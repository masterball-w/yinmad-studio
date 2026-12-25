#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local voice-cloning front end (AI audio branch).

Uses local models under D:/program/videomake:
  - IndexTTS-2.5 (tested): zero-shot clone from a 3-10s clean single-speaker dry reference clip.
  - Qwen3-TTS Base (optional backend): generate_voice_clone(text, ref_audio, ref_text).

Cleaning pipeline avoids loudnorm noise-floor boosting:
  ffmpeg highpass=75 + afftdn denoise -> trim silence keeping 0.15s padding ->
  active-speech RMS normalize to -18 dBFS (peak <= 0.90) + 8ms edge fades.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path

VIDEOMAKE = Path("D:/program/videomake")
INDEXTTS_PY = VIDEOMAKE / "tts_eval/venv_index/Scripts/python.exe"
QWEN_PY = VIDEOMAKE / "tts_eval/venv/Scripts/python.exe"
WORKER_DIR = Path(__file__).resolve().parent


def _frame_db(y, sr, hop_s=0.01, win_s=0.02):
    import numpy as np
    hop = int(hop_s * sr)
    w = int(win_s * sr)
    if len(y) < w:
        return np.array([-120.0])
    pad = np.pad(y, (w // 2, w // 2))
    n = len(y) // hop
    rms = np.array([np.sqrt(np.mean(pad[i * hop:i * hop + w] ** 2) + 1e-12) for i in range(n)])
    return 20.0 * np.log10(rms + 1e-12)


def clean_wav(src, dst, target_rms_db=-18.0, peak_limit=0.90, denoise_nr=10.0, denoise_nf=-45.0):
    """Denoise, trim leading/trailing dead silence, and active-RMS normalize WITHOUT loudnorm."""
    tmp = str(dst) + ".dn.wav"
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-i", str(src),
        "-ac", "1", "-ar", "44100",
        "-af", f"highpass=f=75,afftdn=nr={denoise_nr}:nf={denoise_nf}:tn=1",
        "-c:a", "pcm_s16le", tmp,
    ], check=False)
    if not (os.path.exists(tmp) and os.path.getsize(tmp) > 1000):
        return False
    try:
        import numpy as np
        import soundfile as sf
        y, sr = sf.read(tmp)
        y = (y.mean(1) if y.ndim > 1 else y).astype(np.float64)
        dbs = _frame_db(y, sr)
        pk_db = float(dbs.max())
        nf_db = float(np.percentile(dbs, 5))
        act_idx = np.flatnonzero(dbs > max(pk_db - 36.0, nf_db + 8.0))
        if len(act_idx):
            s0 = max(0, int((act_idx[0] * 0.01 - 0.15) * sr))
            s1 = min(len(y), int((act_idx[-1] * 0.01 + 0.15) * sr))
            y = y[s0:s1]
        dbs2 = _frame_db(y, sr)
        act_f = np.flatnonzero(dbs2 > max(float(dbs2.max()) - 22.0, float(np.percentile(dbs2, 5)) + 10.0))
        if len(act_f):
            hop = int(0.01 * sr)
            mask = np.zeros(len(y), dtype=bool)
            for idx in act_f:
                mask[idx * hop:min(len(y), (idx + 1) * hop)] = True
            act_rms = float(np.sqrt(np.mean(y[mask] ** 2) + 1e-12))
        else:
            act_rms = float(np.sqrt(np.mean(y ** 2) + 1e-12))
        y *= (10.0 ** (target_rms_db / 20.0) / max(act_rms, 1e-12))
        pk = float(np.max(np.abs(y)) + 1e-12)
        if pk > peak_limit:
            y *= (peak_limit / pk)
        nf = int(0.008 * sr)
        if len(y) > 2 * nf:
            y[:nf] *= np.linspace(0, 1, nf)
            y[-nf:] *= np.linspace(1, 0, nf)
        sf.write(str(dst), y.astype(np.float32), sr, subtype="PCM_16")
        os.remove(tmp)
        return True
    except Exception:
        # Fallback: trim silence + fixed fade without loudnorm
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-i", tmp,
            "-af", "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.12,"
                   "areverse,silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.12,areverse,"
                   "afade=t=in:st=0:d=0.008,areverse,afade=t=in:st=0:d=0.008,areverse",
            "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", str(dst),
        ], check=False)
        if os.path.exists(tmp):
            os.remove(tmp)
        return os.path.exists(dst) and os.path.getsize(dst) > 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["indextts", "qwen"], default="indextts")
    ap.add_argument("--ref", default="", help="default reference audio (clean 3-10s single-speaker dry speech)")
    ap.add_argument("--ref-text", default="", help="what the reference says (needed by qwen backend)")
    ap.add_argument("--lines", help="json list: [{id,text,ref?,duration_factor?,emo_text?,emo_audio?,emo_alpha?,seed?}]")
    ap.add_argument("--text", help="single line text (alternative to --lines)")
    ap.add_argument("--out-name", default="line1")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lang", default="ZH")
    ap.add_argument("--duration-factor", type=float, default=1.0, help="default IndexTTS duration_factor (1.25-1.45 slows cleanly)")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--keep-raw", action="store_true", help="keep raw TTS wavs next to cleaned ones")
    a = ap.parse_args()

    if a.lines:
        lines = json.load(open(a.lines, encoding="utf-8"))
    elif a.text:
        lines = [{"id": a.out_name, "text": a.text}]
    else:
        raise SystemExit("need --lines or --text")
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(exist_ok=True)
    jobs = []
    for i, ln in enumerate(lines):
        j = dict(ln)
        j.setdefault("id", f"l{i+1:02d}")
        j["out"] = j["id"] + ".wav"
        j.setdefault("duration_factor", a.duration_factor)
        jobs.append(j)
    jobs_path = out_dir / "indextts_jobs.json"
    json.dump(jobs, open(jobs_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    ref = str(Path(a.ref).resolve()) if a.ref else ""
    if ref and not os.path.exists(ref):
        raise SystemExit("missing reference audio: " + ref)
    if not ref and not all(j.get("ref") for j in jobs):
        raise SystemExit("need --ref or per-job 'ref' for every line")

    t0 = time.time()
    if a.backend == "indextts":
        if not INDEXTTS_PY.exists():
            raise SystemExit("IndexTTS venv python not found: " + str(INDEXTTS_PY))
        worker = WORKER_DIR / "clone_voice_indextts_worker.py"
        cmd = [str(INDEXTTS_PY), str(worker), "--jobs", str(jobs_path),
               "--out-dir", str(raw_dir), "--lang", a.lang, "--duration-factor", str(a.duration_factor)]
        if ref:
            cmd += ["--ref", ref]
        if a.skip_existing:
            cmd += ["--skip-existing"]
    else:
        if not QWEN_PY.exists():
            raise SystemExit("Qwen TTS venv python not found: " + str(QWEN_PY))
        worker = WORKER_DIR / "clone_voice_qwen_worker.py"
        cmd = [str(QWEN_PY), str(worker), "--ref", ref, "--ref-text", a.ref_text,
               "--jobs", str(jobs_path), "--out-dir", str(raw_dir)]
    print("running:", " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit(f"voice clone worker failed ({r.returncode})")
    manifest = []
    for j in jobs:
        raw = raw_dir / j["out"]
        clean = out_dir / j["out"]
        if not raw.exists():
            print("MISSING output", raw, file=sys.stderr)
            continue
        clean_wav(raw, clean)
        manifest.append({"id": j["id"], "text": j["text"], "raw": str(raw), "path": str(clean)})
        print("  clean ->", clean, flush=True)
    json.dump({"backend": a.backend, "ref": ref, "lines": manifest},
              open(out_dir / "manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"done {len(manifest)} lines in {time.time()-t0:.1f}s -> {out_dir/'manifest.json'}")


if __name__ == "__main__":
    main()
