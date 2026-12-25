"""Approximate draft segmentation of generated phrases. Check boundaries before reuse."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from audio_ops import load_audio, save_wav, pyin_f0, split_syllables, tokens_of, SR


def trim_silence(y, sr=SR, rel_db=-25.0):
    hop = int(0.01 * sr)
    nf = max(1, len(y) // hop)
    env = np.sqrt(np.mean(y[:nf * hop].reshape(nf, hop).astype(np.float64) ** 2, axis=1) + 1e-12)
    if env.max() <= 1e-6:
        return y
    act = np.where(env > env.max() * 10 ** (rel_db / 20))[0]
    a = max(0, int(act[0]) * hop - int(0.01 * sr))
    b = min(len(y), (int(act[-1]) + 1) * hop + int(0.03 * sr))
    return y[a:b]


def compress_pauses(y, sr=SR, max_gap=0.06, rel_db=-25.0, min_seg=0.04):
    """Prepare a whole TTS line: trim leading/trailing noise with a safety pad (preserves soft onsets),
    then compress long internal TTS pauses (>=0.18s below ~20% peak) down to ~60ms so the energy-valley
    splitter does not stuff silence into syllable clips. Returns condensed audio."""
    hop = max(1, int(0.01 * sr))
    nf = len(y) // hop
    if nf < 2:
        return y
    rms = np.sqrt(np.mean(y[:nf * hop].reshape(nf, hop).astype(np.float64) ** 2, axis=1) + 1e-12)
    mx = float(rms.max())
    if mx <= 1e-6:
        return y
    # 1) trim edges: first/last frame above rel_db (default -25dB), pad before 80ms + after 40ms
    act = np.where(rms > mx * 10 ** (rel_db / 20.0))[0]
    if len(act):
        a = max(0, int(act[0]) * hop - int(0.08 * sr))
        b = min(len(y), (int(act[-1]) + 1) * hop + int(0.04 * sr))
        y = y[a:b]
    # 2) internal long low-energy runs: remove middle, keep 30ms each side
    nf = len(y) // hop
    rms = np.sqrt(np.mean(y[:nf * hop].reshape(nf, hop).astype(np.float64) ** 2, axis=1) + 1e-12)
    norm = rms / (float(rms.max()) + 1e-12)
    low = norm < 0.20
    keep = np.ones(len(y), dtype=bool)
    i = 0
    while i < nf:
        if low[i]:
            j = i
            while j < nf and low[j]:
                j += 1
            if (j - i) * 0.01 >= 0.18:
                cs = i * hop + int(0.03 * sr)
                ce = j * hop - int(0.03 * sr)
                if ce > cs:
                    keep[cs:ce] = False
            i = j
        else:
            i += 1
    return y[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", help="cloned/manifest.json")
    ap.add_argument("--lines-json", help="alternative: [{id,text,path}]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-punctuation", action="store_true")
    a = ap.parse_args()
    if a.manifest:
        lines = json.load(open(a.manifest, encoding="utf-8"))["lines"]
    elif a.lines_json:
        lines = json.load(open(a.lines_json, encoding="utf-8"))
    else:
        raise SystemExit("need --manifest or --lines-json")
    outroot = Path(a.out); (outroot / "clips").mkdir(parents=True, exist_ok=True)
    rows = []
    for li, ln in enumerate(lines):
        lid = str(ln.get("id", f"l{li+1:02d}"))
        text = ln["text"]
        y = load_audio(ln["path"], SR, True)
        y = compress_pauses(y, SR)
        if len(y) < int(0.10 * SR):
            print("WARN too short", lid, file=sys.stderr); continue
        _, src_midi = pyin_f0(y, SR, fmin=65, fmax=500)
        if src_midi is None:
            _, src_midi = pyin_f0(y, SR, fmin=65, fmax=700)
        if src_midi is None:
            src_midi = 51.8
        parts = split_syllables(y, SR, text)
        toks = tokens_of(text)
        for k, (s0, e0, ch) in enumerate(parts):
            c = y[int(s0 * SR):int(e0 * SR)].copy()
            if len(c) < 600:
                continue
            f = max(12, int(0.004 * SR))
            c[:f] *= np.linspace(0, 1, f, dtype=np.float32)
            c[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
            r = float(np.sqrt(np.mean(c.astype(np.float64) ** 2)) + 1e-9)
            if r > 1e-4:
                c *= 0.10 / r
            pk = float(np.max(np.abs(c))) + 1e-6
            if pk > 0.95:
                c *= 0.95 / pk
            cid = f"{lid}_s{k}"
            cp = outroot / "clips" / f"{cid}.wav"
            save_wav(cp, c, SR)
            rows.append({"id": cid, "part": 0, "line_idx": li, "bvid": lid, "line_text": text,
                         "char": ch, "k": k, "n": len(toks), "path": str(cp), "dur": round(len(c) / SR, 3),
                         "rms": round(float(np.sqrt(np.mean(c.astype(np.float64) ** 2))), 4),
                         "src_midi": round(float(src_midi), 2),
                         "src_f0_hz": round(float(440 * 2 ** ((src_midi - 69) / 12)), 1)})
        print(f"{lid}: {len(parts)} syllables from {len(y)/SR:.2f}s", flush=True)
    json.dump({"rows": rows}, open(outroot / "syllables.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"wrote {len(rows)} syllable clips -> {outroot/'syllables.json'}")


if __name__ == "__main__":
    main()
