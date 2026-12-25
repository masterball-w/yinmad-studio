"""Audio I/O, approximate draft segmentation and final mixing."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np

SR = 44100
CJK = re.compile(r"[\u4e00-\u9fff]")
TOKEN = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+")


# ---------------------------------------------------------------- basic audio I/O
def run(cmd: list[str], **kw):
    r = subprocess.run(cmd, capture_output=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(" ".join(map(str, cmd))[:300] + "\n" + (r.stderr or b"").decode("utf-8", "ignore")[-600:])
    return r


def load_audio(path, sr=SR, mono=True):
    """Decode any media file through ffmpeg to float32 [-1,1]."""
    ch = 1 if mono else 2
    r = run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", str(ch), "-ar", str(sr), "-f", "f32le", "-"])
    y = np.frombuffer(r.stdout, np.float32).astype(np.float32)
    if not mono:
        y = y.reshape(-1, 2).T
    return y


def save_wav(path, y, sr=SR):
    import soundfile as sf
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if y.ndim == 2 and y.shape[0] == 2 and y.shape[1] != 2:
        y = y.T
    sf.write(str(path), np.clip(y, -1.0, 1.0), sr, subtype="PCM_16")


def rms_db(x):
    return float(20 * np.log10(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2)) + 1e-9))


def ebur128(path):
    r = subprocess.run(["ffmpeg", "-nostats", "-hide_banner", "-i", str(path), "-filter_complex",
                        "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True)
    tail = r.stderr[r.stderr.rfind("Summary:"):] if "Summary:" in r.stderr else r.stderr[-2000:]

    def grab(pat):
        m = re.search(pat, tail)
        return float(m.group(1)) if m else None
    return {"lufs": grab(r"I:\s+(-?[\d.]+) LUFS"), "lra": grab(r"LRA:\s+(-?[\d.]+) LU"),
            "true_peak": grab(r"Peak:\s+(-?[\d.]+) dBFS")}


def resample_array(y, sr_from, sr_to):
    if sr_from == sr_to:
        return y
    import librosa
    return librosa.resample(y.astype(np.float32), orig_sr=sr_from, target_sr=sr_to)


def pyin_f0(y, sr=22050, fmin=70, fmax=1100):
    """mono float32 @ sr -> (f0 array, times, midi median)."""
    import librosa
    y22 = resample_array(y, sr, 22050)
    f0, _, _ = librosa.pyin(y22, fmin=fmin, fmax=fmax, sr=22050, frame_length=2048, hop_length=256)
    good = f0[~np.isnan(f0)]
    if len(good) == 0:
        return None, None
    midi = float(np.median(69 + 12 * np.log2(good / 440.0)))
    return f0, midi


def tokens_of(text: str) -> list[str]:
    return TOKEN.findall(text)


def split_syllables(y, sr, text):
    """Return list of (start_s, end_s, token). Energy-valley split, one token per syllable."""
    toks = tokens_of(text)
    if not toks:
        return []
    n = len(y)
    if len(toks) == 1:
        return [(0.0, n / sr, toks[0])]
    hop = int(0.01 * sr)
    nf = max(1, (n - int(0.025 * sr)) // hop)
    win = np.hanning(int(0.025 * sr)).astype(np.float32)
    rms = np.array([np.sqrt(np.mean(y[i * hop:i * hop + len(win)] ** 2) + 1e-12) for i in range(nf)])
    log_e = np.log(rms + 1e-5)
    # smooth a little
    log_e = np.convolve(log_e, np.ones(3) / 3, mode="same")
    K = len(toks)
    bounds = [0]
    for k in range(1, K):
        target = int(k * nf / K)
        winf = max(1, int(0.28 * nf / K))
        lo, hi = max(bounds[-1] + 2, target - winf), min(nf - 1, target + winf)
        if hi <= lo:
            b = min(nf - 1, max(bounds[-1] + 1, target))
        else:
            b = lo + int(np.argmin(log_e[lo:hi]))
        bounds.append(b)
    bounds.append(nf)
    out = []
    for k, tok in enumerate(toks):
        a = bounds[k] * hop
        b = min(n, bounds[k + 1] * hop) if k < K - 1 else n
        if b - a < int(0.03 * sr) and k < K - 1:
            b = min(n, a + int(0.04 * sr))
        out.append((a / sr, b / sr, tok))
    return out


def loudnorm_two_pass(src, dst, I=-7.0, TP=-1.0, LRA=3.0):
    base = f"loudnorm=I={I}:TP={TP}:LRA={LRA}"
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(src), "-af", base + ":print_format=json",
                        "-f", "null", "-"], capture_output=True, text=True)
    txt = r.stderr
    try:
        j = json.loads(txt[txt.rfind("{"):txt.rfind("}") + 1])
        af = (f"loudnorm=I={I}:TP={TP}:LRA={LRA}:measured_I={j['input_i']}:measured_TP={j['input_tp']}"
              f":measured_LRA={j['input_lra']}:measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true")
        run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", af, "-ar", str(SR), "-c:a", "pcm_s16le", str(dst)])
        return True
    except Exception:
        run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", base, "-ar", str(SR), "-c:a", "pcm_s16le", str(dst)])
        return False


def cmd_mix(a):
    voc_raw = load_audio(a.vocal, SR, True)
    # vocal clarity chain: HPF + presence + gentle compression (clarity for tuned consonant-heavy chops)
    if getattr(a, "vocal_fx", True):
        tmpv = str(Path(a.out).with_suffix(".vocal_fx.wav"))
        af = ("highpass=f=85,equalizer=f=130:t=q:w=1:g=1.5,equalizer=f=2900:t=q:w=1.1:g=3.0,"
              "acompressor=threshold=0.12:ratio=2.8:attack=4:release=70")
        run(["ffmpeg", "-v", "error", "-y", "-i", str(a.vocal), "-af", af, "-ar", str(SR), "-ac", "1",
             "-c:a", "pcm_s16le", tmpv])
        voc = load_audio(tmpv, SR, True)
        try:
            os.remove(tmpv)
        except OSError:
            pass
        if len(voc) < len(voc_raw):
            voc = np.pad(voc, (0, len(voc_raw) - len(voc)))
        voc = voc[:len(voc_raw)]
    else:
        voc = voc_raw
    rev = float(getattr(a, "vocal_reverb", 0.0))
    if rev > 0:
        from scipy.signal import fftconvolve
        ir_len = max(0.15, float(getattr(a, "reverb_ms", 700.0)) / 1000.0)
        rng = np.random.default_rng(1234)
        n_ir = int(ir_len * SR)
        t_ir = np.arange(n_ir) / SR
        ir = rng.standard_normal(n_ir).astype(np.float32) * np.exp(-t_ir * (6.9 / ir_len)).astype(np.float32)
        ir = np.diff(ir, prepend=0)  # high-pass-ish, room-like
        ir[:int(0.015 * SR)] *= np.linspace(0, 1, int(0.015 * SR), dtype=np.float32)
        ir /= (np.sqrt(np.mean(ir.astype(np.float64) ** 2)) + 1e-9)
        wet = fftconvolve(voc, ir, mode="full")[:len(voc)].astype(np.float32)
        wet /= (np.sqrt(np.mean(wet.astype(np.float64) ** 2)) + 1e-9)
        vr = np.sqrt(np.mean(voc.astype(np.float64) ** 2)) + 1e-9
        voc = voc + wet * (vr * rev)
    dur = len(voc) / SR
    bgm = load_audio(a.bgm, SR, False) if a.bgm else np.zeros((2, len(voc)), np.float32)
    if bgm.shape[1] < len(voc):
        bgm = np.pad(bgm, ((0, 0), (0, len(voc) - bgm.shape[1])))
    bgm = bgm[:, :len(voc)]
    # additional beds (original ambience / SFX track from rea-video stems); summed before gain staging
    for bp in (getattr(a, "bed", None) or []):
        if not bp or not os.path.exists(bp):
            continue
        bx = load_audio(bp, SR, False)
        if bx.shape[1] < len(voc):
            bx = np.pad(bx, ((0, 0), (0, len(voc) - bx.shape[1])))
        bgm = bgm + bx[:, :len(voc)]
    carve = float(getattr(a, "bgm_carve_db", 0.0))
    if carve > 0 and a.bgm:
        from scipy.signal import sosfilt
        # gentle 1.5-4 kHz dip on the backing so consonants of the tuned voice cut through
        import librosa
        try:
            b22 = librosa.resample(bgm, orig_sr=SR, target_sr=22050, axis=1)
            S = librosa.stft(b22, n_fft=2048, hop_length=512)
            fr = librosa.fft_frequencies(sr=22050, n_fft=2048)
            w = np.exp(-0.5 * ((np.log2(np.maximum(fr, 1) / 2500.0)) / 0.55) ** 2)
            gain = 1.0 - (1.0 - 10 ** (-carve / 20.0)) * w
            y22 = librosa.istft(S * gain[:, None], hop_length=512, length=b22.shape[1])
            b2 = librosa.resample(y22, orig_sr=22050, target_sr=SR, axis=1)
            if b2.shape[1] < bgm.shape[1]:
                b2 = np.pad(b2, ((0, 0), (0, bgm.shape[1] - b2.shape[1])))
            bgm = b2[:, :bgm.shape[1]].astype(np.float32)
        except Exception:
            pass
    target_diff = float(a.vocal_vs_music_db)
    rv = np.sqrt(np.mean(voc.astype(np.float64) ** 2) + 1e-12)
    rm = np.sqrt(np.mean(bgm.astype(np.float64) ** 2) + 1e-12)
    bgm_gain = rv / (10 ** (target_diff / 20)) / max(rm, 1e-6)
    # sidechain duck: pull the backing down while the vocal is sounding so words stay readable
    duck_db = float(getattr(a, "duck_db", 0.0))
    if duck_db > 0:
        hop = int(0.01 * SR)
        nf = max(1, len(voc) // hop)
        env = np.sqrt(np.mean((voc[:nf * hop].reshape(nf, hop).astype(np.float64)) ** 2, axis=1) + 1e-12)
        thr = max(np.percentile(env, 70) * 0.45, 0.015)
        act = np.clip((env - thr) / (np.percentile(env, 90) + 1e-9), 0.0, 1.0)
        # smooth: fast attack (3 frames), slow release (18 frames)
        sm = np.zeros_like(act)
        v = 0.0
        for i in range(len(act)):
            v = act[i] if act[i] > v else v * 0.86 + act[i] * 0.14
            sm[i] = v
        depth = 1.0 - 10 ** (-duck_db / 20.0)
        g = 1.0 - depth * np.interp(np.arange(len(voc)), np.arange(nf) * hop + hop / 2, sm)
    else:
        g = np.ones(len(voc), dtype=np.float64)
    mix = bgm * (bgm_gain * g[None, :])
    mix = mix + voc[None, :] * float(a.vocal_gain)
    for item in (a.adlib or "").split(","):
        if not item.strip():
            continue
        parts = item.split("@")
        p = parts[0]
        t = float(parts[1]) if len(parts) > 1 else 0.0
        dg = float(parts[2]) if len(parts) > 2 else 0.5
        ad = load_audio(p, SR, True)
        i = int(t * SR)
        if i >= len(voc):
            continue
        seg = ad[:max(0, len(voc) - i)] * dg
        # mono adlib into both channels, slightly wide (delayed 9 ms on R for chaos feel)
        mix[0, i:i + len(seg)] += seg
        d = int(0.009 * SR)
        if i + d < len(voc):
            sr_ = seg[:max(0, len(voc) - i - d)]
            mix[1, i + d:i + d + len(sr_)] += sr_ * 0.92
            mix[1, i:i + len(sr_)] += seg[:len(sr_)] * 0.25
        else:
            mix[1, i:i + len(seg)] += seg * 0.9
    # master: normalise, soft-clip, then hit target loudness (LUFS -7 ± 1 like the references)
    peak = float(np.max(np.abs(mix))) + 1e-6
    x = mix / peak * float(a.drive)
    x = np.tanh(x) / np.tanh(float(a.drive))
    x = x / (float(np.max(np.abs(x))) + 1e-6) * 0.95
    tmp = str(Path(a.out).with_suffix(".premaster.wav"))
    save_wav(tmp, x.T, SR)
    src_master = tmp
    if getattr(a, "glue", False):
        tmpg = str(Path(a.out).with_suffix(".glue.wav"))
        run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-af",
             "acompressor=threshold=0.18:ratio=2.0:attack=20:release=220:makeup=1", "-ar", str(SR),
             "-c:a", "pcm_s16le", tmpg])
        src_master = tmpg
    ok = loudnorm_two_pass(src_master, a.out, I=float(a.lufs), TP=-1.0, LRA=float(a.lra))
    for _p in (tmp, str(Path(a.out).with_suffix(".glue.wav"))):
        try:
            os.remove(_p)
        except OSError:
            pass
    info = ebur128(a.out)
    info.update({"vocal_vs_music_target_db": target_diff, "bgm_gain_linear": round(float(bgm_gain), 4),
                 "drive": float(a.drive), "duck_db": duck_db, "bgm_carve_db": carve,
                 "vocal_fx": bool(getattr(a, "vocal_fx", True)), "vocal_reverb": rev,
                 "beds": len(getattr(a, "bed", None) or []), "glue": bool(getattr(a, "glue", False)),
                 "loudnorm_linear": ok, "target_lufs": float(a.lufs), "duration": round(len(voc) / SR, 2)})
    json.dump(info, open(str(Path(a.out).with_suffix(".mix.json")), "w", encoding="utf-8"), indent=1)
    print("mixed ->", a.out, info)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("mix"); p.add_argument("--vocal", required=True); p.add_argument("--bgm"); p.add_argument("--out", required=True)
    p.add_argument("--vocal-vs-music-db", type=float, default=1.0); p.add_argument("--vocal-gain", type=float, default=1.0)
    p.add_argument("--adlib", default=""); p.add_argument("--drive", type=float, default=1.6)
    p.add_argument("--lufs", type=float, default=-14.0); p.add_argument("--lra", type=float, default=3.0)
    p.add_argument("--duck-db", type=float, default=0.0, help="duck backing under vocal by this many dB (clarity)")
    p.add_argument("--vocal-fx", action=argparse.BooleanOptionalAction, default=True,
                   help="HPF + presence EQ + gentle compression for clear consonants")
    p.add_argument("--bgm-carve-db", type=float, default=0.0,
                   help="dip the backing around 2.5 kHz by this much to unmask consonants")
    p.add_argument("--bed", action="append", default=[],
                   help="extra bed stem(s) mixed with --bgm (e.g. original effects/ambience track); repeatable")
    p.add_argument("--vocal-reverb", type=float, default=0.0,
                   help="wet ratio of synthetic room reverb added to the vocal (try 0.08-0.18)")
    p.add_argument("--reverb-ms", type=float, default=700.0, help="reverb impulse length in ms")
    p.add_argument("--glue", action="store_true", help="gentle bus compression before loudness normalisation")
    p.set_defaults(func=cmd_mix)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
