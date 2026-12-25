#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Forced alignment (FunASR fa-zh), consonant-safe syllable slicing, and gentle de-hiss post-processing.

Subcommands:
  align  : Run FunASR fa-zh on one wav or a batch jobs JSON (auto-reexecs into venv_index if needed).
  slice  : Convert fa-zh timestamps to tight, onset-safe [[start,end],...] with:
             - strict leading/trailing/pause margin caps (95/110/70 ms)
             - unvoiced consonant left-boundary valley protection (b/p/d/t/g/k/j/q/x/zh/ch/sh/z/c/s/f/h)
             - leading dead-silence trim for tight beat entry
  post   : Gentle vocal post-processing (75Hz HPF + subtle 6.5kHz+ high-shelf de-hiss + peak 0.88).
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys
from pathlib import Path

INDEX_PY = "D:/program/videomake/tts_eval/venv_index/Scripts/python.exe"
UNVOICED_INITIALS = {"b", "p", "d", "t", "g", "k", "j", "q", "x", "zh", "ch", "sh", "z", "c", "s", "f", "h"}


def _frame_dbc(y, sr):
    import numpy as np
    from scipy.ndimage import gaussian_filter1d
    hop = int(0.01 * sr)
    w = int(0.02 * sr)
    yy = np.r_[np.zeros(w // 2), y, np.zeros(w // 2)]
    n = len(y) // hop
    if n < 1:
        return np.array([-120.0])
    db = 20.0 * np.log10(np.array([np.sqrt(np.mean(yy[i * hop:i * hop + w] ** 2) + 1e-12) for i in range(n)]) + 1e-9)
    return gaussian_filter1d(db, 1.0)


def make_slices(wav_path: str, ts: list[list[float]], text: str,
                pause_thr=0.15, act_db=24.0, nf_margin=10.0) -> list[list[float]]:
    import numpy as np
    import soundfile as sf
    from pypinyin import lazy_pinyin, Style
    y, sr = sf.read(wav_path)
    if y.ndim > 1:
        y = y.mean(1)
    dur = len(y) / sr
    n_chars = len(text)
    max_e = max(0.05, dur - 0.002)
    dbs = _frame_dbc(y, sr)
    pk = float(dbs.max())
    nf = float(np.percentile(dbs, 5))
    thr = max(pk - act_db, nf + nf_margin)
    active = np.convolve((dbs > thr).astype(int), np.ones(3, dtype=int), "same") >= 2
    aa = np.flatnonzero(active)
    on = float(aa[0] * 0.01) if len(aa) else 0.0
    off = float(aa[-1] * 0.01) if len(aa) else max_e

    if len(ts) != n_chars:
        raise ValueError(f"fa-zh timestamp count {len(ts)} != text length {n_chars}")

    initials = lazy_pinyin(text, style=Style.INITIALS, strict=False)
    sp = [[float(s), float(e)] for s, e in ts]
    sp[0][0] = max(0.0, max(ts[0][0] - 0.095, min(ts[0][0], on) - 0.020))
    sp[-1][1] = min(max_e, min(ts[-1][1] + 0.110, max(ts[-1][1], off) + 0.015))

    for k in range(n_chars - 1):
        gap = ts[k + 1][0] - ts[k][1]
        if gap <= pause_thr:
            bnd = ts[k][1]
            if gap <= 0.025 and initials[k + 1] in UNVOICED_INITIALS:
                win_lo = max(ts[k][0] + 0.110, ts[k + 1][0] - 0.055)
                win_hi = ts[k + 1][0]
                if win_hi > win_lo + 0.010:
                    i0 = max(0, int(round(win_lo * 100)))
                    i1 = min(len(dbs), int(round(win_hi * 100)) + 1)
                    if i1 > i0:
                        bnd = float((i0 + int(np.argmin(dbs[i0:i1]))) * 0.01)
            sp[k][1] = bnd
            sp[k + 1][0] = bnd
        else:
            mid = (ts[k][1] + ts[k + 1][0]) / 2.0
            i0 = int(round(ts[k][1] * 100))
            i1 = max(i0 + 1, int(round(mid * 100)))
            act = np.flatnonzero(active[i0:min(len(active), i1)])
            tail = (i0 + act[-1]) * 0.01 if len(act) else ts[k][1]
            sp[k][1] = min(mid, min(ts[k][1] + 0.070, tail + 0.025))
            j0 = int(round(mid * 100))
            j1 = max(j0 + 1, int(round(ts[k + 1][0] * 100)))
            act2 = np.flatnonzero(active[j0:min(len(active), j1)])
            head = (j0 + act2[0]) * 0.01 if len(act2) else ts[k + 1][0]
            sp[k + 1][0] = max(mid, max(ts[k + 1][0] - 0.095, min(ts[k + 1][0], head) - 0.015))

    thr_onset = pk - 30.0
    for k in range(n_chars):
        s, e = sp[k]
        if ts[k][0] - s > 0.040:
            i0 = max(0, int(round(s * 100)))
            i1 = min(len(dbs), int(round(ts[k][0] * 100)) + 1)
            act_h = np.flatnonzero(dbs[i0:i1] > thr_onset)
            if len(act_h):
                first_act = (i0 + int(act_h[0])) * 0.01
                new_s = min(ts[k][0] - 0.020, max(s, first_act - 0.015))
                if k == 0 or new_s >= sp[k - 1][1]:
                    sp[k][0] = new_s

    min_len = 0.02
    for k in range(n_chars):
        s, e = sp[k]
        s = max(0.0 if k == 0 else sp[k - 1][1], s)
        s = min(s, max_e - (n_chars - k) * min_len)
        e = max(s + min_len, e)
        e = min(e, max_e - (n_chars - 1 - k) * min_len)
        sp[k] = [round(float(s), 3), round(float(e), 3)]
    for k in range(n_chars - 1):
        if sp[k][1] > sp[k + 1][0]:
            m = round((sp[k][1] + sp[k + 1][0]) / 2.0, 3)
            sp[k][1] = m
            sp[k + 1][0] = m
    return sp


def post_process(in_wav: str, out_wav: str, hpf_hz=75.0, warmth_db=0.0, peak=0.88):
    import numpy as np
    import soundfile as sf
    from scipy.signal import butter, sosfiltfilt
    y, sr = sf.read(in_wav)
    if y.ndim > 1:
        y = y.mean(1)
    y = y.astype(np.float64)
    y = sosfiltfilt(butter(2, hpf_hz, btype="high", fs=sr, output="sos"), y)
    pts = [
        (hpf_hz, 0.0),
        (160.0, warmth_db * 0.6),
        (220.0, warmth_db),
        (450.0, warmth_db * 0.3),
        (1500.0, 0.0),
        (5000.0, 0.0),
        (6500.0, -1.5),
        (9000.0, -2.5),
        (16000.0, -3.0),
    ]
    n = len(y)
    X = np.fft.rfft(y)
    f = np.fft.rfftfreq(n, 1.0 / sr)
    g = np.interp(np.log(np.maximum(f, 1.0)), np.log([p[0] for p in pts]), [p[1] for p in pts],
                  left=pts[0][1], right=pts[-1][1])
    y = np.fft.irfft(X * 10.0 ** (g / 20.0), n=n)
    y = y / (float(np.max(np.abs(y))) + 1e-12) * peak
    nf = int(0.004 * sr)
    if len(y) > 2 * nf:
        y[:nf] *= np.linspace(0, 1, nf)
        y[-nf:] *= np.linspace(1, 0, nf)
    Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_wav, y.astype(np.float32), sr, subtype="PCM_16")


def cmd_align(a):
    try:
        from funasr import AutoModel
    except Exception:
        if os.path.exists(INDEX_PY) and Path(INDEX_PY).resolve() != Path(sys.executable).resolve():
            raise SystemExit(subprocess.run([INDEX_PY, "-X", "utf8", str(Path(__file__).resolve()), *sys.argv[1:]]).returncode)
        raise SystemExit("funasr is required (use venv_index for fa-zh)")
    m = AutoModel(model="fa-zh", disable_update=True)
    if a.jobs:
        jobs = json.load(open(a.jobs, encoding="utf-8"))
        out = {}
        for j in jobs:
            cid = j["id"]
            txt = j.get("clean_text") or j["text"].rstrip("！？。，,.!?")
            wav = os.path.join(a.audio_dir, j["out"]) if a.audio_dir else j["wav"]
            r = m.model.inference(data_in=[[wav, txt]], key=[cid], data_type=["sound", "text"], **dict(m.kwargs))
            ts_s = [[round(x[0] / 1000.0, 4), round(x[1] / 1000.0, 4)] for x in r[0][0]["timestamp"]]
            out[cid] = dict(text=txt, ts=ts_s)
            if len(ts_s) != len(txt):
                print(f"WARN {cid}: ts={len(ts_s)} != text={len(txt)}", flush=True)
    else:
        if not (a.wav and a.text):
            raise SystemExit("pass --jobs or both --wav and --text")
        r = m.model.inference(data_in=[[a.wav, a.text]], key=["item"], data_type=["sound", "text"], **dict(m.kwargs))
        ts_s = [[round(x[0] / 1000.0, 4), round(x[1] / 1000.0, 4)] for x in r[0][0]["timestamp"]]
        out = dict(text=a.text, ts=ts_s)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("WROTE", a.out)


def cmd_slice(a):
    data = json.load(open(a.fa_json, encoding="utf-8"))
    ts = data[a.key]["ts"] if a.key else data["ts"]
    sp = make_slices(a.wav, ts, a.text, pause_thr=a.pause_thr, act_db=a.act_db, nf_margin=a.nf_margin)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(sp, f)
    print("WROTE", a.out, sp)


def cmd_post(a):
    post_process(a.inp, a.out, hpf_hz=a.hpf_hz, warmth_db=a.warmth_db, peak=a.peak)
    print("WROTE", a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("align", help="run FunASR fa-zh forced alignment")
    p1.add_argument("--wav")
    p1.add_argument("--text")
    p1.add_argument("--jobs", help="batch jobs json [{id,text/clean_text,out/wav}]")
    p1.add_argument("--audio-dir", default="")
    p1.add_argument("--out", required=True)
    p1.set_defaults(func=cmd_align)

    p2 = sub.add_parser("slice", help="build consonant-safe, onset-trimmed [[start,end],...] from fa-zh JSON")
    p2.add_argument("--wav", required=True)
    p2.add_argument("--text", required=True)
    p2.add_argument("--fa-json", required=True)
    p2.add_argument("--key", default="", help="entry key inside batch fa JSON")
    p2.add_argument("--pause-thr", type=float, default=0.15)
    p2.add_argument("--act-db", type=float, default=24.0)
    p2.add_argument("--nf-margin", type=float, default=10.0)
    p2.add_argument("--out", required=True)
    p2.set_defaults(func=cmd_slice)

    p3 = sub.add_parser("post", help="gentle HPF + high-shelf de-hiss post-processing (no 2nd WORLD pass)")
    p3.add_argument("--in", dest="inp", required=True)
    p3.add_argument("--out", required=True)
    p3.add_argument("--hpf-hz", type=float, default=75.0)
    p3.add_argument("--warmth-db", type=float, default=0.0)
    p3.add_argument("--peak", type=float, default=0.88)
    p3.set_defaults(func=cmd_post)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
