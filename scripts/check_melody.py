#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independently verify tuned dry vocals against a real reference vocal track.

Checks two things that comparing against hand-written notes.json cannot detect:
  1. Melody & contour fidelity (F0 correlation, shifted MAE, per-line shift drift).
  2. Raw reference bleed ("ghost layer" detection via normalized waveform cross-correlation).

Auto re-execs into $OTTO_PYWORLD_PY or the local venv if librosa/scipy/soundfile are missing.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

try:
    import librosa  # noqa: F401
    import numpy as np  # noqa: F401
    import soundfile as sf  # noqa: F401
    from scipy.signal import correlate  # noqa: F401
except Exception:
    _cands = [
        os.environ.get('OTTO_PYWORLD_PY', ''),
        'D:/program/videomake/tts_eval/venv/Scripts/python.exe',
    ]
    for _py in _cands:
        if _py and os.path.exists(_py) and Path(_py).resolve() != Path(sys.executable).resolve():
            raise SystemExit(subprocess.run([_py, str(Path(__file__).resolve()), *sys.argv[1:]]).returncode)
    raise SystemExit(
        'Missing librosa/numpy/scipy/soundfile; set OTTO_PYWORLD_PY to a suitable Python interpreter.'
    )

import librosa
import numpy as np
from scipy.signal import correlate

SR = 22050
HOP = 256
FMIN = 65.0
FMAX = 700.0


def load_segment(path: str, offset: float, duration: float | None) -> np.ndarray:
    y, _ = librosa.load(path, sr=SR, mono=True, offset=offset, duration=duration)
    if not y.size or not np.isfinite(y).all():
        raise ValueError(f'Empty or non-finite audio: {path}')
    return y.astype(np.float64)


def extract_midi(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f0, vf, _ = librosa.pyin(y, fmin=FMIN, fmax=FMAX, sr=SR, hop_length=HOP)
    t = librosa.times_like(f0, sr=SR, hop_length=HOP)
    midi = np.where(vf & np.isfinite(f0) & (f0 > 0), 69.0 + 12.0 * np.log2(np.maximum(f0, 1e-9) / 440.0), np.nan)
    return t, midi


def safe_corr(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return None
    val = float(np.corrcoef(a, b)[0, 1])
    return val if math.isfinite(val) else None


def bleed_check(
    tuned: np.ndarray,
    ref: np.ndarray,
    win_s: float = 3.0,
    step_s: float = 2.0,
    max_ms: float = 50.0,
    max_bleed_corr: float = 0.20,
) -> dict:
    n = min(len(tuned), len(ref))
    pad = max(1, round(SR * max_ms / 1000.0))
    if n < max(32, 2 * pad + 16):
        return {
            'status': 'too_short',
            'max_ms': max_ms,
            'threshold': max_bleed_corr,
            'max_abs_wave_corr': None,
            'median_abs_wave_corr': None,
            'windows': [],
            'suspected': False,
        }
    length = min(round(win_s * SR), n - 2 * pad)
    hop = max(1, round(step_s * SR))
    last = n - length - pad
    if last <= pad:
        starts = [pad]
    else:
        starts = list(range(pad, last + 1, hop))
        if last - starts[-1] >= length // 2:
            starts.append(last)

    rows = []
    peaks = []
    for i in starts:
        y = ref[i:i + length].astype(np.float64)
        y = y - y.mean()
        x = tuned[i - pad:i + length + pad].astype(np.float64)
        ey = float(np.sum(y * y))
        if ey < 1e-10 * length or float(np.var(x)) < 1e-10:
            rows.append({'start_s': round(i / SR, 3), 'status': 'silent'})
            continue
        acc = np.cumsum(np.r_[0.0, x])
        acc2 = np.cumsum(np.r_[0.0, x * x])
        ex = acc2[length:] - acc2[:-length] - (acc[length:] - acc[:-length]) ** 2 / length
        z = correlate(x, y, mode='valid', method='fft') / np.sqrt(np.maximum(ex, 1e-10 * length) * ey)
        az = np.abs(z)
        j = int(np.argmax(az))
        peak = float(az[j])
        signed = float(z[j])
        peaks.append(peak)
        rows.append({
            'start_s': round(i / SR, 3),
            'status': 'ok',
            'lag_ms': round((j - pad) * 1000.0 / SR, 3),
            'wave_corr': round(signed, 5),
            'abs_wave_corr': round(peak, 5),
        })

    max_corr = round(max(peaks), 5) if peaks else None
    med_corr = round(float(np.median(peaks)), 5) if peaks else None
    suspected = (max_corr is not None) and (max_corr >= max_bleed_corr)
    return {
        'status': 'suspected' if suspected else ('ok' if peaks else 'silent'),
        'max_ms': max_ms,
        'threshold': max_bleed_corr,
        'max_abs_wave_corr': max_corr,
        'median_abs_wave_corr': med_corr,
        'usable_windows': len(peaks),
        'windows': rows,
        'suspected': suspected,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tuned', required=True, help='tuned dry vocal WAV to verify')
    ap.add_argument('--ref', required=True, help='real reference vocal WAV aligned to same start')
    ap.add_argument('--tuned-offset', type=float, default=0.0, help='start offset (s) in --tuned')
    ap.add_argument('--ref-offset', type=float, default=0.0, help='start offset (s) in --ref')
    ap.add_argument('--duration', type=float, default=None, help='optional duration (s) to compare')
    ap.add_argument('--expected-transpose', type=float, default=None, help='expected semitone shift (tuned - ref)')
    ap.add_argument('--lines-json', default='', help='optional JSON list of {"id","start","end"} relative to offset')
    ap.add_argument('--min-corr', type=float, default=0.55, help='minimum F0 correlation threshold')
    ap.add_argument('--max-mae-st', type=float, default=0.75, help='maximum median abs error (st) after global shift')
    ap.add_argument('--max-shift-drift-st', type=float, default=1.5, help='maximum per-line shift drift (st) vs global shift')
    ap.add_argument('--max-bleed-corr', type=float, default=0.20, help='threshold for raw reference bleed correlation')
    ap.add_argument('--strict', action='store_true', help='exit non-zero if any check fails')
    ap.add_argument('--out', required=True, help='output JSON report path')
    a = ap.parse_args()

    out_path = Path(a.out)
    in_paths = {Path(a.tuned).resolve(), Path(a.ref).resolve()}
    if a.lines_json:
        in_paths.add(Path(a.lines_json).resolve())
    if out_path.resolve() in in_paths:
        ap.error('--out must not overwrite an input file')

    if not all(math.isfinite(x) and x >= 0 for x in (a.tuned_offset, a.ref_offset)):
        ap.error('offsets must be finite and >= 0')
    if a.duration is not None and (not math.isfinite(a.duration) or a.duration <= 0):
        ap.error('--duration must be finite and > 0')

    tuned = load_segment(a.tuned, a.tuned_offset, a.duration)
    ref = load_segment(a.ref, a.ref_offset, a.duration)
    dur_cmp = min(len(tuned), len(ref)) / SR
    tuned = tuned[:int(round(dur_cmp * SR))]
    ref = ref[:len(tuned)]

    tt, mt = extract_midi(tuned)
    tr, mr = extract_midi(ref)
    L = min(len(mt), len(mr))
    t = tr[:L]
    mt = mt[:L]
    mr = mr[:L]

    valid_t = np.isfinite(mt)
    valid_r = np.isfinite(mr)
    both = valid_t & valid_r

    global_flags: list[str] = []
    if int(both.sum()) < 10:
        med_shift = None
        g_corr = None
        g_mae = None
        g_p90 = None
        exp_err = None
        global_flags.append('insufficient_voiced')
    else:
        diff = mt[both] - mr[both]
        med_shift = float(np.median(diff))
        g_corr = safe_corr(mr[both], mt[both])
        abs_err = np.abs(diff - med_shift)
        g_mae = float(np.median(abs_err))
        g_p90 = float(np.percentile(abs_err, 90))
        if g_corr is None or g_corr < a.min_corr:
            global_flags.append('low_corr')
        if g_mae > a.max_mae_st:
            global_flags.append('high_mae')
        if a.expected_transpose is not None:
            exp_err = abs(med_shift - float(a.expected_transpose))
            if exp_err > 1.0:
                global_flags.append('transpose_mismatch')
        else:
            exp_err = None

    bleed = bleed_check(tuned, ref, max_bleed_corr=a.max_bleed_corr)
    if bleed['suspected']:
        global_flags.append('raw_ref_bleed_suspected')

    line_reports = []
    if a.lines_json:
        raw_lines = json.loads(Path(a.lines_json).read_text(encoding='utf-8-sig'))
        if not isinstance(raw_lines, list):
            ap.error('--lines-json must be a JSON array')
        for idx, row in enumerate(raw_lines):
            lid = str(row.get('id', f'L{idx + 1}'))
            s = float(row['start'])
            e = float(row['end'])
            msk = (t >= s) & (t < e)
            bm = msk & both
            r_med = float(np.nanmedian(mr[msk])) if np.any(valid_r[msk]) else None
            t_med = float(np.nanmedian(mt[msk])) if np.any(valid_t[msk]) else None
            l_flags: list[str] = []
            if int(bm.sum()) < 10 or med_shift is None:
                l_shift = None
                l_drift = None
                l_corr = None
                l_mae = None
                l_flags.append('insufficient_voiced')
            else:
                ldiff = mt[bm] - mr[bm]
                l_shift = float(np.median(ldiff))
                l_drift = l_shift - med_shift
                l_corr = safe_corr(mr[bm], mt[bm])
                l_mae = float(np.median(np.abs(ldiff - med_shift)))
                if l_corr is None or l_corr < a.min_corr:
                    l_flags.append('low_corr')
                if l_mae > a.max_mae_st:
                    l_flags.append('high_mae')
                if abs(l_drift) > a.max_shift_drift_st:
                    l_flags.append('shift_drift')
            line_reports.append({
                'id': lid,
                'start': round(s, 3),
                'end': round(e, 3),
                'common_frames': int(bm.sum()),
                'ref_voiced_ratio': round(float(valid_r[msk].mean()), 3) if msk.any() else 0.0,
                'tuned_voiced_ratio': round(float(valid_t[msk].mean()), 3) if msk.any() else 0.0,
                'ref_med_midi': round(r_med, 2) if r_med is not None else None,
                'tuned_med_midi': round(t_med, 2) if t_med is not None else None,
                'shift_st': round(l_shift, 3) if l_shift is not None else None,
                'shift_drift_st': round(l_drift, 3) if l_drift is not None else None,
                'corr': round(l_corr, 4) if l_corr is not None else None,
                'mae_st': round(l_mae, 3) if l_mae is not None else None,
                'flags': l_flags,
            })

    bad_lines = [r['id'] for r in line_reports if r['flags']]
    passed = (not global_flags) and (not bad_lines)

    report = {
        'tuned': a.tuned,
        'ref': a.ref,
        'tuned_offset': a.tuned_offset,
        'ref_offset': a.ref_offset,
        'duration_compared_s': round(dur_cmp, 3),
        'thresholds': {
            'min_corr': a.min_corr,
            'max_mae_st': a.max_mae_st,
            'max_shift_drift_st': a.max_shift_drift_st,
            'max_bleed_corr': a.max_bleed_corr,
            'expected_transpose': a.expected_transpose,
        },
        'global': {
            'frames_total': int(L),
            'tuned_voiced_ratio': round(float(valid_t.mean()), 3) if L else 0.0,
            'ref_voiced_ratio': round(float(valid_r.mean()), 3) if L else 0.0,
            'common_voiced_frames': int(both.sum()),
            'common_voiced_ratio': round(float(both.mean()), 3) if L else 0.0,
            'median_shift_st': round(med_shift, 3) if med_shift is not None else None,
            'corr': round(g_corr, 4) if g_corr is not None else None,
            'mae_after_shift_st': round(g_mae, 3) if g_mae is not None else None,
            'p90_abs_err_st': round(g_p90, 3) if g_p90 is not None else None,
            'expected_transpose_err_st': round(exp_err, 3) if exp_err is not None else None,
            'flags': global_flags,
        },
        'bleed': bleed,
        'lines': line_reports,
        'bad_lines': bad_lines,
        'passed': passed,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    print(
        f"check_melody: passed={passed} corr={report['global']['corr']} "
        f"mae={report['global']['mae_after_shift_st']}st shift={report['global']['median_shift_st']}st "
        f"bleed_max={bleed['max_abs_wave_corr']} ({bleed['status']})"
    )
    if global_flags:
        print('  global_flags:', global_flags)
    if bad_lines:
        print('  bad_lines:', bad_lines)
    if a.strict and not passed:
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
