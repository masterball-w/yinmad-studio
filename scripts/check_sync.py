"""Measure waveform lag between the decoded delivery and time-aligned stems.

Positive lag means the delivery audio is later. This tests routing and encoding,
not beat placement, lyrics, or audio versus picture. Needs ffmpeg, numpy, scipy.
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.signal import correlate


def decode(path, rate):
    cmd = ['ffmpeg', '-v', 'error', '-xerror', '-i', path, '-map', '0:a:0',
           '-ac', '1', '-ar', str(rate), '-f', 'f32le', '-']
    y = np.frombuffer(subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout, '<f4')
    if not len(y) or not np.isfinite(y).all():
        raise ValueError(f'No usable decoded audio: {path}')
    return y


def measure(mix, src, rate, seconds, step, limit_ms, min_corr):
    pad = round(rate * limit_ms / 1000)
    hop = round(rate * step)
    length = min(round(seconds * rate), min(len(mix), len(src)) - 2 * pad)
    if pad < 1 or hop < 1 or length < max(16, 2 * pad):
        raise ValueError('Need a longer recording or shorter lag search; check step and window')
    last = min(len(mix), len(src)) - length - pad
    starts = list(range(pad, last + 1, hop))
    if last - starts[-1] >= length // 2:
        starts.append(last)
    rows = []
    for i in starts:
        row = {'start_s': round(i / rate, 6)}
        rows.append(row)
        y = src[i:i + length].astype('d')
        y -= y.mean()
        x = mix[i-pad:i+length+pad].astype('d')
        energy = np.sum(y*y)
        if energy < 1e-10 * length or np.var(x) < 1e-10:
            row['status'] = 'silent'
            continue
        # Normalized correlation over a constant number of samples at each lag.
        acc = np.cumsum(np.r_[0., x])
        acc2 = np.cumsum(np.r_[0., x*x])
        ex = acc2[length:] - acc2[:-length] - (acc[length:] - acc[:-length])**2 / length
        z = correlate(x, y, mode='valid', method='fft') / np.sqrt(np.maximum(ex, 1e-10*length)*energy)
        j = int(np.argmax(z))
        rival = z.copy()
        radius = max(1, round(rate * .002))
        rival[max(0, j-radius):j+radius+1] = -1
        status = ('weak' if z[j] < min_corr else 'edge' if j in (0, 2*pad)
                  else 'ambiguous' if rival.max() >= .97*z[j] else 'ok')
        row.update(status=status, lag_samples=j-pad, lag_ms=round((j-pad)*1000/rate, 5),
                   correlation=round(float(z[j]), 5))
    delays = [r['lag_ms'] for r in rows if r['status'] == 'ok']
    return {'reference_samples': len(src), 'usable': len(delays), 'window_samples': length,
            'median_ms': float(np.median(delays)) if delays else None,
            'max_abs_ms': max(map(abs, delays), default=None), 'windows': rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--delivery', required=True, help='media file with final audio')
    ap.add_argument('--ref', action='append', required=True, help='full-length aligned reference; repeat for more stems')
    ap.add_argument('--out', type=Path, required=True, help='JSON report')
    ap.add_argument('--rate', type=int, default=44100)
    ap.add_argument('--window', type=float, default=3, help='window seconds')
    ap.add_argument('--step', type=float, default=5, help='step seconds')
    ap.add_argument('--max-ms', type=float, default=100, help='search radius, not a passing threshold')
    ap.add_argument('--min-corr', type=float, default=.2)
    a = ap.parse_args()
    if not all(np.isfinite(p) and p > 0 for p in (a.rate, a.window, a.step, a.max_ms)) or not 0 < a.min_corr <= 1:
        ap.error('positive rate, window, step, max-ms and 0 < min-corr <= 1 required')
    if a.out.resolve() in {Path(p).resolve() for p in [a.delivery, *a.ref]}:
        ap.error('report would overwrite an input')
    mix = decode(a.delivery, a.rate)
    report = {'delivery': a.delivery, 'samples': len(mix), 'rate': a.rate,
              'positive_lag': 'delivery audio later than reference', 'max_ms': a.max_ms,
              'min_corr': a.min_corr, 'step_s': a.step, 'refs': {}}
    for path in a.ref:
        r = measure(mix, decode(path, a.rate), a.rate, a.window, a.step, a.max_ms, a.min_corr)
        report['refs'][path] = r
        print(path, 'usable', r['usable'], '/', len(r['windows']), 'median ms', r['median_ms'],
              'max abs ms', r['max_abs_ms'])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf8')
    if any(not r['usable'] for r in report['refs'].values()):
        raise SystemExit('No reliable window for at least one reference; inspect the JSON report.')


if __name__ == '__main__':
    main()
