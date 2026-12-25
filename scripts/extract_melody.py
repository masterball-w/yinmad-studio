#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从参考人声分轨提取音高平台、滑音与候选停顿。音节边界仅为初估。

参考分轨按实际演唱文本定位。另存用户改词与原词的映射。本脚本不做强制对齐。

Usage:
  python extract_melody.py --vocals ref_vocals.wav \
      --lines-json lines.json --out melody_gestures.json

lines.json（推荐，带显式时间窗，一行=一个连续气口/乐句，标点会被忽略）:
  [{"text": "第一句原词", "start": 0.00, "end": 2.50}, ...]
  或纯文本每行一句，脚本自动用能量 VAD 切乐句（句数对不上会 WARN）。

输出 JSON 每句包含：
  - syllables[]：按等比例附近能量谷估计的起止、有声标志、median MIDI、平台音符 notes[]、
    gesture（起始/结束/最高/最低相对音高、滑入/滑出量 st、range）
  - notes[]：整句检测到的半音平台（含 start/end/dur/midi/note）
  - pauses[]：低能量候选，参考文件内的绝对秒数
  - contour：F0 曲线（默认 10ms、MIDI、null=无有效值），--pitch-ref 另读音频
  - gap_before / gap_after：句窗之间的间隔，不保证静音

提示：复杂长句（带逗号停顿）建议按气口拆成多行；自动 VAD 只作兜底。
"""
from __future__ import annotations
import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audio_ops as om  # noqa: E402

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def note_name(m: int) -> str:
    return f"{NOTE_NAMES[int(m) % 12]}{int(m) // 12 - 1}"


def load_lines(a):
    if getattr(a, 'lines_json', None):
        raw = json.load(open(a.lines_json, encoding='utf-8-sig'))
        if not isinstance(raw, list):
            raise SystemExit('--lines-json expects an array')
        return [x if isinstance(x, dict) else {'text': str(x)} for x in raw]
    if getattr(a, 'lyrics_file', None):
        return [{'text': ln.strip()} for ln in open(a.lyrics_file, encoding='utf-8') if ln.strip()]
    raise SystemExit('need --lines-json or --lyrics-file')


def detect_phrases(y, sr, gap=0.20, min_phrase=0.30):
    hop = int(0.02 * sr); win = int(0.04 * sr)
    nf = max(1, (len(y) - win) // hop)
    rms = np.array([np.sqrt(np.mean(y[i * hop:i * hop + win].astype(np.float64) ** 2) + 1e-12) for i in range(nf)])
    thr = max(float(np.percentile(rms, 50)) * 0.45, 1e-4)
    act = rms > thr
    segs = []; i = 0
    while i < nf:
        if act[i]:
            j = i
            while j < nf and act[j]:
                j += 1
            segs.append([i * 0.02, j * 0.02]); i = j
        else:
            i += 1
    merged = []
    for x0, x1 in segs:
        if merged and x0 - merged[-1][1] < gap:
            merged[-1][1] = x1
        else:
            merged.append([x0, x1])
    return [[x0, x1] for x0, x1 in merged if x1 - x0 >= min_phrase]


def quant_notes(t, midi, a, b, min_note_ms=60.0, merge_gap_s=0.035):
    """平台音符：把 [a,b] 内的 MIDI 曲线四舍五入到半音，找 >=min_note_ms 的稳定段并合并短缝。"""
    sel = (t >= a) & (t < b)
    tt, mm = t[sel], midi[sel]
    q = np.round(mm)
    ev = []
    i = 0
    while i < len(q):
        if np.isnan(q[i]):
            i += 1; continue
        j = i + 1
        while j < len(q) and not np.isnan(q[j]) and q[j] == q[i]:
            j += 1
        dur = float(tt[j - 1] - tt[i] + 0.005)
        if dur * 1000 >= min_note_ms:
            ev.append({'midi': int(q[i]), 'note': note_name(int(q[i])),
                       'start': round(float(tt[i]), 3), 'end': round(float(tt[j - 1] + 0.005), 3),
                       'dur': round(dur, 3), 'f0_median': round(float(np.median(mm[i:j])), 2)})
        i = j
    merged = []
    for e in ev:
        if merged and merged[-1]['midi'] == e['midi'] and (e['start'] - merged[-1]['end']) <= merge_gap_s:
            merged[-1]['end'] = e['end']
            merged[-1]['dur'] = round(merged[-1]['end'] - merged[-1]['start'], 3)
            merged[-1]['f0_median'] = round(e['f0_median'], 2)
        else:
            merged.append(dict(e))
    return merged


def find_pauses(t_rms, rms, a, b, rel_thr=0.04, min_pause=0.06):
    seg = (t_rms >= a) & (t_rms < b)
    tt, rr = t_rms[seg], rms[seg]
    if len(rr) == 0:
        return []
    act = rr > max(float(rr.max()) * rel_thr, 1e-4)
    out = []; i = 0
    while i < len(act):
        if not act[i]:
            j = i
            while j < len(act) and not act[j]:
                j += 1
            end_t = float(tt[min(j, len(tt) - 1)] + 0.01)
            dur = end_t - float(tt[i])
            if dur >= min_pause and i > 0 and j < len(act):
                out.append({'start': round(float(tt[i]), 2), 'end': round(end_t, 2), 'dur': round(dur, 2)})
            i = j
        else:
            i += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--vocals', required=True, help='clean vocal stem (use `rea-video stems`)')
    ap.add_argument('--lyrics-file', help='one lyric line per file line (no timings; VAD windows)')
    ap.add_argument('--lines-json', help='JSON [{text,start,end}...] recommended; times in seconds of --vocals')
    ap.add_argument('--strict-windows', action='store_true', help='require explicit ordered non-overlapping windows with tokens, in range and >=80ms')
    ap.add_argument('--out', required=True, help='output melody_gestures.json')
    ap.add_argument('--gap', type=float, default=0.20, help='auto VAD merge gap (s)')
    ap.add_argument('--min-phrase', type=float, default=0.30)
    ap.add_argument('--min-note-ms', type=float, default=60.0)
    ap.add_argument('--contour-step', type=float, default=0.01, help='contour sample step seconds')
    ap.add_argument('--f0-min', type=float, default=60.0)
    ap.add_argument('--f0-max', type=float, default=900.0)
    a = ap.parse_args()

    import librosa
    lines = load_lines(a)
    if not lines:
        ap.error('no reference lines')
    y = om.load_audio(a.vocals, om.SR, True)
    dur = len(y) / om.SR
    use_explicit = all(('start' in x and 'end' in x) for x in lines)
    if a.strict_windows:
        if not use_explicit:
            ap.error('--strict-windows needs start and end on every reference line')
        last = 0.0
        for i, x in enumerate(lines):
            if not isinstance(x.get('text'), str) or not om.tokens_of(x['text']):
                ap.error(f'line {i}: no singable tokens')
            lo, hi = x['start'], x['end']
            if (type(lo) not in (float, int) or type(hi) not in (float, int)
                    or not (last <= lo < hi <= dur) or hi-lo < .08 - 1e-10):
                ap.error(f'line {i}: invalid, overlapping, short or out-of-range interval [{lo},{hi}] for {dur:.6f}s')
            last = hi
    elif not use_explicit and any('start' in x or 'end' in x for x in lines):
        print('WARN partial timings: all supplied times ignored; using VAD', file=sys.stderr)
    y22 = librosa.resample(y, orig_sr=om.SR, target_sr=22050)
    f0, _, _ = librosa.pyin(y22, fmin=a.f0_min, fmax=a.f0_max, sr=22050, frame_length=1024, hop_length=110)
    t_f0 = librosa.times_like(f0, sr=22050, hop_length=110)
    midi = np.where(~np.isnan(f0), 69.0 + 12.0 * np.log2(np.maximum(f0, 1e-9) / 440.0), np.nan)
    hop = int(0.01 * om.SR); nf = len(y) // hop
    rms = np.sqrt(np.mean(y[:nf * hop].reshape(nf, hop).astype(np.float64) ** 2, axis=1) + 1e-12)
    t_rms = np.arange(nf) * 0.01

    if use_explicit:
        windows = [(float(x['start']), float(x['end'])) for x in lines]
    else:
        windows = detect_phrases(y, om.SR, a.gap, a.min_phrase)
        if len(windows) != len(lines):
            print(f"WARN detected {len(windows)} phrases vs {len(lines)} lyric lines; pairing min count", file=sys.stderr)
            if len(windows) > len(lines):
                while len(windows) > len(lines) and len(windows) > 1:
                    k = int(np.argmin([windows[i + 1][0] - windows[i][1] for i in range(len(windows) - 1)]))
                    windows[k] = [windows[k][0], windows[k + 1][1]]
                    windows.pop(k + 1)
            else:
                lines = lines[:len(windows)]

    out = {'vocal': a.vocals, 'duration': round(dur, 2), 'f0_hop_s': 110/22050,
           'phrase_source': 'explicit' if use_explicit else 'vad',
           'syllable_timing': 'approximate: local energy minima around proportional cuts',
           'lyrics_rule': 'user-provided lyrics are authoritative; no ASR/subtitle character substitution',
           'phrases': []}
    for li, (line, (pa, pb)) in enumerate(zip(lines, windows)):
        pa = max(0.0, pa); pb = min(dur, pb)
        if pb - pa < 0.08 - 1e-10:
            print(f"WARN phrase {li} too short; skipped", file=sys.stderr); continue
        text = str(line['text'])
        seg = y[int(pa * om.SR):int(pb * om.SR)]
        splits = om.split_syllables(seg, om.SR, text)
        toks = om.tokens_of(text)
        if len(splits) != len(toks):
            print(f"WARN phrase {li}: tokens={len(toks)} splits={len(splits)} text={text}", file=sys.stderr)
        line_sel = (t_f0 >= pa) & (t_f0 < pb)
        line_good = midi[line_sel & ~np.isnan(midi)]
        line_med = float(np.median(line_good)) if len(line_good) else 51.8
        syls = []
        for k, (s0, s1, ch) in enumerate(splits):
            sa, sb = pa + s0, pa + s1
            sel = (t_f0 >= sa) & (t_f0 < sb) & ~np.isnan(midi)
            vals = midi[sel]
            notes = quant_notes(t_f0, midi, sa, sb, a.min_note_ms)
            med = float(np.median(vals)) if len(vals) else line_med
            g = {'start_st': None, 'end_st': None, 'min_st': None, 'max_st': None,
                 'range_st': None, 'onset_slide_st': None, 'offset_slide_st': None}
            if len(vals) >= 2:
                ref_first = float(notes[0]['midi']) if notes else round(med)
                ref_last = float(notes[-1]['midi']) if notes else round(med)
                g.update({
                    'start_st': round(float(vals[0] - ref_first), 2),
                    'end_st': round(float(vals[-1] - ref_last), 2),
                    'min_st': round(float(vals.min() - med), 2),
                    'max_st': round(float(vals.max() - med), 2),
                    'range_st': round(float(vals.max() - vals.min()), 2),
                    'onset_slide_st': round(float(vals[:max(1, min(len(vals), 8))].mean() - ref_first), 2),
                    'offset_slide_st': round(float(vals[-max(1, min(len(vals), 8)):].mean() - ref_last), 2),
                })
            syls.append({
                'k': k, 'char': ch, 'start': round(sa, 3), 'end': round(sb, 3),
                'rel_start': round(sa - pa, 3), 'rel_end': round(sb - pa, 3), 'dur': round(sb - sa, 3),
                'voiced': bool(len(vals) >= 2),
                'midi_median': round(med, 2),
                'notes': notes,
                'gesture': g,
            })
        all_notes = quant_notes(t_f0, midi, pa, pb, a.min_note_ms)
        pauses = find_pauses(t_rms, rms, pa, pb)
        c_t = np.arange(pa, pb, a.contour_step)
        c_midi = []
        for x in c_t:
            v = midi[(t_f0 >= x) & (t_f0 < x + a.contour_step) & ~np.isnan(midi)]
            c_midi.append(round(float(np.median(v)), 2) if len(v) else None)
        gap_before = round(max(0.0, pa - windows[li - 1][1]), 2) if li > 0 else round(pa, 2)
        gap_after = round(max(0.0, windows[li + 1][0] - pb), 2) if li + 1 < len(windows) else round(dur - pb, 2)
        out['phrases'].append({
            'i': li, 'text': text, 'start': round(pa, 3), 'end': round(pb, 3), 'dur': round(pb - pa, 3),
            'gap_before': gap_before, 'gap_after': gap_after,
            'tokens': toks, 'syllables': syls,
            'notes': all_notes, 'pauses': pauses,
            'contour': {'t0': round(pa, 3), 'step': a.contour_step, 'midi': c_midi},
        })
    all_midi = [n['midi'] for p in out['phrases'] for n in p['notes']]
    out['summary'] = {
        'n_phrases': len(out['phrases']),
        'n_syllables': sum(len(p['syllables']) for p in out['phrases']),
        'n_note_plateaus': len(all_midi),
        'midi_median': round(float(np.median(all_midi)), 2) if all_midi else None,
        'midi_min': int(min(all_midi)) if all_midi else None,
        'midi_max': int(max(all_midi)) if all_midi else None,
    }
    json.dump(out, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(out['summary'], ensure_ascii=False))
    for p in out['phrases']:
        print(f"  [{p['i']}] {p['start']:.2f}-{p['end']:.2f}s {p['text']} | syllables={len(p['syllables'])} notes={len(p['notes'])} pauses={[(x['start'], x['end']) for x in p['pauses']]}")


if __name__ == '__main__':
    main()
