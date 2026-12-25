# -*- coding: utf-8 -*-
"""True pitch-locked retuning (WORLD vocoder) + reference-pitch-gesture following.

Map voiced source frames to target MIDI pitches while reusing the source spectral
envelope and aperiodicity. Optionally follow the aligned reference singer's F0
within each target's permitted range. Use --check-only to validate the input plan.

Run with system python: the script auto re-execs into the local venv that has pyworld
(D:/program/videomake/tts_eval/venv/Scripts/python.exe; override with $OTTO_PYWORLD_PY).

Example:
  python scripts/pitch_lock_tune.py \
    --src work/<proj>/clone/line1.wav \
    --text "第一句歌词" --segs-json work/<proj>/line1.segs.json \
    --notes-json work/<proj>/notes.json \
    --pitch-ref work/<proj>/ref_stems/stems/vocals.wav \
    --pitch-ref-offset <reference line base seconds> --pitch-transpose <semitones> \
    --lead 0 --tail 0 --no-preserve-consonant --smart-long-hold --fade-in-ms 3.0 \
    --voiced-ap-scale 0.65 --formant-shift -0.5 \
    --out work/<proj>/tune_locked.wav
"""
from __future__ import annotations
import argparse, json, math, os, subprocess, sys
from pathlib import Path

try:
    import pyworld as pw  # noqa: F401
except Exception:
    _cands = [os.environ.get('OTTO_PYWORLD_PY', ''), 'D:/program/videomake/tts_eval/venv/Scripts/python.exe']
    for _py in _cands:
        if _py and os.path.exists(_py) and Path(_py).resolve() != Path(sys.executable).resolve():
            raise SystemExit(subprocess.run([_py, str(Path(__file__).resolve()), *sys.argv[1:]]).returncode)
    raise SystemExit('pyworld is not installed; set OTTO_PYWORLD_PY to a python with pyworld (e.g. D:/program/videomake/tts_eval/venv/Scripts/python.exe)')

import numpy as np
import soundfile as sf
import pyworld as pw

sys.path.insert(0, str(Path(__file__).resolve().parent))
if (Path(__file__).resolve().parent / 'audio_ops.py').exists():
    import audio_ops as om
else:
    import otto_mad as om
from singing import reference, render, validate
from legato import dynamics, level_syllables, link_gaps, attacks, vocal_belting_polish
import clone_corpus as cc  # noqa: E402

SR = 44100
FP = 5.0  # ms


def number(value, label):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f'{label} must be a finite number')
    return float(value)


def checked_segments(rows, notes, tokens, seconds):
    """Validate pre-aligned source spans without changing their time base."""
    if not isinstance(rows, list) or not isinstance(notes, list) or not tokens:
        raise ValueError('expected segment and note arrays and nonempty text tokens')
    if len(rows) != len(tokens) or len(notes) != len(tokens):
        raise ValueError(f'token/segment mismatch: text tokens={len(tokens)} segs={len(rows)} notes={len(notes)}')
    segments = []
    for i, (pair, note, token) in enumerate(zip(rows, notes, tokens)):
        label = f'index {i} ({token})'
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError(f'{label}: expected [start, end] in source seconds')
        start, end = [number(x, label) for x in pair]
        if not 0 <= start < end <= seconds or (segments and start < segments[-1][1]):
            raise ValueError(f'{label}: invalid or overlapping {pair}, source length {seconds:.6f}s')
        if not isinstance(note, dict) or note.get('char') != token:
            raise ValueError(f'{label}: note char missing or out of order')
        midi = number(note.get('midi'), label + ' midi')
        dur = number(note.get('dur'), label + ' dur')
        gap = number(note.get('gap'), label + ' gap')
        if not (0 <= midi <= 127 and dur > 0 and gap >= 0):
            raise ValueError(f'{label}: expected MIDI in [0,127], dur > 0, gap >= 0')
        segments.append((start, end, token))
    return segments


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', help='per-syllable articulation and F0 diagnostics JSON')
    ap.add_argument('--src', required=True)
    ap.add_argument('--text', required=True)
    ap.add_argument('--notes-json', required=True)
    ap.add_argument('--segs-json', help='checked source [[start,end],...] seconds; bypass trimming and automatic splitting')
    ap.add_argument('--out', help='output audio (required unless --check-only)')
    ap.add_argument('--check-only', action='store_true', help='validate explicit segments, notes and reference coverage without synthesis')
    ap.add_argument('--lead', type=float, default=0.06)
    ap.add_argument('--tail', type=float, default=0.12)
    ap.add_argument('--fp', type=float, default=5.0, help='WORLD frame period ms (2.5-5)')
    ap.add_argument('--tune-preset', choices=['legacy', 'crisp', 'natural'], default='legacy',
                    help='tuning preset: legacy (back-compat), crisp (BV1vK4y1p7F5 YTPMV snappy lock), natural (balanced singing)')
    ap.add_argument('--no-preserve-consonant', action='store_true', default=None, help='disable legacy nucleus-landmark remap (recommended for natural whole-line TTS)')
    ap.add_argument('--smart-long-hold', action='store_true', default=None, help='keep consonant onset near 1x, protect coda closing, and ping-pong ultra-long sustains under --no-preserve-consonant')
    ap.add_argument('--link-legato', action='store_true', default=None, help='trim dead inter-syllable silence/bleed, connect sonorant boundaries with portamento, and sustain linked vowel tails')
    ap.add_argument('--sustain-mode', choices=['auto', 'linear', 'pingpong'], default='auto', help='sustain strategy for --smart-long-hold')
    ap.add_argument('--melisma-formant-follow', type=float, default=0.0, help='follow formant slightly on wide intra-syllable bends under --no-preserve-consonant (e.g. 0.08)')
    ap.add_argument('--auto-long-vibrato', type=float, default=None, help='optional subtle tail vibrato (semitones) on steady notes >=0.70s (e.g. 0.14)')
    ap.add_argument('--fade-in-ms', type=float, default=None, help='phrase fade-in ms (use 3.0 to protect plosive/fricative onsets)')
    ap.add_argument('--fade-out-ms', type=float, default=14.0)
    ap.add_argument('--glide-ms', type=float, default=None, help='short portamento between connected sonorant notes (crisp=20, natural=24, legacy=12)')
    ap.add_argument('--pcenter-align', type=float, default=None, help='max ms to pre-shift unvoiced consonant onsets so vowel P-center lands on beat (e.g. 45)')
    ap.add_argument('--ref-follow-strength', type=float, default=None, help='0..1 blend weight toward median-cleaned pitch-ref contour (crisp=0.92, natural=0.96, legacy=1.0)')
    ap.add_argument('--pitch-quantize', type=float, default=None, help='0..1 melisma-safe plateau de-jitter with --pitch-ref, or integer snap when --pitch-ref omitted (crisp=0.35, natural=0.20, legacy=0.0)')
    ap.add_argument('--presence-db', type=float, default=None, help='voiced-only upper-mid presence boost dB (with -1.5dB anti-boxiness at 720Hz) under --no-preserve-consonant (crisp=2.6)')
    ap.add_argument('--vocal-drive', type=float, default=None, help='0..1 parallel harmonic saturation + soft-knee compression for belting density (crisp=0.22, natural=0.14, legacy=0.0)')
    ap.add_argument('--level-strength', type=float, default=None, help='0..1 per-syllable RMS leveling strength without lifting silence (crisp=0.35)')
    ap.add_argument('--pitch-ref', default='', help='reference vocal wav: follow its F0 contour instead of flat steps')
    ap.add_argument('--require-pitch-ref', action='store_true', help='error out if --pitch-ref is not provided')
    ap.add_argument('--pitch-ref-offset', type=float, default=0.0, help='time offset (s) in pitch-ref where output t=0 starts')
    ap.add_argument('--pitch-transpose', type=float, default=0.0, help='semitones added to pitch-ref F0 contour')
    ap.add_argument('--formant-shift', type=float, default=0.0, help='shift spectral envelope on voiced frames (semitones; negative=deeper/thicker)')
    ap.add_argument('--voiced-ap-scale', type=float, default=None, help='band-limited (250-2400Hz) aperiodicity scale on true periodic vowel frames; preserves 3.2kHz+ natural air')
    a = ap.parse_args()
    _presets = {
        'legacy': dict(
            glide_ms=12.0, no_preserve_consonant=False, smart_long_hold=False, link_legato=False,
            pcenter_align=0.0, ref_follow_strength=1.0, pitch_quantize=0.0, presence_db=0.0,
            vocal_drive=0.0, level_strength=0.0, fade_in_ms=8.0, voiced_ap_scale=1.0, auto_long_vibrato=0.0,
        ),
        'crisp': dict(
            glide_ms=24.0, no_preserve_consonant=True, smart_long_hold=True, link_legato=True,
            pcenter_align=40.0, ref_follow_strength=0.96, pitch_quantize=0.25, presence_db=2.6,
            vocal_drive=0.22, level_strength=0.35, fade_in_ms=3.0, voiced_ap_scale=0.78, auto_long_vibrato=0.0,
        ),
        'natural': dict(
            glide_ms=24.0, no_preserve_consonant=True, smart_long_hold=True, link_legato=True,
            pcenter_align=40.0, ref_follow_strength=0.96, pitch_quantize=0.20, presence_db=1.6,
            vocal_drive=0.14, level_strength=0.35, fade_in_ms=3.0, voiced_ap_scale=0.80, auto_long_vibrato=0.0,
        ),
    }
    _pd = _presets[a.tune_preset]
    for _k, _v in _pd.items():
        if getattr(a, _k) is None:
            setattr(a, _k, _v)
    if a.check_only and not a.segs_json:
        ap.error('--check-only needs --segs-json (automatic splitting cannot verify a plan)')
    if not a.check_only and not a.out:
        ap.error('--out required for synthesis')
    if a.require_pitch_ref and not a.pitch_ref:
        ap.error('--require-pitch-ref was set, but --pitch-ref is empty')
    if not all(math.isfinite(x) and x >= 0 for x in (a.glide_ms, a.fade_in_ms, a.fade_out_ms, a.melisma_formant_follow, a.auto_long_vibrato, a.pcenter_align, a.presence_db)):
        ap.error('glide, fades, melisma-formant-follow, auto-long-vibrato, pcenter-align, and presence-db must be nonnegative and finite')
    if not all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in (a.ref_follow_strength, a.pitch_quantize, a.level_strength, a.vocal_drive)):
        ap.error('ref-follow-strength, pitch-quantize, level-strength, and vocal-drive must be in [0, 1]')
    if not all(math.isfinite(x) for x in (a.formant_shift, a.voiced_ap_scale)) or a.voiced_ap_scale < 0:
        ap.error('invalid formant_shift or voiced_ap_scale')
    if not a.pitch_ref and not a.check_only:
        print('WARNING: --pitch-ref omitted; using explicit score without reference singing contour', file=sys.stderr)
    global FP
    FP = float(a.fp)
    if not math.isfinite(FP) or FP <= 0 or any(not math.isfinite(x) or x < 0 for x in (a.lead, a.tail)):
        ap.error('expected finite fp > 0 and lead/tail >= 0')
    if not all(math.isfinite(x) for x in [a.pitch_transpose, a.pitch_ref_offset]):
        ap.error('pitch transpose and offset must be finite')
    notes = json.loads(Path(a.notes_json).read_text(encoding='utf-8-sig'))
    if not isinstance(notes, list) or not notes or not all(isinstance(n, dict) for n in notes):
        ap.error('expected nonempty JSON array of note objects')
    y = om.load_audio(a.src, SR, True).astype(np.float64)
    toks = om.tokens_of(a.text)
    if not y.size or not np.isfinite(y).all() or not np.any(y):
        ap.error('empty, non-finite or silent source')
    try:
        if a.segs_json:
            rows = json.loads(Path(a.segs_json).read_text(encoding='utf-8-sig'))
            segs = checked_segments(rows, notes, toks, len(y) / SR)
        else:
            print('WARNING: approximate splitting after pause compression; use --segs-json for checked timing', file=sys.stderr)
            y = cc.compress_pauses(y, SR).astype(np.float64)
            segs = om.split_syllables(y, SR, a.text)
        for n in notes:
            validate(n)
        limits = [number(n.get('ref_limit_st', 12.5), f'note {i} ref_limit_st') for i, n in enumerate(notes)]
        if any(lim < 0 for lim in limits):
            raise ValueError('negative ref_limit_st')
    except (TypeError, ValueError) as exc:
        ap.error(str(exc))
    y = y / (np.sqrt(np.mean(y ** 2)) + 1e-12) * 0.1
    if len(segs) != len(notes) or len(notes) != len(toks):
        raise SystemExit(f'token/segment mismatch: text tokens={len(toks)} segs={len(segs)} notes={len(notes)}')
    ry = None
    if a.pitch_ref:
        ry = om.load_audio(a.pitch_ref, SR, True)
        if a.segs_json:
            first = a.pitch_ref_offset + a.lead
            last = first + math.fsum(n['dur'] + n['gap'] for n in notes) - notes[-1]['gap']
            if first < -1 / SR or last > (len(ry) + 1) / SR:
                ap.error(f'reference time [{first:.6f}, {last:.6f}] outside pitch-ref duration {len(ry)/SR:.6f}s; check offset and lead')
            if not np.isfinite(ry).all() or not np.any(ry[max(0, round(first * SR)):round(last * SR)]):
                ap.error('silent or non-finite pitch reference in planned range')
    if a.check_only:
        total = a.lead + math.fsum(n['dur'] + n['gap'] for n in notes) + a.tail
        print(json.dumps(dict(tokens=len(toks), source_s=len(y) / SR, planned_s=total,
                              reference_checked=ry is not None, checks='structure and time bounds only')))
        return

    f0, t = pw.harvest(y, SR, f0_floor=65.0, f0_ceil=700.0, frame_period=FP)
    sp = pw.cheaptrick(y, f0, t, SR)
    apow = pw.d4c(y, f0, t, SR)

    out_notes = []
    cur = a.lead
    for i, n in enumerate(notes):
        dur = float(n.get('dur', 0.25))
        out_notes.append({'start': cur, 'end': cur + dur, 'midi': float(n['midi']), 'char': n.get('char', toks[i])})
        cur += dur + float(n.get('gap', 0.02))
    total = cur + a.tail
    ref = reference(ry, SR, a.pitch_ref_offset, a.lead, total) if ry is not None else None
    link_gaps(notes, out_notes, None if a.no_preserve_consonant else ref)
    ref_tt = None if ref is None else ref[0]
    f0o, spo, apo, stats = render(notes, segs, out_notes, total, t, f0, sp, apow, ref, limits, a, SR, FP / 1000, y)
    voiced_frames = sum(row['voiced'] for row in stats)
    ref_used_frames = sum(row['ref_used'] for row in stats)
    for k, row in enumerate(stats):
        if not row['voiced']:
            print(f"WARNING: no voiced frames for {k} {row['char']}", file=sys.stderr)
    spo = np.maximum(spo, 1e-16)
    apo = np.clip(apo, 0.0, 1.0)
    if a.formant_shift != 0.0:
        scale = 2.0 ** (float(a.formant_shift) / 12.0)
        bins = np.arange(spo.shape[1], dtype=np.float64)
        for q in np.flatnonzero(f0o > 0):
            spo[q] = np.interp(bins / scale, bins, spo[q], right=spo[q, -1] * 0.25)
        spo = np.maximum(spo, 1e-16)
    if a.voiced_ap_scale != 1.0:
        freqs = np.linspace(0.0, SR / 2.0, apo.shape[1])
        mid_mask = (freqs >= 300.0) & (freqs <= 3000.0)
        # Band-limited reduction: tighten 250-2200Hz muddy breathiness while smoothly
        # restoring 1.0x native aperiodicity by 3200Hz so 3-10kHz air stays natural (no buzz).
        v_mask = (f0o > 0) & (apo[:, mid_mask].mean(axis=1) < 0.65)
        s = float(a.voiced_ap_scale)
        scale_curve = np.ones(len(freqs), dtype=np.float64)
        scale_curve[(freqs >= 250.0) & (freqs <= 2200.0)] = s
        trans = (freqs > 2200.0) & (freqs < 3200.0)
        if np.any(trans):
            p = (freqs[trans] - 2200.0) / 1000.0
            scale_curve[trans] = s + (1.0 - s) * (0.5 - 0.5 * np.cos(np.pi * p))
        apo[v_mask] = np.clip(apo[v_mask] * scale_curve[None, :], 0.0, 1.0)
    y_out = pw.synthesize(f0o, spo, apo, SR, FP)
    y_out = np.nan_to_num(y_out, nan=0.0, posinf=0.0, neginf=0.0)
    y_out = y_out[:round(total * SR)].astype(np.float32)
    if not a.no_preserve_consonant:
        attacks(y_out, y, SR, stats, apo, FP / 1000)
    if a.report:
        rp = Path(a.report)
        rp.parent.mkdir(exist_ok=True, parents=True)
        rp.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf8')
    env = np.zeros(len(y_out), dtype=np.float32)
    fin = max(1, int(a.fade_in_ms / 1000.0 * SR))
    fout = max(1, int(a.fade_out_ms / 1000.0 * SR))
    phrases = []
    for idx, no in enumerate(out_notes):
        if not phrases or notes[idx - 1].get('join') == 'rest' or (no['start'] - phrases[-1]['end']) > 1e-9:
            phrases.append({'start': no['start'], 'end': no['end']})
        else:
            phrases[-1]['end'] = max(phrases[-1]['end'], no['end'])
    for ph in phrases:
        i0 = max(0, round(ph['start'] * SR))
        i1 = min(len(env), round(ph['end'] * SR))
        if i1 <= i0:
            continue
        env[i0:i1] = 1.0
        n_in = min(fin, (i1 - i0) // 2)
        n_out = min(fout, (i1 - i0) // 2)
        if n_in > 0:
            env[i0:i0 + n_in] *= np.linspace(0, 1, n_in, dtype=np.float32)
        if n_out > 0:
            env[i1 - n_out:i1] *= np.linspace(1, 0, n_out, dtype=np.float32)
    if not a.no_preserve_consonant:
        y_out = dynamics(y_out, SR, ref, out_notes, notes)
    else:
        if a.link_legato and ref is not None:
            y_dyn = dynamics(y_out, SR, ref, out_notes, notes)
            y_out = (0.25 * y_out + 0.75 * y_dyn).astype(y_out.dtype, copy=False)
        if a.level_strength > 0.0:
            lvl_s = a.level_strength * 0.6 if (a.link_legato and ref is not None) else a.level_strength
            y_out = level_syllables(y_out, SR, out_notes, notes, strength=lvl_s)
    if a.vocal_drive > 0.0:
        y_out = vocal_belting_polish(y_out, SR, drive=a.vocal_drive)
    y_out *= env
    nf = int(0.004 * SR)
    if len(y_out) > nf:
        y_out[:nf] *= np.linspace(0, 1, nf, dtype=np.float32)
        y_out[-nf:] *= np.linspace(1, 0, nf, dtype=np.float32)
    rms = np.sqrt(np.mean(y_out.astype(np.float64) ** 2) + 1e-12)
    y_out *= 0.12 / rms
    pk = float(np.max(np.abs(y_out)) + 1e-9)
    if pk > 0.96:
        y_out *= 0.96 / pk
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    sf.write(a.out, y_out.astype(np.float32), SR)
    ref_msg = ''
    if ref_tt is not None and voiced_frames > 0:
        ratio = ref_used_frames / voiced_frames
        ref_msg = f' ref_follow {ref_used_frames}/{voiced_frames} ({ratio * 100:.1f}%)'
        if ratio < 0.35:
            print(
                f'WARNING: low pitch-ref follow ratio ({ref_used_frames}/{voiced_frames} = {ratio * 100:.1f}%); '
                'check --pitch-ref-offset, --pitch-transpose, target midi, or ref_limit_st',
                file=sys.stderr,
            )
    print('wrote', a.out, 'dur', round(len(y_out) / SR, 2), 'notes',
          [(n['char'], int(n['midi']), round(n['end'] - n['start'], 2)) for n in out_notes], ref_msg.strip())


if __name__ == '__main__':
    main()
