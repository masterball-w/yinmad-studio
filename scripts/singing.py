"""Frame-level Mandarin diction, reference contour, smart long-hold/melisma and voiced junctions for WORLD."""
from __future__ import annotations
import legato
import numpy as np
from scipy.ndimage import median_filter, gaussian_filter1d
from scipy.signal import resample_poly


def validate(n):
    for key in ('body', 'hold', 'curve', 'melisma'):
        if key not in n:
            continue
        v = np.asarray(n[key], dtype=float)
        if not np.all(np.isfinite(v)):
            raise ValueError(f'non-finite {key}')
        if key == 'curve':
            if (v.ndim != 2 or v.shape[1] != 2 or len(v) < 2 or v[0, 0] != 0 or v[-1, 0] != 1
                    or np.any(np.diff(v[:, 0]) <= 0) or v[:, 1].min() < 0 or v[:, 1].max() > 127):
                raise ValueError('curve must be ordered [[0,MIDI],...,[1,MIDI]]')
        elif key == 'melisma':
            if (v.ndim != 2 or v.shape[1] != 2 or len(v) < 2
                    or v[:, 0].min() < 0 or v[:, 0].max() > 127 or np.any(v[:, 1] <= 0)):
                raise ValueError('melisma must be [[midi,weight],...] with >=2 pairs, midi in [0,127], weight > 0')
        elif v.shape != (2,) or not 0 <= v[0] < v[1] <= 1:
            raise ValueError(f'{key} needs normalized [begin,end]')
    if n.get('join', 'auto') not in ('auto', 'rest', 'link'):
        raise ValueError('join must be auto, rest or link')
    if n.get('sustain_mode', 'auto') not in ('auto', 'linear', 'pingpong'):
        raise ValueError('sustain_mode must be auto, linear or pingpong')
    for key in ('shift', 'gain_db', 'vibrato', 'rate', 'bend_ms', 'curve_smooth_ms', 'formant_shift'):
        if key in n and not np.isfinite(float(n.get(key, 0))):
            raise ValueError('invalid ' + key)
    if float(n.get('bend_ms', 0)) < 0 or float(n.get('curve_smooth_ms', 0)) < 0:
        raise ValueError('bend_ms and curve_smooth_ms must be nonnegative')


def reference(audio, sr, offset, lo, hi):
    """Analyze a padded phrase. Do not bridge unvoiced portions with an F0 ramp."""
    import librosa
    start = max(0, int((lo + offset - .18) * sr))
    end = min(len(audio), int((hi + offset + .18) * sr))
    x = resample_poly(audio[start:end].astype(np.float32), 1, 2)
    hop = 110
    f, voiced, prob = librosa.pyin(x, sr=sr // 2, fmin=60, fmax=700, frame_length=1024, hop_length=hop)
    time = np.arange(len(f)) * hop / (sr / 2) + start / sr - offset
    valid = voiced & np.isfinite(f) & (prob >= .045)
    midi = np.full(len(f), np.nan)
    if valid.any():
        import pyworld as pw
        fine = pw.stonemask(x.astype(float), np.where(valid, f, 0.).astype(float),
                            np.arange(len(f)) * hop / (sr / 2), sr // 2)
        safe = valid & (fine > f * .963) & (fine < f * 1.038)
        f[safe] = .30 * f[safe] + .70 * fine[safe]
        idx = np.flatnonzero(valid)
        filled = np.interp(np.arange(len(f)), idx, 69 + 12 * np.log2(f[idx] / 440))
        valid &= np.abs(filled - median_filter(filled, 9, mode='nearest')) < 7
        midi[valid] = gaussian_filter1d(median_filter(filled, 3, mode='nearest'), 1.65)[valid]
    power = np.abs(librosa.stft(x, n_fft=1024, hop_length=hop)) ** 2
    bands = np.stack([power[i:j].sum(axis=0) for i, j in [(4, 17), (17, 37), (37, 70), (70, 148)]])
    bands = gaussian_filter1d(bands, 2, axis=1)
    shape = np.sqrt(bands / (bands.sum(axis=0) + 1e-12)).T
    return time, midi, shape, legato.level(x, sr // 2, time - start / sr + offset, 30)


def coda(char):
    try:
        from pypinyin import lazy_pinyin, Style
        final = lazy_pinyin(char, style=Style.FINALS, strict=False)[0]
        return final.endswith(('n', 'ng', 'ai', 'ei', 'ao', 'ou', 'ui', 'iu', 'er'))
    except (ImportError, IndexError):
        return False


def closure(shape):
    """Find a persistent timbre change after the early vowel. Return no guess if weak."""
    if len(shape) < 12:
        return None
    m = len(shape)
    core = np.median(shape[m // 5:2 * m // 5], axis=0)
    tail = np.median(shape[-max(3, m // 8):], axis=0)
    if np.linalg.norm(core - tail) < .14:
        return None
    diff = np.linalg.norm(shape - core, axis=1) - np.linalg.norm(shape - tail, axis=1)
    w = max(3, m // 12)
    match = np.flatnonzero(np.convolve((diff > .012).astype(float), np.ones(w) / w, 'valid') > .74)
    match = match[match >= int(.37 * m)]
    return match[0] / m if len(match) else None


def trim_padding(y, sr, s0, s1):
    """Remove long margins of source silence only, retaining soft attack/release pads."""
    hop = round(.005 * sr)
    x = y[round(s0 * sr):round(s1 * sr)]
    blocks = len(x) // hop
    if blocks < 16:
        return s0, s1
    energy = np.mean(x[:blocks * hop].reshape(blocks, hop) ** 2, axis=1)
    active = np.flatnonzero(energy > np.percentile(energy, 90) * .0016)
    if len(active) < 6:
        return s0, s1
    first = s0 + int(active[0]) * hop / sr
    last = s0 + int(active[-1] + 1) * hop / sr
    return (first - .014 if first - s0 > .042 else s0,
            last + .021 if s1 - last > .052 else s1)


def warp(n, s0, s1, t, f0, sp, ref, start, end, sr, preserve):
    """Map target onset/nucleus/coda to source, with explicit overrides on both axes."""
    d = end - start
    length = s1 - s0
    ix = np.flatnonzero((t >= s0) & (t < s1) & (f0 > 0))
    if not preserve or len(ix) < 3 or d < .035:
        return [0, 1], [0, 1], 'linear'
    first, last = ix[[0, -1]]
    a = np.clip((t[first] - s0) / length, 0, .65)
    b = np.clip((t[last] - s0) / length, a + .06, 1)
    has_tail = coda(n['char'])
    if has_tail:
        fr = np.linspace(0, sr / 2, sp.shape[1])
        bands = np.stack([sp[ix][:, (fr >= l) & (fr < h)].sum(axis=1)
                          for l, h in [(80, 360), (360, 790), (790, 1500), (1500, 3200)]], axis=1)
        shape = np.sqrt(bands / (bands.sum(axis=1, keepdims=True) + 1e-14))
        turn = closure(gaussian_filter1d(shape, 1.5, axis=0))
        b = a + (b - a) * (turn if turn is not None else .78)
    a = min(a + .012 / length, a + .09, b - .025)
    a, b = n.get('body', (a, b))
    head = min(a * length, .145, .36 * d) / d
    tail = min((1 - b) * length, .135 if has_tail else .065, .33 * d) / d
    how = 'source'
    if ref is not None and has_tail and d >= .22:
        rt, rm, shape = ref[:3]
        voiced = np.flatnonzero((rt >= start) & (rt < end) & np.isfinite(rm))
        if len(voiced) * .005 > .5 * d:
            split = closure(shape[voiced])
            if split is not None:
                at = (rt[voiced[int(split * len(voiced))]] - start) / d
                tail = np.clip(.52 * (1 - at) + .48 * tail, .055, min(.40, .73 - head))
                how = 'reference-candidate'
    h, j = n.get('hold', (head, 1 - tail))
    if 'hold' in n:
        how = 'manual'
    return [0, float(a), float(b), 1], [0, float(h), float(j), 1], how


def smart_hold_src(n, s0, s1, local, d, t, sp, apow, sr, default_sustain='auto', f0=None):
    """Preserve consonant attack (~1x), protect Chinese diphthong/nasal coda closing,
    and smoothly ping-pong sustain ultra-long notes to avoid sluggish stretch artifacts.

    When f0 is provided, requires contiguous voiced frames (f0>0 and low aperiodicity)
    to locate v0/v1 so low-frequency plosive bursts (p/t/k/b/d/g) never trick vowel detection
    into stretching unvoiced aspiration across a long note."""
    src_len = s1 - s0
    sustain_mode = n.get('sustain_mode', default_sustain)
    if sustain_mode == 'linear' or src_len < 0.16 or d <= src_len * 1.30:
        return None
    if f0 is not None:
        vo = legato.find_voiced_onset(s0, s1, t, f0, sp, apow, sr, min_frames=4)
        if vo is None:
            return None
        v0, v1 = vo
    else:
        ix_s = np.flatnonzero((t >= s0) & (t < s1))
        if len(ix_s) < 6:
            return None
        fr = np.linspace(0.0, sr / 2.0, sp.shape[1])
        mid_ap = np.clip(apow[ix_s][:, (fr >= 300.0) & (fr <= 3000.0)].mean(axis=1), 0.0, 1.0)
        e_low = sp[ix_s][:, fr < 1200.0].sum(axis=1) * (1.0 - mid_ap)
        emax = float(np.max(e_low))
        if emax <= 1e-12:
            return None
        v_on = np.flatnonzero(e_low >= 0.25 * emax)
        v_off = np.flatnonzero(e_low >= 0.15 * emax)
        if not (len(v_on) and len(v_off)):
            return None
        v0 = float(t[ix_s[v_on[0]]])
        v1 = float(t[ix_s[v_off[-1]]])

    has_coda = coda(n.get('char', ''))
    head_s = float(np.clip((v0 - s0) + 0.025, 0.035, min(0.24, 0.58 * src_len)))
    if has_coda:
        # Hold only the open main vowel nucleus; keep closing glide/nasal inside the tail.
        v1_open = min(v1, v0 + 0.65 * max(0.08, v1 - v0))
        tail_s = float(np.clip((s1 - v1_open) + 0.020, 0.025, min(0.12, 0.30 * src_len)))
        tail_cap = 0.20 * d
        tail_scale = 1.15
    else:
        tail_s = float(np.clip((s1 - v1) + 0.020, 0.020, min(0.09, 0.25 * src_len)))
        tail_cap = 0.18 * d
        tail_scale = 1.10

    if src_len - head_s - tail_s < 0.075:
        return None
    bh = head_s / src_len
    bt = 1.0 - tail_s / src_len
    hh = min(head_s * 1.02, 0.35 * d) / d
    ht = 1.0 - min(tail_s * tail_scale, tail_cap) / d
    if hh >= ht - 0.05:
        return None

    body = [0.0, bh, bt, 1.0]
    hold = [0.0, hh, ht, 1.0]
    u = local / d
    nuc_dur_src = src_len * (bt - bh)
    nuc_dur_out = d * (ht - hh)
    v_stretch = nuc_dur_out / max(1e-4, nuc_dur_src)

    use_pp = (sustain_mode == 'pingpong')
    if use_pp and nuc_dur_out > 0.20:
        span = bt - bh
        m0 = bh + 0.20 * span
        m1 = bh + 0.80 * span
        # Safety guard: ensure ping-pong loop NEVER crosses an unvoiced aspiration/closure gap!
        if f0 is not None:
            fr_g = np.linspace(0.0, sr / 2.0, sp.shape[1])
            t0_l = s0 + m0 * src_len
            t1_l = s0 + m1 * src_len
            ix_l = np.flatnonzero((t >= t0_l) & (t <= t1_l))
            if len(ix_l) >= 6:
                ap_l = np.clip(apow[ix_l][:, (fr_g >= 300.0) & (fr_g <= 3000.0)].mean(axis=1), 0.0, 1.0)
                v_l = (f0[ix_l] > 0.0) & (ap_l < 0.65)
                if np.mean(v_l) < 0.96:
                    # Shrink strictly to the longest contiguous pure-voiced sub-run
                    vi = np.flatnonzero(v_l)
                    if len(vi) >= 8:
                        runs = np.split(vi, np.where(np.diff(vi) > 1)[0] + 1)
                        best_r = max(runs, key=len)
                        if (t[ix_l[best_r[-1]]] - t[ix_l[best_r[0]]]) >= 0.08:
                            m0 = float((t[ix_l[best_r[0]]] - s0) / src_len)
                            m1 = float((t[ix_l[best_r[-1]]] - s0) / src_len)
                        else:
                            use_pp = False
                    else:
                        use_pp = False
    if use_pp and nuc_dur_out > 0.20:
        rel = np.zeros_like(u)
        pre = u < hh
        post = u > ht
        mid = (~pre) & (~post)
        rel[pre] = np.interp(u[pre], [0.0, hh], [0.0, bh])
        rel[post] = np.interp(u[post], [ht, 1.0], [bt, 1.0])

        # Mid region: smooth enter (bh->m1), cosine ping-pong inside [m0, m1], smooth exit (->bt)
        t_mid = (u[mid] - hh) * d
        dur_mid = nuc_dur_out
        t_in = min(0.08, 0.15 * dur_mid)
        t_out = min(0.08, 0.15 * dur_mid)
        t_loop = max(0.0, dur_mid - t_in - t_out)
        period = 0.36  # ~0.36s full forward+back cycle -> gentle organic breathing
        pos_m = np.empty_like(t_mid)
        m_in = t_mid < t_in
        m_out = t_mid > t_in + t_loop
        m_lp = (~m_in) & (~m_out)
        if np.any(m_in):
            p = t_mid[m_in] / max(t_in, 1e-6)
            pos_m[m_in] = bh + (m1 - bh) * p
        if np.any(m_lp):
            # start at m1 at t_lp=0 so it is C0 continuous with m_in
            t_lp = t_mid[m_lp] - t_in
            pos_m[m_lp] = 0.5 * (m0 + m1) + 0.5 * (m1 - m0) * np.cos(2.0 * np.pi * t_lp / period)
        if np.any(m_out):
            end_val = float(0.5 * (m0 + m1) + 0.5 * (m1 - m0) * np.cos(2.0 * np.pi * t_loop / period)) if t_loop > 0 else m1
            p = (t_mid[m_out] - (t_in + t_loop)) / max(t_out, 1e-6)
            pos_m[m_out] = end_val + (bt - end_val) * (0.5 - 0.5 * np.cos(np.pi * np.clip(p, 0.0, 1.0)))
        rel[mid] = pos_m
        return s0 + src_len * rel, body, hold, 'smart_pingpong'

    return s0 + src_len * np.interp(u, hold, body), body, hold, 'smart_long_hold'


def _apply_pingpong_map(u, hh, ht, bh, bt, d, s0, src_len, t, f0, sp, apow, sr, sustain_mode):
    """Map normalized target time u in [0,1] using cosine ping-pong inside the verified voiced core."""
    nuc_dur_src = src_len * (bt - bh)
    nuc_dur_out = d * (ht - hh)
    v_stretch = nuc_dur_out / max(1e-4, nuc_dur_src)
    use_pp = (sustain_mode == 'pingpong')
    if use_pp and nuc_dur_out > 0.25:
        span = bt - bh
        m0 = bh + 0.20 * span
        m1 = bh + 0.80 * span
        if f0 is not None:
            fr_g = np.linspace(0.0, sr / 2.0, sp.shape[1])
            ix_l = np.flatnonzero((t >= s0 + m0 * src_len) & (t <= s0 + m1 * src_len))
            if len(ix_l) >= 6:
                ap_l = np.clip(apow[ix_l][:, (fr_g >= 300.0) & (fr_g <= 3000.0)].mean(axis=1), 0.0, 1.0)
                v_l = (f0[ix_l] > 0.0) & (ap_l < 0.65)
                if np.mean(v_l) < 0.96:
                    vi = np.flatnonzero(v_l)
                    if len(vi) >= 8:
                        runs = np.split(vi, np.where(np.diff(vi) > 1)[0] + 1)
                        best_r = max(runs, key=len)
                        if (t[ix_l[best_r[-1]]] - t[ix_l[best_r[0]]]) >= 0.08:
                            m0 = float((t[ix_l[best_r[0]]] - s0) / src_len)
                            m1 = float((t[ix_l[best_r[-1]]] - s0) / src_len)
                        else:
                            use_pp = False
                    else:
                        use_pp = False
        if use_pp:
            rel = np.zeros_like(u)
            pre = u < hh
            post = u > ht
            mid = (~pre) & (~post)
            rel[pre] = np.interp(u[pre], [0.0, hh], [0.0, bh])
            rel[post] = np.interp(u[post], [ht, 1.0], [bt, 1.0])
            t_mid = (u[mid] - hh) * d
            dur_mid = nuc_dur_out
            t_in = min(0.08, 0.15 * dur_mid)
            t_out = min(0.08, 0.15 * dur_mid)
            t_loop = max(0.0, dur_mid - t_in - t_out)
            period = 0.36
            pos_m = np.empty_like(t_mid)
            m_in = t_mid < t_in
            m_out = t_mid > t_in + t_loop
            m_lp = (~m_in) & (~m_out)
            if np.any(m_in):
                pos_m[m_in] = bh + (m1 - bh) * (t_mid[m_in] / max(t_in, 1e-6))
            if np.any(m_lp):
                t_lp = t_mid[m_lp] - t_in
                pos_m[m_lp] = 0.5 * (m0 + m1) + 0.5 * (m1 - m0) * np.cos(2.0 * np.pi * t_lp / period)
            if np.any(m_out):
                end_val = float(0.5 * (m0 + m1) + 0.5 * (m1 - m0) * np.cos(2.0 * np.pi * t_loop / period)) if t_loop > 0 else m1
                p = (t_mid[m_out] - (t_in + t_loop)) / max(t_out, 1e-6)
                pos_m[m_out] = end_val + (bt - end_val) * (0.5 - 0.5 * np.cos(np.pi * np.clip(p, 0.0, 1.0)))
            rel[mid] = pos_m
            return s0 + src_len * rel, True
    return s0 + src_len * np.interp(u, [0.0, hh, ht, 1.0], [0.0, bh, bt, 1.0]), False


def sing_warp_src(n, s0, s1, local, d, t, f0, sp, apow, sr, next_linked=False, default_sustain='auto'):
    """Singing-style consonant-compress + open-vowel-sustain time warp for ALL syllables
    (not just long final notes). Eliminates sluggish spoken consonants and dying word tails
    between linked syllables while keeping unvoiced attacks intact."""
    src_len = s1 - s0
    if src_len < 0.095 or d < 0.060 or any(k in n for k in ('body', 'hold', 'keep_padding')):
        return None
    sustain_mode = n.get('sustain_mode', default_sustain)
    vo = legato.find_voiced_onset(s0, s1, t, f0, sp, apow, sr, min_frames=3)
    if vo is None:
        return None
    v0, v1 = vo
    head_src = max(0.0, v0 - s0)
    # Keep the entire unvoiced consonant/aspiration inside bh so it NEVER enters the vowel sustain
    head_cut_src = float(np.clip(head_src + 0.015, 0.012, min(0.24, 0.55 * src_len)))
    init = legato.consonant(n.get('char', ''))
    if init in ('m', 'n', 'l', 'r', 'w', 'y', ''):
        head_out = min(max(0.010, head_src * 0.85), 0.038, 0.24 * d)
    elif init in ('s', 'sh', 'x', 'f', 'h', 'ch', 'c', 'q'):
        head_out = min(max(0.012, head_src * 0.78), 0.055, 0.28 * d)
    else:
        head_out = min(max(0.012, head_src * 0.75), 0.045, 0.26 * d)
    if head_src > 0.065:
        head_out = min(max(head_out, head_src * 0.80), 0.30 * d)

    has_coda = coda(n.get('char', ''))
    if next_linked:
        if has_coda:
            v1_open = min(v1, v0 + 0.78 * max(0.05, v1 - v0))
            tail_src = float(np.clip(s1 - v1_open, 0.015, min(0.065, 0.26 * src_len)))
            tail_out = min(tail_src * 0.80, 0.035, 0.14 * d)
        else:
            # Open vowel flowing into next word: sustain right up to the end of the voiced core
            v1_open = v1
            tail_src = float(np.clip(s1 - v1_open, 0.005, min(0.035, 0.15 * src_len)))
            tail_out = min(0.015, 0.06 * d)
    else:
        if has_coda:
            v1_open = min(v1, v0 + 0.65 * max(0.08, v1 - v0))
            tail_src = float(np.clip((s1 - v1_open) + 0.020, 0.025, min(0.12, 0.30 * src_len)))
            tail_out = min(tail_src * 1.15, 0.20 * d)
        else:
            tail_src = float(np.clip((s1 - v1) + 0.020, 0.020, min(0.09, 0.25 * src_len)))
            tail_out = min(tail_src * 1.10, 0.18 * d)

    bh = head_cut_src / src_len
    bt = 1.0 - tail_src / src_len
    if bt - bh < 0.12:
        return None
    hh = head_out / d
    ht = 1.0 - tail_out / d
    if ht - hh < 0.10:
        return None
    u = local / d
    if sustain_mode != 'pingpong':
        src_t = s0 + src_len * np.interp(u, [0.0, hh, ht, 1.0], [0.0, bh, bt, 1.0])
        mode = 'sing_legato'
    else:
        src_t, used_pp = _apply_pingpong_map(u, hh, ht, bh, bt, d, s0, src_len, t, f0, sp, apow, sr, sustain_mode)
        mode = 'sing_pingpong' if used_pp else 'sing_legato'
    return src_t, [0.0, bh, bt, 1.0], [0.0, hh, ht, 1.0], mode


def phrase_ref_contour(notes, windows, grid, ref, limits, transpose,
                       ref_follow_strength=0.96, pitch_quantize=0.25):
    """Build one continuous, silky phrase-level MIDI contour across each linked phrase directly
    from --pitch-ref, eliminating artificial per-syllable F0 boundary seams while preserving
    100% of real melismas and the song's true tuning center."""
    ph_midi = np.full(len(grid), np.nan, dtype=np.float64)
    ph_tracked = np.zeros(len(grid), dtype=bool)
    if ref is None or not notes:
        return ph_midi, ph_tracked
    rt, rm = ref[:2]
    r_shape = ref[2] if len(ref) > 2 else None
    r_db = ref[3] if len(ref) > 3 else None
    # Group contiguous linked syllables into phrases
    phrases = []
    for k, w in enumerate(windows):
        if not phrases or notes[k - 1].get('join') == 'rest' or (w['start'] - windows[k - 1]['end']) > 0.08:
            phrases.append([k])
        else:
            phrases[-1].append(k)
    strength = float(np.clip(ref_follow_strength, 0.0, 1.0))
    q = float(np.clip(pitch_quantize, 0.0, 1.0))
    for grp in phrases:
        ph_s = windows[grp[0]]['start']
        ph_e = windows[grp[-1]]['end']
        i_ph, j_ph = np.searchsorted(grid, [ph_s - 1e-10, ph_e - 1e-10])
        if j_ph <= i_ph:
            continue
        # Collect valid ref points in phrase using each note's original ref_start/ref_end for limit check
        r_idx = np.flatnonzero((rt >= ph_s - 0.01) & (rt <= ph_e + 0.01) & np.isfinite(rm))
        if not len(r_idx):
            continue
        p80_db = float(np.percentile(r_db[r_idx], 80)) if r_db is not None else -np.inf
        kept_t, kept_m, owner_midis = [], [], []
        for idx in r_idx:
            if r_db is not None and r_db[idx] < p80_db - 18.0:
                continue
            tk = float(rt[idx])
            mv = float(rm[idx]) + float(transpose)
            # Match owning note by original beat-aligned ref_start/ref_end
            owner = grp[0]
            for gk in grp:
                rs = float(windows[gk].get('ref_start', windows[gk]['start']))
                re = float(windows[gk].get('ref_end', windows[gk]['end']))
                if rs - 0.02 <= tk <= re + 0.02:
                    owner = gk
                    break
            owner_midi = float(notes[owner]['midi'])
            # High-freq energy only indicates a consonant-hiss F0 hallucination when pitch
            # also departs significantly from the owning note; keep steady bright vowels.
            if (r_shape is not None and getattr(r_shape, 'ndim', 0) == 2
                    and r_shape.shape[1] >= 4 and r_shape[idx, 3] >= 0.70
                    and abs(mv - owner_midi) > 1.5):
                continue
            if abs(mv - owner_midi) <= limits[owner]:
                kept_t.append(tk)
                kept_m.append(mv)
                owner_midis.append(owner_midi)
        if len(kept_t) < 3:
            continue
        # Reject short (<0.065s) runs where |km - owner_midi| > 2.2 st (consonant-hiss F0 spikes),
        # while preserving real >=65ms melismas.
        outlier = np.array([abs(m - om) > 2.2 for m, om in zip(kept_m, owner_midis)], dtype=bool)
        keep_mask = np.ones(len(kept_t), dtype=bool)
        if np.any(outlier):
            oi = np.flatnonzero(outlier)
            splits = [0]
            for p_idx in range(1, len(oi)):
                if oi[p_idx] != oi[p_idx - 1] + 1 or (kept_t[oi[p_idx]] - kept_t[oi[p_idx - 1]]) > 0.025:
                    splits.append(p_idx)
            splits.append(len(oi))
            for s_i, e_i in zip(splits[:-1], splits[1:]):
                run = oi[s_i:e_i]
                run_dur = (kept_t[run[-1]] - kept_t[run[0]]) + 0.005
                if run_dur < 0.065:
                    keep_mask[run] = False
        kt = np.asarray(kept_t, dtype=np.float64)[keep_mask]
        km = np.asarray(kept_m, dtype=np.float64)[keep_mask]
        if len(kt) < 3:
            continue
        if len(km) >= 7:
            km = median_filter(km, size=5, mode='nearest')
        g_t = grid[i_ph:j_ph]
        # Track which grid frames are near a real ref observation (gap <= 0.11s bridged smoothly)
        loc = np.searchsorted(kt, g_t)
        d_left = np.abs(g_t - kt[np.maximum(loc - 1, 0)])
        d_right = np.abs(g_t - kt[np.minimum(loc, len(kt) - 1)])
        dist = np.minimum(d_left, d_right)
        near = dist <= 0.060
        # Always construct smooth phrase nominal baseline so ref dropouts/octave-errors
        # decay cleanly back to each note's nominal MIDI instead of clamping/ramping wildly.
        nom = np.empty_like(g_t)
        for gk in grp:
            gi, gj = np.searchsorted(grid, [windows[gk]['start'] - 1e-10, windows[gk]['end'] - 1e-10])
            a0 = max(0, gi - i_ph)
            a1 = min(len(nom), gj - i_ph)
            if a1 > a0:
                nom[a0:a1] = float(notes[gk]['midi'])
        if len(nom) >= 7:
            nom = gaussian_filter1d(nom, 2.0, mode='nearest')
        w_ref = np.clip((0.095 - dist) / 0.055, 0.0, 1.0)
        raw_interp = np.interp(g_t, kt, km)
        interp_m = nom + (w_ref * strength) * (raw_interp - nom)
        # Pre-beat P-center protection: clamp shifted lead-in frames to the note's own pitch
        for gk in grp:
            w_s = float(windows[gk]['start'])
            r_s = float(windows[gk].get('ref_start', w_s))
            if w_s < r_s:
                clamp_mask = (g_t >= w_s) & (g_t < r_s)
                if np.any(clamp_mask):
                    sample_t = min(r_s + 0.015, float(windows[gk]['end']))
                    if float(np.min(np.abs(kt - sample_t))) <= 0.060:
                        interp_m[clamp_mask] = float(np.interp(sample_t, kt, km))
                    else:
                        interp_m[clamp_mask] = float(notes[gk]['midi'])
        if len(interp_m) >= 7:
            interp_m = gaussian_filter1d(interp_m, 1.4, mode='nearest')
        if q > 0.0 and len(interp_m) >= 9:
            loc_med = median_filter(interp_m, size=9, mode='nearest')
            dp = np.abs(np.gradient(interp_m))
            flat = (dp < 0.07) & (np.abs(interp_m - loc_med) < 0.30)
            interp_m = np.where(flat, interp_m + q * (loc_med - interp_m), interp_m)
        ph_midi[i_ph:j_ph] = interp_m
        ph_tracked[i_ph:j_ph] = near
    return ph_midi, ph_tracked


def _melisma_contour(melisma, local, d, bend_ms=35.0):
    """Build a smooth multi-note pitch bend inside a single syllable without re-attacking."""
    arr = np.asarray(melisma, dtype=float)
    notes = arr[:, 0]
    weights = arr[:, 1] / np.sum(arr[:, 1])
    edges = np.r_[0.0, np.cumsum(weights)] * d
    pitch = np.full(len(local), notes[-1], dtype=float)
    for k in range(len(notes)):
        m = (local >= edges[k]) & (local < edges[k + 1])
        pitch[m] = notes[k]
    half_bend = 0.5 * max(0.0, float(bend_ms)) / 1000.0
    if half_bend > 0:
        for k in range(len(notes) - 1):
            c = edges[k + 1]
            left_span = edges[k + 1] - edges[k]
            right_span = edges[k + 2] - edges[k + 1]
            hb = min(half_bend, 0.45 * left_span, 0.45 * right_span)
            if hb <= 1e-5:
                continue
            m = (local >= c - hb) & (local <= c + hb)
            if np.any(m):
                p = (local[m] - (c - hb)) / (2.0 * hb)
                pitch[m] = notes[k] + (notes[k + 1] - notes[k]) * (0.5 - 0.5 * np.cos(np.pi * p))
    return pitch


def pitches(n, local, d, ref, start, limit, transpose, auto_long_vibrato=0.0,
            ref_follow_strength=1.0, pitch_quantize=0.0, ref_start=None, ref_end=None):
    base = float(n['midi'])
    used = np.zeros(len(local), bool)
    explicit_contour = ('curve' in n) or ('melisma' in n)
    # Only snap to A440 integer MIDI when there is NO pitch reference!
    # With --pitch-ref, preserve the song's real tuning center and real melismas (转音).
    snap_base = float(round(base)) if (not explicit_contour and pitch_quantize > 0.0 and ref is None) else base
    pitch = np.full(len(local), snap_base)
    if 'curve' in n:
        pos, ms = np.asarray(n['curve']).T
        pitch = np.interp(local / d, pos, ms)
        smooth_ms = float(n.get('curve_smooth_ms', 0.0))
        if smooth_ms > 0.0 and len(local) >= 8:
            dt_ms = max(1.0, float(np.median(np.diff(local))) * 1000.0)
            pitch = gaussian_filter1d(pitch, max(0.5, smooth_ms / dt_ms), mode='nearest')
    elif 'melisma' in n:
        pitch = _melisma_contour(n['melisma'], local, d, bend_ms=float(n.get('bend_ms', 35.0)))
    elif ref is not None:
        rt, rm, _ = ref[:3]
        rs = start if ref_start is None else float(ref_start)
        re = (start + d) if ref_end is None else float(ref_end)
        mild_clean = (ref_follow_strength < 1.0) or (pitch_quantize > 0.0)
        if not explicit_contour and mild_clean:
            span = max(0.0, re - rs)
            # Tight boundary guard only (18ms max) so tail/head melismas are NEVER cut off!
            head_guard = min(0.018, 0.08 * span)
            tail_guard = min(0.018, 0.08 * span)
            window = (rt >= rs + head_guard) & (rt < re - tail_guard) & np.isfinite(rm)
            if window.sum() < 3:
                window = (rt >= rs - .0025) & (rt < re) & np.isfinite(rm)
        else:
            window = (rt >= start - .0025) & (rt < start + d) & np.isfinite(rm)
        valid = window & (np.abs(rm + transpose - snap_base) <= limit)
        if valid.any():
            x = rt[valid] - start
            y = rm[valid] + transpose
            if not explicit_contour and mild_clean and len(y) >= 7:
                # 5-frame median removes 1-2 frame pYIN spikes while preserving >=0.8st melismas
                y = median_filter(y, size=5, mode='nearest')
            loc = np.searchsorted(x, local)
            dist = np.minimum(abs(local - x[np.maximum(loc - 1, 0)]), abs(local - x[np.minimum(loc, len(x) - 1)]))
            used = dist <= .012
            weight = np.clip((.065 - dist) / .042, 0, 1)
            raw_dev = np.interp(local, x, y) - snap_base
            strength = float(np.clip(ref_follow_strength, 0.0, 1.0))
            if strength < 1.0 and len(raw_dev) >= 5:
                raw_dev = gaussian_filter1d(raw_dev, 1.0, mode='nearest')
            pitch += weight * strength * raw_dev
    if not explicit_contour and pitch_quantize > 0.0 and len(local) >= 2:
        q = float(np.clip(pitch_quantize, 0.0, 1.0))
        if ref is None:
            target_q = np.where(np.abs(pitch - snap_base) <= 0.70, snap_base, np.round(pitch))
            pitch = pitch + q * (target_q - pitch)
        elif len(pitch) >= 9:
            # Melisma-safe local plateau stabilization: ONLY calm flat steady frames,
            # leaving real bends/melismas (|dp|>=0.08 st/frame or >0.35 st excursion) untouched!
            loc_med = median_filter(pitch, size=9, mode='nearest')
            dp = np.abs(np.gradient(pitch))
            flat = (dp < 0.08) & (np.abs(pitch - loc_med) < 0.35)
            pitch = np.where(flat, pitch + q * (loc_med - pitch), pitch)
    pitch += float(n.get('shift', 0))
    vib = float(n.get('vibrato', 0.0))
    if vib:
        pitch += vib * np.sin(2 * np.pi * float(n.get('rate', 5.4)) * local) * np.clip((local / d - .55) / .25, 0, 1)
    elif auto_long_vibrato > 0.0 and d >= 0.70 and len(local) >= 12:
        tail_sel = local >= 0.55 * d
        if np.any(tail_sel) and float(np.ptp(pitch[tail_sel])) < 1.2:
            env_v = np.clip((local / d - 0.55) / 0.22, 0.0, 1.0)
            pitch += float(auto_long_vibrato) * np.sin(2 * np.pi * float(n.get('rate', 5.3)) * local) * env_v
    return pitch, used


def join_frames(index, left, right, f0, sp, ap, dt, glide):
    """Blend timbre in log power on voiced boundaries only. Preserve stop consonants."""
    width = min(round(.014 / dt), left // 4, right // 4)
    if width < 1 or not np.all(f0[index - width:index + width] > 0):
        return False
    sl = slice(index - width, index + width)
    w = np.linspace(0, 1, 2 * width + 2)[1:-1, None]
    w = w * w * (3 - 2 * w)
    for matrix, log in [(sp, True), (ap, False)]:
        z = matrix[sl]
        if log:
            z = np.log(np.maximum(z, 1e-15))
        l = np.vstack([z[:width], np.repeat(z[width - 1:width], width, axis=0)])
        r = np.vstack([np.repeat(z[width:width + 1], width, axis=0), z[width:]])
        blend = (1 - w) * l + w * r
        matrix[sl] = np.exp(blend) if log else blend
    g = min(round(glide * .0005 / dt), left // 4, right // 4)
    if g > 0 and np.all(f0[index - g:index + g] > 0):
        hz = f0[index - g:index + g]
        hz[:] = np.exp(gaussian_filter1d(np.log(hz), max(.7, g * .55), mode='nearest'))
    return True


def render(notes, segs, windows, total, t, f0, sp, apow, ref, limits, a, sr, dt, y):
    grid = np.arange(int(np.ceil(total / dt)) + 1) * dt
    out = np.zeros(len(grid))
    power = np.full((len(grid), sp.shape[1]), 1e-15)
    noise = np.ones_like(power)
    stats = []
    tracked = np.zeros(len(grid), bool)
    previous = 0
    db = legato.level(y, sr, t)
    sustain_default = getattr(a, 'sustain_mode', 'auto')
    mel_ff = float(getattr(a, 'melisma_formant_follow', 0.0))
    auto_vib = float(getattr(a, 'auto_long_vibrato', 0.0))
    pcenter_align = float(getattr(a, 'pcenter_align', 0.0))
    ref_follow_strength = float(getattr(a, 'ref_follow_strength', 1.0))
    pitch_quantize = float(getattr(a, 'pitch_quantize', 0.0))
    presence_db = float(getattr(a, 'presence_db', 0.0))
    link_legato = bool(getattr(a, 'link_legato', False))
    if not a.no_preserve_consonant:
        legato.anticipate(notes, windows, ref)
    else:
        if link_legato:
            segs = legato.trim_linked_edges(notes, segs, windows, y, sr, t, f0, sp, apow)
        if pcenter_align > 0.0:
            legato.anticipate_pcenter(
                notes, segs, windows, t, f0, sp, apow, sr,
                float(getattr(a, 'lead', 0.0)), max_ms=pcenter_align,
            )
    ph_midi, ph_tracked = (
        phrase_ref_contour(notes, windows, grid, ref, limits, a.pitch_transpose,
                           ref_follow_strength=ref_follow_strength, pitch_quantize=pitch_quantize)
        if (a.no_preserve_consonant and link_legato and ref is not None)
        else (None, None)
    )
    fr_sp = np.linspace(0.0, sr / 2.0, power.shape[1])
    mid_sp_mask = (fr_sp >= 300.0) & (fr_sp <= 3000.0)
    for k, (n, span, no) in enumerate(zip(notes, segs, windows)):
        start, end = no['start'], no['end']
        s0, s1, _ = span
        if not a.no_preserve_consonant and 'body' not in n and not n.get('keep_padding'):
            s0, s1 = trim_padding(y, sr, s0, s1)
        i, j = np.searchsorted(grid, [start - 1e-10, end - 1e-10])
        if i >= j:
            raise ValueError(f'empty target frame range for {k}')
        local = np.maximum(0, grid[i:j] - start)
        d = end - start
        body, hold, mode = warp(n, s0, s1, t, f0, sp, ref, start, end, sr, not a.no_preserve_consonant)
        prev = k > 0 and abs(windows[k - 1]['end'] - start) < 1e-8 and notes[k - 1].get('join') != 'rest'
        following = k + 1 < len(notes) and abs(windows[k + 1]['start'] - end) < 1e-8 and n.get('join') != 'rest'
        if not a.no_preserve_consonant:
            anchors = legato.landmarks(n, s0, s1, t, sp, f0, db, sr, d, following, prev)
            if anchors:
                s0, s1, body, hold = anchors
                mode = 'nucleus'
                if 'hold' in n:
                    mode = 'manual'
                elif coda(n['char']):
                    source, target, how = warp(n, s0, s1, t, f0, sp, ref, start, end, sr, True)
                    if source[2] > body[1] + .1 and target[2] > hold[1] + .1:
                        body[2] = min(body[2], source[2])
                        hold[2] = min(hold[2], target[2])
                        mode = how
        src = s0 + (s1 - s0) * np.interp(local / d, hold, body)
        if a.no_preserve_consonant:
            warped = None
            if link_legato:
                warped = sing_warp_src(n, s0, s1, local, d, t, f0, sp, apow, sr,
                                       next_linked=following, default_sustain=sustain_default)
            if warped is None and (getattr(a, 'smart_long_hold', False) or n.get('sustain_mode') in ('auto', 'pingpong')):
                warped = smart_hold_src(n, s0, s1, local, d, t, sp, apow, sr, default_sustain=sustain_default, f0=f0)
            if warped is not None:
                src, body, hold, mode = warped
        low, high = np.searchsorted(t, [s0, s1])
        if high <= low:
            raise ValueError(f'source shorter than frame at {k}')
        pos = np.clip(src / dt, low, high - 1)
        l = pos.astype(int)
        r = np.minimum(l + 1, high - 1)
        frac = (pos - l)[:, None]
        power[i:j] = ((1 - frac) * sp[l] + frac * sp[r]) * 10 ** (float(n.get('gain_db', 0)) / 10)
        noise[i:j] = (1 - frac) * apow[l] + frac * apow[r]
        voiced = f0[np.rint(pos).astype(int)] > 0
        # Within-syllable sung vowel sustain leveling: counteract spoken TTS dying vowel tails
        if a.no_preserve_consonant and link_legato:
            vp = voiced & (noise[i:j][:, mid_sp_mask].mean(axis=1) < 0.60)
            if int(np.sum(vp)) >= 6:
                p_tot = power[i:j].sum(axis=1)
                p_ref = float(np.percentile(p_tot[vp], 82))
                if p_ref > 1e-12:
                    ratio_db = np.where(vp & (p_tot < p_ref) & (p_tot > 1e-12),
                                        np.clip(10.0 * np.log10(p_ref / np.maximum(p_tot, 1e-12)) * 0.68, 0.0, 7.0),
                                        0.0)
                    if not following and len(ratio_db) > 6:
                        n_tap = min(6, len(ratio_db) // 3)
                        ratio_db[-n_tap:] *= np.linspace(1.0, 0.0, n_tap)
                    ratio_db = gaussian_filter1d(ratio_db, 2.5, mode='nearest')
                    # Front-loaded crisp onset bite (+1.6 dB decaying over first 55ms of voiced core)
                    vp_idx = np.flatnonzero(vp)
                    if len(vp_idx):
                        v_first = int(vp_idx[0])
                        t_from_v = np.maximum(0.0, (np.arange(len(ratio_db)) - v_first) * dt)
                        bite = np.where((np.arange(len(ratio_db)) >= v_first) & vp,
                                        1.6 * np.exp(-t_from_v / 0.025), 0.0)
                        ratio_db = ratio_db + bite
                    power[i:j] *= (10.0 ** (ratio_db / 10.0))[:, None]
        explicit_c = ('curve' in n) or ('melisma' in n)
        if ph_midi is not None and not explicit_c and np.all(np.isfinite(ph_midi[i:j])):
            pitch = ph_midi[i:j].copy() + float(n.get('shift', 0.0))
            used = ph_tracked[i:j].copy()
            vib = float(n.get('vibrato', 0.0))
            if vib:
                pitch += vib * np.sin(2 * np.pi * float(n.get('rate', 5.4)) * local) * np.clip((local / d - .55) / .25, 0, 1)
        else:
            pitch, used = pitches(
                n, local, d, ref, start, limits[k], a.pitch_transpose,
                auto_long_vibrato=auto_vib,
                ref_follow_strength=ref_follow_strength,
                pitch_quantize=pitch_quantize,
                ref_start=no.get('ref_start', start),
                ref_end=no.get('ref_end', end),
            )
        if not a.no_preserve_consonant:
            source_hz = f0[np.rint(pos).astype(int)]
            shift = np.where(voiced, pitch - 69 - 12 * np.log2(np.maximum(1, source_hz) / 440), 0)
            stretch = 2 ** (gaussian_filter1d(np.clip(shift, -7, 12), .014 / dt) * .10 / 12)
            bins = np.arange(sp.shape[1])
            for q in np.flatnonzero(voiced):
                power[i + q] = np.interp(bins / stretch[q], bins, power[i + q])
        else:
            # Optional gentle per-syllable formant shift + melisma formant follow
            note_fs = float(n.get('formant_shift', 0.0))
            do_mel_ff = mel_ff > 0.0 and float(np.ptp(pitch)) >= 2.5 and np.any(voiced)
            if note_fs != 0.0 or do_mel_ff:
                med_p = float(np.median(pitch[voiced])) if np.any(voiced) else float(n['midi'])
                delta = np.zeros(len(pitch))
                if do_mel_ff:
                    delta = gaussian_filter1d(np.clip(pitch - med_p, -6.0, 6.0), max(0.7, 0.014 / dt)) * mel_ff
                scale = 2.0 ** ((note_fs + delta) / 12.0)
                bins = np.arange(sp.shape[1], dtype=np.float64)
                for q in np.flatnonzero(voiced):
                    if abs(scale[q] - 1.0) > 1e-4:
                        power[i + q] = np.interp(bins / scale[q], bins, power[i + q], right=power[i + q, -1] * 0.25)
        tracked[i:j] = used
        out[i:j] = np.where(voiced, 440 * 2 ** ((pitch - 69) / 12), 0)
        joined = False
        if prev:
            sonorant = legato.consonant(n['char']) in ('m', 'n', 'l', 'r', 'w', 'y', '')
            if not a.no_preserve_consonant:
                joined = legato.connect(i, previous, j - i, out, power, noise, dt, a.glide_ms, sonorant)
            if not joined and sonorant:
                joined = join_frames(i, previous, j - i, out, power, noise, dt, a.glide_ms)
        previous = j - i
        row_v0 = no.get('v0_offset_ms')
        if row_v0 is None:
            _vo = legato.find_voiced_onset(s0, s1, t, f0, sp, apow, sr)
            row_v0 = round(max(0.0, _vo[0] - s0) * 1000.0, 1) if _vo is not None else 0.0
        stats.append(dict(char=n['char'], start=start, end=end, source=[s0, s1], body=body[1:3], hold=hold[1:3],
                          timing=mode, frames=[int(i), int(j)], bridged_ms=no.get('bridged_ms', 0),
                          v0_offset_ms=row_v0, pcenter_shift_ms=no.get('pcenter_shift_ms', 0.0),
                          blended=joined, midi_range=[round(float(x), 2) for x in (pitch.min(), pitch.max())]))
    if not a.no_preserve_consonant:
        legato.nasals(notes, stats, grid, ref, sr, dt, power, noise, out)
        legato.focus(power, noise, out, sr, dt)
    else:
        # Remove isolated <=2 frame (<=10ms) false-voiced spikes at consonant edges
        if pitch_quantize > 0.0 or link_legato:
            vi = np.flatnonzero(out > 0.0)
            if len(vi):
                runs = np.split(vi, np.where(np.diff(vi) > 1)[0] + 1)
                for r in runs:
                    if len(r) <= 2:
                        out[r] = 0.0
                        noise[r] = np.maximum(noise[r], 0.85)
        if link_legato:
            legato.smooth_linked_transitions(notes, windows, grid, out, power, noise, dt, glide_ms=a.glide_ms)
        if presence_db > 0.0:
            freqs = np.linspace(0.0, sr / 2.0, power.shape[1])
            mid_mask = (freqs >= 300.0) & (freqs <= 3000.0)
            v_pure = (out > 0) & (noise[:, mid_mask].mean(axis=1) < 0.65)
            w = gaussian_filter1d(v_pure.astype(float), max(0.5, 0.006 / dt))
            anti_box = -1.5 * np.exp(-0.5 * ((freqs - 720.0) / 320.0) ** 2)
            pres_curve = presence_db * np.exp(-0.5 * ((freqs - 2800.0) / 1150.0) ** 2)
            air_curve = 1.2 * np.exp(-0.5 * ((freqs - 5000.0) / 1500.0) ** 2)
            power *= 10.0 ** (w[:, None] * (anti_box + pres_curve + air_curve)[None, :] / 10.0)
    for row in stats:
        s = slice(*row['frames'])
        row['voiced'] = int((out[s] > 0).sum())
        row['ref_used'] = int(((out[s] > 0) & tracked[s]).sum())
    return out, power, noise, stats
