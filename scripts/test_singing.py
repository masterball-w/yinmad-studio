"""Offline regression tests for both skill packages. Run under the WORLD interpreter."""
import json, subprocess, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pyworld as pw
import soundfile as sf
import legato
from singing import join_frames, phrase_ref_contour, pitches, render, sing_warp_src, smart_hold_src, trim_padding, validate, warp


class SingingTests(unittest.TestCase):
    def test_reference_gap_respects_rests_and_manual_edits(self):
        t = np.arange(0, 1, .005)
        m = np.full(len(t), 59.)
        level = np.full(len(t), -22.)

        def check(note, expected, ref=(t, m, None, level)):
            windows = [dict(start=0, end=.4), dict(start=.58, end=1)]
            legato.link_gaps([note, {}], windows, ref)
            self.assertEqual(windows[0]['end'], expected)
            self.assertEqual(windows[1]['start'], .58)
        check({}, .58)
        check({}, .4, None)
        check(dict(join='rest'), .4)
        check(dict(hold=[.12, .9]), .4)
        check(dict(curve=[[0, 59], [1, 61]]), .4)
        level[85:100] = -65.
        check({}, .4)
        level[:] = -22.
        m[85:100] = np.nan
        check({}, .4)

    def test_nasal_closure_and_consonant_boundary(self):
        grid = np.arange(0, .5, .005)
        m = np.full(100, 59.)
        shape = np.zeros((100, 4))
        shape[70:, 0] = .95
        hz = np.full(100, 200.)
        noise = np.zeros((100, 513))
        power = np.ones_like(noise)
        power[:9, :8] = 500
        row = {'frames': [0, 100]}
        ref = (grid, m, shape, np.full(100, -20.))
        original = power.copy()
        for note in [dict(char='慢', hold=[.1, .9]), dict(char='慢')]:
            legato.nasals([note], [row], grid, ref, 44100, .005, power, noise, hz)
            if 'hold' in note:
                np.testing.assert_array_equal(power, original)
        self.assertGreater(row['nasal_ms'], 80)
        self.assertGreater(power[85, 1], power[85, 40])
        np.testing.assert_allclose(power.sum(axis=1), original.sum(axis=1))
        self.assertFalse(legato.connect(50, 50, 50, hz, power, noise, .005, 12, False))
        hz[48:52] = 0
        self.assertTrue(legato.connect(50, 50, 50, hz, power, noise, .005, 12, True))
        self.assertTrue((hz > 0).all())

    def test_voice_only_join(self):
        hz = np.full(24, 200.)
        spectrum = np.ones((24, 3))
        spectrum[12:] *= 20
        noise = np.zeros_like(spectrum)
        hz[12] = 0
        self.assertFalse(join_frames(12, 12, 12, hz, spectrum, noise, .005, 12))
        self.assertEqual(spectrum[12, 0], 20)
        hz[12] = 300
        self.assertTrue(join_frames(12, 12, 12, hz, spectrum, noise, .005, 12))
        self.assertLess(spectrum[12, 0] - spectrum[11, 0], 19)
        self.assertTrue(200 < hz[12] < 300)

    def test_curve_and_tail(self):
        n = {'char': '光', 'midi': 60, 'body': [.18, .7], 'hold': [.1, .9], 'curve': [[0, 60], [.4, 67], [1, 62]]}
        validate(n)
        m, mask = pitches(n, np.array([0, .4, 1.]), 1, None, 0, 3, 0)
        np.testing.assert_allclose(m, [60, 67, 62])
        self.assertFalse(mask.any())
        for bad in [dict(hold=[.7, .3]), dict(curve=[[0, 60], [0, 61]]), dict(join='x'),
                    dict(melisma=[[60, 1]]), dict(sustain_mode='bad'), dict(bend_ms=-5)]:
            with self.assertRaises(ValueError):
                validate(n | bad)
        t = np.arange(0, 1, .005)
        body, hold, mode = warp(n, 0, 1, t, np.ones(200), np.ones((200, 256)), None, 0, 2, 44100, True)
        self.assertEqual(body[1:3], [.18, .7])
        self.assertEqual(hold[1:3], [.1, .9])
        self.assertEqual(mode, 'manual')

    def test_padding_and_tracking(self):
        s, e = trim_padding(np.r_[np.zeros(120), np.ones(680), np.zeros(200)], 1000, 0, 1)
        self.assertTrue(.08 < s < .12 and .80 < e < .85)
        t = np.arange(0, 1, .005)
        m = np.repeat([60., 67., 62., np.nan], 50)
        y, used = pitches({'midi': 60}, t, 1, (t, m, None), 0, 12.5, 0)
        np.testing.assert_allclose(y[[20, 70, 120, 190]], [60, 67, 62, 60])
        self.assertFalse(used[-1])

    def test_transfer_and_rest(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            sr = 44100
            t = np.arange(sr) / sr
            freq = np.select([t < .2, t < .4, t < .6], [220, 330, 247], default=220)
            sf.write(d / 'ref.wav', .34 * np.sin(2 * np.pi * np.cumsum(freq) / sr), sr)
            sf.write(d / 'src.wav', sum(.22 / k * np.sin(2 * np.pi * 190 * k * t) for k in range(1, 7)), sr)
            notes = [dict(char='光', midi=57, dur=.60, gap=.025, join='rest'), dict(char='明', midi=57, dur=.375, gap=0)]
            (d / 'notes.json').write_text(json.dumps(notes), encoding='utf8')
            (d / 'segs.json').write_text('[[0,0.5],[0.5,1]]', encoding='utf8')
            script = Path(__file__).resolve().with_name('pitch_lock_tune.py')
            cmd = [sys.executable, str(script), '--src', 'src.wav', '--segs-json', 'segs.json', '--notes-json', 'notes.json',
                   '--text', '光明', '--lead', '0', '--tail', '0', '--pitch-ref', 'ref.wav', '--require-pitch-ref', '--out', 'out.wav']
            subprocess.run(cmd, cwd=d, check=True)
            y, s = sf.read(d / 'out.wav')
            self.assertEqual(len(y), sr)
            self.assertTrue(np.all(y[round(.60 * s):round(.625 * s)] == 0))
            f, tt = pw.dio(y, s)
            for mid, target in [(.10, 220), (.30, 330), (.49, 247)]:
                value = np.median(f[np.abs(tt - mid) < .045])
                self.assertLess(abs(value - target), 10, (mid, value, target))

    def test_obstruent_not_smeared_under_nopres(self):
        sr = 44100
        dt = 0.005
        t = np.arange(0, 0.8, dt)
        f0 = np.full(len(t), 200.0)
        sp = np.ones((len(t), 513))
        ap = np.full((len(t), 513), 0.1)
        y = np.zeros(int(0.8 * sr))
        args = SimpleNamespace(no_preserve_consonant=True, smart_long_hold=False, sustain_mode='auto',
                               glide_ms=12.0, pitch_transpose=0.0, melisma_formant_follow=0.0, auto_long_vibrato=0.0)
        notes = [dict(char='在', midi=55), dict(char='抄', midi=55), dict(char='明', midi=55)]
        segs = [(0.0, 0.25, '在'), (0.25, 0.50, '抄'), (0.50, 0.75, '明')]
        wins = [dict(start=0.0, end=0.25), dict(start=0.25, end=0.50), dict(start=0.50, end=0.75)]
        _, _, _, stats = render(notes, segs, wins, 0.75, t, f0, sp, ap, None, [5, 5, 5], args, sr, dt, y)
        self.assertFalse(stats[1]['blended'])  # '抄' (ch) obstruent must NOT be smeared
        self.assertTrue(stats[2]['blended'])   # '明' (m) sonorant blends smoothly

    def test_smart_long_hold_and_pingpong(self):
        sr = 44100
        dt = 0.005
        t = np.arange(0, 0.50, dt)
        sp = np.ones((len(t), 513)) * 0.01
        ap = np.full((len(t), 513), 0.8)
        # Simulated consonant head [0, 0.08s], open vowel [0.08, 0.34s], coda [0.34, 0.42s]
        sp[16:68, :30] = 5.0
        ap[16:68, :] = 0.12
        sp[68:84, :15] = 2.0
        ap[68:84, :] = 0.25
        local = np.arange(0, 1.40, dt)
        res = smart_hold_src(dict(char='抄'), 0.0, 0.42, local, 1.40, t, sp, ap, sr, 'auto')
        self.assertIsNotNone(res)
        src_t, body, hold, mode = res
        self.assertEqual(mode, 'smart_long_hold')
        self.assertTrue(np.all(np.diff(src_t) >= -1e-9))
        self.assertEqual(len(src_t), len(local))
        self.assertTrue(np.all(np.isfinite(src_t)))
        self.assertTrue(src_t.min() >= 0.0 and src_t.max() <= 0.42 + 1e-6)
        # Head preserved near 1x speed (not stretched 3x)
        self.assertLess(hold[1] * 1.40, body[1] * 0.42 * 1.25 + 0.02)
        # Explicit opt-in pingpong still works when requested
        res_pp = smart_hold_src(dict(char='抄'), 0.0, 0.42, local, 1.40, t, sp, ap, sr, 'pingpong')
        self.assertIsNotNone(res_pp)
        self.assertEqual(res_pp[3], 'smart_pingpong')

    def test_melisma_and_formant_and_voiced_ap(self):
        local = np.arange(0, 1.0, 0.005)
        n = dict(char='晓', midi=60, melisma=[[60, 1.0], [65, 1.4], [62, 1.0]], bend_ms=35.0)
        validate(n)
        m, _ = pitches(n, local, 1.0, None, 0.0, 6.0, 0.0)
        self.assertAlmostEqual(m[10], 60.0, places=2)
        self.assertAlmostEqual(m[100], 65.0, places=2)
        self.assertAlmostEqual(m[185], 62.0, places=2)
        # Smooth bend at transition (not hard step)
        self.assertTrue(60.5 < m[int(round(1.0 / 3.4 / 0.005))] < 64.5)
        # curve_smooth_ms
        nc = dict(char='晓', midi=60, curve=[[0, 60], [0.5, 66], [1, 60]], curve_smooth_ms=18.0)
        mc, _ = pitches(nc, local, 1.0, None, 0.0, 6.0, 0.0)
        self.assertLess(mc.max(), 66.0)
        # CLI test: formant shift + melisma-formant-follow + safe voiced-ap-scale
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            sr = 44100
            t = np.arange(int(0.6 * sr)) / sr
            src_w = sum(.20 / k * np.sin(2 * np.pi * 180 * k * t) for k in range(1, 7))
            sf.write(d / 'src.wav', src_w, sr)
            notes = [dict(char='抄', midi=57, dur=1.1, gap=0.0, melisma=[[57, 1.0], [62, 1.2], [59, 1.0]])]
            (d / 'notes.json').write_text(json.dumps(notes), encoding='utf8')
            (d / 'segs.json').write_text('[[0.0,0.55]]', encoding='utf8')
            script = Path(__file__).resolve().with_name('pitch_lock_tune.py')
            cmd = [sys.executable, str(script), '--src', 'src.wav', '--segs-json', 'segs.json',
                   '--notes-json', 'notes.json', '--text', '抄', '--lead', '0', '--tail', '0',
                   '--no-preserve-consonant', '--smart-long-hold', '--fade-in-ms', '3.0',
                   '--formant-shift', '-0.5', '--melisma-formant-follow', '0.08',
                   '--voiced-ap-scale', '0.65', '--auto-long-vibrato', '0.14',
                   '--report', 'rep.json', '--out', 'out.wav']
            subprocess.run(cmd, cwd=d, check=True)
            y, s = sf.read(d / 'out.wav')
            self.assertEqual(len(y), round(1.1 * s))
            self.assertTrue(np.all(np.isfinite(y)))
            rep = json.loads((d / 'rep.json').read_text(encoding='utf8'))
            self.assertIn(rep[0]['timing'], ('smart_long_hold', 'smart_pingpong'))

    def test_smart_hold_ignores_plosive_burst_before_aspiration(self):
        sr = 44100
        dt = 0.005
        t = np.arange(0, 0.50, dt)
        sp = np.ones((len(t), 513)) * 0.01
        ap = np.full((len(t), 513), 0.90)
        f0 = np.zeros(len(t))
        # Plosive pop at 0.025-0.040s: loud low-band energy, f0=0 (must NOT fool v0!)
        sp[5:8, :20] = 6.0
        # Unvoiced aspiration [0.040, 0.130s]: mid energy, high ap, f0=0
        sp[8:26, 20:100] = 0.8
        ap[8:26, :] = 0.85
        # True voiced vowel [0.130, 0.380s]: strong low energy, low ap, f0=200Hz
        sp[26:76, :30] = 5.0
        ap[26:76, :] = 0.12
        f0[26:76] = 200.0
        local = np.arange(0, 1.30, dt)
        res = smart_hold_src(dict(char='跑'), 0.0, 0.42, local, 1.30, t, sp, ap, sr, 'auto', f0=f0)
        self.assertIsNotNone(res)
        _, body, hold, mode = res
        self.assertIn(mode, ('smart_long_hold', 'smart_pingpong'))
        # Consonant + aspiration [0, 0.130s] MUST remain inside head (body[1]*0.42 >= 0.130)
        self.assertGreaterEqual(body[1] * 0.42, 0.130)
        # Head should play near 1x speed, never stretched 3x
        self.assertLess(hold[1] * 1.30, body[1] * 0.42 * 1.25 + 0.02)

    def test_pcenter_anticipates_plosive_and_respects_rest(self):
        sr = 44100
        dt = 0.005
        t = np.arange(0, 0.80, dt)
        sp = np.ones((len(t), 513)) * 0.01
        ap = np.full((len(t), 513), 0.90)
        f0 = np.zeros(len(t))
        # First syllable [0.0, 0.30]: voiced throughout
        sp[:60, :30] = 4.0; ap[:60, :] = 0.15; f0[:60] = 200.0
        # Second syllable '跑' [0.30, 0.60]: 60ms plosive+aspiration before vowel at 0.36s
        sp[72:120, :30] = 4.0; ap[72:120, :] = 0.15; f0[72:120] = 200.0
        segs = [(0.0, 0.30, '别'), (0.30, 0.60, '跑')]
        # Linked case: borrows up to ~51ms cleanly
        notes_l = [dict(char='别', midi=60), dict(char='跑', midi=60)]
        wins_l = [dict(start=0.05, end=0.35), dict(start=0.35, end=0.75)]
        shifts = legato.anticipate_pcenter(notes_l, segs, wins_l, t, f0, sp, ap, sr, lead=0.05, max_ms=55.0)
        self.assertGreater(shifts[1], 35.0)
        self.assertAlmostEqual(wins_l[0]['end'], wins_l[1]['start'], places=6)
        # Rest case: preserves at least 15ms of intentional rest gap
        notes_r = [dict(char='别', midi=60, join='rest'), dict(char='跑', midi=60)]
        wins_r = [dict(start=0.05, end=0.32), dict(start=0.35, end=0.75)]
        shifts_r = legato.anticipate_pcenter(notes_r, segs, wins_r, t, f0, sp, ap, sr, lead=0.05, max_ms=55.0)
        self.assertLessEqual(shifts_r[1], 16.0)
        self.assertGreaterEqual(wins_r[1]['start'] - wins_r[0]['end'], 0.014)

    def test_pitch_quantize_and_ref_blend(self):
        local = np.arange(0, 0.80, 0.005)
        rng = np.random.default_rng(7)
        # Noisy reference oscillating +/-0.45 st around MIDI 60
        ref_m = 60.0 + 0.45 * np.sin(2 * np.pi * 6.0 * local) + rng.normal(0, 0.08, len(local))
        y_raw, _ = pitches(dict(midi=60), local, 0.80, (local, ref_m, None), 0.0, 5.0, 0.0,
                           ref_follow_strength=1.0, pitch_quantize=0.0)
        y_crisp, _ = pitches(dict(midi=60), local, 0.80, (local, ref_m, None), 0.0, 5.0, 0.0,
                             ref_follow_strength=0.40, pitch_quantize=0.65)
        interior = (local >= 0.05) & (local <= 0.75)
        self.assertLess(np.std(y_crisp[interior]) * 100.0, 18.0)
        # Melisma-safe de-jitter reduces noisy wobble markedly without crushing real bends
        self.assertLess(np.std(y_crisp[interior]), np.std(y_raw[interior]) * 0.45)
        # Explicit melisma must NOT be flattened by pitch_quantize
        n_mel = dict(char='晓', midi=60, melisma=[[60, 1.0], [65, 1.0]], bend_ms=30.0)
        y_mel, _ = pitches(n_mel, local, 0.80, None, 0.0, 5.0, 0.0, pitch_quantize=1.0)
        self.assertGreater(np.ptp(y_mel), 4.5)

    def test_integer_semitone_snap_and_pcenter_ref_isolation(self):
        # 1) Score-only (ref=None): snaps fractional MIDI 53.30 toward integer 53.0
        local = np.arange(0, 0.35, 0.005)
        y_score, _ = pitches(dict(char='投', midi=53.30), local, 0.35, None, 0.0, 5.0, 0.0,
                             pitch_quantize=0.85)
        self.assertLess(abs(float(np.median(y_score)) - 53.0) * 100.0, 10.0)
        # 2) With --pitch-ref: preserves real melisma (55->58->54->55) & isolates pre-beat head
        loc2 = np.arange(0, 0.60, 0.005)
        ref_m = np.full_like(loc2, 55.30)
        ref_m[loc2 < 0.06] = 52.0  # previous-syllable tail inside [0, ref_start=0.05)
        ref_m[(loc2 >= 0.20) & (loc2 < 0.32)] = 58.30  # +3 st real melisma peak
        ref_m[(loc2 >= 0.35) & (loc2 < 0.45)] = 54.30  # -1 st dip
        y_ref, _ = pitches(
            dict(char='抄', midi=55.30), loc2, 0.60, (loc2, ref_m, None),
            0.0, 6.0, 0.0, ref_follow_strength=0.92, pitch_quantize=0.35,
            ref_start=0.05, ref_end=0.60,
        )
        # Melisma peak must be preserved (within 0.5 st of 58.30), NOT crushed to 55.0!
        self.assertGreater(float(np.max(y_ref[40:64])), 57.7)
        # Head before ref_start must NOT plunge toward 52.0!
        self.assertGreater(float(y_ref[0]), 54.8)

    def test_trim_linked_edges_removes_dead_closure_and_bleed(self):
        sr = 44100
        dt = 0.005
        t = np.arange(0, 0.80, dt)
        y = np.zeros(int(0.80 * sr), dtype=np.float64)
        sp = np.ones((len(t), 513)) * 0.001
        ap = np.full((len(t), 513), 0.90)
        f0 = np.zeros(len(t))
        # Syllable 0 [0.00, 0.35]: 50ms dead leading silence, vowel [0.05, 0.26], 90ms unvoiced bleed [0.26, 0.35]
        y[int(0.05 * sr):int(0.26 * sr)] = 0.25 * np.sin(2 * np.pi * 200 * np.arange(int(0.21 * sr)) / sr)
        sp[10:52, :30] = 5.0; ap[10:52, :] = 0.12; f0[10:52] = 200.0
        sp[52:70, 60:140] = 1.0; ap[52:70, :] = 0.92
        # Syllable 1 [0.35, 0.70]: vowel [0.38, 0.65]
        y[int(0.38 * sr):int(0.65 * sr)] = 0.25 * np.sin(2 * np.pi * 220 * np.arange(int(0.27 * sr)) / sr)
        sp[76:130, :30] = 5.0; ap[76:130, :] = 0.12; f0[76:130] = 220.0
        notes = [dict(char='币', midi=55), dict(char='三', midi=57)]
        segs = [(0.00, 0.35, '币'), (0.35, 0.70, '三')]
        wins = [dict(start=0.0, end=0.35), dict(start=0.35, end=0.70)]
        trimmed = legato.trim_linked_edges(notes, segs, wins, y, sr, t, f0, sp, ap)
        # Dead leading silence trimmed from 50ms to ~12ms
        self.assertGreater(trimmed[0][0], 0.030)
        # Trailing unvoiced bleed trimmed near v1 + 15ms (~0.275s)
        self.assertLess(trimmed[0][1], 0.295)
        self.assertGreaterEqual(trimmed[0][1] - trimmed[0][0], 0.085)

    def test_sing_warp_compresses_consonant_and_sustains_linked_vowel(self):
        sr = 44100
        dt = 0.005
        t = np.arange(0, 0.35, dt)
        sp = np.ones((len(t), 513)) * 0.01
        ap = np.full((len(t), 513), 0.90)
        f0 = np.zeros(len(t))
        # Consonant head [0, 0.07s], vowel [0.07, 0.24s], dying tail [0.24, 0.30s]
        sp[14:48, :30] = 5.0; ap[14:48, :] = 0.12; f0[14:48] = 200.0
        local = np.arange(0, 0.30, dt)
        # Activates even when d == src_len (0.30 == 0.30) on linked non-final syllable!
        res = sing_warp_src(dict(char='打'), 0.0, 0.30, local, 0.30, t, f0, sp, ap, sr, next_linked=True)
        self.assertIsNotNone(res)
        src_t, body, hold, mode = res
        self.assertIn(mode, ('sing_legato', 'sing_pingpong'))
        # Consonant head compressed to <= 60ms (<= 0.20*0.30)
        self.assertLessEqual(hold[1] * 0.30, 0.062)
        # Open vowel nucleus sustained across >= 70% of the linked note
        self.assertGreaterEqual(hold[2] - hold[1], 0.70)
        self.assertTrue(np.all(np.isfinite(src_t)))

    def test_phrase_ref_contour_continuous_across_linked_syllables(self):
        grid = np.arange(0, 1.0, 0.005)
        rt = grid.copy()
        rm = np.full_like(rt, 55.0)
        # Real 3-semitone melisma in syllable 1 [0.40, 0.80]
        rm[(rt >= 0.50) & (rt < 0.65)] = 58.0
        notes = [dict(char='打', midi=55.0), dict(char='野', midi=55.0), dict(char='跑', midi=60.0)]
        # 0->1 linked, 1->2 separated by rest
        notes[1]['join'] = 'rest'
        wins = [dict(start=0.0, end=0.35), dict(start=0.35, end=0.75), dict(start=0.80, end=1.0)]
        rm[rt >= 0.80] = 60.0
        ph_m, _ = phrase_ref_contour(notes, wins, grid, (rt, rm, None), [6.0, 6.0, 6.0], 0.0,
                                     ref_follow_strength=0.96, pitch_quantize=0.25)
        # Boundary 0->1 at t=0.35s (index 70) must be silky (<25c step)
        self.assertLess(abs(float(ph_m[70] - ph_m[69])) * 100.0, 25.0)
        # Melisma peak preserved
        self.assertGreater(float(np.max(ph_m[95:135])), 57.5)
        # Rest boundary resets cleanly to 60.0
        self.assertGreater(float(np.median(ph_m[165:195])), 59.5)

    def test_phrase_ref_contour_rejects_short_consonant_hiss_spike(self):
        grid = np.arange(0, 1.0, 0.005)
        rt = grid.copy()
        rm = np.full_like(rt, 51.4)
        shape = np.zeros((len(rt), 4))
        shape[:, 1] = 0.7
        shape[:, 3] = 0.2
        # 45ms +4.5 st (55.9) spike with high-freq frication (shape[:, 3] = 0.80)
        s1 = (rt >= 0.10) & (rt < 0.145)
        rm[s1] = 55.9
        shape[s1, 3] = 0.80
        # 40ms +4.0 st (55.4) spike with normal spectral shape
        s2 = (rt >= 0.30) & (rt < 0.340)
        rm[s2] = 55.4
        # Real 120ms +3.0 st (54.4) melisma on the next note
        s3 = (rt >= 0.65) & (rt < 0.770)
        rm[s3] = 54.4
        notes = [dict(char='气', midi=51.4), dict(char='高', midi=51.4)]
        wins = [dict(start=0.0, end=0.50, ref_start=0.0, ref_end=0.50),
                dict(start=0.50, end=1.00, ref_start=0.50, ref_end=1.00)]
        ph_m, _ = phrase_ref_contour(notes, wins, grid, (rt, rm, shape), [12.5, 12.5], 0.0,
                                     ref_follow_strength=0.96, pitch_quantize=0.25)
        # Both short spikes rejected (within +-0.5 st of 51.4)
        self.assertLess(float(np.max(np.abs(ph_m[:100] - 51.4))), 0.5)
        # Real 120ms melisma preserved (>= 54.0)
        self.assertGreaterEqual(float(np.max(ph_m[130:155])), 54.0)
        # Bright steady on-pitch note (shape[:,3]=0.82, |m-owner|=0.3 st) must NOT be dropped
        rm_b = np.full_like(rt, 58.3)
        rm_b[:60] = 60.3
        shape_b = np.zeros((len(rt), 4)); shape_b[:, 1] = 0.5; shape_b[:60, 3] = 0.82
        notes_b = [dict(char='说', midi=60.0), dict(char='的', midi=58.3)]
        wins_b = [dict(start=0.0, end=0.30, ref_start=0.0, ref_end=0.30),
                  dict(start=0.30, end=1.00, ref_start=0.30, ref_end=1.00)]
        ph_b, tr_b = phrase_ref_contour(notes_b, wins_b, grid, (rt, rm_b, shape_b), [12.5, 12.5], 0.0)
        self.assertGreater(float(np.median(ph_b[10:50])), 60.0)
        self.assertTrue(np.all(tr_b[10:50]))

    def test_find_voiced_onset_splits_across_voiced_stop_closure(self):
        sr = 44100
        dt = 0.005
        t = np.arange(0, 0.45, dt)
        sp = np.ones((len(t), 513)) * 0.01
        ap = np.full((len(t), 513), 0.12)
        f0 = np.full(len(t), 155.0)
        # 30ms loud previous-word tail [0.00, 0.03s]
        sp[:6, :30] = 5.0
        # 70ms -20dB voiced velar closure [0.03, 0.10s] (still f0>0, low ap!)
        sp[6:20, :30] = 0.05
        # 300ms true vowel [0.10, 0.40s]
        sp[20:80, :30] = 5.0
        vo = legato.find_voiced_onset(0.0, 0.40, t, f0, sp, ap, sr, min_frames=3)
        self.assertIsNotNone(vo)
        self.assertGreaterEqual(vo[0], 0.095)

    def test_phrase_ref_contour_falls_back_to_nominal_across_ref_dropout(self):
        # Mimic T29: [0] 抽 nom=48.3 with octave-error ref (36.3), [1] 象 nom=60.3,
        # [2] 落 nom=58.3, [3] 幕 nom=53.6 with 500ms nan dropout
        grid = np.arange(0, 2.80, 0.005)
        rt = grid.copy()
        rm = np.full_like(rt, np.nan)
        rm[rt < 0.50] = 36.3  # octave error on 抽 (rejected by limit)
        rm[(rt >= 0.55) & (rt < 1.25)] = 60.4  # 象
        rm[(rt >= 1.25) & (rt < 1.90)] = 58.3  # 落
        # [1.90, 2.40] nan hole across 幕
        rm[rt >= 2.40] = 53.6  # tail end of 幕 / start of next
        notes = [
            dict(char='抽', midi=48.3), dict(char='象', midi=60.3),
            dict(char='落', midi=58.3), dict(char='幕', midi=53.6),
        ]
        wins = [
            dict(start=0.00, end=0.51, ref_start=0.00, ref_end=0.51),
            dict(start=0.51, end=1.28, ref_start=0.51, ref_end=1.28),
            dict(start=1.28, end=1.91, ref_start=1.28, ref_end=1.91),
            dict(start=1.91, end=2.80, ref_start=1.91, ref_end=2.80),
        ]
        ph_m, _ = phrase_ref_contour(notes, wins, grid, (rt, rm, None), [3.5, 3.0, 3.0, 3.0], 0.0)
        # 抽 must fall back near 48.3 (NOT clamped to 60.4!)
        self.assertLess(abs(float(np.median(ph_m[10:80])) - 48.3), 0.5)
        # 幕 interior [2.00, 2.30s] must stay near 53.6 (NOT ramp down from 58.3!)
        self.assertLess(abs(float(np.median(ph_m[400:460])) - 53.6), 0.6)

    def test_belting_polish_and_short_note_no_pingpong(self):
        sr = 44100
        t = np.arange(int(0.6 * sr)) / sr
        # Weak fundamental-heavy wave (simulating breathy/肾虚 vocal) + leading silence
        sig = 0.25 * np.sin(2 * np.pi * 200 * t) + 0.05 * np.sin(2 * np.pi * 600 * t)
        x = np.concatenate([np.zeros(int(0.1 * sr)), sig]).astype(np.float32)
        out = legato.vocal_belting_polish(x, sr, drive=0.25)
        self.assertEqual(len(out), len(x))
        self.assertTrue(np.all(np.isfinite(out)))
        # Silence must stay silent (no pumping)
        self.assertLess(float(np.sqrt(np.mean(out[:int(0.08 * sr)] ** 2))), 1e-4)
        # Upper harmonic band (2.2-3.8 kHz) energy must increase materially
        def band_e(w):
            sp = np.abs(np.fft.rfft(w[int(0.15 * sr):])) ** 2
            fr = np.fft.rfftfreq(len(w) - int(0.15 * sr), 1.0 / sr)
            return float(np.sum(sp[(fr >= 2200) & (fr <= 3800)]))
        self.assertGreater(band_e(out), band_e(x) * 3.0)
        # Short/medium note (d=0.47s < 0.70s) MUST stay sing_legato (never double-attack pingpong!)
        dt = 0.005
        tf = np.arange(0, 0.30, dt)
        sp_m = np.ones((len(tf), 513)) * 0.01; ap_m = np.full((len(tf), 513), 0.9); f0_m = np.zeros(len(tf))
        sp_m[8:52, :30] = 5.0; ap_m[8:52, :] = 0.12; f0_m[8:52] = 200.0
        res = sing_warp_src(dict(char='欧'), 0.0, 0.27, np.arange(0, 0.47, dt), 0.47, tf, f0_m, sp_m, ap_m, sr, next_linked=True)
        self.assertIsNotNone(res)
        self.assertEqual(res[3], 'sing_legato')
        # Long diphthong (d=2.0s, default_sustain='auto') MUST stay strictly monotonic sing_legato
        res_long = sing_warp_src(dict(char='笑'), 0.0, 0.27, np.arange(0, 2.0, dt), 2.0, tf, f0_m, sp_m, ap_m, sr, next_linked=False, default_sustain='auto')
        self.assertIsNotNone(res_long)
        self.assertEqual(res_long[3], 'sing_legato')
        self.assertTrue(np.all(np.diff(res_long[0]) >= -1e-9))

    def test_tune_preset_crisp_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            sr = 44100
            t = np.arange(int(0.8 * sr)) / sr
            freq = np.full_like(t, 185.0)
            src_w = sum(.18 / k * np.sin(2 * np.pi * freq * k * t) for k in range(1, 7))
            sf.write(d / 'src.wav', src_w, sr)
            ref_freq = 220.0 * 2.0 ** ((0.35 * np.sin(2 * np.pi * 5.0 * t)) / 12.0)
            sf.write(d / 'ref.wav', 0.30 * np.sin(2 * np.pi * np.cumsum(ref_freq) / sr), sr)
            notes = [dict(char='打', midi=57, dur=0.25, gap=0.0), dict(char='跑', midi=57, dur=0.50, gap=0.0)]
            (d / 'notes.json').write_text(json.dumps(notes), encoding='utf8')
            (d / 'segs.json').write_text('[[0.0,0.38],[0.38,0.78]]', encoding='utf8')
            script = Path(__file__).resolve().with_name('pitch_lock_tune.py')
            cmd = [sys.executable, str(script), '--src', 'src.wav', '--segs-json', 'segs.json',
                   '--notes-json', 'notes.json', '--text', '打跑', '--lead', '0.05', '--tail', '0.05',
                   '--pitch-ref', 'ref.wav', '--tune-preset', 'crisp',
                   '--report', 'rep.json', '--out', 'out.wav']
            subprocess.run(cmd, cwd=d, check=True)
            y, s = sf.read(d / 'out.wav')
            self.assertEqual(len(y), round(0.85 * s))
            self.assertTrue(np.all(np.isfinite(y)))
            self.assertLessEqual(float(np.max(np.abs(y))), 0.98)
            rep = json.loads((d / 'rep.json').read_text(encoding='utf8'))
            self.assertIn('v0_offset_ms', rep[0])
            self.assertIn('pcenter_shift_ms', rep[0])


if __name__ == '__main__':
    unittest.main()
