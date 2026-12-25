# -*- coding: utf-8 -*-
"""Offline unit tests for mv_studio.py (shared by yinmad and otto-yinmad skill packages)."""
from __future__ import annotations
import json, os, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np
import mv_studio as mv

SCRIPTS = Path(__file__).resolve().parent


def _tiny_plan(tmp: Path, head_png: str | None = None):
    plan = {
        'width': 320, 'height': 180, 'fps': 30, 'duration': 2.0,
        'title_text': '测试标题', 'title_subtitle': '副标题',
        'lyrics': [
            {'display': '一二三', 'spans': [[0.55, 0.70], [0.70, 0.85], [0.85, 1.00]]},
            {'display': '四五六', 'spans': [[1.20, 1.35], [1.35, 1.50], [1.50, 1.65]]},
        ],
        'scenes': [
            {'start': 0.0, 'end': 0.5, 'kind': 'title', 'crt_intro': 0.10, 'moon': [960, 165, 1.0],
             'props': [{'name': 'medal', 'x': 500, 'y': 540, 'size': 150, 'glow': 'cyan', 'motion': 'bob'}]},
            {'start': 0.5, 'end': 1.1, 'kind': 'night', 'palette': 'silver', 'moon': [940, 150, 0.9],
             'props': [{'name': 'wolf', 'x': 300, 'y': 560, 'size': 130, 'motion': 'dash', 'ramp': 0.5, 'period': 0.8, 'x_from': 1350, 'x_to': -150}],
             'fx': [{'type': 'snow', 'n': 20}, {'type': 'sparkles', 'n': 8}, {'type': 'rings', 'cx': 640, 'cy': 360}]},
            {'start': 1.1, 'end': 1.6, 'kind': 'stage', 'palette': 'neon',
             'spots': [{'x_top': 400, 'y_top': -10, 'x_bot': 400, 'y_bot': 640, 'w_bot': 420}],
             'props': [{'name': 'mic', 'x': 640, 'y': 420, 'size': 240, 'glow': 'gold', 'motion': 'bob'}],
             'fx': [{'type': 'rays', 'cx': 640, 'cy': 330, 'n': 8}, {'type': 'embers', 'n': 12}]},
            {'start': 1.6, 'end': 2.0, 'kind': 'curtain', 'palette': 'red',
             'props': [{'name': 'crown', 'x': 640, 'y': 320, 'size': 180, 'motion': 'pulse'}]},
        ],
        'fx': {'vignette': 0.42, 'scanlines': 0.07, 'grain': 0.0, 'cut_static': 0.05,
               'shakes': [[1.1, 0.2, 4.0]], 'flashes': [[0.5, 0.2]], 'strobes': [{'start': 1.55, 'end': 1.6, 'period': 0.05}],
               'fade_out': {'start': 1.9, 'dur': 0.1}},
    }
    if head_png:
        plan['heads'] = {'otto': head_png}
        plan['scenes'][1]['heads'] = [{'who': 'otto', 'expr': 'face', 'x': 640, 'y': 420, 'size': 220, 'glow': 'cyan'}]
    return plan


class MvStudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.tmpdir = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_01_sprite_library(self):
        sp = mv.build_sprites()
        for name in ['medal', 'crown', 'wolf', 'dragon', 'radio', 'mic', 'cuff', 'book']:
            self.assertIn(name, sp)
            arr = sp[name]
            self.assertEqual(arr.ndim, 3)
            self.assertEqual(arr.shape[2], 4)
            self.assertTrue(arr.shape[0] > 8 and arr.shape[1] > 8)
            self.assertTrue(np.isfinite(arr).all())
            self.assertGreaterEqual(float(arr.min()), 0.0)
            self.assertLessEqual(float(arr.max()), 1.0)
            self.assertGreater(float(arr[..., 3].max()), 0.02)

    def test_02_paste_and_glow(self):
        frame = np.zeros((mv.H, mv.W, 3), np.float32)
        sp = mv.sp_medal()
        mv.paste(frame, sp, 640, 360, scale=1.0)
        self.assertGreater(float(frame.sum()), 0.0)
        before = float(frame.sum())
        mv.glow_add(frame, mv.make_radial_glow(64, (255, 200, 120)), 100, 100, scale=1.0, alpha=0.5)
        self.assertGreater(float(frame.sum()), before)
        mv.vgrad(frame, 500, 720, (255, 0, 0), 0.0, 0.5)
        mv.fill_rect(frame, 10, 10, 20, 20, (0, 1, 0), alpha=0.5)
        mv.add_lines(frame, lambda m: mv.draw_lightning(m, [(0, 0), (100, 80), (200, 40)], 2), (255, 255, 255), 0.5, blur=0.0)
        self.assertTrue(np.isfinite(frame).all())

    def test_03_backdrop_and_emitters(self):
        mv.configure(1280, 720, 30)
        mv.init_assets()
        f1 = np.zeros((mv.H, mv.W, 3), np.float32)
        f2 = np.zeros((mv.H, mv.W, 3), np.float32)
        mv.backdrop(f1, 'cold', 1.0)
        mv.backdrop(f2, 'gold', 1.0)
        self.assertFalse(np.allclose(f1, f2))
        for fn in [
            lambda f: mv.snow(f, 0.6, n=20),
            lambda f: mv.embers(f, 0.6, n=15),
            lambda f: mv.sparkles(f, 0.6, n=10),
            lambda f: mv.rings(f, 640, 360, 0.3),
            lambda f: mv.rays(f, 640, 360, 0.3),
            lambda f: mv.spot_cone(f, 640, 0, 640, 620, 400),
            lambda f: mv.bolt(f, mv.make_bolt(100, 100, 500, 300, np.random.default_rng(1))),
            lambda f: mv.rain(f, 0.2, n=15),
            lambda f: mv.draw_glow_disc(f, 500, 400, 200, (255, 180, 90)),
        ]:
            g = f1.copy(); fn(g)
            self.assertTrue(np.isfinite(g).all())
            self.assertGreaterEqual(float(g.min()), -0.05)

    def test_04_lyrics_and_title_overlay(self):
        head = self.tmpdir / 'face.png'
        from PIL import Image
        Image.new('RGBA', (48, 48), (255, 120, 40, 255)).save(head)
        plan = _tiny_plan(self.tmpdir, str(head))
        ctx = mv.prepare(plan)
        ln0 = mv.A['lines'][0]
        self.assertLess(ln0['show_start'], 0.55)
        self.assertAlmostEqual(ln0['show_end'], 1.20 - 0.36)
        self.assertIsNone(mv.sub_overlay(0.05))
        ov1 = mv.sub_overlay(0.60)
        self.assertIsNotNone(ov1)
        self.assertEqual(ov1.shape[1], mv.W)
        self.assertGreater(float(ov1[..., 3].max()), 0.5)
        ov2 = mv.sub_overlay(0.80)
        self.assertFalse(np.allclose(ov1, ov2))
        t1 = mv.title_overlay('测试标题', '副标题')
        self.assertEqual(t1.shape[2], 4)
        self.assertGreater(float(t1[..., 3].max()), 0.5)

    def test_05_render_frames_all_scene_kinds(self):
        head = self.tmpdir / 'face.png'
        if not head.exists():
            from PIL import Image
            Image.new('RGBA', (48, 48), (255, 120, 40, 255)).save(head)
        plan = _tiny_plan(self.tmpdir, str(head))
        ctx = mv.prepare(plan)
        for t in (0.03, 0.20, 0.70, 1.05, 1.30, 1.58, 1.80, 1.98):
            fr = mv.render_frame(t, ctx)
            self.assertEqual(fr.dtype, np.uint8)
            self.assertEqual(fr.shape, (180, 320, 3))
            self.assertGreater(int(fr.max()), 0)
        # deterministic
        a = mv.render_frame(0.72, ctx); b = mv.render_frame(0.72, ctx)
        self.assertTrue(np.array_equal(a, b))
        # full design-space frame
        ff = mv.render_frame_full(0.72, ctx)
        self.assertEqual(ff.shape, (720, 1280, 3))

    def test_06_custom_scene_and_registration(self):
        def handler(t, lt, sc, ctx):
            fr = np.zeros((mv.H, mv.W, 3), np.float32)
            fr[..., 0] = 0.25 + 0.1 * min(1.0, lt)
            return fr

        mv.register_scene('unit_custom', handler)
        plan = _tiny_plan(self.tmpdir)
        plan['width'] = 160; plan['height'] = 90
        plan['scenes'] = [{'start': 0.0, 'end': 0.5, 'kind': 'unit_custom'}]
        plan['lyrics'] = []
        plan['fx'] = {}
        ctx = mv.prepare(plan)
        fr = mv.render_frame(0.2, ctx)
        self.assertEqual(fr.shape, (90, 160, 3))
        self.assertGreater(float(fr[..., 0].mean()), float(fr[..., 1].mean()))

    def test_07_plan_validation(self):
        bad = _tiny_plan(self.tmpdir)
        bad['scenes'] = [{'start': 0.0, 'end': 0.6, 'kind': 'night'}, {'start': 0.5, 'end': 1.0, 'kind': 'night'}]
        with self.assertRaises(ValueError):
            mv.prepare(bad)
        missing = _tiny_plan(self.tmpdir)
        missing['scenes'] = [{'start': 0.0, 'end': 0.5, 'kind': 'night', 'props': [{'name': 'no_such_prop', 'x': 1, 'y': 1}]}]
        ctx = mv.prepare(missing)
        with self.assertRaises(KeyError):
            mv.render_frame(0.1, ctx)

    def test_08_cli_stills_and_mux(self):
        plan = _tiny_plan(self.tmpdir)
        plan['width'] = 160; plan['height'] = 90
        pp = self.tmpdir / 'plan.json'
        pp.write_text(json.dumps(plan, ensure_ascii=False), encoding='utf-8')
        od = self.tmpdir / 'stills'
        r = subprocess.run([sys.executable, str(SCRIPTS / 'mv_studio.py'), '--plan', str(pp),
                            '--stills', '0.2,0.8', '--outdir', str(od)], capture_output=True, text=True, encoding='utf-8', errors='replace')
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        self.assertTrue((od / 'still_000.20.jpg').exists() and (od / 'still_000.80.jpg').exists())
        # tiny video render (4 frames) with audio mux
        wav = self.tmpdir / 'tone.wav'
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'sine=frequency=440:duration=0.5', str(wav)], check=True)
        out = self.tmpdir / 'clip.mp4'
        r2 = subprocess.run([sys.executable, str(SCRIPTS / 'mv_studio.py'), '--plan', str(pp), '--out', str(out),
                             '--start', '0.0', '--end', '0.2', '--audio', str(wav), '--audio-filter', 'apad'],
                            capture_output=True, text=True, encoding='utf-8', errors='replace')
        self.assertEqual(r2.returncode, 0, r2.stderr[-500:])
        self.assertTrue(out.exists() and out.stat().st_size > 2000)
        pr = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type,width,height', '-of', 'csv=p=0', str(out)],
                            capture_output=True, text=True, encoding='utf-8', errors='replace')
        self.assertIn('160,90', pr.stdout)
        self.assertIn('audio', pr.stdout)


if __name__ == '__main__':
    unittest.main()
