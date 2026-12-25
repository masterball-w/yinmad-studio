# -*- coding: utf-8 -*-
"""Offline tests for coding_video.py (bridge/diagnostics for the videomake coding-video collection)."""
from __future__ import annotations
import json, os, subprocess, sys, tempfile, unittest
from pathlib import Path
import coding_video as cv

SCRIPTS = Path(__file__).resolve().parent
SCRIPT = SCRIPTS / 'coding_video.py'


def _make_fake_home(tmp: Path):
    vs = tmp / 'skills' / 'video-studio'
    (vs / '.privacy').mkdir(parents=True, exist_ok=True)
    (vs / 'templates').mkdir(exist_ok=True)
    (vs / 'flows').mkdir(exist_ok=True)
    (vs / 'SKILL.md').write_text('# video studio\n', encoding='utf-8')
    (vs / 'templates' / 'timing.ts').write_text('export const x = 1;\n', encoding='utf-8')
    (vs / 'flows' / 'flow-kichiku.md').write_text('# flow D\n', encoding='utf-8')
    (vs / 'flows' / 'flow-original.md').write_text('# flow A\n', encoding='utf-8')
    lemo = tmp / 'skills' / 'lemo-opuscar'
    (lemo / 'core' / 'render').mkdir(parents=True, exist_ok=True)
    (lemo / 'core' / 'render' / 'video.mjs').write_text('//\n', encoding='utf-8')
    for sid in ('watercolor', 'archive-lighttable'):
        d = lemo / 'styles' / sid
        d.mkdir(parents=True, exist_ok=True)
        (d / 'STYLE.md').write_text('# style\n', encoding='utf-8')
    mp = tmp / 'skills' / 'motion-prompt' / 'skills' / 'motion-prompt' / 'scripts'
    mp.mkdir(parents=True, exist_ok=True)
    (mp / 'motion-prompt.mjs').write_text('//\n', encoding='utf-8')
    sc = tmp / 'skills' / 'video-shotcraft'
    (sc / 'references').mkdir(parents=True, exist_ok=True)
    (sc / 'SKILL.md').write_text('# shotcraft\n', encoding='utf-8')
    (sc / 'references' / 'music-beat-sync.md').write_text('# beat sync\n', encoding='utf-8')
    of = tmp / 'tools' / 'openfilm'
    of.mkdir(parents=True, exist_ok=True)
    (of / 'package.json').write_text('{"name":"openfilm"}\n', encoding='utf-8')
    cfg = {
        'workspace': str(tmp).replace('\\', '/'),
        'python': sys.executable,
        'ffmpeg': '', 'ffprobe': '',
        'lemo_opuscar_dir': str(lemo).replace('\\', '/'),
        'motion_prompt_dir': str(tmp / 'skills' / 'motion-prompt').replace('\\', '/'),
        'comfyui_url': 'http://127.0.0.1:1',
        'comfyui_dir': str(tmp / 'no_comfyui').replace('\\', '/'),
        'secret_token': 'should-not-leak',
    }
    (vs / '.privacy' / 'config.json').write_text(json.dumps(cfg, ensure_ascii=False), encoding='utf-8')
    return tmp


class CodingVideoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpobj = tempfile.TemporaryDirectory()
        cls.home = _make_fake_home(Path(cls.tmpobj.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmpobj.cleanup()

    def _run(self, *args, env=None, timeout=60):
        e = dict(os.environ)
        if env: e.update(env)
        return subprocess.run([sys.executable, '-X', 'utf8', str(SCRIPT), *args], capture_output=True, text=True,
                              encoding='utf-8', errors='replace', env=e, timeout=timeout)

    def test_01_resolve_home(self):
        old = os.environ.get('VIDEOMAKE_HOME')
        try:
            os.environ['VIDEOMAKE_HOME'] = str(self.home)
            self.assertEqual(cv.resolve_home(), self.home)
            self.assertEqual(cv.resolve_home('/x/y'), Path('/x/y'))
            del os.environ['VIDEOMAKE_HOME']
            self.assertEqual(cv.resolve_home(), Path(cv.DEFAULT_HOME))
        finally:
            if old is not None: os.environ['VIDEOMAKE_HOME'] = old

    def test_02_load_config_and_mask(self):
        cfg = cv.load_config(self.home)
        self.assertTrue(cfg['_found']); self.assertTrue(cfg['_real'])
        self.assertEqual(cfg['workspace'], str(self.home).replace('\\', '/'))
        masked = cv._mask_cfg(cfg)
        self.assertEqual(masked['secret_token'], '***masked***')
        self.assertNotIn('should-not-leak', json.dumps(masked))
        missing = cv.load_config(self.home / 'does_not_exist', include_installed=False)
        self.assertFalse(missing['_found'])

    def test_03_detect_engines(self):
        cfg = cv.load_config(self.home)
        eng = {e['id']: e for e in cv.detect_engines(self.home, cfg)}
        self.assertEqual(eng['video-studio']['status'], cv.OK)
        self.assertIn('2 flows', eng['video-studio']['detail'])
        self.assertEqual(eng['lemo-opuscar']['status'], cv.OK)
        self.assertIn('2 styles', eng['lemo-opuscar']['detail'])
        self.assertEqual(eng['motion-prompt']['status'], cv.OK)
        self.assertEqual(eng['video-shotcraft']['status'], cv.OK)
        self.assertEqual(eng['openfilm']['status'], cv.OK)
        self.assertEqual(eng['comfyui']['status'], cv.WARN)
        self.assertEqual(eng['video-studio']['entry'], 'SKILL.md')

    def test_04_recommend_routing(self):
        eng = cv.detect_engines(self.home, cv.load_config(self.home))
        ids = [r['engine'] for r in cv.recommend('做一支鬼畜卡点MV，素材循环，加逐字歌词', eng)]
        self.assertIn('openfilm', ids); self.assertIn('video-shotcraft', ids); self.assertIn('remotion', ids)
        ids = [r['engine'] for r in cv.recommend('数学公式几何推导', eng)]
        self.assertEqual(ids[0], 'manim')
        ids = [r['engine'] for r in cv.recommend('水彩艺术风格动画', eng)]
        self.assertIn('lemo-opuscar', ids); self.assertIn('huashu-art-motion', ids)
        ids = [r['engine'] for r in cv.recommend('不知道要什么', eng)]
        self.assertEqual(ids[0], 'video-studio')

    def test_05_cli_doctor_json(self):
        r = self._run('doctor', '--home', str(self.home), '--json')
        self.assertEqual(r.returncode, 0, r.stderr[-400:])
        rep = json.loads(r.stdout)
        self.assertTrue(rep['config_found'])
        self.assertEqual(Path(rep['home']), self.home)
        ids = {e['id']: e for e in rep['engines']}
        self.assertEqual(ids['lemo-opuscar']['status'], cv.OK)
        self.assertIn('tools', rep); self.assertIn('summary', rep)
        names = {t['name'] for t in rep['tools']}
        for n in ('node', 'ffmpeg', 'ffprobe', 'python(config)'):
            self.assertIn(n, names)

    def test_06_cli_doctor_text_and_config_mask(self):
        r = self._run('doctor', '--home', str(self.home))
        self.assertEqual(r.returncode, 0, r.stderr[-400:])
        self.assertIn('[Tools]', r.stdout); self.assertIn('[Engines]', r.stdout)
        self.assertIn('Summary:', r.stdout)
        r2 = self._run('config', '--home', str(self.home), '--json')
        self.assertEqual(r2.returncode, 0)
        d = json.loads(r2.stdout)
        self.assertEqual(d['secret_token'], '***masked***')
        self.assertNotIn('should-not-leak', r2.stdout)
        self.assertIn('workspace', d)

    def test_07_cli_engines_and_recommend(self):
        r = self._run('engines', '--home', str(self.home), '--json')
        self.assertEqual(r.returncode, 0, r.stderr[-400:])
        self.assertTrue(any(e['id'] == 'video-studio' for e in json.loads(r.stdout)))
        r2 = self._run('recommend', '做一支鬼畜卡点MV', '--home', str(self.home), '--json')
        self.assertEqual(r2.returncode, 0, r2.stderr[-400:])
        rec = json.loads(r2.stdout)['recommend']
        self.assertEqual(rec[0]['engine'], 'openfilm')
        self.assertIn('status', rec[0])
        r3 = self._run('recommend', '做一支纪录片', '--home', str(self.home))
        self.assertEqual(r3.returncode, 0)
        self.assertIn('cinematic-skill', r3.stdout)

    def test_08_missing_home_is_safe(self):
        r = self._run('doctor', '--home', str(self.home / 'nope'), '--json')
        self.assertEqual(r.returncode, 0, r.stderr[-300:])
        rep = json.loads(r.stdout)
        self.assertFalse(rep['home_exists'])
        # in-process with an explicitly empty config: every engine must be missing
        empty = {'_path': None, '_found': False, '_real': False}
        rep2 = cv.build_report(self.home / 'nope', cfg=empty)
        self.assertTrue(all(e['status'] == cv.MISS for e in rep2['engines'] if e['id'] != 'comfyui'))
        json.dumps(rep2, ensure_ascii=False)  # must be JSON-serializable


if __name__ == '__main__':
    unittest.main()
