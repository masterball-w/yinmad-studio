#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""coding_video.py -- bridge & diagnostics for the D:/program/videomake coding-video collection.

The yinmad / otto-yinmad skills own the 音MAD audio side (TTS clone, forced alignment, WORLD pitch lock,
vocal instruments, mixing, lyric timing).  Full coding-video visual production (Remotion / OpenFilm /
lemo-opuscar / huashu-art-motion / video-shotcraft / cinematic / Manim / motion-prompt / ComfyUI ...)
lives in the videomake workspace; this script locates that workspace, reads video-studio's local
config, reports which engines/tools are usable, and routes a visual need to the right engine.

Usage:
  python scripts/coding_video.py doctor [--home D:/program/videomake] [--json]
  python scripts/coding_video.py engines [--json]
  python scripts/coding_video.py recommend "做一支鬼畜卡点 MV，素材循环 + 逐字歌词" [--json]
  python scripts/coding_video.py config [--json]

Environment: VIDEOMAKE_HOME overrides the default workspace root (D:/program/videomake).
No third-party dependencies; read-only (never modifies the workspace or starts servers).
"""
from __future__ import annotations
import argparse, json, os, re, shutil, socket, subprocess, sys, urllib.parse
from pathlib import Path

DEFAULT_HOME = 'D:/program/videomake'
CONFIG_CANDIDATES = [
    ('skills/video-studio/.privacy/config.json', True),
    ('skills/video-studio/.privacy/config.example.json', False),
]
SECRET_HINTS = ('key', 'token', 'secret', 'password', 'passwd', 'cookie', 'auth')

OK, WARN, MISS = 'ok', 'warn', 'missing'
ICON = {OK: '[OK]  ', WARN: '[WARN]', MISS: '[MISS]'}

# need keywords -> engine ids (ordered) + short reason
ROUTES = [
    (r'鬼畜|音m[aA]d|循环|鬼叫|素材剪辑|剪辑|恶搞|玩梗|二创|卡点剪辑|混剪|影视解说',
     ['openfilm', 'video-shotcraft', 'remotion', 'video-studio'],
     '素材剪辑 / 鬼畜循环 / 卡点：OpenFilm 组装（素材不重编码）+ shotcraft music-beat-sync 卡点；Remotion 做逐帧控制'),
    (r'歌词|字幕|舞台|逐字|卡拉|mv|片头|字标|标题|动效短片|音乐卡点|时间轴',
     ['remotion', 'video-studio', 'motion-prompt'],
     '逐字歌词 / 舞台 / 时间轴驱动：Remotion + video-studio templates（timing.ts / Captions.tsx / ShotHost.tsx）'),
    (r'讲解|科普|explainer|知识|宣传|promo|产品|vox|实拍|信息图|数据|图表|dataviz|叙述',
     ['remotion', 'lemo-opuscar', 'video-shotcraft', 'video-studio'],
     '讲解 / 数据 / 宣传：Remotion（讲解、Vox、数据）或 shotcraft 镜头卡；lemo-opuscar DataViz 风格'),
    (r'艺术|风格|水彩|水墨|油画|插画|绘画|版画|复古|像素|胶片|动画短片|质感|氛围',
     ['lemo-opuscar', 'huashu-art-motion'],
     '艺术风格片：lemo-opuscar 99 种 STYLE.md（首选）或 huashu 36 风格配方 / 9 种解说动画语法'),
    (r'纪录片|传记|老照片|档案|手写|注记|地图|印章|品牌故事|人物故事',
     ['cinematic-skill', 'lemo-opuscar'],
     '纪录片 / 传记：cinematic（Skia 渲染，照片+注记+印章）或 lemo-opuscar Edit & Documentary 类'),
    (r'数学|公式|几何|推导|定理|方程|函数|manim|3b1b',
     ['manim'],
     '数学 / 公式：Manim（ManimCE/GL；需 LaTeX；渲染成片段嵌入 Remotion）'),
    (r'动效|运镜|转场|命名|特效库|motion.?prompt|镜头语言',
     ['motion-prompt', 'remotion', 'video-shotcraft'],
     '具名动效/运镜/转场：motion-prompt 264 条查询（get/kit/prompt/porting）'),
    (r'生图|生成图|文生图|图生视频|抠图|素材生成|comfyui|插画素材|背景图|角色图',
     ['comfyui', 'video-studio'],
     '生成素材：ComfyUI 本地 API（Qwen-Image 文生图 / MiniMax H3 图生视频 / u2net 抠图；见 video-studio/tools/comfyui-api.md）'),
    (r'解说|旁白|配音视频|影视|narrator|vox',
     ['narrator-ai-cli-skill', 'vox-explainer-skill', 'video-studio'],
     '解说 / 旁白片：narrator-ai-cli（云端出坯或本地旁白）+ OpenFilm；vox-explainer 全流程'),
    (r'技术图|结构图|等距|剖面|爆炸图|anatomy|svg|原理图',
     ['anatomy'],
     '技术图解：anatomy 等距 SVG 交互图'),
]
DEFAULT_ROUTE = (['video-studio', 'remotion'], '通用画面：走 video-studio 九阶段（选流程线 A/B/C/D），引擎按阶段 6 矩阵选')


def _p(v):
    return Path(os.path.expandvars(os.path.expanduser(str(v))))


def resolve_home(cli_home=None):
    if cli_home:
        return _p(cli_home)
    env = os.environ.get('VIDEOMAKE_HOME')
    if env:
        return _p(env)
    return _p(DEFAULT_HOME)


def load_config(home, include_installed=True):
    """Return dict with _path/_found/_real (+ config keys). Searches workspace then installed skill."""
    for rel, is_real in CONFIG_CANDIDATES:
        p = home / rel
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding='utf-8'))
            except Exception as exc:
                return {'_path': str(p), '_found': True, '_real': is_real, '_error': str(exc)}
            d = {'_path': str(p), '_found': True, '_real': is_real}
            d.update(data or {})
            return d
    inst = Path.home() / '.agents/skills/video-studio/.privacy/config.json'
    if include_installed and inst.exists():
        try:
            data = json.loads(inst.read_text(encoding='utf-8'))
        except Exception as exc:
            return {'_path': str(inst), '_found': True, '_real': True, '_error': str(exc)}
        d = {'_path': str(inst), '_found': True, '_real': True}
        d.update(data or {})
        return d
    return {'_path': None, '_found': False, '_real': False}


def _exists(p):
    try:
        return bool(p) and Path(p).exists()
    except Exception:
        return False


def _cfg_path(v):
    if not v:
        return None
    return _p(v)


def _which(name):
    return shutil.which(name)


def _reachable(url, timeout=0.4):
    try:
        u = urllib.parse.urlparse(url if '://' in url else 'http://' + url)
        host = u.hostname
        if not host:
            return False
        port = u.port or (443 if u.scheme == 'https' else 80)
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except Exception:
        return False


def _ffmpeg_has_rubberband(ffmpeg):
    try:
        r = subprocess.run([str(ffmpeg), '-hide_banner', '-filters'], capture_output=True, text=True,
                           errors='replace', timeout=8)
        return 'rubberband' in (r.stdout or '')
    except Exception:
        return False


def _dir_count(p, exclude_prefix='_'):
    try:
        return sum(1 for x in Path(p).iterdir() if x.is_dir() and not x.name.startswith(exclude_prefix))
    except Exception:
        return 0


def detect_tools(home, cfg):
    rows = []

    def add(name, status, detail):
        rows.append(dict(name=name, status=status, detail=detail))

    for t in ('node', 'npm', 'npx', 'git'):
        p = _which(t)
        add(t, OK if p else WARN, p or 'not in PATH')
    # ffmpeg (config first, then PATH); rubberband filter is required for transposition
    ff = cfg.get('ffmpeg')
    ffp = _p(ff) if ff and _exists(ff) else (_which('ffmpeg') or '')
    if ffp:
        rb = _ffmpeg_has_rubberband(ffp)
        add('ffmpeg', OK if rb else WARN, f'{ffp}' + ('' if rb else '  (rubberband filter NOT found)'))
    else:
        add('ffmpeg', MISS, 'not found (config.ffmpeg or PATH)')
    fp = cfg.get('ffprobe')
    fpp = _p(fp) if fp and _exists(fp) else (_which('ffprobe') or '')
    add('ffprobe', OK if fpp else WARN, str(fpp) if fpp else 'not found')
    # configured interpreter
    py = cfg.get('python')
    if py:
        ok = _exists(py) or _which(str(py)) is not None
        add('python(config)', OK if ok else MISS, str(py))
    # manim / LaTeX for math videos
    mx = _which('manim')
    add('manim', OK if mx else WARN, mx or 'not in PATH (only needed for Manim math scenes)')
    lx = _which('latex')
    add('latex', OK if lx else WARN, lx or 'not in PATH (needed by Manim)')
    # optional local assets referenced by config
    for key in ('whisper_model', 'tts_config', 'tts_dir', 'comfyui_dir', 'u2net_model'):
        v = cfg.get(key)
        if v:
            p = _p(v)
            add(key, OK if _exists(p) else WARN, str(p))
    return rows


def detect_engines(home, cfg):
    out = []

    def add(eid, name, kind, status, detail, path=None, entry='', desc='', docs=''):
        out.append(dict(id=eid, name=name, kind=kind, status=status, detail=detail,
                        path=str(path) if path else '', entry=entry, desc=desc, docs=docs))

    # --- video-studio (pipeline hub)
    vs = home / 'skills/video-studio'
    if (vs / 'SKILL.md').exists():
        nt = len([x for x in (vs / 'templates').glob('*')]) if (vs / 'templates').is_dir() else 0
        nf = len([x for x in (vs / 'flows').glob('*.md')]) if (vs / 'flows').is_dir() else 0
        add('video-studio', 'Video Studio', 'pipeline', OK,
            f'{nf} flows (A/B/C/D), {nt} templates', vs, 'SKILL.md',
            '九阶段总控流水线：intake→script→voice→style→storyboard→assets→compose→qa→deliver（Flow D 鬼畜为骨架）',
            'references/、flows/flow-kichiku.md、stage-6-compose.md')
    else:
        add('video-studio', 'Video Studio', 'pipeline', MISS, 'skills/video-studio not found', vs, 'SKILL.md',
            '九阶段总控流水线', '')

    # --- Remotion (via video-studio templates + node)
    tpl = vs / 'templates'
    node = _which('node')
    if node and (tpl / 'timing.ts').exists():
        add('remotion', 'Remotion', 'compose', OK, 'templates/timing.ts + ShotHost/Captions/anim/theme', tpl, 'templates/remotion.config.ts',
            'React 按帧渲染：讲解/舞台/逐字歌词/卡点/Vox；时间轴由实测配音驱动', 'video-studio/references/stage-6-compose.md')
    else:
        why = 'node missing' if not node else 'video-studio/templates missing'
        add('remotion', 'Remotion', 'compose', MISS, why, tpl, '', 'React 按帧渲染', '')

    # --- OpenFilm
    of = home / 'tools/openfilm'
    of_bin = _which('openfilm')
    if (of / 'package.json').exists() or of_bin:
        add('openfilm', 'OpenFilm', 'compose', OK, str(of if (of / 'package.json').exists() else of_bin), of,
            'npx -y openfilm@latest open <folder>',
            '网页即影片：一镜一页，剪素材不重编码，Studio 手改；恶搞/鬼畜/解说', 'video-studio/references/stage-6-compose.md')
    else:
        add('openfilm', 'OpenFilm', 'compose', MISS, 'tools/openfilm not found (npx -y openfilm@latest may still work)',
            of, '', '网页即影片', '')

    # --- lemo-opuscar
    lemo = _cfg_path(cfg.get('lemo_opuscar_dir')) or (home / 'skills/lemo-opuscar')
    if (lemo / 'core/render/video.mjs').exists():
        ns = _dir_count(lemo / 'styles')
        add('lemo-opuscar', 'lemo-opuscar', 'style-film', OK, f'{ns} styles dirs (each has STYLE.md)', lemo, 'core/render/video.mjs',
            '99 种电影/短视频风格引擎（HTML/Canvas 逐帧）；DataViz / Edit & Documentary 类',
            'styles/<id>/STYLE.md、TECHNIQUE.md')
    else:
        add('lemo-opuscar', 'lemo-opuscar', 'style-film', MISS, 'lemo-opuscar dir not found', lemo, '', '99 种风格引擎', '')

    # --- huashu-art-motion
    hua = home / 'skills/huashu-art-motion'
    if (hua / 'SKILL.md').exists() and (hua / 'scripts/deliver.py').exists():
        add('huashu-art-motion', 'huashu-art-motion', 'style-film', OK, 'canvas engine + storyboard_lint/qa/deliver',
            hua, 'scripts/deliver.py', '艺术风格动画：36 实做风格 + 16 配方 + 9 种解说动画语法（画风偏绘画/传统）',
            'SKILL.md、references/09-视频动画语法.md')
    else:
        add('huashu-art-motion', 'huashu-art-motion', 'style-film', MISS, 'skill not found', hua, '', '艺术风格动画', '')

    # --- video-shotcraft
    sc = home / 'skills/video-shotcraft'
    if (sc / 'SKILL.md').exists() and (sc / 'references/music-beat-sync.md').exists():
        add('video-shotcraft', 'video-shotcraft', 'shots', OK, '124 shot cards / Ink Press / music-beat-sync / sound design',
            sc, 'SKILL.md', '电影感产品片：镜头卡、真实页面截图、卡点方法论、音效选材与对齐；镜头卡也可抽用单镜头',
            'references/music-beat-sync.md、references/sfx-sourcing.md')
    else:
        add('video-shotcraft', 'video-shotcraft', 'shots', MISS, 'skill not found', sc, '', '镜头卡与卡点', '')

    # --- cinematic-skill
    cin = home / 'skills/cinematic-skill/skills/cinematic-film'
    if (cin / 'scripts/render.py').exists():
        add('cinematic-skill', 'cinematic (Skia)', 'style-film', OK, 'Python + Skia renderer (slow; draft at 720p)',
            cin, 'scripts/render.py', '纪录片/传记：照片+文件+手写注记+印章，词级命中', 'SKILL.md、scripts/')
    else:
        add('cinematic-skill', 'cinematic (Skia)', 'style-film', MISS, 'skill not found', cin, '', '纪录片引擎', '')

    # --- manim
    man = home / 'skills/manim_skill'
    mm = _which('manim')
    if man.exists():
        add('manim', 'Manim', 'math', OK if mm else WARN, 'manim CLI not in PATH' if not mm else 'manim CLI found',
            man, 'skills/manimce-best-practices/SKILL.md', '数学/公式动画（ManimCE / ManimGL）', 'skills/*/SKILL.md')
    else:
        add('manim', 'Manim', 'math', MISS, 'skills/manim_skill not found', man, '', '数学动画', '')

    # --- motion-prompt
    mp = _cfg_path(cfg.get('motion_prompt_dir')) or (home / 'skills/motion-prompt')
    mpjs = mp / 'skills/motion-prompt/scripts/motion-prompt.mjs'
    if mpjs.exists():
        add('motion-prompt', 'motion-prompt', 'library', OK, '264 named effects (motion/camera/transition/style/chart)',
            mp, 'skills/motion-prompt/scripts/motion-prompt.mjs',
            '具名动效/运镜/转场/画风/光位/图表查询（get/kit/prompt/porting；不渲染）',
            'skills/motion-prompt/references/porting.md')
    else:
        add('motion-prompt', 'motion-prompt', 'library', MISS, 'motion-prompt dir not found', mp, '', '动效命名库', '')

    # --- anatomy
    ana = home / 'skills/anatomy'
    if (ana / 'SKILL.md').exists() and (ana / 'kit/iso-kit.mjs').exists():
        add('anatomy', 'anatomy', 'diagram', OK, 'isometric SVG interactive diagrams', ana, 'kit/iso-kit.mjs',
            '等距 SVG 技术图（实拍级结构图/原理图）', 'SKILL.md')
    else:
        add('anatomy', 'anatomy', 'diagram', MISS, 'skill not found', ana, '', '等距 SVG 技术图', '')

    # --- narrator / vox / claude-motion
    nar = home / 'skills/narrator-ai-cli-skill'
    if (nar / 'SKILL.md').exists():
        has_cli = _which('narrator-ai-cli') or _which('narrator')
        key = bool(os.environ.get('NARRATOR_APP_KEY'))
        add('narrator-ai-cli-skill', 'narrator-ai-cli', 'commentary', OK if (has_cli or key) else WARN,
            f"cli={'yes' if has_cli else 'no'}, NARRATOR_APP_KEY={'set' if key else 'unset'}",
            nar, 'SKILL.md', 'AI 影视解说（云端出坯，需账号/计费确认）', 'SKILL.md')
    else:
        add('narrator-ai-cli-skill', 'narrator-ai-cli', 'commentary', MISS, 'skill not found', nar, '', '影视解说', '')

    vox = home / 'skills/vox-explainer-skill'
    if (vox / 'SKILL.md').exists():
        add('vox-explainer-skill', 'vox-explainer', 'pipeline', OK, 'topic -> finished Vox-style film (Atlas Cloud API)',
            vox, 'SKILL.md', 'Vox 风全流程（云端 API：Seedream/Gemini/xAI/MiniMax）', 'references/vox-style-guide.md')
    else:
        add('vox-explainer-skill', 'vox-explainer', 'pipeline', MISS, 'skill not found', vox, '', 'Vox 风', '')

    cm = home / 'skills/claude-motion'
    if (cm / 'package.json').exists():
        add('claude-motion', 'claude-motion', 'compose', OK, 'Remotion motion examples (src/scenes)', cm, 'package.json',
            'Remotion 动效示例工程（可借鉴组件/场景）', 'src/scenes/')
    else:
        add('claude-motion', 'claude-motion', 'compose', MISS, 'not found', cm, '', 'Remotion 动效示例', '')

    # --- comfyui service
    url = cfg.get('comfyui_url')
    if url:
        up = _reachable(url)
        add('comfyui', 'ComfyUI', 'assets', OK if up else WARN,
            f"{url} {'reachable' if up else 'not reachable (start ComfyUI)'}", cfg.get('comfyui_dir') or '', 'tools/comfyui-api.md',
            '本地生图/图生视频/抠图 API（Qwen-Image / MiniMax H3 / u2net）', 'video-studio/tools/comfyui-api.md')
    else:
        add('comfyui', 'ComfyUI', 'assets', WARN, 'comfyui_url not configured', '', '', '本地生图/图生视频', 'video-studio/tools/comfyui-api.md')
    return out


def build_report(home, cfg=None):
    cfg = load_config(home) if cfg is None else cfg
    tools = detect_tools(home, cfg)
    engines = detect_engines(home, cfg)
    summ = dict(ok=0, warn=0, missing=0)
    for r in engines + tools:
        summ[r['status']] = summ.get(r['status'], 0) + 1
    return dict(home=str(home), home_exists=home.exists(), config_path=cfg.get('_path'), config_found=bool(cfg.get('_found')),
                config_real=bool(cfg.get('_real')), config_error=cfg.get('_error'), tools=tools, engines=engines, summary=summ)


def recommend(need, engines=None):
    res = []
    seen = set()
    for pat, ids, why in ROUTES:
        if re.search(pat, need or '', flags=re.I):
            for eid in ids:
                if eid not in seen:
                    seen.add(eid); res.append(dict(engine=eid, why=why))
    if not res:
        for eid in DEFAULT_ROUTE[0]:
            res.append(dict(engine=eid, why=DEFAULT_ROUTE[1]))
    if engines is not None:
        by = {e['id']: e for e in engines}
        for r in res:
            e = by.get(r['engine'])
            if e:
                r['status'] = e['status']; r['path'] = e['path']; r['entry'] = e['entry']
    return res


def _mask_cfg(cfg):
    out = {}
    for k, v in cfg.items():
        if any(h in str(k).lower() for h in SECRET_HINTS) and v:
            out[k] = '***masked***'
        else:
            out[k] = v
    return out


def _print_doctor(rep):
    print(f"videomake home : {rep['home']}  ({'exists' if rep['home_exists'] else 'MISSING'})")
    if rep['config_found']:
        print(f"config         : {rep['config_path']}" + ('' if rep['config_real'] else '  (EXAMPLE template, not filled)'))
    else:
        print('config         : NOT FOUND (expected skills/video-studio/.privacy/config.json)')
    if rep.get('config_error'):
        print('config error   :', rep['config_error'])
    print('\n[Tools]')
    for r in rep['tools']:
        print(f"  {ICON[r['status']]} {r['name']:<16} {r['detail']}")
    print('\n[Engines]')
    for r in rep['engines']:
        extra = f"  — {r['detail']}" if r['detail'] else ''
        print(f"  {ICON[r['status']]} {r['id']:<22} {r['name']}{extra}")
    s = rep['summary']
    print(f"\nSummary: {s.get('ok', 0)} ok, {s.get('warn', 0)} warn, {s.get('missing', 0)} missing")
    print('Next: read references/coding-video-engines.md; run  coding_video.py recommend "<need>"  for routing.')


def _print_engines(engines):
    for r in engines:
        print(f"{ICON[r['status']]} {r['id']:<22} [{r['kind']:<11}] {r['name']} — {r['desc']}")
        if r['detail']:
            print(f"        {r['detail']}")
        if r['path']:
            print(f"        path: {r['path']}" + (f"   entry: {r['entry']}" if r['entry'] else ''))


def main(argv=None):
    ap = argparse.ArgumentParser(description='Bridge/diagnostics for the D:/program/videomake coding-video collection.')
    ap.add_argument('--home', dest='home_root', default=None, help='videomake workspace root (default env VIDEOMAKE_HOME or D:/program/videomake)')
    sub = ap.add_subparsers(dest='cmd', required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--home', dest='home', default=None, help='videomake workspace root')
    common.add_argument('--json', action='store_true', help='machine-readable JSON output')
    sub.add_parser('doctor', parents=[common], help='report usable tools / engines')
    sub.add_parser('engines', parents=[common], help='list engines and status')
    sub.add_parser('config', parents=[common], help='show resolved config (secrets masked)')
    pr = sub.add_parser('recommend', parents=[common], help='route a visual need to engines')
    pr.add_argument('need', nargs='+', help='what the video needs (Chinese or English)')
    a = ap.parse_args(argv)
    home = resolve_home(a.home or getattr(a, 'home_root', None))
    cfg = load_config(home)

    if a.cmd == 'doctor':
        rep = build_report(home, cfg)
        if a.json:
            print(json.dumps(rep, ensure_ascii=False, indent=1))
        else:
            _print_doctor(rep)
        return 0
    if a.cmd == 'engines':
        eng = detect_engines(home, cfg)
        if a.json:
            print(json.dumps(eng, ensure_ascii=False, indent=1))
        else:
            _print_engines(eng)
        return 0
    if a.cmd == 'config':
        masked = _mask_cfg(cfg)
        if a.json:
            print(json.dumps(masked, ensure_ascii=False, indent=1))
        else:
            print(f"config path: {cfg.get('_path')}  (found={cfg.get('_found')}, real={cfg.get('_real')})")
            for k, v in masked.items():
                if str(k).startswith('_'):
                    continue
                print(f"  {k} = {v}")
        return 0
    if a.cmd == 'recommend':
        need = ' '.join(a.need)
        eng = detect_engines(home, cfg)
        rec = recommend(need, eng)
        if a.json:
            print(json.dumps(dict(need=need, recommend=rec), ensure_ascii=False, indent=1))
        else:
            print('need:', need)
            for i, r in enumerate(rec, 1):
                st = ICON.get(r.get('status', ''), '') if r.get('status') else ''
                print(f"  {i}. {r['engine']} {st} {r['why']}")
                if r.get('path'):
                    print(f"       path: {r['path']}" + (f"  entry: {r['entry']}" if r.get('entry') else ''))
            print('详情见 references/coding-video-engines.md；先跑 doctor 看本机哪些引擎可用。')
        return 0
    return 0


if __name__ == '__main__':
    sys.exit(main())
