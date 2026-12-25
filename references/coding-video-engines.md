# coding-video 引擎集成（`D:\program\videomake` 集合）

本技能（`yinmad` / `OTTO-YinMad`）负责音MAD 的**声音与内容核心**：TTS 克隆/原声切片、逐字对齐与定谱、WORLD 锁音高、人声乐器化、混音、梗词与归属、字幕时间轴、画面红线。

整片画面的**分镜 / 动效 / 风格引擎 / 素材生成 / 编码交付**不在本仓库里重造——它们属于 `D:\program\videomake` 这个 **coding-video 集合**：`skills/video-studio`（九阶段总控）+ 一组引擎技能（lemo-opuscar / huashu-art-motion / video-shotcraft / cinematic / Manim / OpenFilm / motion-prompt / anatomy …）+ `tools/`、`shared/`、`tts_eval/` 本地模型。本页是两边共用的**路由与交接手册**。

> 只有「给已有 MV 盖滚动字幕 / 跟脸贴图」这种轻量任务才继续用本技能自带的 `lyrics_mv.py` / `bighead_track.py`；要**从零做 MV 画面或走完整分镜流水线**时，走本页。

## 0. 先跑诊断

```bash
python scripts/coding_video.py doctor            # 工具 + 引擎可用性总览（✅/⚠/❌）
python scripts/coding_video.py engines           # 引擎列表：id / 类型 / 入口 / 路径
python scripts/coding_video.py recommend "做一支鬼畜卡点 MV，素材循环 + 逐字歌词"
python scripts/coding_video.py config            # 解析后的本机配置（密钥字段自动打码）
```

- 工作区根默认 `D:/program/videomake`；换机用环境变量 `VIDEOMAKE_HOME` 或 `--home <路径>` 覆盖，所有子命令都接受 `--json`。
- 脚本只读：读取 `skills/video-studio/.privacy/config.json`（本机真实配置，**不进版本库**；模板见同目录 `config.example.json`）并按 `engines_dir / lemo_opuscar_dir / motion_prompt_dir / python / ffmpeg / comfyui_url …` 定位引擎；找不到真实配置时会退回 `config.example.json` 或已安装的 `~/.agents/skills/video-studio/.privacy/config.json`，并明确标出。
- 关键配置字段：`workspace`、`python`、`ffmpeg`、`ffprobe`、`engines_dir`、`lemo_opuscar_dir`、`motion_prompt_dir`、`comfyui_url`、`comfyui_dir`、`comfyui_text2img_model`、`comfyui_img2video_model`、`u2net_model`、`whisper_model`、`tts_config`、`tts_dir`、`tts_url`、`skill_dir`。

## 1. 工作区地图

| 路径 | 是什么 |
|---|---|
| `skills/video-studio/` | **总控流水线**（九阶段 `intake→script→voice→style→storyboard→assets→compose→qa→deliver`，四条流程线 A 原创 / B 模仿 / C 解说 / **D 鬼畜**，`templates/`、`tools/`、`references/`） |
| `skills/lemo-opuscar/` | 99 种电影/短视频风格引擎（`styles/<id>/STYLE.md`；含 DataViz、Edit & Documentary 类） |
| `skills/huashu-art-motion/` | 艺术风格动画引擎（36 实做风格 + 16 配方 + 9 种解说动画语法；canvas；带 `storyboard_lint.py / qa.py / deliver.py`） |
| `skills/video-shotcraft/` | 124 张镜头配方卡 + Ink Press 模板 + **`references/music-beat-sync.md` 卡点方法论** + 音效选材/对齐 |
| `skills/cinematic-skill/` | 纪录片/传记引擎（Python + Skia：照片 + 手写注记 + 印章 + 词级命中） |
| `skills/manim_skill/` | Manim 最佳实践（ManimCE / ManimGL / composer）；数学/公式场景 |
| `skills/motion-prompt/` | 264 个具名动效/运镜/转场/画风/光位/图表查询库（CLI：`motion-prompt.mjs`） |
| `skills/anatomy/` | 等距 SVG 技术图（交互式结构/原理图） |
| `skills/vox-explainer-skill/`、`skills/narrator-ai-cli-skill/` | Vox 风讲解全流程 / AI 影视解说（云端出坯，需账号与计费确认） |
| `skills/claude-motion/` | Remotion 动效示例工程（可借鉴组件/场景） |
| `tools/openfilm/` | OpenFilm 源码（网页即影片：一镜一页、剪素材不重编码、Studio 手改） |
| `projects/<项目名>/` | 24 个已做项目（结构见 video-studio README §12：`project.json`、`assets/`、`style/`、`analysis/`、`out/`、引擎工程） |
| `shared/`、`tts_eval/` | 本地模型与音频资源（`shared/railgun-audio/tts_v2.yaml` GPT-SoVITS 配置、whisper 模型、IndexTTS-2.5 等） |

## 2. 画面需求 → 引擎路由

`coding_video.py recommend "<需求>"` 会按下面规则给出排序（含本机可用状态）：

| 需求关键词 | 首选引擎 | 入口 / 依据 |
|---|---|---|
| 鬼畜 / 素材循环 / 混剪 / 恶搞玩梗 / 卡点剪辑 / 影视解说 | **OpenFilm** + video-shotcraft（卡点） + Remotion（需逐帧控制时） | `tools/openfilm`；`video-studio/flows/flow-kichiku.md`；`video-shotcraft/references/music-beat-sync.md` |
| 逐字歌词 / 舞台 / 字幕 / 片头字标 / 时间轴卡点 | **Remotion**（video-studio templates） | `video-studio/templates/{timing.ts,Captions.tsx,ShotHost.tsx,GridBg.tsx,anim.ts,theme.ts,remotion.config.ts,make_phrase_ts.py}` |
| 讲解 / 科普 / 数据 / 宣传 / 产品 / Vox 实拍感 | **Remotion** / lemo-opuscar（DataViz）/ video-shotcraft（镜头卡） | `video-studio/references/stage-3/4/6`；`video-shotcraft/SKILL.md` |
| 艺术风格片（水彩/水墨/像素/胶片/版画…） | **lemo-opuscar**（99 种）或 **huashu-art-motion** | `lemo-opuscar/styles/<id>/STYLE.md`；`huashu-art-motion/SKILL.md` |
| 纪录片 / 传记 / 老照片 / 手写注记 / 地图印章 | **cinematic-skill**（Skia）或 lemo Edit & Documentary 类 | `cinematic-skill/skills/cinematic-film/SKILL.md`、`scripts/` |
| 数学 / 公式 / 几何推导 | **Manim** | `manim_skill/skills/*/SKILL.md`（需 `manim` + LaTeX） |
| 查具名动效 / 运镜 / 转场 / 风格名 | **motion-prompt** | `node <motion-prompt>/skills/motion-prompt/scripts/motion-prompt.mjs get 027`、`kit camera`、`prompt <id>`；移植规则看 `references/porting.md` |
| 生成图 / 图生视频 / 抠图 | **ComfyUI** 本地 API | `video-studio/tools/comfyui-api.md`（Qwen-Image 文生图 / MiniMax H3 图生视频 / u2net 抠图） |
| 技术图 / 等距结构图 | **anatomy** | `anatomy/SKILL.md`、`kit/iso-kit.mjs` |
| 解说 / 旁白片 | narrator-ai-cli（云端）/ vox-explainer / OpenFilm | 各自 `SKILL.md`（云端服务先确认账号与计费） |

### 2.1 Video Studio 九阶段（总控）

读 `<home>/skills/video-studio/SKILL.md`（先读 `.privacy/config.json`）。硬规则：脚本先行、VO-first（配音时长=主时钟）、帧级 QA、风格锚定帧确认、不跳步、效果自主选型、真实物体不画简笔画、需求词不进画面。四条流程线在 `flows/`；每阶段在 `references/stage-N-*.md`；引擎选择矩阵在 `references/stage-6-compose.md`。

**注意现状**（video-studio README §14）：只有 `fructose-gout` 一条完整走过九阶段（lemo dataviz + ComfyUI）；**Flow D 鬼畜是骨架**（缺口正是音频调音链）；B/C 线、部分引擎组合未完整实做。第一次用新引擎先最小栈验证（`--stills` → 短段 → 全片）。

### 2.2 各引擎入口速查

- **Remotion**：`npx create-video@latest --yes --blank --no-tailwind <工程>` → `npm i` → 拷 `video-studio/templates/remotion.config.ts` 并对齐 `templates/{theme,anim,GridBg}.ts(x)`、`timing.ts`（由实测配音时长驱动，禁止手填帧数）；实拍素材用 `<OffthreadVideo>`。
- **OpenFilm**：`npx -y openfilm@latest open <文件夹>`（起 Studio）；改片前 `npx -y openfilm@latest skill edit`；一镜一页，素材用 `#t=` 不改码，字幕 `.vtt` 旁挂。
- **lemo-opuscar**：读 `AGENTS.md` / `DIRECTOR.md` / `TECHNIQUE.md` 与选定 `styles/<id>/STYLE.md`；`node core/render/still.mjs <demo> 1.5 12 --range 0:50:2` 预览，`node core/render/video.mjs <folder> --fps 24 --workers 3` 出片，`events.mjs` / `readcheck.mjs` / `sh core/render/mux.sh`；首次先跑 `sh plugin/skills/lemo-opuscar/scripts/setup.sh`；标 ✦ 的风格需要图像生成器（`python3 core/image/gen_image.py --check`）。
- **huashu-art-motion**：读 `SKILL.md` 的「轨道档」：写镜头表 → `uv run scripts/storyboard_lint.py` → `cp -R scripts/engine` 逐镜渲染（`render.py --spec` / scenes）→ `qa.py` → `deliver.py`。
- **video-shotcraft**：先读 `SKILL.md`（模板 / 自主 / 共同三模式）；只做音效/卡点可直接看 `references/sound-design.md`、`sfx-sourcing.md`、`music-beat-sync.md`；镜头卡在 `references/shots` 与模板 `template/TEMPLATE.md`。
- **cinematic-skill**：`scripts/new_project.py` → `tts_say.py`/`split_takes.py`/`build_narration.py` → **必跑 `prep_assets.py`** → `render.py --size 1280x720 --out out/draft.mp4`（渲染慢，迭代用 720p + `--probe/--strip`）；另有 `fetch_commons.py`、`burn_captions.py`、`mix_soundtrack.py`。
- **Manim**：`pip install manim`（需 LaTeX），`manim -pqh scene.py SceneName`；渲染成 MP4 后嵌入 Remotion 合成字幕/配音。
- **motion-prompt 移植铁律**：一包一模块；规格数值不改；时间只来自帧/`useCurrentFrame()`；MIT 署名行随代码走；交付列编号 + demo 链接。

## 3. 音MAD × coding-video 推荐流水线（怎么接）

1. **声音侧先由本技能完成**：对齐/定谱 → 自然整句 TTS 克隆（`fa-zh`）→ `pitch_lock_tune.py --tune-preset crisp` → `vocal_instrument.py` 人声乐器 → 混音 `mix/final_mix.wav`（同时保留 `plan/ref_final.json`、`plan/groups.json`、各 `audio/tune/*.wav`、原声叠加表）。
2. `python scripts/coding_video.py doctor` → 确认 node / ffmpeg(rubberband) / 各引擎 / ComfyUI 是否就绪。
3. 打开 `<home>/skills/video-studio/SKILL.md`，按 `flows/flow-kichiku.md`（Flow D）或 `flow-original.md` 走：
   - stage 0–1：已有音MAD 文案/梗点/歌词，可只补 `project.json`、分镜意图；
   - stage 2（配音）：本技能已完成配音与终混，可跳过或只做 whisper 复核；
   - stage 3（风格）：MV 可把风格锚定简化成 1 张参考帧；要艺术风格再选 lemo/huashu；
   - stage 4（分镜）：逐镜卡点表（BPM / 重音秒 / 叠加层）；遵守 `music-beat-sync.md`（全画面级冲击 ≤3 处、相邻 ≥16 拍）；
   - stage 5（素材）：原片切片（先紧裁预览去字幕/水印）、ComfyUI 生图/图生视频、音效/BGM；
   - stage 6（合成）：按引擎矩阵选 OpenFilm（素材循环/恶搞）或 Remotion（逐帧/逐字歌词/舞台）或 lemo/huashu/cinematic/Manim；卡点/动效按 `effect-selection.md` 与 `motion-prompt`；
   - stage 7–8：帧级 QA、字幕同步、响度、contact sheet、交付。
4. **交给画面引擎的数据**（本技能产物直接可导出）：
   - 时钟：`mix/final_mix.wav`（总长 = 片长）；所有时间点用浮点秒，进帧才换算。
   - 逐字歌词：`[{"display":"…","spans":[[t0,t1],…]}, …]`（由 `plan/ref_final.json` + `plan/groups.json` 或 `out/lyric_timing.csv` 生成；Remotion `timing.ts`/`Captions.tsx`、OpenFilm 字或自有字幕组件直接用）。
   - 事件表：原声插入秒（哇袄/欧西给/啊哈/警笛/收音机尾声）、换段秒、BPM/拍点（librosa 或 ffmpeg 分析 `final_mix.wav` / 伴奏）。
   - 画面红线继续执行本技能 `visual-guidelines.md` / `visual-style.md`（AI 合成说明只在外部简介；不把歌词/梗词贴道具/灯牌；切片先紧裁预览；突脸避开底部歌词；真实物体用图不手绘），与 video-studio 硬规则 8/9 一致。
5. **封装**：画面 + `mix/final_mix.wav` 合并时按 `-af "apad,volume=-1.0dB"` 给 AAC 留峰值余量（交付回读约 −12 LUFS / TP −1 dBTP），`ffprobe` + 全片解码 + `ebur128` + 60 帧 contact sheet 三件套照查。

## 4. 边界与注意

- **不把大引擎拷进本仓库**（lemo 153MB、huashu 144MB、shotcraft 97MB、motion-prompt 81MB 等）；它们独立存在于 `D:\program\videomake\skills`，通过 `VIDEOMAKE_HOME` + `config.json` 访问。本仓库只保留轻量的 `coding_video.py` 桥接与路由文档。
- **音MAD 调音以本技能为准**：`pitch_lock_tune.py`、`fa_slice.py`、`vocal_instrument.py` 比 `video-studio/tools/audio-tuning-tools.md` 里的选型（RVC/Applio/Demucs，Flow D 尚未实跑）更成熟；后者的音频工具只作备选/补充。
- 部分引擎/流程未实做验证（Flow D、B/C 线、无口播路径、剪映草稿、ComfyUI 图生视频工作流需现导出）；第一次用先做最小栈，避免一次装齐/全片直跑。
- 换机：设置 `VIDEOMAKE_HOME`，按 `skills/video-studio/.privacy/config.example.json` 填自己的 `config.json`；没有该集合时本页的路由仍可参考，但命令路径需自行替换。
- 本技能不靠这份文档替代各引擎的 SKILL / references——**规格与命令以各自技能文件为准**。
