# 程序化舞台 MV：`mv_studio.py`

从零把一条时间轴计划（`plan.json`）渲染成 1280×720 / 30fps 的舞台风 MV：月夜山脊、红幕舞台、CRT 电视噪声、红毯/聚光、生成式矢量道具、角色头贴、原片切片卡片、逐字高亮歌词、震动/闪白/警灯/淡出与可选音频封装。内核从《八千里路明月照》音 MAD（`mvlib.py` + `render_mv.py` 的 32 段分镜）提炼而来，去掉了项目专属素材与硬编码剧本，改为**声明式 plan + 自定义场景 Python 钩子**。

## 什么时候用它

| 需求 | 用哪个 |
|---|---|
| 已有实拍/动画 MV，只想把新歌词盖在原字幕区 | `lyrics_mv.py`（见 `rolling.md`） |
| 原片镜头内静态跟脸贴图（基线/预览） | `bighead_track.py`（见 `visual-style.md`） |
| 随机拼贴/浮动贴纸草稿 | `meme_video.py` |
| **没有现成 MV，或要整首从零做程序化分镜（夜景/舞台/红幕/电视 + 道具 + 头贴 + 切片卡 + 逐字歌词 + 全局特效）** | **`mv_studio.py`（本页）** |
| 需要 AI 生成背景/插画素材 | `comfy_gen.py` 出图后作为 `heads`/`clips` 或 `custom` 场景素材接入 |

## 快速开始

命令从技能根目录运行；需要支持 `numpy / opencv-python / Pillow` 的 Python 与 PATH 中 `ffmpeg / ffprobe`（无其它重型依赖，不需要 GPU）：

```bash
# 1) 看内置调色板 / 道具 / 光晕 / 场景种类
python scripts/mv_studio.py --list-assets

# 2) 先出几张静帧检查画面（不跑整片）
python scripts/mv_studio.py --plan examples/mv_studio_demo_plan.json \
  --stills 0.2,3.1,6.0,8.6 --outdir work/stills

# 3) 渲染整片（无声）或带音频封装
python scripts/mv_studio.py --plan work/plan.json --out work/mv_silent.mp4
python scripts/mv_studio.py --plan work/plan.json --out work/final.mp4 \
  --audio work/final_audio.wav --audio-filter "apad,volume=-1.0dB"

# 4) 并行分段渲染（长片提速），再 concat
python scripts/mv_studio.py --plan work/plan.json --start 0   --end 43 --out work/parts/p1.mp4
python scripts/mv_studio.py --plan work/plan.json --start 43  --end 86 --out work/parts/p2.mp4
# ... 其余段；写 list.txt（file '...' 绝对路径）后：ffmpeg -f concat -safe 0 -i list.txt -c copy full.mp4

# 5) 单测
python -m unittest discover -s scripts -p "test_*.py"
```

- 内部**始终按 1280×720 设计坐标渲染**；`plan.width / plan.height`（或 `--width/--height`）是**输出分辨率**（如 640×360 会在写帧时等比缩小，默认 1280×720）。坐标、尺寸直接写 720p 数值。
- `--start/--end` 的单位是秒（整片 `duration` 见 plan）；分段渲染不含音频，最后封装时统一 mux。
- 带 `--audio` 时先写无声临时 mp4 再 `apad + 最短` 封装成 AAC 256k；需要峰值余量可加 `--audio-volume-db -1.0` 或 `--audio-filter "apad,volume=-1.0dB"`（与 `finish` 流程一致）。

## plan.json 结构

```json
{
  "width": 1280, "height": 720, "fps": 30, "duration": 173.25,
  "title_text": "八千里路明月照", "title_subtitle": "原曲：泽国同学 · 动物园翻唱",
  "lyric_style": {"size_main": 50, "size_small": 30, "y0": 540, "prev_next": true, "glow": true},
  "lyrics": "work/lyrics.json",
  "heads": {"otto": "assets/heads_otto", "xuan": "assets/heads_xuan", "shan": "assets/heads_shan"},
  "clips": {"clip_snr": {"path": "work/clips/snr.mp4", "start": 4.2, "end": 6.2, "width": 640, "height": 207, "crop": [0, 120, 854, 396]}},
  "scenes": [
    {"start": 0.0, "end": 5.18, "kind": "title", "palette": "cold", "moon": [960, 170, 1.05],
     "props": [{"name": "medal", "x": 500, "y": 590, "size": 180, "glow": "cyan", "motion": "bob", "amp": 8}]},
    {"start": 5.18, "end": 7.65, "kind": "night", "palette": "silver", "moon": [930, 165, 0.95],
     "heads": [{"who": "otto", "expr": "o02_0", "x": 500, "y": 430 + 0, "size": 260, "glow": "cyan", "glow_alpha": 0.22, "motion": "bob", "amp": 10}],
     "props": [{"name": "medal", "x": 800, "y": 340, "size": 200, "glow": "cyan", "glow_alpha": 0.45, "motion": "rise", "rise": 46}],
     "fx": [{"type": "rings", "cx": 800, "cy": 340, "color": [200, 228, 255], "n": 2, "period": 1.3},
            {"type": "sparkles", "n": 18, "color": [210, 230, 255]}, {"type": "snow", "n": 55, "alpha": 0.65}]},
    {"start": 126.5, "end": 128.46, "kind": "stage", "palette": "neon",
     "heads": [{"who": "shan", "expr": "s05", "x": 640, "y": 420, "size": 280, "glow": "red"}],
     "bg_fx": [{"type": "vgrad", "y0": 500, "y1": 720, "color": [40, 20, 60], "a0": 0.0, "a1": 0.8}],
     "fx": [{"type": "embers", "n": 30, "color": [255, 170, 80]}]}
  ],
  "fx": {
    "vignette": 0.42, "scanlines": 0.07, "grain": 0.012, "cut_static": 0.10,
    "shakes": [[97.03, 0.72, 15.0]], "flashes": [[97.03, 0.62]], "strobes": [{"start": 126.52, "end": 127.80, "period": 0.145}],
    "fade_out": {"start": 166.0, "dur": 5.2}
  }
}
```

- `lyrics` 支持三种：① 上面的 `[{display, spans:[[start,end],...]}]` 列表（可为文件路径）；② `{"groups": [...], "ref": [...]}` 同现有 `groups.json` + `ref_final.json` 结构（按 `line_id` 关联）；③ 省略则无歌词。每句的显示窗自动算：`show_start = 首字起点 − 0.32`，`show_end = min(末字终点 + 0.60, 下一句首字 − 0.36)`（过近时退让 0.34）；可在单句里显式给 `show_start/show_end`。
- `heads`：`{"人物名": "目录" | [文件...] | {"expr名":"png路径"}}`。目录会自动读所有 `.png/.webp`（键为去扩展名文件名，另支持纯数字索引字符串）。RGBA 透明 PNG 直接贴合；没透明通道的素材请先抠像/裁切。
- `clips`：原片/直播切片卡素材，`start/end` 是源视频内秒数，`width/height` 是缓存帧尺寸，`crop:[x0,y0,x1,y1]` 在缩放前紧裁（**嵌入前先导出裁剪预览图，去字幕/水印/黑边**）。渲染时按场景本地时间（`lt`）逐帧播放循环。
- 时间轴用绝对秒，场景 `[start, end)` 不重叠；允许留空（黑帧）。

## 场景种类（`kind`）

| kind | 效果 | 专有字段 |
|---|---|---|
| `title` | CRT 开机线动画 → 月夜背景 + 发光标题/副标题（淡入淡出）+ 道具/头贴 | `title_text`, `subtitle_text`, `crt_intro`(默认0.42), `title_hold_until`(默认场景end), `title_fade_in/out`, `title_y` |
| `night` | 夜空渐变 + 星星闪烁 + 月亮 + 云 + 远近山脊 + 元素/特效 | `palette`, `moon:[x,y,scale]` 或 `null`, `clouds`, `mountains`, `stars_alpha`, `clouds_alpha`, `mtn_dx` |
| `stage` | 同上但默认无月/可无山（按需传 `mountains:false`），配合 `spots` 聚光锥 | 同 `night` + `spots:[{x_top,y_top,x_bot,y_bot,w_bot,color,alpha}]` |
| `curtain` | 红幕渐变 + 竖向褶皱 + 两束默认聚光 | `palette`(默认`red`), `curtain_color`, `curtain_a0`, `spots`(默认true), `spot_list`, `spot_color`, `spot_alpha` |
| `tv` | 深底 CRT 电视：逐帧雪花噪声 + 滚动亮带 + 扫描线 | `tv_base`(RGB 0-255), `tv_static`(0.10), `tv_band_speed`(160) |
| `custom` | 自定义 Python 场景（见下） | `module`+`func` 或已注册的 `handler` 名 |

调色板：`cold`（冷蓝夜）、`silver`（银蓝月夜）、`gold`（金红）、`neon`（紫霓虹）、`dusk`（暮色橙）、`red`（红幕）、`green`（绿夜）。光晕色：`warm / gold / purple / red / cyan / white`。

每个场景支持的公共字段：`props` / `heads` / `clips`（元素列表，可设 `z` 排序）、`bg_fx`（背景层特效，先于元素画）、`spots`（聚光锥，等价 bg 层 spot）、`fx`（前景层特效，后于元素画）、`elements`（显式 `type` 的通用元素列表，与前三者合并按 `z` 排序）。

## 元素（props / heads / clips）

所有元素：`x, y, size, tilt(度), alpha, flipx, glow, glow_alpha, motion, z`，以及运动参数 `amp(默认8), freq(默认1/BEAT≈2.13Hz), phase`。

- **prop**：`{"name": "wolf", ...}`，`size` 为最长边像素；可用道具：
  `medal, medal_gold, ingot, coin, die, card_h3, card_s2, cuff, crown, megaphone, megaphone_gold, whiskey, wolf, horse, dragon, book, page, trophy, gavel, lawbook, radio, cassette, jester, chair, mic`。
- **head**：`{"who": "otto", "expr": "o02_0", ...}`，`size` 为最长边；`glow` 光晕按 `size/200*glow_scale`。
- **clip**：`{"clip": "clip_snr", "x": 640, "y": 185, "w": 380, "tilt": -2, "glow": "gold", "border": 6, "border_color": [0.95,0.82,0.78]}`；另有 `h`（按高缩放）、`loop`(默认true)。卡片带边框整体旋转。

### 运动 `motion`

| motion | 行为 | 参数 |
|---|---|---|
| `bob`（head/prop 默认；clip 默认 `none`） | 上下浮沉 | `amp`, `freq`, `phase`, 可选 `sway`(横向摆幅) |
| `float` / `none` | 同 bob / 静止 | — |
| `sway` | 左右摆 + 轻倾斜 | `amp`, `freq`, `phase` |
| `rise` | 从起点下方升入（缓出）并浮沉 | `rise`(px, 默认46), `ramp`(秒, 默认1.2), `amp`, `freq` |
| `spin` | 持续旋转 + 浮沉 | `spin`(度/秒, 默认60) |
| `pulse` | 呼吸缩放 | `freq`, `phase` |
| `drift` | 横向循环漂移 + 浮沉 | `vx`(px/s), `span`, `x_phase` |
| `orbit` | 绕 `(x,y)` 椭圆轨迹 | `rx`, `ry`, `freq`, `phase` |
| `dash` | 周期性横穿画面 | `x_from`, `x_to`, `ramp`(穿越秒数), `period`(周期秒) |

任何元素还可加 `enter`(进入延迟秒，渐变出现，`enter_dur` 默认0.25)、`exit`(退出开始秒，`exit_dur` 默认0.25)。

## 特效 `fx.type`

| type | 参数（默认） |
|---|---|
| `snow` | `n`(60), `color`([235,244,255]), `alpha`(0.75), `speed`(55), `wind`(14), `seed`(3), `rmax`(2.6) |
| `embers` | `n`(46), `color`([255,190,90]), `alpha`(0.85), `speed`(70), `seed`(5), `area`([x0,x1,顶,底]) |
| `sparkles` | `n`(26), `color`([255,226,150]), `seed`(11), `alpha`(0.9), `area` |
| `rings` | `cx, cy`, `color`([255,210,120]), `n`(3), `r0`(70), `speed`(170), `period`(0.85), `maxr`(520), `thick`(4), `alpha`(0.55)；负 speed 向内收 |
| `rays` | `cx, cy`, `color`([255,210,120]), `n`(14), `r0`(60), `r1`(700), `thick`(14), `alpha`(0.16), `speed`(0.25) |
| `bolt` | `from:[x,y]`, `to:[x,y]`, `color`([255,236,170]), `alpha`(0.9), `thick`(3), `jag`(26), `segs`(7), `flicker`(6/s), `seed` |
| `rain` | `n`(70), `color`([150,175,210]), `alpha`(0.3), `speed`(520), `slant`(-6), `length`(26), `seed` |
| `glow` | `name`(gold), `cx, cy`, `scale`(1.0), `alpha`(0.45), `pulse`(bool), `pulse_freq`(4), `phase` |
| `vgrad` | `y0`(520), `y1`(720), `color`([40,20,60]), `a0`(0.0), `a1`(0.8) |
| `spot` | `x_top, y_top, x_bot, y_bot, w_bot`(560), `color`([255,220,160]), `alpha`(0.22) |
| `disc` | `cx, cy, r`(200), `color`([255,200,120]), `alpha`(0.35), `power`(2.0) |

## 全局 `fx`

- `vignette`(0.42) 暗角、`scanlines`(0.07) 隔行扫描、`grain`(0.012) 颗粒；
- `shakes`: `[[起秒, 时长, 幅度px], ...]` 镜头抖动；
- `flashes`: `[[起秒, 幅度], ...]` 闪白（指数衰减 0.35s）；
- `strobes`: `[{"start":..,"end":..,"period":0.145,"colors":[[r,g,b],[r,g,b]],"mix":0.16,"bars":0.25,"bar_h":90}]` 红蓝警灯频闪；
- `cut_static`: 场景切点 0.10s 随机白点干扰（`static_skip_cuts:[秒,...]` 可跳过指定切点）；
- `fade_in`(0.06s), `fade_out: {"start": 166.0, "dur": 5.2}` 结尾渐黑。
- 默认字幕在 `apply_fx` 之后合成，保证字清晰；标题卡在 `title` 场景内先画。

## 歌词字幕

`lyric_style`（全部可选）：`size_main`(50), `size_small`(30), `prev_next`(true), `prev_next_gap`(1.4s), `y0`(540 遮罩带起点，内部 190 高), `y_prev`(60), `y_cur`(118), `y_next`(164), `glow`(true 金色辉光), `color_sung`([255,222,122]), `color_unsung`([248,245,236]), `color_prev`, `color_next`, `stroke_cur`, `stroke_small`。字体自动按 `simkai.ttf → msyhbd.ttc → msyh.ttc → simsun.ttc → Noto CJK → PingFang` 回退。当前行逐字根据 `spans` 高亮（`t >= start - 0.02` 视为已唱）；上一行/下一行错时小字显示（间隔 <1.4s 才显示）。换行/字距自动按字宽排版。

## 自定义场景（Python 钩子）

声明式 `night/stage/curtain/tv/title` 覆盖不了的特殊镜头，用 Python 写函数并复用同一套素材与特效；另存一个 `my_scenes.py`，在 plan 里引用：

```python
# my_scenes.py
import numpy as np, math
import mv_studio as mv

def tornado_scene(t, lt, sc, ctx):
    frame = np.zeros((mv.H, mv.W, 3), np.float32)
    mv.backdrop(frame, 'cold', t, moon=(1020, 130, 0.8))
    # 画你自己的东西：mv.put_head / mv.put_sp / mv.put_clip_card / mv.rings / mv.rays / mv.bolt / mv.embers...
    mv.put_head(frame, 'otto', 'o15_0', 640, 430 + mv.bob(t, 10), 300, glow='cyan')
    mv.embers(frame, t, n=30)
    return frame          # 返回 HxWx3 float32 RGB（0..1，可略超，由全局 fx 前 clamp 前处理）
```

```json
{"start": 30.0, "end": 35.0, "kind": "custom", "module": "work/my_scenes.py", "func": "tornado_scene"}
```

也可以进程内注册：`mv.register_scene('tornado', fn)`，场景写 `"kind": "tornado"`。`fn(t, lt, sc, ctx)` 中 `t` 为全片绝对秒，`lt = t − 场景起点`，`sc` 为场景 dict，`ctx` 含 `plan / scenes / cut_times / fx`。可直接调用模块里全部公开函数（`put_head / put_sp / put_clip_card / backdrop / paste / glow_add / vgrad / add_lines / rings / rays / bolt / make_bolt / spot_cone / snow / embers / sparkles / rain / bob...`）。

> 设计上限：本引擎是**平面矢量/贴纸风**的程序化分镜，不做口型动画、不生成写实画面；需要 AI 插画/场景图时用 `comfy_gen.py` 或外部工具产出 RGB 素材（头贴用透明 PNG），再作为 heads/clips 或自定义场景底图使用。

## 验收与红线

1. **出片前先看静帧**：`--stills` 抽每个场景首/中/尾 + 换场点若干帧逐张目检；整片完成后抽 60 帧接触表复核，重点看歌词换行、头贴/道具出画、原片卡片是否漏出字幕水印。
2. **文字白名单**：画面只允许底部歌词 + 用户明确要求的片头/剧情字幕。`title_text/title_subtitle` 是显式片头题卡，**不要**把 AI 标识、角标横幅、歌词/梗词字牌画进 `props` 或字幕以外的文字。`mv_studio` 本身不画任何其它文字。
3. **道具语义**：为谐音梗/词条配道具前先核对真实含义，禁按字面同音误配（如「刷币」不是金币，不配 ingot/coin 喷泉）。`mv_studio` 只是画你指定的道具。
4. **切片画中画**：`clips.crop` 先出裁剪预览图确认去掉烧录字幕、平台水印与黑边；突脸/快缩放元素中心放画面中上部（720p 建议 `y≈290–300`，尺寸 ≤620），避开底部歌词区。
5. **时间轴**：场景不重叠；歌词 `spans` 与音频逐字对齐一致；检查每场 `start/end` 与音频段落（可用 `check_sync.py` 或接触表）。
6. **成片**：`ffprobe` 确认分辨率/帧率/时长/音频流；`ffmpeg -v error -xerror -i final.mp4 -f null -` 全片解码；`ebur128=peak=true` 回读响度/真峰值；确认 `fade_out` 尾部归黑。
7. **单测**：`test_mv_studio.py` 覆盖贴图/背景/特效/字幕/各场景 kind/自定义场景/CLI 静帧与音频封装；改动内核后必跑 `python -m unittest discover -s scripts -p "test_*.py"`。
