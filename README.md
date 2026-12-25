# yinmad-studio

**通用音 MAD / 鬼畜调音 / 人力 VOCALOID 工具箱。**

给一首歌，给一份改词，把「原唱真实怎么唱」拆成逐字的时间、音高与气口，再把新的演唱、原声采样、乐器与滚动字幕重新拼成作品。面向通用曲目的音 MAD 与多人改词翻唱；如果是电棍 / 炫狗 / 山泥若的动物园二创，请配合姊妹仓库 [OTTO-YinMad](https://github.com/masterball-w/OTTO-YinMad)。

---

## 它不是「按字数均分」的调音器

音 MAD 最难的不是把音准拉直，而是**字落在拍点上、咬字还像人**。这套脚本把流程拆成可验证的几步：

- **三条时间轴对齐**：原唱字界、参考旋律 F0、调音源字界分别建立，用真实对齐结果定谱，杜绝「整句均分 / 拆最长字凑数」造成的串字。
- **强制对齐 + 辅音保护**：`fa_slice.py` 基于 FunASR `fa-zh` 做逐字强制对齐，限制边距、保护清辅音左界能量谷、去除起音死静音，并给出 `post` 轻量去嘶声收尾。
- **WORLD 锁音高 + 原唱 F0 跟随**：`pitch_lock_tune.py` 必须配 `--pitch-ref` 跟随真实原唱的转音、滑音与停顿；`--tune-preset crisp / natural` 一键打开整字线性映射、字头咬字激励、全句连续 F0 彩带、谐波饱和压缩与分频去气声，告别「元音核心拉长十倍」的嗫嚅感。
- **自然连唱**：同声部优先整句 TTS 连读（禁逗号分字），用 `clone_voice.py --duration-factor` 控制语速，清洗不做 `loudnorm`（避免把底噪抬起来）。
- **人声当乐器**：`vocal_instrument.py` 支持 `lead / stab / pluck / arp / chord / bass` 多轨编配，从人声采样直接拟合伴奏声部；标准 MIDI 或 `--music` 自动提旋律均可驱动。
- **画面两条路**：已有 MV 用 `lyrics_mv.py` 覆盖原字幕做上下两行错时滚动 + 逐字高亮；没有现成 MV / 要整片从零做时用 **`mv_studio.py`**：一份 `plan.json` 声明时间轴、场景（月夜/舞台/红幕/CRT/标题卡）、26 种程序化矢量道具、角色 RGBA 头贴、原片切片卡片、逐字字幕与抖动/闪白/警灯/淡出，输出 720p/30fps 成片（支持自定义 Python 场景钩子与音频封装，见 [references/mv-studio.md](references/mv-studio.md)）。
- **画面与验收**：`check_melody.py`、`check_sync.py`、`mv_studio.py` 自带静帧/封装 CLI 与四份离线单测负责把「听起来差不多、看着差不多」变成可核对的证据。

---

## 快速开始

环境：支持 `pyworld / numpy / scipy / librosa / soundfile` 的 Python（推荐独立 venv）、`ffmpeg / ffprobe`；强制对齐需 FunASR `fa-zh`，语音克隆需本地 TTS（如 IndexTTS-2.5）。命令从本目录运行。

```bash
# 1) 连续语流逐字对齐与切片
python scripts/fa_slice.py align  --wav line.wav --text "十年白银无人晓" --out fa.json
python scripts/fa_slice.py slice  --wav line.wav --text "十年白银无人晓" --fa-json fa.json --out segs.json
python scripts/fa_slice.py post   --in src.wav --out src_clean.wav

# 2) 逐字锁音高：以真实原唱裁片为 F0 参考
python scripts/pitch_lock_tune.py \
  --src src_clean.wav --text "十年白银无人晓" \
  --segs-json segs.json --notes-json notes.json \
  --pitch-ref ref_line.wav --pitch-ref-offset 0.010 --require-pitch-ref \
  --tune-preset crisp --out tuned.wav

# 3) 用人声采样编伴奏
python scripts/vocal_instrument.py --list-presets
python scripts/vocal_instrument.py --preset <preset> --mode lead --music music.wav --out-dir out

# 4) 从零程序化分镜 MV（无现成 MV 时）
python scripts/mv_studio.py --list-assets
python scripts/mv_studio.py --plan examples/mv_studio_demo_plan.json --stills 0.2,3.1,6.0 --outdir stills
python scripts/mv_studio.py --plan work/plan.json --out work/final.mp4 --audio work/master.wav --audio-filter "apad,volume=-1.0dB"

# 5) 离线单测与验收
python -m unittest discover -s scripts -p "test_*.py"
python scripts/check_melody.py   # 调后干声 vs 真实原唱人声
python scripts/check_sync.py      # 交付音轨分窗同步
```

`SKILL.md` 是给 AI agent 的完整工作流说明；`references/` 收录制作命令、三条时间轴、扒谱锁音高、节奏与交付、画面规范等细节。

---

## 目录

```
SKILL.md                      # agent 工作流入口
agents/openai.yaml            # agent 配置
references/                   # 制作、对齐、调音、节奏交付、画面规范
scripts/
  fa_slice.py                 # fa-zh 强制对齐 + 辅音安全切片 + post
  pitch_lock_tune.py          # WORLD 锁音高与 --tune-preset crisp/natural
  singing.py / legato.py      # 共享调音内核（与 OTTO-YinMad 字节一致）
  vocal_instrument.py         # 人声采样乐器化（lead/stab/pluck/arp/chord/bass）
  mv_studio.py                # 程序化舞台 MV（plan.json -> mp4/stills，道具/头贴/切片卡/逐字歌词/全局特效）
  extract_melody.py / score.py / perform.py / anchors.py
  clone_voice.py / clone_corpus.py / clone_voice_*_worker.py
  lyrics_mv.py / bighead_track.py / sources.py
  check_melody.py / check_sync.py / test_*.py
```

## 制作红线

1. **原曲作唱腔，不作铺底**：以原唱为真实旋律参考并传 `--pitch-ref`，禁止用均分字长 + 平阶梯 MIDI 糊弄，禁止把原曲人声当 ghost layer 低电平垫底。
2. **移调要人声与伴奏同步**；高音副歌超音域时只对那一段降整八度保持合调。
3. **尊重原词与归属**：多人声部由用户明确指定，不自动轮唱；字幕显示文本与合成 TTS 文本分开保存。
4. **未经授权不上传发布**；使用合成声音时在外部简介或交付说明中写清二创/合成属性。

## 作品展示

> 展示位暂留空。

---

仅供音视频二创与调音技术研究；所用原曲、录音与画面的版权归原作者及相关权利人所有。
