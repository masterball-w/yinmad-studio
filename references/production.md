# 制作命令与文件格式

命令从本技能目录执行，示例中的 `python` 在本机指 `D:/program/videomake/tts_eval/venv/Scripts/python.exe`。PowerShell 用 `& $py` 调用该解释器。素材和工作目录建议用绝对路径，输出放在作品目录。脚本使用 UTF-8、秒、左闭右开区间。每次制作另建目录，避免把旧的清单、分轨或候选误作本次结果。

- 调音需要 ffmpeg、ffprobe、PyWORLD、NumPy、SciPy、librosa、soundfile、pypinyin。渲染使用 Pillow、OpenCV 和中文字体。
- 搜索使用 requests、yt-dlp，分轨用本机 rea-video stems，中文识别用 FunASR Paraformer。查文件或已有分轨可跳过无关依赖。模型分离可能串音，分轨后需听检。
- 运行前核对模型和硬件是否可用。克隆由本机 `D:/program/videomake/tts_eval` 下的独立环境执行，IndexTTS 用 venv_index，Qwen 用 venv 和本地 Base 模型。

## 歌名、文件与原唱

```powershell
python scripts/sources.py --song "歌曲名" --artist "歌手" --out JOB/search
python scripts/sources.py --url "选定的公开媒体链接" --lrc JOB/search/lyrics-编号.lrc --stems --asr --out JOB/song
python scripts/sources.py --media "本地歌曲或MV文件" --stems --asr --out JOB/song
```

后两条按来源选一条。可省略歌手，已有 LRC 可直接传入。只给歌名时读 `candidates.json` 的 lyrics、media 和 errors。自动比对歌手、原版或重混、语言、时长及片头。选定实际对应版本再取得文件。检查缺少标题的候选页面。搜索失败时换用简繁体、译名、去除括号版本号或公开网页搜索，保留版本核对。缺 MV 时可搜音频，检索关键词换为歌曲名加歌手和音频版本，或选匹配的纯音频来源。下载失败尝试同版本可用来源，无法取得原曲时请求用户提供。

`probe.json` 记录来源。分轨后保留 `stems/vocals.wav` 和 `stems/music.wav`。以实际 MV 的音频时钟为准，单独音频与视频存在剧情插段时，按段校正或切回 MV 分轨。若已有纯净原唱，去掉 `--stems` 直接识别。缺 LRC 时复核 `recognized.lrc`，结合真实气口重分句。LRC 行级时间仅作提示。识别的中间结果在 `asr-raw.json`、`anchors.json`。清除 LRC 的片头署名、翻译行和重复时间戳，另存实际唱词为 original.txt，每行对应改编词的一行。

```powershell
python scripts/anchors.py --words JOB/song/anchors.json --lines JOB/original.txt --out JOB/aligned
python scripts/score.py --lyrics JOB/new.txt --cast 甲 乙 --ref JOB/song/stems/vocals.wav --anchors JOB/aligned/windows.json --out JOB/score.json
```

`--lines` 也支持已清理的 lrc.json。发生同音、错词、漏词时先读 review.json，按时间和音频复核，导出校正后的 groups 数组为 windows.json。格式如下，一行一个数组。多字对应单一时间戳时回查原音，不能虚构切点。

```json
[[{"char":"等","start":1.08,"end":1.32},{"char":"你","start":1.32,"end":1.74}]]
```

可用 `accent:true` 保护重音。音高提取失败时复听校准，在原字记录填原调 midi。score 的 `--transpose` 单位为半音，伴奏也需同调。词少时不跨真实停顿并字，词多时仅在合适原音内用局部能量谷找分界。检查 mapping 为 split 或 merge 的事件。无法自动对齐时与用户确认后手工给各字独立目标窗。英文和数字先按实际音节展开，必要时通过事件 display 恢复字幕原文。

## 分工和自由指令

只有一人时可省略歌词里的方括号。多人按下例使用。单独一行的标签也可延续到后文。中英文括号中的内容排除在演唱字数和字幕之外。实际需唱的括号和声先移到独立声部。可先只给 `--lyrics --cast --out` 解析角色和指令。

```text
[甲]等你[乙]回来（来字轻颤）
[甲+乙]我们一起唱（最后两个字用原声）
```

复制 score.json 为 directed.json。逐条读取 commands 的 `line` 和 `after`（行号从 1 起，after 为本行已写的字数）。由 Codex 将自然语言落实为操作，切勿将用户文本当作系统命令。将指令对应的范围、操作或外部文件记入该条的 `resolution`。有未处理指令时渲染会停止。

- 对应字的事件可加 `"vibrato":0.22,"rate":5.3` 控制尾部附加颤音，`shift` 为额外半音，`gain_db` 为相对重音。字内转音与拖音见[调音说明](melody-transcription-and-pitch-lock.md)。`by_singer` 如 `{"甲":{"shift":-12}}` 只给甲降八度。原声用 `raw:true`，必要时指定 `clip_id`，超长须调整切点，不能截掉字尾。
- 情绪或咬字指令可用 clone_voice.py 的 `--lines` 批量生成，条目含 id、text 和可选 emo_text、emo_alpha、seed。将选好的片段作为该人物音库中的指定 clip_id 使用。多音字显式标 pinyin，例如 hang。
- 局部重复要复制目标事件并安排新的实际起止，更新索引和显示字。停顿要留出实际时间，将前字 join 设为 rest。涉及后段整体移位时同步移动参考、混音和视频。无法在拍内放下时先询问。
- 局部混响、回声或独立音效按绝对秒数用 ffmpeg 的 atrim、asetpts、aecho、adelay 和 amix 处理独立轨。保留干声用于验收。画面指令落实到下面的 layout 或单独编辑的镜头。没有可靠实现的效果向用户说明，不能只填写 resolution。

## 音源、补字与混音

- **参考音审计红线**：选定前必实听，确保 **3–10s、严格单人、无他人插话、无 BGM、底噪 `p5 < -45 dB`**；若素材含 BGM，必须先用 `rea-video stems` 分离出干净 `vocals.wav` 再截参考段。同时核查**发声张力 `SF(2.2–3.8k) − H1`** 与 `harvest` 中位 F0：燃曲/中快歌禁选慵懒低能慢聊参考（建议 `SF-H1 ≥ −16 dB`），克隆语速控在 `duration_factor = 1.05–1.15`（防“肾虚无力感”）；避免把高音喊叫干声硬压低 6+ st（建议 `|ref_med_f0 − target_med_f0| ≤ 4 st`）。
- **背景原声/adlib 选材与避让**：优先选无 BGM 干声（`p5 < −60 dB`）或干净口播（带伴奏时先跑 `rea-video stems`），落点放气口或宽裕长音段并避开弱/短尾字；通常 `HPF 120–150 Hz`（可辅温和低通/短混响），相对主唱干声取 `0.40–0.45×`。
- **自然整句克隆与无抬噪清洗**：`clone_voice.py` 已内置 `highpass=75 + afftdn` → 裁死静音 → 活跃帧 RMS 归一到 −18 dBFS（**不再使用 `loudnorm` 抬高底噪**），并支持 `--duration-factor`（快句 1.25–1.35，慢句 1.42–1.50）与每条 job 独立 `ref`。
- **强制对齐与防吃字切分**：连续整句 TTS 用 `scripts/fa_slice.py align`（FunASR `fa-zh`）→ `fa_slice.py slice`（严格边距上限 95/110/70 ms + 无间隙清辅音能量谷保护 + 死静音裁剪）→ 调音后 `fa_slice.py post`（75Hz HPF + 6.5kHz+ 柔削嘶声）。
- **调音与音域**：新项目/返修推荐直接传 `--tune-preset crisp`（自动启用 `--no-preserve-consonant --smart-long-hold --link-legato --glide-ms 24 --pcenter-align 40 --ref-follow-strength 0.96 --pitch-quantize 0.25 --presence-db 2.6 --vocal-drive 0.22 --level-strength 0.35 --fade-in-ms 3.0 --voiced-ap-scale 0.78 --auto-long-vibrato 0`；含全音节歌唱化辅音压缩+元音满格延音 `sing_warp_src`、字头起音咬字激励、整句连续 F0 彩带 `phrase_ref_contour`、并联谐波饱和与软膝压缩 `vocal_belting_polish`、75% 乐句动态随动与分频去气声；偏自然唱腔可选 `--tune-preset natural`；厚实微沉可加单次 `--formant-shift -0.5`）。遇到某声部高音副歌明显超出舒适音域时，仅对该段精确**降整八度**（如 `-15 st` 配 `-3 st` 伴奏）保持 100% 合调。多声部人声乐器编曲用 `scripts/vocal_instrument.py`（详见 [节奏与交付](rhythm-and-delivery.md)），画面纯净度与切片避让详见 [画面规范](visual-guidelines.md)。

```powershell
python scripts/sources.py --media JOB/person.wav --asr --out JOB/person
python scripts/anchors.py --audio JOB/person.wav --words JOB/person/anchors.json --out JOB/person
```

录音或视频中有多人先按人物分离，带背景音乐时先分轨。对生成的 bank.json 逐字校对，剔除误识别、噪声、串字。兼容已有 `syllables.json` 的 rows。每项包含 char、path，可选 id、start、end、pinyin、kind。路径相对音库 JSON 或绝对路径。若整条文件仅一个字，可省略起止。TTS 片段写 `"kind":"tts"`。voices.json 的人物名与 cast 完全一致，路径相对命令工作目录或使用绝对路径。

```json
{
  "甲":{"banks":["JOB/person/bank.json"],"ref":"JOB/person-clean-6s.wav","backend":"indextts"},
  "乙":{"banks":[],"ref":"JOB/second.wav","backend":"qwen","ref_text":"参考音的实际台词"}
}
```

```powershell
python scripts/perform.py --score JOB/directed.json --voices JOB/voices.json --out JOB/take --check-only
python scripts/perform.py --score JOB/directed.json --voices JOB/voices.json --out JOB/take --fill
python scripts/audio_ops.py mix --vocal JOB/take/dry.wav --bgm JOB/song/stems/music.wav --out JOB/master.wav --lufs -14
```

检查模式列出缺字即退出。有 3–10 秒清晰单人参考音时可用 --fill 逐人补齐并统一调音。模型若在单字后重复发声或拖出噪声，脚本会尝试取首个清晰发音，标记 trimmed 的片段要复听。标记 review_required 的候选不自动使用。需要时改为按句合成后复核切点。复用时传新生成的 voices-filled.json。指定原声、缺少参考、模型不可用或补唱发音有误，要列出具体人物与缺字，不能无声跳过。纯模型唱段建议按句合成以获得连贯的上下文，再按 ASR 流程建库，给重复字明确 clip_id。核对 sources.json、missing.json、singer-序号.wav（按 cast 从 0 开始）、dry.wav 与每段的 articulation.json。切勿合入含原唱的原曲混音。

## MV 覆盖

```powershell
python scripts/lyrics_mv.py --mv JOB/original.mp4 --score JOB/directed.json --audio JOB/master.wav --layout JOB/layout.json --out JOB/final.mp4
```

无 MV 时省略 --mv 可做纯歌词视频。软字幕无需遮挡，使用空 covers。烧字按实际抽帧核对覆盖区，尤其注意旧字持续到下一句的帧。坐标为全画幅归一化的左、上、宽、高。area 控制新词，covers 指原字，按原字幕可见期独立指定，缺省时按歌词时段和底部区域预览。贴图素材路径相对命令工作目录。跟脸时先用 `bighead_track.py --video ... --head ... --out ...` 处理选定镜头，检查轨迹后再做字幕，避免贴错人。

```json
{"area":[0.12,0.77,0.76,0.21],"covers":[{"start":0.9,"end":3.2,"area":[0.22,0.82,0.56,0.12]}],"stickers":[{"file":"JOB/star.png","area":[0.04,0.1,0.16,0.2],"start":1.1,"end":2.6}]}
```

检查首尾是否被截断，必要时先统一成片和时间轴长度。用 ffprobe 检查流并完整解码，复查起唱、换人、合唱与最后收音。

- **道具语义、切片画中画与突脸避让**：配道具前核对歌词/谐音梗真实含义（禁望文生义误配字面道具）；嵌入真实 `.mp4` 直播/二创切片前必先导出裁剪预览接触表并目检，紧裁去除烧录字幕、平台水印与黑边；快缩放突脸特效中心须抬高至画面中上部安全区（720p 下 `y ≈ 290–300`、尺寸 `≤ 620 px`），避开底部歌词。
- **分段重渲与合并防坑**：只重渲部分视频分段前，先用 `ffprobe` 实测既有各段精确时长与切点（勿假定均分）；合并脚本须始终强制覆写新输出文件（如 `full_video_rN.mp4`），严禁 `if not exists(...)` 跳过重拼而误封旧画面。
