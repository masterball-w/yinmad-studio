---
name: yinmad
description: 制作或返修通用音 MAD、鬼畜调音、人力 VOCALOID 和单人或多人改词翻唱。接收歌名、歌曲或 MV 与改编歌词，查找 LRC 和 MV，按原唱逐字定谱，混合原声与合成音源，执行括号中的局部指令，替换滚动歌词和贴图。电棍专属梗库创作优先使用 otto-yinmad。
---

# 通用音 MAD

以原唱的实际表演为准。保留人物有辨识度的咬字，连接唱腔，保留真实气口、重音与一字多音。用户交付的歌词原文和上一版作品单独保留，在新的工作目录制作。

## 问清缺项

先核对聊天、附件和项目。已知项直接采用，首次缺少以下内容时，一次列出缺项让用户选择或填空。素材检索等独立步骤可同时做。只返修局部时沿用已确定的设置。

- 原曲可填歌名和可选歌手、版本，或给本地歌曲、MV。收取改编歌词，明确整曲或选段。
- 演唱可选单人或多人，填写人物和音源库、录音、视频或模型参考。多人完全手动指定。支持 `[甲]`、`[甲+乙]`、`[合唱]` 和句内切换，标签延续到下一个标签。合唱指全体。未指定归属的内容列出来让用户补，不能自动轮唱。
- 局部处理可选无、已用括号写明、补充要求。中文或英文括号内接受自然语言，例如 `[甲]等你[乙]回来（来字收尾加轻颤）`。若可能是和声歌词、作用范围不明或影响其他句的节拍，先询问。只将确认的演唱文字送入合成和字幕。
- 有 MV 或要找 MV 时询问贴图，可选不贴、定时贴图、跟脸，补充素材、人物、位置和出现范围。纯音频任务跳过画面问题。默认用原字幕区域的上下两行交替滚动、当前字高亮覆盖原字。

## 执行

按 [制作命令与文件格式](references/production.md) 运行。脚本负责可验证的信号处理，Codex 负责版本判别、自然语言指令、校对和修复。如某个依赖不可用，保留完成的成果和待补项目。

1. **确定参考。** 歌名调用 `sources.py --song` 自动查 LRC 与 MV，按原唱、版本、歌词、时长、首尾和复唱位置核对。明确命中时继续，有不同可行版本时给候选让用户选。工具检索不全时用可用的网页搜索补查公开来源。只使用可获取的媒体，记录出处。文件优先使用本地版本，不用同名其他录音替换。无 MV 则继续制作音频，可选纯歌词视频。无可用原曲时请求文件。
2. **对齐。** 分离伴奏和人声。缺 LRC 时从原唱识别生成时间轴。有 LRC 也要核查实际字界和 MV 剧情造成的偏移。读 [三条时间轴](references/reference-and-syllable-alignment.md)，用 `anchors.py` 比对原唱与识别结果。漏识别先复核，不按全句均分或拆最长字凑数。
3. **定谱与分工。** 用 `score.py` 解析用户歌词，在已核实的原字窗口内局部拆分或合并。多音不等于多字。检查改动的重音、转音和换气。差距过大或会破坏节拍时指出原句、新句和具体位置，请用户调整。尊重原文。解析每条括号指令，落实到音符、音源、局部效果或画面事件，并记录执行结果。
4. **选音与调音。** 用 `perform.py` 按人物独立选择原字原声、同音原声，再以同人物模型补唱。指定原声处禁用合成替代。多音字核对读音。缺字不得跳过或换人。按 [调音说明](references/melody-transcription-and-pitch-lock.md) 使用真实人声参考和共用 WORLD 调音器。保留每位演唱者的干声与音源清单。
5. **混音与画面。** 只混入用户指定声部与干净伴奏，不把原唱叠回。移调同时处理伴奏。按用户要求添加局部音效、贴图；已有 MV 可用 `lyrics_mv.py` 覆盖原字幕；需要整片 coding-video 级画面（分镜/动效/风格引擎/生成素材/包装）时，先跑 `python scripts/coding_video.py doctor`，按 [coding-video 引擎集成](references/coding-video-engines.md) 路由到 `D:\program\videomake` 的 video-studio 九阶段与各引擎（Remotion / OpenFilm / lemo-opuscar / huashu / video-shotcraft / cinematic / Manim / motion-prompt / ComfyUI 等），本技能只负责音MAD 声音与字幕时间轴。复查换行、字尾、转场、原歌词残留、画面遮挡及音画时差。
6. **交付。** 用 `check_melody.py` 将调后干声与真实原唱对比。抽听快句、拖音、转音、补字与换人段，检查静音、峰值和全片解码。交付音频或 MV 与需要的分轨、逐字谱和问题清单。说明使用了哪些合成声音，不代为发布。

## coding-video 引擎集成

整片画面制作不在本仓库里重造：`D:\program\videomake` 是配套的 coding-video 集合（`skills/video-studio` 九阶段总控 + lemo-opuscar / huashu-art-motion / video-shotcraft / cinematic / Manim / OpenFilm / motion-prompt / anatomy / ComfyUI 等引擎与本地模型）。先跑 `python scripts/coding_video.py doctor` 看本机可用性与引擎路由，再读 [coding-video 引擎集成](references/coding-video-engines.md) 的路由矩阵与交接契约（音MAD 产物 = `mix/final_mix.wav` + 逐字时间轴 → video-studio Flow D / stage-6）。音MAD 的调音、人声与字幕时间轴仍用本技能脚本；**不要把引擎源码拷进本仓库**。

## 连唱听检

- 同一声部优先保留自然整句连读素材（禁用逗号分字；通过 `clone_voice.py --duration-factor` 控制语速，清洗禁 `loudnorm` 防抬底噪，参考音必查单人无 BGM 并先用 `rea-video stems` 分离）。连续语流优先用 `scripts/fa_slice.py align/slice/post` 做 `fa-zh` 强制对齐、防吃字限边距切分、清辅音左界能量谷保护与去起音死静音。
- 调音推荐一键预设 **`--tune-preset crisp`**（自动开启 `--no-preserve-consonant --smart-long-hold --link-legato --glide-ms 24 --pcenter-align 40 --ref-follow-strength 0.96 --pitch-quantize 0.25 --presence-db 2.6 --vocal-drive 0.22 --level-strength 0.35 --fade-in-ms 3.0 --voiced-ap-scale 0.78 --auto-long-vibrato 0`；含全音节歌唱化辅音压缩+元音延音、字头咬字激励、整句连续 F0 彩带、并联谐波饱和压缩、75% 乐句动态随动与分频去气声；偏自然唱腔用 `--tune-preset natural`）。参考音必查**发声张力（禁选慵懒慢聊源，燃曲建议 `SF-H1 ≥ −16 dB` 且克隆 `duration_factor = 1.05–1.15`）**与音域匹配（建议 `|Δf0| ≤ 4 st`）。`smart_hold_src` 现已强制连续浊音帧定位 `v0`（防爆破音把清送气拉长 3×），P-Center 预起音让全辅音元音核踩死拍点，半音软吸附抑制分离飘音抖动。多声部人声乐器化（`lead/stab/pluck/arp/chord/bass`）用 `scripts/vocal_instrument.py`（详见 [节奏与交付](references/rhythm-and-delivery.md)）；画面红线、道具语义、切片紧裁与突脸避让详见 [画面规范](references/visual-guidelines.md)。参考音必查**音域与发声态匹配**（自然胸声口播，建议 `|Δf0| ≤ 4 st`），**低音区超长拖音**（`dur ≥ 1.5s`）建议切 `--sustain-mode linear --voiced-ap-scale 0.60 --melisma-formant-follow 0.0`；**短尾字吃字**紧裁 `peak − 14 dB` 后的衰减尾并用临时补静音参考副本避免越界，谐音/易吞字用明确同音字重克隆。
- 移调须人声伴奏同移（`rubberband`）；高音副歌超音域时仅对该段降整八度保持 100% 合调。对照原唱复核谱面空隙，真实停顿在前字指定 `join:"rest"`。背景原声铺垫优选无 BGM 干声并避开弱尾字；嵌入直播切片前出裁剪预览图去字幕/水印，道具核查真实语义，突脸特效避开底部歌词，分段重渲先 `ffprobe` 核实切点并强制覆写合并视频。筛选候选坚持**先看 raw TTS 清晰度，再看 `ref_follow`/`harvest` 并分段导出短 MP3 实听**（高音长音下 ASR 有固有衰减）。
