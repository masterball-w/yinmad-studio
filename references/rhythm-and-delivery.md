# 人声采样编曲、拍感排查与成片复测

## 1. 先定位偏差发生在哪一层

把原曲人声与伴奏、调好的人声、独立鼓轨、采样乐器、混音 WAV 和最终视频解码音频放在各自可核对的起点。保留原始音轨用于 A/B。先在问题段循环听原唱加原鼓、新人声加原鼓、新人声加新鼓、最后加采样乐器。比较时匹配响度。

> **严禁原唱铺底与旋律打架**：在主唱演唱段，严禁把原曲人声当作低电平“鬼影层/身份层”（ghost layer）混进干声或伴奏底下，尤其严禁未移调原唱与移调克隆主唱异调叠底。重编伴奏（DJ/电音/唢呐等）时，和声进行与主奏乐器必须贴合原曲移调后的调性与旋律，并在主唱发声段让出中高频空间，避免无关套路副旋律持续占满频段与主唱打架。

| 现象 | 先验证 | 修法 |
|---|---|---|
| 只有某字或某个复唱不对 | 单听干声、查替换点、该字声核、前后休止及重复段映射 | 修局部源区间或目标窗口，回查全曲同类位置。 |
| 两轨间总差近似恒定 | 同源波形多窗互相关，确认是轨道原点、切片前垫还是效果延迟 | 明确正负方向，在引入延迟的环节补偿一次，保护前奏与尾音。 |
| 越到后面偏差越大或突然跳变 | 不同段落的起止、实际采样率和 PTS，错把变速片段当完整参考、累加舍入或漏拍 | 分段定位变化点。连续漂移才考虑改速度或拟合拍长，突变先查剪接。 |
| BPM 对却总像抢或拖一拍 | 分别比较底鼓、军鼓、踩镲在小节内的分布，检查弱起和半速/倍速 | 先调整鼓型与小节相位，主唱不随错误鼓型整体移动。 |
| 只有加嘟声后发散 | 查不同采样和移调后的实际起音、重复触发、延迟尾巴，旁路效果比较 | 逐音补偿起音，压低妨碍下一字的回声，保留有意切分与和弦展开。 |

## 2. 拍速、相位与重音

- 以听清楚的段落建立候选拍长 `T = 60 / BPM` 和参考起点 `A`。`A` 可以是拾音点，未必是小节第一拍。用原曲分轨对照多段，不用重混后的自动 beat track 反证自己。
- 可分低频、中频和高频看瞬态上升沿。按每拍的 2 或 4 个细分叠加多小节，比较各位置的短窗能量、重复鼓声模板和实际听感。高频瞬态也可能是踩镲或齿音，不能仅凭高频命中数宣称识别了多少次军鼓。
- 对可信近邻计算 `残差 = 实测时刻 − (A + i×T)`，保留有效点数、窗口、离群点和单位。残差以秒计，若稳速段拟合为 `b + k×i`，则更新 `A+b` 和 `T+k`。只取网格附近样本的拟合无法排除整拍移位，还需独立检查重音和跨段位置。自由速度用分段拍表。
- 用 `round((A + beat×T)×sr)` 定位事件。先在全局表检查同声部、同音高、同一起点或片段衔接处的重复音。和声叠层和装饰音要看编曲用途。小节切换、过门、间奏回唱和最后一拍分别回放。画面缩放和闪白若随拍触发，使用同一份最终拍表。

## 3. “嘟嘟嘟”做伪唢呐

1. 记录可用人声出处和秒数。各取几种干净的“嘟”起音与稳定长元音，保留一段自然连吹做可选引子，排除邻接说话声。短音保留原始瞬态，长音按可信基频累计相位，在稳定元音中取整数周期并交叉淡化循环。检查循环接缝、尾滑和八度跳变。
2. 主奏可加轻微上滑、颤音、饱和和中高频谐波。低音和和弦减少高频与装饰，按声部留出主唱空间。替换乐器时依照原曲和声及旋律移到与目标人声一致的调性，鼓与噪声打击乐单列。先听纯伴奏，再叠人声。
3. 在每个实际变调、包络处理后的独奏音符上估起音。可考察前 80 ms，以 4 ms 滑动 RMS 首次达到本段第 95 百分位的 48% 的窗中心作起点。参数只用于近似短促起音。静音、渐强铺底、前置噪声或慢起音需另判，不以阈值硬拉齐。
4. `播放采样点 = round((目标拍时刻 + 有意偏移 − 起音耗时) × sr)`。负起点用共用预卷再统一裁切，避免负索引回绕。只量化明确应落网格的音。独奏音符补偿后的计算残差只代表排程精度，用独立打印的声部或实际混音重新听检。不要把同一个检测器算出的近零残差当成人声与鼓点的听感误差。

### 3.1 通用多声部人声乐器化引擎（`scripts/vocal_instrument.py`）

借鉴头部 YTPMV 多层编曲结构（将不同角色的标志性短采样分工为主奏、重拍击打、十六分音符琶音、和弦铺底与贝斯，而非单条 mono 旋律线），`scripts/vocal_instrument.py` 支持任意干声素材一键乐器化：

- **5 种演奏模式（`--mode`）**：
  - `lead`：声门相位循环波表主奏（自动 `harvest + stonemask` 建周期 LUT、起音 scoop、连音弯音、延迟颤音与存在感饱和）；
  - `stab` / `pluck`：保留清辅音瞬态字头（1× 原速），仅对浊音主体定音并做 **P-Center 起音前置补偿**，确保重音核踩死节拍；
  - `arp`：短促门限重触发 + 左右声道交替 Ping-Pong 声像（支持 `--subdiv-s` 或 `subdiv_beats` 细分）；
  - `chord`：三声部微失谐（`±7 cents`）立体声和弦铺底（默认 `[0, 3, 7]`，可在 JSON 指定 `chord_intervals`）；
  - `bass`：降八度（A1–G3）、低通 `60–750 Hz` 单声道居中低音贝斯。
- **3 种编曲驱动**：
  - `--music <backing.wav>`：自动 `ffmpeg rubberband` 移调 + `hpss/pYIN` 扒主旋律 + 音阶量化 + 领奏段频段挖槽与人声段 `-12 dB` 自动避让；
  - `--arrangement <score.json>`：多轨 JSON 总谱（支持 `bpm + beat` 或秒数，每轨独立 `sample/preset`、`mode`、`pan`、`reverb`、`gain_db` 与四拍侧链泵感 `sidechain_bpm`）；
  - `--midi <file.mid>`：零依赖内置标准 MIDI（SMF Type 0/1）解析器。

```bash
# 直接指定任意人物干声乐器化
python scripts/vocal_instrument.py --sample voice.wav --start 0.50 --end 1.05 --mode pluck --music backing.wav --transpose -3 --out-dir work/inst
# 多轨 JSON 编曲
python scripts/vocal_instrument.py --arrangement score.json --out-dir work/ytpmv
```

## 4. 混音、画面封装与检查

`scripts/otto_mad.py mix` 以 `--vocal` 长度为准。先将干声放到含头尾留白的完整时间轴。`--bgm` 选保留的配乐或新伴奏。`--bed` 可重复传入环境音效，缺文件可能被跳过，核实输入与输出。检查残留原唱、原对白和插话重叠。试听辅音、底鼓、唢呐同响的片段，按需减闪避、减重叠或给人声留频段。以下数值只用于起调：

```bash
python scripts/check_melody.py --tuned vocal_full.wav --tuned-offset 7.5 --ref ref_vocals.wav --duration 22.5 --expected-transpose -7 --lines-json lines.json --strict --out melody_check.json
python scripts/otto_mad.py mix --vocal vocal_full.wav --bgm band.wav --vocal-vs-music-db 2.7 --vocal-reverb 0.10 --reverb-ms 620 --duck-db 4 --bgm-carve-db 3.5 --glue --drive 1.2 --lufs -10 --out mix.wav
ffmpeg -v error -i clean.mp4 -i mix.wav -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -b:a 256k -movflags +faststart delivery.mp4
ffprobe -v error -show_entries stream=codec_name,width,height,avg_frame_rate,nb_frames,start_time,duration,sample_rate,channels -of json delivery.mp4
ffmpeg -hide_banner -xerror -i delivery.mp4 -af ebur128=peak=true:framelog=verbose -f null -
python scripts/check_sync.py --delivery delivery.mp4 --ref mix.wav --ref vocal_full.wav --ref band.wav --out sync.json
```

- 先核对源视频时长、起始 PTS、帧率与导出音轨长度。不要用 `-shortest` 或强截时长掩盖缺尾。ffprobe 的帧数字段可能缺失，需要时用 `-count_frames`。复测编码后的响度、真峰值和有无削波，必要时给有损编码再留余量。
- **背景原声铺垫（Overlay / Adlib）选材与避让规范**：优先选无 BGM 干声素材（`p5 < −60 dB`）或干净口播；避免把带鼓点/强伴奏的片段直接叠在主混音上（必须用时先跑 `rea-video stems` 分离）。落点尽量放在气口或宽裕长音段，**主动避开或提前截断于弱/短尾字之前**；通常施以 `HPF 120–150 Hz`（可辅以温和低通与短混响），相对主唱干声取 `0.40–0.45×` 左右以免掩蔽主唱咬字。
- **分段增量重渲与合并防坑**：只重渲部分视频分段前，务必先用 `ffprobe` 实测既有各分段 MP4 的精确时长与切点（切勿想当然假定均分）。合并脚本应**始终强制覆写新输出文件**（如 `full_video_rN.mp4`），严禁使用 `if not exists(full_video.mp4)` 跳过重拼而误封旧画面。
- `check_sync.py` 需要 ffmpeg、numpy 和 scipy。支持多个已经同原点、全长的相同素材参考，可追加独立鼓轨。默认 44.1 kHz 单声道，每 5 s 取 3 s，在 ±100 ms 做归一化波形互相关。`--max-ms` 是搜索范围，`--min-corr` 是筛选值。正延迟表示交付音轨比参考晚。
- 看每窗的时间、相关和延迟。`silent / weak / edge / ambiguous` 不计入统计，保留原因。有效窗为零时脚本写报告后返回非零。少量有效窗、重复音、极性相反、降混抵消或大幅加工时改用其他参照。脚本成功仅表示存在可用窗口。它比较解码后的波形，不能验证容器音画 PTS、歌词唱对、鼓点编对或两种不同演唱的拍差。另看头中尾、镜头动作与字幕。
- 本机《急啥子嘛》终版示例在约 129 BPM 的候选网格上校准了数毫秒的起点并复核鼓型。以和弦拾音为原点，主要底鼓和军鼓分别落在其后 1 拍和 3 拍。另修正了嘟声起音及尾奏重复音。以上相位、转调和量化方式不能直接套用到其他歌曲。
