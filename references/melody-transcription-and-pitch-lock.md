# 扒谱、编写逐字计划与 WORLD 锁音高

先按 [参考源与逐字对齐](reference-and-syllable-alignment.md) 核实唱段和源文件。命令从技能根目录执行。相对路径仅示意，示例文件需换为本项目的数据。使用可导入 pyworld、librosa、numpy、scipy、soundfile、pypinyin 的 Python，ffmpeg 在 PATH 中。若系统 Python 无法导入 pyworld，`pitch_lock_tune.py` 会尝试 `OTTO_PYWORLD_PY` 和本机预设解释器。优先直接调用已验证的环境。

## 1. 提取参考线索

用现成人声分轨，或用 `rea-video stems` 分离原曲后检查实际输出和串音。`lines.json` 推荐逐句提供参考录音里的原词和秒数，例如：

```json
[{"text":"慌啥子嘛慢慢来","start":17.709,"end":20.980}]
```

```bash
python scripts/extract_melody.py --vocals vocals.wav --lines-json lines.json --strict-windows --out melody_gestures.json
```

`--strict-windows` 用于已分好句的单声部，要求每行有可识别 token、显式起止、顺序不重叠、时长至少 80 ms 且在参考内。80 ms 来自提取器的句窗限制，不规定字长。仅部分行有时间而不传此开关时，整表将改用自动检测。检查输出 `phrases[]` 的数量与索引 `i`，在外部保留行 ID。缺少显式时间时可能只匹配到较少的句子，极短句也可能跳过。`syllables[]` 是按输入 token 推出的候选区间，`notes[]` 是音高平台，`gesture` 和 `contour.midi` 辅助定位滑入、下降、回弹及漏检。`pauses[]` 是能量候选，`gap_before/after` 来自句窗之间的差，不证明实际静音。不要直接将这些字段当作校对后的音符计划。`voiced=false` 时即使有 `midi_median` 也可能是回退估值。修正边界后，在新窗口内重取 F0。

## 2. 准备锁音输入

`--src` 是实际送入的单句干声。`--text` 是这次演唱的新词。`audio_ops.tokens_of` 逐个匹配基本汉字、连续英文字母数字串，跳过标点。外语、多音节数字与特殊符号先整理读音串，另存与显示文本的映射。汉字有重复时也逐个计数。

`--segs-json` 是相对 `--src` 文件开头的秒数，允许跳过噪声和空白，严格非重叠。下面用“慢慢”说明两份输入格式，示例时间仅供演示。

```json
[[0.08,0.42],[0.49,0.84]]
```

`--notes-json` 是目标音节数组。精调模式逐项要求 `char` 与 token 相同，`midi` 为目标 MIDI 音高（可带小数），`dur` 为正秒数，`gap` 为非负秒数。`ref_limit_st` 是可选的逐音节跟随范围。

```json
[
  {"char":"慢","midi":58.9,"dur":0.44,"gap":0.0},
  {"char":"慢","midi":56.8,"dur":0.44,"gap":0.0,"ref_limit_st":3.2}
]
```

```bash
python scripts/pitch_lock_tune.py --src source.wav --text "慢慢" --segs-json segs.json --notes-json notes.json --pitch-ref ref_clip.wav --pitch-ref-offset 0.010 --pitch-transpose -4 --require-pitch-ref --lead 0 --tail 0 --glide-ms 12 --out tuned.wav
```

先将命令末尾的 `--out tuned.wav` 换成 `--check-only`，无需合成即可查区间和音符结构、跟随范围参数、参考覆盖（若给了参考）与计划时长。实际调音也进行相同检查。只要任务要求跟随原曲或指定参考旋律（含《说的道理》这类倒放曲调），**必须传入 `--pitch-ref` 并建议加 `--require-pitch-ref`**。通过只代表结构和时间范围合理，参考内容、声核、音高和口齿仍需复核。

- **倒放/变速类参考曲调做法**：先将原曲实际演唱音频按目标 BPM 与小节数做时间规整得到参考人声 WAV，直接从该参考人声测真实音节边界、停顿与 F0 轮廓，并把它作为 `--pitch-ref`。**严禁手工反转整数 MIDI、再用公式均分字长（如 `D/(n+0.55)`）且省略 `--pitch-ref`**；也严禁把原曲人声当低电平背景铺底来掩盖唱腔不像。

- 提供源区间时跳过 `compress_pauses` 和自动切字，坐标仍属源文件。脚本先检查字序、数量、数值、越界和重叠。另做声核检查。省略 `--segs-json` 会进入兼容草稿路径，压缩源停顿再近似切字，打印警告。
- `midi` 可取参考窗口有声帧的 MIDI 中位数加移调量，含多个平台时对照主音和实际走向。`--pitch-transpose` 只加到参考曲线上，**不会修改 notes 里的 midi**。示例降四半音需要同时给出已经降调的目标 midi 和 `--pitch-transpose -4`。伴奏按相同调性处理。无参考时该参数不负责移调。
- 参考文件中的查询时刻等于输出局部时刻加 `--pitch-ref-offset`。若参考文件内首字起点为 `r`，输出首字在 `lead`，则 `offset = r − lead`。示例切片首字前垫 10 ms，输出无前垫，故传 0.010。若首字在全曲 19.580 s，直接用全长参考且输出有 0.060 s 前垫，则传 19.520，混回时把输出文件开头也放到 19.520 s。前垫不能重复计入。
- 输出时长为 `lead + Σ(dur + gap) + tail`，末字 gap 也计入。已在组间按绝对起点排好的休止不要再推迟下一组。脚本兼容默认前后垫 0.06/0.12 s，拼整曲时显式传参。默认吸收不超过 8 ms 的小缝。8–230 ms 的谱面空隙，只有参考人声的基频和能量都连续、前字没有手工时值或曲线限制时，才自动延长前字。前字写 `join:"rest"` 强制保留停顿，`join:"link"` 允许直接吸收至多 45 ms，超过 45 ms 仍需参考连续。延长不推迟下一字。短语边缘默认淡入/淡出 8/14 ms。

## 3. 咬字、长音与一字多音

同一声部按整句合成。连续的响音在字界两侧短窗内平滑音色、非周期成分和音高。清辅音保留原素材的无声带振动部分，有明确的拍前能量低谷时，擦音可提前最多 69 ms 起音，保持整句长度。真实停顿不跨接。`--glide-ms` 控制有声接缝的音高平滑范围，默认 12 ms，0 关闭接缝音高平滑。

- 脚本用能量、声带振动和频谱定位主元音，略过源切片边缘过长的低能空白。`keep_padding:true` 禁用裁边。鼻音收口参考原唱低频变化，使用本声部相邻的鼻音音色。力度跟随参考的强弱变化，不混入原唱波形。缺 pypinyin 时只做通用估计。
- 传 `--report articulation.json` 查看源区间 source、发声帧 voiced、参考覆盖 ref_used、音高跨度 midi_range、字间混合 blended 和时长分配。bridged_ms 记录被接通的谱面空隙，attack_ms 和 nasal_ms 分别记录保留的清辅音和鼻音处理量。timing 的 nucleus 表示依据元音能量定位，reference-candidate 表示参考有收尾变化，source 表示按源字估计，manual 表示手工指定保持区间，linear 表示证据不足或已关闭保护。检查短字、过度拉伸和相邻字的起音。
- `body` 是源主元音在原切片内的起止比例，显式给出后不裁边。`hold` 是主元音在输出字长中的起止比例。例中把源字 15%–70% 的部分放到目标 8%–90%，剩下 10% 收尾。如原唱在拖鼻尾，可把 0.90 前移到实际收尾起点。两者均为 0 到 1 的有序数对。
- 默认跟随原唱连续曲线。对齐正确且确需人工校正时，同一个字使用一条 `curve`，按字内进度 0 到 1 记录最终 MIDI，任意数量的音高节点线性相连。它优先于该字的参考跟随，不重复叠加整体移调。不要为多个音重复起辅音。`shift` 额外移调，`gain_db` 为相对力度，`vibrato` 为附加尾颤半音振幅，`rate` 为频率 Hz。已有真实颤音时不重复加。

```json
[{"char":"光","midi":60,"dur":0.86,"gap":0.03,"join":"rest","body":[0.15,0.70],"hold":[0.08,0.90],"curve":[[0,60],[0.25,60],[0.40,65],[0.64,65],[0.77,62],[1,62]]}]
```

### 3.1 自然整句模式、单字拉长（归韵/Ping-Pong）与单字转音优化

针对自然整句克隆 TTS（配合 `fa_slice.py` 切字），推荐使用 `--no-preserve-consonant` 避免旧 `landmarks()` 把短元音核拉长 10+ 倍导致「嗫嚅糊字」，同时开启以下优化参数：

```bash
python scripts/pitch_lock_tune.py \
  --src clean.wav --text "第一句长音" --segs-json segs.json --notes-json notes.json \
  --pitch-ref ref_clip.wav --pitch-ref-offset 0.010 --pitch-transpose -3 --require-pitch-ref \
  --lead 0 --tail 0 --no-preserve-consonant --smart-long-hold --sustain-mode auto \
  --fade-in-ms 3.0 --formant-shift -0.5 --voiced-ap-scale 0.65 \
  --melisma-formant-follow 0.08 --auto-long-vibrato 0.14 --out tuned.wav
```

- **清辅音防涂抹（默认已修）**：即便在 `--no-preserve-consonant` 下，脚本也仅在响音声母（`m/n/l/r/w/y/零声母`）边界做跨帧融合，绝不再把前字元音涂抹到 `b/p/d/t/g/k/j/q/x/zh/ch/sh/z/c/s/f/h` 起音上；同时把 `--fade-in-ms` 设为 `3.0`（默认 8ms 容易吃掉停顿后首字的爆破起音）。
- **单字拉长与归韵保护（`--smart-long-hold`）**：
  - 当目标字长 `d > 源长 × 1.30`（且源长 `>= 0.16s`）时，自动定位低频周期性主元音区，保持字首辅音 **~1× 原速**（避免把 `ch/p/g/h` 拉成 300ms 拖嘶声）。
  - 对含韵尾/鼻尾的汉字（`ao/ai/ei/ou/ui/iu/er/n/ng`），只拉伸开口主元音核，将双元音/鼻韵尾收口保留在末尾归韵段（`tail`）。
  - `--sustain-mode auto|linear|pingpong`（默认 `auto`）：`auto` 默认采用单调线性开口主元音延音，避免中文双元音/介音韵尾（`-iao/-ao/-iang` 等）在长转音中反复倒放共振峰产生“呀呀呀”颤音；`pingpong` 仅在显式传 `--sustain-mode pingpong` 时启用。
- **单字转音优化（`melisma` / `curve_smooth_ms` / 共振峰微随）**：
  - 支持在 `notes.json` 里直接写 `melisma` 简写：`{"char":"晓","midi":58,"dur":0.95,"gap":0,"melisma":[[58,1.0],[63,1.4],[60,1.0]],"bend_ms":35}`，按权重切分字内音高平台并在交界处做余弦 S 曲线平滑弯音（不重复起辅音）。
  - 若使用 `curve`，可加 `"curve_smooth_ms": 18` 对折线节点做高斯平滑消除生硬折角。
  - `--melisma-formant-follow 0.08`：单字内跨度 `>= 2.5 st` 时让共振峰随局部音高轻微上移/下沉，高转音自然微亮、低转音自然微沉，消除静态共振峰塑料感。
  - `--auto-long-vibrato 0.14`：给未手工指定 `vibrato`、`dur >= 0.70s` 且后半段平稳的长音在末尾 45% 自动淡入轻颤（默认 5.3 Hz）。
- **去噪、音色厚实度与合调移调准则**：
  - **严禁只降人声 2–4 半音而伴奏不动**（会严重跑调）；应使用 `ffmpeg rubberband=pitch=2^(st/12)` 将伴奏同幅度移调。
  - **高音副歌分声部整八度下移**：若某声部遇到原曲高音副歌（如 C4–C5，高出自然声线 15–20 st）发尖发糊，可仅对该段精确**降整八度**（如 `-15 st` 配 `-3 st` 伴奏，100% 合调）。
  - **单次 WORLD + 安全去气声**：`--voiced-ap-scale 0.60~0.65` 仅缩减真正周期性元音帧（`ap_mid < 0.65`）的 250 Hz+ 非周期度，避免误伤清辅音；**禁止二次 WORLD 降八度叠层**与**大幅拉高 7 kHz**；需要轻微低沉厚实感时用单次 `--formant-shift -0.5~-1.0` 并配合 `fa_slice.py post` 温和削减 6.5 kHz+ 高频嘶声。
  - **低音区超长拖音的参数边界**：在降八度等低音区长拖音（`dur ≥ 1.5s`，如 C3–C4 副歌）上，`--sustain-mode auto`（ping-pong 往返）搭配偏低 `--voiced-ap-scale`（`≤ 0.55`）容易产生机械颤音/蜂鸣感；而把 `--voiced-ap-scale` 拉高（`≥ 0.75`）再叠加激进中高频 EQ（如 `+2.6 dB @ 2.6 kHz`）会放大沙哑气声。推荐改用 **`--sustain-mode linear --voiced-ap-scale 0.60 --melisma-formant-follow 0.0`**，并把「提清晰度/穿透力」留到**混音阶段**做温和存在感 EQ（`250 Hz −1.0 dB`、`1.8–3.0 kHz +1.4~1.8 dB`）与适量增益（`+1.5~1.7 dB`）。
  - **验收提示**：`legato.focus()` 已将 `fricative` 判据收紧为 `(high>low*2.0)&(noise[:,2]>.97)` 避免低声线 `/i/`、`/z/` 误杀清零；高音/长拖音下 ASR 会有固有衰减，验收需结合 **raw TTS 清晰度 + `ref_follow` + `harvest` 复验 + 短 MP3（15–20s）分段实听**。

### 3.2 爽脆音 MAD 预设（`--tune-preset crisp`）、P-Center 对齐与稳态音高净化

对标百万播放标杆音 MAD（`@DJRicher`《电棍：向♿奔去》`BV1vK4y1p7F5` 分离干声量化基准）与我方逐帧诊断结果，自然整句模式常出现三类听感差距：
1. **爆破音 + 清送气误判迟到**：旧 `smart_hold_src()` 仅靠低频能量定位元音起点，容易被 `p/t/k/b/d/g` 的低频爆破脉冲误导，把随后 `50–80 ms` 的清送气划入拉伸体放大 3 倍形成无声气洞（实测可导致尾字元音晚 `~200 ms`）。现已改为 `legato.find_voiced_onset()`：**强制要求连续 ≥ 4 帧（≥ 20 ms）真正浊音（`f0 > 0` 且 `ap_mid < 0.65`）**，并放宽字头 1× 保护上限至 `min(0.24s, 0.58 × 源长)`。
2. **100% 盲跟分离原唱 F0 导致发飘/发晃**：真人滑音与人声分离边界噪点直接贴到 WORLD 干声上，使半音误差高达 `~26.7c`、稳态抖动高达 `~48.8c`（标杆干声仅 **`13.0c` / `24.4c`**）。
3. **`--no-preserve-consonant` 跳过动态均衡与存在感激励**：导致音节动态跨度达 `~16.7 dB`（标杆 **`10.4 dB`**），`1.5–4 kHz` 存在感偏暗 **`5.9 dB`**，弱尾字容易掉出混音。

推荐直接使用一键预设 `--tune-preset crisp`（或偏自然的 `natural`；默认 `legacy` 保留完全向后兼容，任意手动参数可覆盖预设）：

```bash
python scripts/pitch_lock_tune.py \
  --src clean.wav --text "打野快别跑" --segs-json segs.json --notes-json notes.json \
  --pitch-ref ref_clip.wav --pitch-ref-offset 0.010 --pitch-transpose -3 --require-pitch-ref \
  --lead 0.06 --tail 0.06 --tune-preset crisp \
  --report articulation.json --out tuned.wav
```

| 预设 / 参数 | `legacy` | `natural`（偏自然唱腔） | `crisp`（推荐音 MAD） | 作用说明 |
|---|---:|---:|---:|---|
| `--link-legato` | 关 | 开 | 开 | **全音节歌唱化时值塑形（`sing_warp_src`）**：所有连唱字均压缩清辅音至歌唱时长并让开口元音饱满满格延音；**整句连续 F0 彩带（`phrase_ref_contour`）**消除字界音高硬接缝；字内元音衰减补偿 + 75% 乐句动态随动 |
| `--pcenter-align` (ms) | `0` | `40` | `40` | 全辅音 P-Center 预起音（记录原始 `ref_start/ref_end`，防止提前起音误读前字尾音高） |
| `--ref-follow-strength` | `1.00` | `0.96` | `0.96` | 经 5 帧中值去尖峰 + 7 ms 柔滑后整句跟随原唱 F0（100% 保留真实转音与原曲调律） |
| `--pitch-quantize` | `0.00` | `0.20` | `0.25` | 有 `--pitch-ref` 时仅对平坦稳态帧做**保转音去抖**（**不强制吸附 A440 整数**）；仅无参考时吸附整数半音 |
| `--glide-ms` | `12.0` | `24.0` | `24.0` | 响音衔接处平滑滑音与双侧频谱过渡；浊音连界 10 ms 抗咔哒混合 |
| `--presence-db` | `0.0` | `1.6` | `2.6` | 仅对周期性浊音帧施加 **`−1.5 dB @ 720 Hz` 去盒感** + `2.8 kHz` 歌手共振峰存在感 + `1.2 dB @ 5.0 kHz` 空气 |
| `--vocal-drive` | `0.00` | `0.14` | `0.22` | `105 Hz` 高通 + `260 Hz` 去闷 + 并联中高频谐波饱和激励（补 H3–H8 胸腔咬字张力）+ `2.5:1` 门限软膝压缩 |
| `--level-strength` | `0.00` | `0.35` | `0.35` | 与 75% `legato.dynamics` 配合贴合原唱呼吸强弱曲线，静音段归零不抬底噪 |
| `--fade-in-ms` / `--voiced-ap-scale` | `8.0 / 1.0` | `3.0 / 0.80` | `3.0 / 0.78` | **分频去气声**：仅压缩 `250–2200 Hz` 杂气，**`3.2 kHz+` 保留 1.0× 原生非周期气息** |
| `--auto-long-vibrato` | `0.0` | `0.0` | `0.0` | 默认关闭人工尾颤，优先保留原唱真实转音与自然颤音 |

> **关键教训**：切勿对带 `--pitch-ref` 的翻唱强行吸附 A440 整数半音或把 `ref_follow_strength` 降到 `0.85` 以下——许多歌曲伴奏本身偏离标准 A440（如 `+25~35 cents`），且尾字转音（`2–4 st` 拐弯）会被直接压平。

`--report` 输出新增 `v0_offset_ms`（源字头辅音时长）与 `pcenter_shift_ms`（实际前移补偿毫秒数），便于排查尾字迟到。目标验收参考（音 MAD 干声）：半音中位误差 `≤ 16c`、`steady_note_std ≤ 25c`、动态跨度 `p90 − p10 ≈ 9–12 dB`。

## 4. 诊断音高与听感

默认跟随范围为主音上下 12.5 半音。先去掉短暂孤立的八度跳点，保留持续的音高平台。低置信度和超出 ref_limit_st 的候选不纳入跟随。小空洞插值，长空洞平滑回到谱面主音。旧谱若显式设定了较窄的 ref_limit_st，须复查是否误伤了真实转音。`--pitch-ref` 读取音频文件，不读取提取的 JSON。合成结束会打印 `ref_follow <used>/<voiced> (<pct>%)`；若低于 35% 会向 stderr 告警，先排查 `--pitch-ref-offset`、`--pitch-transpose`、目标 `midi` 或 `ref_limit_st`。

- 听见转音变平先查参考切片原点、调性、无声帧和八度误检，确认没有漏传 `--pitch-ref`。确有大跨度滑音时，只在已复核的音节增大 `ref_limit_st`。检查该字以及相邻字的 F0 图和回放，避免把别的歌或组号写进脚本。无可靠有声帧时依据邻近平台或乐谱指定目标，标记人工处理。
- **独立旋律验收（禁止自证闭环）**：只拿调后干声对比自己手写的 `notes.json` 只能说明合成器服从了手写表，不能证明像原曲。必须运行 `scripts/check_melody.py` 拿**调后纯净干声**直接对照**真实参考人声**：

```bash
python scripts/check_melody.py --tuned vocal_dry.wav --tuned-offset 7.5 --ref ref_vocals.wav --duration 22.5 --expected-transpose -7 --lines-json lines.json --strict --out melody_check.json
```
- 字头不清先听原始片段、检查切点与拉伸比。可用同一句的其他生成候选或核实过的同音借字。全句过高时先考虑整体移调和重新选源，保持旋律关系。参考样本的音域、音符密度或步进比例不能替代本曲旋律。
按 [逐字复核](reference-and-syllable-alignment.md) 检查干声，再按 [节奏与交付](rhythm-and-delivery.md) 检查伴奏、最终混音和封装。


单个短窗口中同音高的周期信号也可能触发 raw_ref_bleed_suspected。保留严格模式的告警，再查真实参考波形、跨窗延迟和混音来源，不能仅凭相关峰认定掺入原唱。可运行 `python scripts/test_singing.py` 在临时目录验证合成后的三音转音、短休止和接缝。
