# 第三步：音频改词与局部嫁接（仅 Suno 走 APIMART）

画面母版完成后执行本步。**原曲不重唱**：整条原歌曲保留，仅用 APIMART Suno `replaceMusic` 重唱改动句并拼回原曲；窗口外与原曲逐样本一致，最终时长 = 原片 − 删除段。

## 1. 原片 ASR

```text
PYTHON scripts/launch.py lyric_changes.py transcribe SOURCE.mp4 --language en --output RUN/audio/source.words.json
PYTHON scripts/launch.py lyric_changes.py show --source-asr RUN/audio/source.words.json
```

西语源片传 `--language es`（原语言不变，绝不翻译）。固定使用本机 faster-whisper **`medium`** 模型（`small` 在唱歌音频上易幻听）。`show` 输出带词编号的停顿行。**注意**：对长音乐剧歌曲，Whisper 偶发将 `Lymphoria` 误听为 `euphoria`/`lymphia`、将 `Stillingia` 误听为 `still injure` 或漏听轻声段落，务必结合 `read_file` 亲听疑似产品段落原声与核对画面字幕！

## 2. Agent 写跨品类 `changes.json`

只改以下 6 类，其余全曲（80%+）一字不动：

| 改什么 | 示例（已定稿跨品类标准参考） |
|---|---|
| 品牌名 | `Lymphoria`（4 音节）→ **`NutriSecret`**（4 音节，完美对齐） |
| 淋巴排毒机理句 → 肠道失衡/积滞清淤 | `Once your estrogen starts dropping, your body's drain slows all the way down ... your lymphatic system is that drain, and it ain't got no pump` → `When your gut gets out of balance, your whole body slows all the way down ... your sluggish gut holds all that waste, and it can't clear out`；`You have to drain it` → `You have to clear it` |
| 棕色滴瓶/容器描述 | `a little amber bottle` / `dropper bottle` → **`a little olive green pouch`** |
| 4 种淋巴草本 → NutriSecret 4 合 1 成分 | `Stillingia` → **`Oregano`**（`Oregano breaks the buildup down`）；`Cleavers` → **`Black seed`**（`Black seed sweeps it out`）；`Prickly Ash Bark` → **`Ginger extract`**（`Ginger extract gets everything moving again`）；`Red Clover` → **`Olive leaf`**（固定参考：**`Olive leaf calms the bloating`**） |
| 滴管用法与蜂蜜味 → 2 粒软胶囊与无刺激余味 | `half a dropper in the morning, half a dropper at night` → **`just two softgels in the morning, gets your gut feeling right`** / **`two softgels every single day`**；`and it tastes like honey` → **`and no harsh aftertaste`** |
| 买一/二/三送一等赠送促销 | 删掉该短语（不换别的优惠）；整句只有赠送促销就标 `deleted: true` |

**明确不改（用户已锁定的固定规则）**：
- **Week 1 跑厕所原词原画不改**：如 *"running to the bathroom..."* 一律保留原唱与原画！
- **片尾常规折扣与质保期不改**：如 `70% off`、`30-day guarantee` 一律保留原唱！
- **核心剧情与过渡句不改**：`"Baby, that ain't all fat, that's waste."`、8 周消肿蜕变等故事台词原样保留。
- **故事里别品牌的产品**（主角以前买过、没效果的）标 `product_ref: "other_product"` 原样保留（画面同步不换）。

```json
{"competitor_brand":"Lymphoria",
 "competitor_words":["Lymphoria","lymphatic","Stillingia","Cleavers","Prickly Ash","Red Clover","dropper","amber bottle"],
 "style":"soulful contemporary R&B storytelling, powerful female lead vocal with gospel-tinged harmonies, crisp finger-snap and clap groove",
 "changes":[
  {"id":"C2","w":[710,729],"lyric":"You have to drain it, she reached in her sewing kit, and put a little amber bottle in my hand",
   "revised":"You have to clear it, she reached in her sewing kit, and put a little olive green pouch in my hand","product_ref":"target"}]}
```

- `w` 为 `show` 中首尾词编号（含）；`lyric` 填实际唱的原词（修正 ASR 误听如 `still injure` → `Stillingia`）；句内有改有不改时整句写进上下文。
- 改词尽量与原句音节数对齐，便于 Suno 贴合原旋律节拍。

```text
PYTHON scripts/launch.py lyric_changes.py build --source-asr RUN/audio/source.words.json --changes RUN/audio/changes.json --output RUN/audio/lyrics-map.json
```

`build` 会校验：target 句无竞品词残留、含竞品品牌句已换为 `NutriSecret`、`other_product` 未被改动、词编号不越界重叠，并列出 `unlisted_competitor_words` 供逐条核查补漏或排除误报。

## 3. Suno 局部嫁接（APIMART）

```text
PYTHON scripts/launch.py suno_graft.py plan --lyrics-map RUN/audio/lyrics-map.json --source-asr RUN/audio/source.words.json --source-media SOURCE.mp4 --fps FPS --max-window-s 14.0 --output RUN/audio/graft/graft-plan.json
PYTHON scripts/launch.py suno_graft.py run --plan RUN/audio/graft/graft-plan.json --output-dir RUN/audio/graft --allow-submit
PYTHON scripts/launch.py suno_graft.py select ...   # 仅当 run 报 needs_listen
PYTHON scripts/launch.py suno_graft.py assemble --plan RUN/audio/graft/graft-plan.json --ledger RUN/audio/graft/graft-ledger.json --output RUN/audio/final-song.wav --report RUN/audio/graft/graft-report.json --polish-seams --audit-dir RUN/audio/graft/seam_audits
```

- **plan（防截断 + 防幻听硬规）**：每个改动句一个窗口（首词前 0.2s 到末词后 0.3s，间隔 <1s 合并），**单窗硬上限 `MAX_SUNO_WINDOW_S = 14.0s`**（超过 14s 自动按乐句切分为多个短窗，彻底杜绝 Suno 长窗在 11s 附近截断或越往后画面越错位）；窗口内 `infill_lyrics` 写新词，而 `prompt` 里的**前一句/后一句上下文必须严格使用原曲真实唱的 `original_text`**（绝不填邻窗改词，防止 Suno 抢拍幻听）。整句删除的促销不进 Suno，记为帧对齐本地删除段。
- **超 8 分钟长片自动分段（已内置进 `suno_graft.py`）**：APIMART Suno `uploadTask` 存在约 8 分钟（480 秒）单段时长上限。`suno_graft.py` 已内置自动分段逻辑：当 `source_duration > 460s` 时自动按窗口切出 `<=360s`（前后各留足上下文）的无损分段分别上传 `uploadTask` 并自动平移 `start_s`/`end_s` 调用 `replaceMusic`，最后 `assemble` 仍直接对齐拼回完整全长原曲母带，无需手动切歌（先确认改动区间无脏话/真违规词，绝不借此绕过内容安全审查）。
- **run 与选优**：每个窗口 Suno 返回 2 条候选，两条均用本机 `medium` 听写并由当前 Agent 直接用 `read_file` 听音核验，挑改动词最全、品牌名 `NutriSecret` 清晰可辨的一条。仅在清楚唱出旧词时付费重提（首次 + 最多 3 次）；停在 `needs_listen` 时由 Agent 直接用 `read_file` 听两条候选后执行 `suno_graft.py select --basis "听到的内容"`，不付费盲重提。未改动词轻微含糊不算失败。
- **assemble + `audio_seam_polish.py`（零断词、零抢唱、零漂移硬规）**：先用上下文互相关对齐做 0.12s 等功率交叉淡化，再开启 `--polish-seams` 调用 `scripts/audio_seam_polish.py` 对每个窗口出窗接缝跑 Demucs 人声/伴奏分离与 25ms 人声 RMS 检测：
  - 若检测到 Suno 唱完本句后在静音谷后又抢唱半个下句辅音（如 `Se-`）或尾音直接粘连下句（如 `bloating-It-`），自动**只对人声轨在干净位置柔滑收口并补温和暗色房间混响尾韵**，底层 `no_vocals` 鼓点/拍手做 280ms 等功率交叉淡化，严格保证 `drift_samples == 0`（零画面错位）。
  - 自动在 `RUN/audio/graft/seam_audits/` 导出每个出窗 5 秒特写 MP3（`<wid>_exit.mp3`），**Agent 必须用 `read_file` 逐条亲听全部出窗特写 MP3**，确认无任何半字截断、无重唱叠音、无鼓点突停后才允许登记 `audio` 阶段。

## 4. 登记

按 `next` 模板登记 `audio-gate-v5`（`source_asr`、`changes`、`lyrics_map`、`graft_report`、`final_audio`）。极个别实在唱不清又不愿继续付费的窗口可记入 `accepted_unclear_windows` 并如实告知用户。
