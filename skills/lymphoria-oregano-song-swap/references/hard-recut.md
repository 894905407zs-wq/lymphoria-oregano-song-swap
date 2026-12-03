# 第四步：原时间轴回剪、补字幕、改冲突字幕与盖水印

嫁接后的歌曲保持原片时间轴，**不逐句硬匹配、不变速**。视觉母版原样保留，仅剪除 `graft-report.json` 中帧对齐的删除段并混入嫁接音频，在同一遍编码内完成生成段重画字幕、保留镜头冲突字幕改词与漂浮水印盖印：

```text
PYTHON scripts/launch.py render_graft_recut.py --visual-master RUN/visual-master.mp4 --audio RUN/audio/final-song.wav --graft-report RUN/audio/graft/graft-report.json --lyrics-map RUN/audio/lyrics-map.json --edit-plan RUN/edit-plan.json --watermark-scan RUN/watermark/scan.json --output RUN/recut/strict-recut.mp4 --report RUN/recut/strict-recut-report.json
```

## 1. 删除段处理
- 包含整句促销删除和变短窗口的 `window_shrink`；后者位置自动对齐到窗口内的镜头切点（报告 `video_cuts` 记 `snapped_to_shot_change`）。

## 2. 生成段像素级原样补字幕（`caption_render.py`，已固化）
- 自动区分并像素级拟合原片的两种主流广告字幕样式，做到与原视频几乎一模一样：
  1. **黑描边固定基线型**（Resilia / CapCut / TikTok 常见样式）：
     - 直接从原片字幕帧像素自动检测 2px 实心黑描边环（`measure_outline`），自动关闭伪高亮色块（防止误采肤色）；
     - 在系统无衬线字体候选（优先 `Helvetica Neue Medium` / `Helvetica Neue Regular` / `Arial` / `Liberation Sans`）中，用原片白字实际宽度与大写字高联合拟合出最接近的字体与精确字号（720p 下典型为 `Helvetica Neue Medium 24px`）；
     - 渲染 **白字 + 2px 纯黑外描边（按字号等比缩放，`round(sz * 0.083)`）+ 柔影（`alpha=90, blur=1.2`）**；
     - 用原片全片字幕样本中位数锁死统一的水平居中 `fixed_cx = W/2` 与精确基线 `fixed_base_y`，确保保留镜头与生成段切镜时字幕零抖动、零跳位；
     - 亮背景救回与 Whisper 漏词兜底：凡在锁定字幕带内且通过黑描边像素核验的真字幕，即使叠在白色包装袋/白桌面上也不误删，且在 Whisper 漏听静默段时仍完整保留（如 `and 70% off right now`、`with a 30-day guarantee`、`Same softgels` 等），同时自动过滤非字幕带上的袋面印刷与旋转金币数字；
     - 完整保留原片标点（引号 `"`、连字符 `30-day`、百分号 `70%`、句号与英/西语重音字母），并按 `lyrics-map.json` 将冲突词替换为改词后的新词（如 `It's called RESILIA` → `It's called NUTRISECRET`，自动保持原大小写）。
  2. **卡拉 OK 色块高亮型**（如彩色圆角底框逐词高亮）：自动保留原高亮色块颜色、框高、内边距与逐词堆叠逻辑。
- 复用换画面阶段 `evidence/S###.reference.work` 的 OCR 结果，自动平滑 ≤10 帧空档/闪烁及短子串抖动。

## 3. 保留镜头冲突字幕改词（`caption_fix.py`，双样式同步）
- 仅检查改词窗口时间内、未替换的保留原片镜头；字幕含被替换词（如 `Resilia`、`60 softgels`）时，**只用 LaMa 抹掉并重画该冲突词**，同行其余词保留原片像素与样式。
- `caption_fix.py` 与 `caption_render.py` 保持同等黑描边自动识别：检测到原片为黑描边字幕时，自动使用同款 `Helvetica Neue Medium` + 等比黑描边 + 柔影重画冲突词；卡拉 OK 色块型则保留圆角高亮底框。
- 词表取 `lyrics-map.json` 的真实原词（`lyric_original`），中英/西语常用虚词不单独误改。

## 3b. 跨品类/整句改词硬规：像素标定 + 缓存 LaMa + 准确改词字幕（`ground_truth_captions.py`）
- **何时强制启用**：凡是跨品类改词（如滴剂改牛至油软胶囊）或单句内改动超过 2 个词时，**严禁依赖 `caption_render.py` / `caption_fix.py` 的模糊 `word_map` 逐词硬映射**（会导致拼写错乱、错位或保留帧残留旧词如 `like honey`、`the swelling`）。
- **标准三步法**：
  1. **像素 IoU 字形标定 + 目视确认**：
     ```text
     PYTHON scripts/launch.py ground_truth_captions.py calibrate --source SOURCE.mp4 \
       --sample "200.0:That's waste" --sample "259.5:to that wedding" \
       --out-style RUN/v2_sub_calib/style.json --out-proof RUN/v2_sub_calib/calibration-proof.png
     ```
     Agent 必须用 `read_file` 查看 `calibration-proof.png`，确认字体粗细（如 `Helvetica Bold 35px` + `4px` 黑描边 + 柔影）、宽度、字高与 `cap_top_y` 位置与原片几乎一模一样。
  2. **逐帧锁边 + 多进程缓存 LaMa**：找出改词窗口内全部未换画面的保留帧区间（`lama-spans.json`），并对最终定稿音轨跑 `medium` 逐词听写，按准确改词文本生成单行 2–4 词的 `cues.json`（完整覆盖所有生成段与 LaMa 擦除段，零叠字、零遗漏）。
  3. **单遍高质量封装**：
     ```text
     PYTHON scripts/launch.py ground_truth_captions.py render --visual-master RUN/visual-master.mp4 \
       --audio RUN/audio/final-song.wav --style-json RUN/v2_sub_calib/style.json \
       --cues-json RUN/v2_sub_calib/cues.json --lama-spans-json RUN/v2_sub_calib/lama-spans.json \
       --cache-dir RUN/v2_sub_calib/lama_cache --output RUN/recut/strict-recut.mp4 --report RUN/recut/strict-recut-report.json
     ```
     LaMa 擦除帧会按帧持久化缓存在 `lama_cache/`，后续任何字幕时间点微调重出仅需约 30 秒。

## 4. 漂浮水印盖白色 `NUTRISECRET`（`watermark_stamp.py`）
- 若原片存在漂浮竞品水印（如 `LYMPHORIA`），在 visual 或 audio 阶段先扫一次水印：

```text
PYTHON scripts/launch.py watermark_stamp.py scan --source SOURCE.mp4 --target LYMPHORIA --output-dir RUN/watermark
```

- 扫描完成后由当前 Agent 用 `read_file` 查看放大图确认是否为漂浮水印与读向（瓶身印刷文字不算水印）。
- **无漂浮水印的原片**（许多 3D 音乐剧原片无漂浮水印）：确认无水印后，回剪时可省略 `--watermark-scan`。
- 渲染完成后自动核验 `watermark.verification.ok`（抽检盖字白色覆盖）。

## 5. 单遍编码与终审留意点
- 整条回剪只解码一次、编码一次（`libx264 -crf 12`），输出 `graft-recut-report-v1` 并核验 `总帧数 = 母版帧数 − 删除帧` 及音画时长一致。
- **终审重点排查**：
  1. 保留镜头上是否残留旧品牌/旧机理/旧草本字（如 `Lymphoria`、`drain it`、`tastes like honey`、`Stillingia`、`the swelling`）；
  2. 赠品删除切点后是否有约 0.3–0.4 秒的字幕拖尾。

最后按 `next` 模板登记 `hard-recut-gate-v2`（`strict_recut`、`strict_recut_report`）。
