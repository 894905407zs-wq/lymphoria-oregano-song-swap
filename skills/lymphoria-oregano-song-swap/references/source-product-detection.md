# 第一步：时间码原片产品与成分识别

固定顺序：原片烧码代理 → Agent 原生扫看召回竞品与成分画面 → 0.1 秒外扩局部复核 → 帧级锁边并后延 3 帧 → 导出锁定区间。执行前先读 [边界复核规则](boundary-review.md)。

## 1. 制作时间码代理与映射

```text
PYTHON scripts/launch.py source_product_detection.py prepare INPUT.mp4 --run RUN/visual-detection
```

- 输出 `source-map.json`、`timecoded.mp4` 和首/中/末三处时间码校验图。程序校验逐帧 PTS、总帧数与整数 CFR 一一映射；Agent 用 `read_file` 查看三处校验图确认烧码准确。
- 非整数帧率（如 `29.97fps`、`23.976fps`）或 VFR 原片已在 `production_orchestrator.py init` 阶段自动静默以无损音轨转为严格 `30fps` CFR（`RUN/normalized-source-cfr30.mp4`），此处直接使用该标准化原片。
- 烧码代理仅用于检测；后续参考片、人物/场景帧、视觉母版与回剪一律使用 `source-map.json` 指向的无时间码原片。

## 2. Agent 原生召回竞品候选（零外部 Gemini）

```text
PYTHON scripts/launch.py gemini_detect.py RUN/visual-detection/timecoded.mp4 --source-map RUN/visual-detection/source-map.json --output-dir RUN/visual-detection/gemini
```

脚本自动生成 `RUN/visual-detection/sweep/` 的 1 秒/格带时间码扫看帧板，并打印锚点图（`assets/detection/lymphoria-anchor.png`）与 `timecoded.mp4` 路径。Agent 用 `read_file` 看锚点图、全部 1 秒扫看帧板（可疑区间直接 `read_file` 看 `timecoded.mp4`），写出候选 JSON 数组 `[{"start_time":"HH:MM:SS:FF","end_time":"HH:MM:SS:FF","type":"...","details":"..."}]` 到 `RUN/visual-detection/agent-candidates.json`（务必捕捉所有棕色玻璃滴剂瓶、黑色滴管、滴液特写、手机页、绿色淋巴管网透视动画以及 0.5 秒低头看瓶短镜；穿插的 3D 肉粉色通道冲走黄色堵塞动画、Week 1 跑厕所与故事里其他品牌产品跳过），然后导入绑定：

```text
PYTHON scripts/launch.py gemini_detect.py RUN/visual-detection/timecoded.mp4 --source-map RUN/visual-detection/source-map.json --output-dir RUN/visual-detection/gemini --import-candidates RUN/visual-detection/agent-candidates.json
```

## 2b. 成分画面识别（必做）

Agent 对照扫看帧板与原片找出所有把“成分”当作画面元素展示的镜头（植物、花、叶、浆果、根、草药动画、成分字卡），写出 JSON 数组 `[{"start_time":"...","end_time":"...","ingredient":"...","visual":"...","caption_text":"..."}]` 后导入：

```text
PYTHON scripts/launch.py ingredient_detect.py --source-map RUN/visual-detection/source-map.json --output-dir RUN/visual-detection/ingredients --import-findings RUN/visual-detection/agent-ingredients.json
```

脚本自动对照 `assets/product-profile.json` 过滤掉我方 4 种成分（牛至油、黑种草籽油、橄榄叶、生姜）；`to_review` 中为 NutriSecret 没有的成分，需与包装候选一样逐帧锁边，写入复核区间（`candidate_index: null`、`type: "成分画面"`、`details` 写原成分及替换的我方成分），换画面时用 `ingredient` 动作。

## 2c. 全片 1 秒扫看确认（必做）

```text
PYTHON scripts/launch.py source_product_detection.py sweep --source-map RUN/visual-detection/source-map.json --output-dir RUN/visual-detection/sweep
```

Agent 完整看完所有 1 秒帧板（排查候选窗口外的漏报、手机页、成分画面、漂浮水印与第三方产品），在复核记录 `full_sweep` 填写 manifest 路径、哈希、`reviewed: true` 与 `findings`。故事里**别的品牌**产品（主角以前买过、没效果的那类）不换画面、不改唱词（音频标 `other_product`）。

## 3. 局部外扩核实与逐帧锁边

```text
PYTHON scripts/launch.py source_product_detection.py review --source-map RUN/visual-detection/source-map.json --candidates RUN/visual-detection/gemini/candidates.json --output-dir RUN/visual-detection/boundary-review --pad-seconds 5 --step-seconds 0.1
```

- 每个候选起点检查 `[起点−5秒, 起点+1秒]`，终点检查 `[终点−1秒, 终点+5秒]`，看 `sheets/` 下的带时间码帧板即可。
- 窗口最外侧仍有目标或疑点时，仅向该方向继续外扩 3 秒直到外侧明确干净：

```text
PYTHON scripts/launch.py source_product_detection.py review --source-map MAP.json --candidates CANDIDATES.json --output-dir REVIEW_EXTENSION --extend-manifest PREVIOUS_REVIEW/review-manifest.json --extend-seconds 3 --edge before
```

- 在粗判首/末可见帧附近按真实每帧检查（`FIRST`/`LAST` 为 0 起算含首尾帧号，可多次传 `--frame-range`）：

```text
PYTHON scripts/launch.py source_product_detection.py review --source-map MAP.json --candidates CANDIDATES.json --output-dir REVIEW_FINE --step-frames 1 --frame-range FIRST LAST
```

复制 `boundary-review/review-template.json` 为同目录 `verified-review.json` 并据实填写：
- 保留 schema `timecoded-boundary-review-v1` 及哈希；`review_manifests` 列出粗看、扩展与逐帧证据的路径和 SHA256；`reviewed_window_ids` 列出全部实际看完的窗口 ID。
- `mapping_spot_checks_reviewed: true`、`outer_edges_clear: true`、`full_sweep` 仅在真实看完后填写；`reviewer` 写 `local_claude` 或 `local_gpt`（兼容门禁校验）。
- 每个 `interval` 写 `candidate_index`（1 起算，新发现写 `null`，合并候选写列表如 `[3, 4]`）、`first_visible_frame`、`last_visible_frame`、`type`、`details`；误报写入 `dismissed_candidate_indices`。

## 4. 切点对齐、后延 3 帧与导出

```text
PYTHON scripts/launch.py source_product_detection.py finalize --source-map MAP.json --candidates CANDIDATES.json --review RUN/visual-detection/boundary-review/verified-review.json --output-dir RUN/visual-detection
```

- 导出时自动对齐 3 秒内相邻镜头硬切，避免在镜头或叠化中间切入；程序从未经扩展的最后可见帧 `L` 计算 `min(L + 3, 末帧)`，重复执行幂等。
- 输出 `verified-intervals.json`、`detected-segments.json`（`start` 含、`end` 不含）与 `visual-detection-gate.json`。若原片无竞品候选，完成三处校验图与全片扫看后导入空数组 `[]`，后续按 `next` 走视觉 `passthrough`。
