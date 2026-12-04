# 唯一执行入口

从当前技能根目录运行；`PYTHON` 为本机隔离环境 Python（`$SKILL/.venv/bin/python`），所有生产脚本统一经 `scripts/launch.py` 调用。

```text
PYTHON scripts/launch.py production_orchestrator.py init INPUT.mp4 --run RUN
PYTHON scripts/launch.py production_orchestrator.py next --run RUN
```

- **非整数帧率 / VFR 自动规范化**：`init` 遇到非整数帧率（如 `29.97fps`、`23.976fps`）或 VFR 原片时，自动静默以无损音轨（`-c:a copy` / 无损 `alac`）转为严格 `30fps` CFR（`RUN/normalized-source-cfr30.mp4`）并绑定为当前 run 的统一源片，后续 5 个阶段无缝执行，不再阻塞询问。
- **固定阶段顺序**：`visual_detection → visual → audio → hard_recut → final_audit → deliver`。多条视频之间无全局屏障，各条独立推进，禁止绕过阶段门禁直接触发后续收费步骤。
- `next` 返回本步 `inputs`、`outputs`、`reference`、`command` 与 `after_completion`。有 `command` 直接执行；`command` 为 `null` 表示需由当前 Agent 按对应文档完成看听与判断并写出回执，不能跳过。

| 阶段 | 默认回执路径 |
|---|---|
| `visual_detection` | `visual-detection/visual-detection-gate.json`（`finalize` 自动生成） |
| `visual` | `visual/visual-gate.json` |
| `audio` | `audio/audio-gate.json` |
| `hard_recut` | `recut/hard-recut-gate.json` |
| `final_audit` | `final-audit.json` |

```text
PYTHON scripts/launch.py production_orchestrator.py bind --run RUN --stage STAGE --receipt RECEIPT.json
PYTHON scripts/launch.py production_orchestrator.py next --run RUN
```

- 未检测到竞品时，`next` 指向 `prepare-passthrough`，直接沿用原画面，跳过视频生成，照常完成音频嫁接与原时间轴回剪。
- 第一步按 [时间码识别](source-product-detection.md) 完成烧码代理、原生召回与逐帧锁边；后续画面用无时间码原片；视频生成固定走 100x `100x-minimax-h3`（`standard`/`768P`，4～15 整数秒向上适配，不走外部 APIMART）；嫁接音频仅 Suno 走 APIMART 并沿用原片时间轴，成片只减去整句删除的促销段。

## 恢复：只重做变化处

`status` / `next` 为轻量查询，不重读全片；单步完成时验证该步，正式 `deliver` 时统一深核验一次。

```text
PYTHON scripts/launch.py production_orchestrator.py status --run RUN
PYTHON scripts/launch.py production_orchestrator.py resume --run RUN --stage hard_recut
PYTHON scripts/launch.py production_orchestrator.py resume --run RUN --stage hard_recut --receipt CORRECTED_RECEIPT.json
PYTHON scripts/launch.py production_orchestrator.py verify --run RUN
```

- `resume` 撤销指定阶段及下游登记，旧回执归档至 `RUN/history`，保留所有已生成素材、提示词、缓存与付费账本；`next` 为重渲染分配新的 revision 路径，不覆盖旧成片。
- 语义未变且哈希一致的子镜头直接复用；单镜穿帮不重建整条 run。若仅文件时间戳变化，用 `verify` 核验字节一致即可，不必重新付费。同一 run 不能更换原片。

## 批量并发与隔离

批量任务由多个彼此独立的 run 组成，并发数按本机 CPU 核心预算控制（为系统预留约 4 核，每个 worker 限 2 线程）。`batch_production_runner.py` 提供 `init / next / status` 摘要查询，manifest 使用 `video-production-batch-v2`：

```json
{"schema_version":"video-production-batch-v2","items":[
  {"id":"V01","source":"input-1.mp4","run":"runs/V01"},
  {"id":"V02","source":"input-2.mp4","run":"runs/V02"}
]}
```

```text
PYTHON scripts/launch.py batch_production_runner.py init BATCH.json --batch-run BATCH_DIR
PYTHON scripts/launch.py batch_production_runner.py next BATCH.json --batch-run BATCH_DIR
```

- 每条 `run` 目录必须互不相同且不嵌套；单条异常只隔离该条（`partial_attention`），其余健康条目持续推进直到交付。
- 可并发不同 run 的 API 调用及同 run 内的生成队列，不允许同一 run 多个执行者同时写状态。

## 最终接缝检查与交付

Agent 直接用 `read_file` 看听**成片的实际编辑接缝**：每个替换段的进出点、删除段剪切点、黄色高亮字幕与切点后字幕残尾，同时用 `read_file` 真听并配合本机 `medium` 听写核验每处改词句是否唱出新词与 `NutriSecret`。用回剪报告的 `kept_frame_ranges` 把原片时间换算到成片时间；无需全片重扫。发现问题回对应阶段修（画面回 `visual`、唱词回 `audio` 重提该窗口、字幕/水印回 `hard_recut`）。

按 `next` 模板填写 `RUN/final-audit.json`（`final-check-v3`）：

```json
{"schema_version":"final-check-v3","reviewer":"agent","status":"PASS","final_video_sha256":"…",
 "seams_checked":[642.0,965.0,1060.5],"findings":[],"known_defects":["17:40 那句 NutriSecret 唱得略有口糊"]}
```

门禁校验：绑定成片、`seams_checked` 非空、`findings` 为空；`known_defects` 原样写入交付回执并如实告知用户。

```text
PYTHON scripts/launch.py production_orchestrator.py bind --run RUN --stage final_audit --receipt RUN/final-audit.json
PYTHON scripts/launch.py production_orchestrator.py deliver --run RUN --output FINAL.mp4
```

## 单页三栏同步对比看板（每批必出，禁止首页跳转）

单条或批量交付完成后，**必须**启动内置 Range HTTP 单页三栏对比看板服务供用户审片与提修改意见：

```text
# 单条视频：
PYTHON scripts/compare_board.py --run RUN --edited FINAL.mp4 --serve --port 8769
# 多条批量视频（支持 RUN 或 RUN=FINAL.mp4，统一单页三栏，无首页跳转）：
PYTHON scripts/compare_board.py --runs RUN1 RUN2 ... --serve --port 8769
```

- **左侧栏**：批量视频竖排导览（编号/ID/时长/换镜数/改词窗数/已填意见角标），同页点击无刷新切换；
- **顶部中栏**：实时跟随播放与跳转展示当前换镜段 / Suno 改词窗的词级改词对照（红删线原词 → 绿底高亮新词），无需滑动即可直看改词，无改词段提供全片 Suno 改词窗一键直达按钮；
- **中部主区**：左原片 / 右成片 0.000s 帧同步播放、画面换镜 / Suno 改词 / 水印三条时间轴、「仅连播替换段」与逐帧步进；
- **右侧栏**：按时间顺序列出全部换镜段与纯 Suno 改词窗，默认开启「跟随播放自动跳转」，每段内置独立意见输入框与「▶ 播」按钮，实时保存至 `localStorage` 与 `board_feedback.json`（`/api/feedback`），顶部一键复制全部跨片修改意见。
- 默认在 `RUN/对比看板/` 生成 `index.html`、`board_data.json` 与 `media/` 软链接（加 `--copy-media` 可打包独立离线副本），内置 Range HTTP 服务支持 10～20 分钟大文件秒级拖动。
