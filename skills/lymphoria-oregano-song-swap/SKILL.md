---
name: 音乐剧-lymphoria淋巴换NutriSecret牛至油
description: "音乐剧-lymphoria淋巴换NutriSecret牛至油（lymphoria-oregano-song-swap，Antigravity 原生零 Gemini 跨品类换品版）：把英语或西语的 Lymphoria 淋巴排毒滴剂音乐剧广告跨品类换成 NutriSecret® Oil of Oregano（4合1牛至油软胶囊，300 Softgels，8,500 mg Equivalent）成片。所有视觉与音频识别/审片步骤均由当前 Antigravity Agent 直接用 read_file 看视频/帧板与听音轨执行（零外部 Gemini/Flash/Aiberm）；非整数帧率或 VFR 原片在 init 时静默无损音轨转为严格 30fps CFR 后一并全量执行；使用 Lymphoria 棕色滴瓶锚点识别全部滴瓶、滴管交互、手机页与绿色淋巴管网透视动画（穿插的 3D 肉粉色通道冲走黄色堵塞动画、Week 1 跑厕所原画原词与片尾常规促销话术直接保留）；跨品类机理从淋巴排水重构为肠道积滞发炎胀气，4 种淋巴草本（Stillingia/Cleavers/Prickly Ash/Red Clover）替换为我方 4 种成分（Oregano/Black Seed/Ginger/Olive Leaf），棕色滴瓶/滴管服用替换为 1 袋深橄榄绿配米白正面 NutriSecret 自立袋与 2 粒琥珀软胶囊；视频生成固定只走 100x 渠道 `100x-minimax-h3`（`standard` / `768P` / `9:16`），强化 3D 动画/深肤色防串写实浅肤色人手护栏；原曲不重唱，仅 APIMART Suno 按 ≤14s 短窗分切+原曲上下文改词嫁接，并经 `audio_seam_polish.py` Demucs 出窗修音与 5s 特写必听验收；跨品类整句改词字幕强制走 `ground_truth_captions.py`（像素 IoU 字形标定 + 多进程缓存 LaMa + 定稿音轨准确单行重绘），漂浮水印盖 NUTRISECRET；每批任务终审后必须交付单页三栏 Range HTTP 批量审片看板（`compare_board.py --runs ... --serve`，无首页跳转，左侧批量视频导览 + 顶部实时词级改词对照条 + 右侧跟随播放自动跳转与逐段意见输入框 + 一键复制全部意见）。触发词：音乐剧-lymphoria淋巴换NutriSecret牛至油、lymphoria-oregano-song-swap、Lymphoria 换牛至油、淋巴滴剂换牛至油、淋巴换 NutriSecret、淋巴音乐剧换牛至油。"
metadata:
  version: "1.2.0"
---

# 音乐剧-lymphoria淋巴换NutriSecret牛至油（Antigravity 原生跨品类版）

全链路：**原片（非整数帧静默无损转 30fps CFR）→ Lymphoria 滴瓶/滴管/绿色淋巴透视原生识别 → 100x MiniMax H3 跨品类换画面（棕色滴瓶→橄榄绿自立袋、滴管滴液→吞2粒软胶囊、淋巴管网→肠道积滞胀气、4草本换4成分）→ APIMART Suno ≤14s 短窗改词嫁接 + Demucs 出窗零断词修音 → 原时间轴回剪（像素 IoU 标定 + 缓存 LaMa + 准确改词字幕 + 漂浮水印盖 NUTRISECRET）→ 看听接缝终审 → 交付。**

## 运行入口

- 插件根目录：`$SKILL = $HOME/.gemini/config/plugins/lymphoria-oregano-song-swap/skills/lymphoria-oregano-song-swap`
- 所有生产脚本统一通过隔离 Python 与 `launch.py` 调用：`"$SKILL/.venv/bin/python" "$SKILL/scripts/launch.py" SCRIPT.py 参数…`
- **默认零外部 Gemini / Flash / Aiberm 模式**（`scripts/agent_native.py` 默认开启）：所有原需外部多模态模型的步骤均由当前 Antigravity Agent 直接用 `read_file` 看视频/帧板与听音轨完成：
  1. **时间码竞品与淋巴透视识别**（`gemini_detect.py`）：使用内置 Lymphoria 棕色滴瓶锚点生成 1 秒/格烧码扫看帧板与 `timecoded.mp4`，Agent 亲自看完后写候选 JSON（含滴瓶、滴管交互、手机页、绿色淋巴管网透视动画，不漏 0.5s 短镜）并 `--import-candidates` 导入绑定。
  2. **成分画面识别**（`ingredient_detect.py`）：Agent 看帧板/原片列出淋巴 4 草本（Stillingia 白花、Cleavers 绿草、Prickly Ash 红果、Red Clover 紫花）及其他非我方成分画面，用 `--import-findings` 导入并自动对照我方 4 种成分（牛至油、黑种草籽油、橄榄叶、生姜）过滤。
  3. **单段画面事实提取**（`analyze_video_gemini.py --stage reverse`）：**第一遍扫片与帧级锁边用帧板；锁边拆子段后，用 `--prepare-native` 输出片段与参考图路径，Agent 必须直接用 `read_file` 原生观看每个子段的完整原片视频 `clip.mp4`**，看清动态、肤色、3D/实拍质感与光影后写出 `shots[]` 事实 JSON 并 `--import-facts` 绑定缓存；生成后审片同样用 `read_file` 原生观看成片 MP4。
  4. **漂浮水印复核与音频选优**：水印优先走扫描检测（默认目标 `LYMPHORIA`），由 Agent 用 `read_file` 查看放大图确认；音频选优与终审由 Agent 直接 `read_file` 听 WAV/MP4 与 `seam_audits/<wid>_exit.mp3`，配合本机 Whisper `medium` 双重核验。

## 执行步骤

1. 先读 [执行入口](references/production-workflow.md) 和 [固定资产](references/fixed-assets.md)。每条原片一个独立 run；已有 run 先查 `next`，**只按 `production-run.json` 决定下一步**。
2. 按固定顺序推进，到哪步读哪份文档：

| 步骤 | 做什么 | 交给下一步 |
|---|---|---|
| 1. [识别](references/source-product-detection.md) | `init`（非整数帧/VFR 静默无损转 30fps CFR）→ 烧码 → Agent 看 1 秒扫看帧板与烧码视频召回全部 Lymphoria 滴瓶/滴管/手机页/绿色淋巴管网透视（`--import-candidates`）+ 4 草本成分画面（`--import-findings`）→ 局部外扩复核、逐帧锁边 | 锁定的替换区间 |
| 2. [换画面](references/visual-replacement.md) | 按切镜拆子段 → 去字幕参考片（≤19 MB）→ Agent 用 `read_file` 看片写画面事实（`--import-facts`）→ 按 [产品与动作](references/product-rules.md) 出骨架写五段式 → 100x `100x-minimax-h3`（`standard`/`768P`）生成 → 切点对齐 → 看帧板/成片只找穿帮 → 穿帮只重做那一镜 → `visual-review.json` → 渲染母版 | 视觉母版 |
| 3. [改词嫁接](references/audio-workflow.md) | 原片 `medium` 听写 → agent 写跨品类 `changes.json` → `lyric_changes.py build` → `suno_graft.py` plan（`--max-window-s 14.0`）/run/assemble（`--polish-seams --audit-dir`）→ 逐条必听出窗 5s 特写 | 原时间轴嫁接音频 |
| 4. [回剪](references/hard-recut.md) | 跨品类整句改词**默认直接走 `ground_truth_captions.py`**：像素 IoU 标定原片字形（目视确认 `calibration-proof.png`）→ 改词窗保留帧多进程缓存 LaMa 擦除 → 定稿音轨 `medium` 听写准确重绘单行字幕 + 漂浮水印盖 `NUTRISECRET` | 成片 |
| 5. [交付](references/production-workflow.md) | Agent 直接看听全部编辑接缝与改词句（配合 `medium` 听写核验），写 `final-check-v3`，`deliver`，**必跑** `compare_board.py --runs ... --serve` 起单页三栏批量审片看板 | 最终 MP4 + 单页三栏审片看板 |

## 跨品类核心规则（Lymphoria 淋巴滴剂 → NutriSecret 牛至油）

- **保留全片 80%+ 原画原曲**：剧情演进、`"Baby, that ain't all fat, that's waste."` 过渡句、**Week 1 跑厕所原画面与原词**、**穿插的纯 3D 肉粉色组织冲走黄色堵塞动画**（无绿色淋巴管、无滴瓶）、**片尾常规折扣与质保（如 `70% off`、`30-day guarantee`）**、故事里主角以前买过没效果的别品牌产品，**全部原样保留**。
- **机理与透视动画跨品类重构**：
  - 画面：全身/躯干发光绿色淋巴管网透视动画必须重做（`--product-form ingredients` + `--stage anatomy_gut`），彻底去掉绿色淋巴管线，改为**腹部肠道/消化道积滞与暗橙红发炎胀气光晕**，保留原片 3D 风格、人物构图与脸颊轻微浮肿感。
  - 歌词：从 *estrogen drops / lymphatic system is that drain / drain it* 改写为肠道菌群失衡/肠道积滞清淤（如 *When your gut gets out of balance ... your sluggish gut holds all that waste, and it can't clear out ... You have to clear it*）。
- **包装、剂型与 4 草本精准替换**：
  - 品牌名：`Lymphoria`（4 音节）→ **`NutriSecret`**（4 音节完美对齐）。
  - 包装描述：`a little amber bottle` / `dropper bottle` → **`a little olive green pouch`**。
  - 4 草本一一对应：
    - `Stillingia`（白花）→ **`Oregano` / 野生牛至叶+小碗金黄牛至精油**（如 *Oregano breaks the buildup down*）
    - `Cleavers`（绿草）→ **`Black seed` / 乌黑黑种草籽+金琥珀油**（如 *Black seed sweeps it out*）
    - `Prickly Ash Bark`（红果）→ **`Ginger extract` / 鲜姜根茎与淡黄多汁姜片**（如 *Ginger extract gets everything moving again*）
    - `Red Clover`（紫花）→ **`Olive leaf` / 狭长灰绿橄榄叶枝条**（固定参考唱法：**`Olive leaf calms the bloating`**）
  - 用法与口感：`half a dropper in the morning, half a dropper at night` → **`just two softgels in the morning, gets your gut feeling right`** / **`two softgels every single day`**；`and it tastes like honey` → **`and no harsh aftertaste`**。
  - 画面动作：所有棕色滴瓶换 **1 袋 NutriSecret 深橄榄绿配米白正面自立拉链袋**（画面里不撕袋、正面朝镜头、只放 1 袋）；所有旋盖/抽滴管/舌下滴液动作重写为手持 2 粒琥珀软胶囊送入口中自然吞服（画面绝不出现瓶子、滴管、勺子）。
- **防穿帮与 3D 动画手部硬护栏**：
  - **严禁把用户仅用于推理产品与人脸比例的实拍图传进 `image_urls`**（仅将其比例结论写进 `大小参照：`）。
  - **3D 动画或深肤色角色的手部特写**（Lymphoria 音乐剧常见 3D 皮克斯深肤色女主）挂载 `softgels-hand.png` / `pouch-hand-scale.png` 时，提示词必须强锚定 `@视频1` 的人物肤色与 3D 动画手质感、严禁串入参考图中的写实浅肤色人手；掌心软胶囊特写优先让 `@视频1` 原片双手同时握住 NutriSecret 自立袋并托举 2 粒软胶囊；若首生仍串入写实浅色手，立即单镜重制。
- **Suno 14s 短窗 + Demucs 零断词修音硬门禁**：
  - `suno_graft.py plan` 强制单窗上限 **`MAX_SUNO_WINDOW_S = 14.0s`**（跨品类连续改词段自动按乐句拆分，杜绝长窗在 11s 截断与画面错位）；前后句上下文固定使用原曲真实唱的 `original_text`。
  - `suno_graft.py assemble --polish-seams --audit-dir` 自动用 Demucs 检出并柔滑修整出窗抢唱半字/硬切尾音（零采样漂移），并导出 `seam_audits/<wid>_exit.mp3`，**Agent 必须用 `read_file` 逐窗亲听确认后才允许绑定音频阶段**。
- **跨品类整句改词字幕硬门禁（强制 `ground_truth_captions.py`）**：
  - 因 Lymphoria → NutriSecret 涉及大段整句跨品类改词，**严禁依赖模糊 `word_map` 逐词硬映射**，强制使用 `scripts/ground_truth_captions.py`：
    1. `calibrate` 在原片取样做像素 IoU 拟合（含 `Helvetica Bold` 字体池与等比粗描边），输出 `calibration-proof.png` 由 Agent 用 `read_file` 目视确认 1:1 一致；
    2. 对改词窗内全部未换画面的保留镜头（如 `You have to clear it`、4 段 3D 清淤动画、`and no harsh aftertaste`）启用多进程缓存 LaMa（`lama_cache/`）抹净旧字幕，再用定稿音轨的 Whisper `medium` 逐词时间戳按准确改词文本单行重绘（2–4 词/行）。
  - 漂浮水印默认扫 `LYMPHORIA`，有则盖白色 `NUTRISECRET`（无水印跳过）。
- **单页三栏批量审片看板必交付（每批必出，禁止首页跳转）**：凡单条或批量任务完成终审交付，**必须**启动 `scripts/compare_board.py --runs RUN1 RUN2 ... --serve --port <空闲端口>`（单条用 `--run RUN --edited FINAL.mp4 --serve`）产出统一单页三栏 Range HTTP 对比看板——**左侧栏**批量视频竖排无刷新切换、**顶部中栏**随播放与跳转实时展示当前段/Suno 改词窗词级改词对照（无需滑动页面）、**中部主区**双播帧同步与「仅连播替换段」、**右侧栏**替换段与纯改词窗随播放自动跳转高亮并内置逐段意见输入框（持久化至 `localStorage` 与 `board_feedback.json`）及「一键复制全部修改意见」。

## 并行、复用与故障原则

- **服务分工**：视觉/音频分析与审片 = 当前 Antigravity 原生看听（零外部 Gemini/Flash/Aiberm）；视频生成 = **仅 100x**（`100x-minimax-h3` / `standard` / `768P` / `9:16`，禁用外部 APIMART 视频生成）；唱词嫁接 = **仅 APIMART Suno**。见 [API与凭据](references/api-and-credentials.md)。首次上传与付费需用户授权，已授权范围不反复询问。
- **并发隔离**：按本机 CPU 预算并发独立推进（为系统预留约 4 核），每条独立推进、独立重试与交付，单条异常不阻塞其余。
- **幂等与诚实汇报**：成功产物未变直接复用；远端已建任务只恢复查询/下载；POST 结果不明严禁盲目重复付费；接口错误、余额与权限问题如实报告；修改已完成阶段用该条 `resume`，不重建其他视频任务。
