# 第二步：换画面（参考片 + 五段式 + 100x MiniMax H3）

输入为第一步锁定的 `detected-segments.json`。先读 [产品与动作](product-rules.md)。检测区间不可随意缩短；后续全部步骤使用 `source-map.json` 对应的**无时间码原片**。生成时长向上取整到 4～15 整数秒；成片沿用原时间轴，生成段按原片切点对齐放回原位置。

## 1. 按镜头拆子段并一次准备证据

按真实切镜、人物/场景变化和主要动作拆分父区间：**优先控制在每子段 ≤ 8–9 秒、≤ 3 个镜头**（实测超过 10 秒且含 4+ 个切镜的长段易引发 H3 漏换或镜头重排；硬上限仍为 15 秒）；不足 4 秒保留原边界，生成 4 秒后裁取。写入 `atomic-segments.json`（每项 `id/parent_id/start/end`），首尾相接正好覆盖父区间。

```text
PYTHON scripts/launch.py workflow.py prepare-evidence-bundle INPUT.mp4 --segments ATOMIC_SEGMENTS.json --run RUN/evidence
```

- 一次解码产出各段切片、人物候选、逐秒审查帧及 manifest，内容未变直接复用。
- 如需裁图或同场景干净相邻帧，使用唯一登记命令（不手改清单）：

```text
PYTHON scripts/launch.py workflow.py register-reference INPUT.mp4 --run RUN/evidence --segment-id S001 --role person --source-time 12.5 --crop 40 30 300 420
```

时间超出当前子段时加 `--same-scene-reason "同人物、服装、场景的干净相邻镜头"` 并真实看图确认；已收费后不再悄悄变更参考。

## 2. 制作去字幕参考片（≤19 MB）

每个替换子段把**本段无时间码原片**去字幕后作为 `@视频1` 送模型，复刻人物、服装、陈设、机位、切镜与手部轨迹；人物/场景截图只给 Agent 看，不再上传，只上传实拍产品图。

```text
PYTHON scripts/launch.py reference_video.py RUN/evidence/S001/clip.mp4 --duration N --lyrics-text "本段实际唱词（原片ASR）" --output RUN/evidence/S001.reference.mp4 --report RUN/evidence/S001.reference.json
```

- 只用 LaMa 抹掉与本段唱词对应的烧录字幕（包装字样、招牌不动）；**竞品袋原样保留不抹**（抹出的糊块会被照搬，抹到脸会换人）。
- 末帧定住补到整数生成秒数 `N = max(4, ceil(源秒数))`，去音轨，自动控制在 **≤19 MB**（满足 100x 20 MB 上传上限）。
- 用 `read_file` 看参考片帧板确认字幕干净、无糊块；若报 `captions_left`，核实残留帧确为包装印刷而非字幕后加 `--accept-leftovers "看到的内容"` 重跑。

## 3. Agent 原生看整段 MP4 提事实并按骨架写五段式（零外部 Gemini）

**硬规则（第一遍扫片用帧板，锁边之后看原生视频）**：写每一段提示词前，当前 Agent **必须直接用 `read_file` 原生观看本段完整的无时间码视频 `RUN/evidence/S###/clip.mp4`**（不再仅凭压缩帧板猜测动态动作、镜头运动、光影和人物神态），必要时再配合单帧高清单图核对精确的人脸/手掌大小参照，提取每个镜头的客观事实（`shots[]`，含 `start`/`end`/`what_is_seen`/`competitor`，`prompt_source: "agent_segment_facts"`），再用 `prompt_skeleton.py` 出骨架填写五段式：

```text
PYTHON scripts/launch.py analyze_video_gemini.py CLIP.mp4 --stage reverse --product-form pouch --output RUN/prompts/S001-facts.json --prepare-native
# Agent 看完 CLIP.mp4 写出 S001-facts.raw.json 后导入绑定：
PYTHON scripts/launch.py analyze_video_gemini.py CLIP.mp4 --stage reverse --product-form pouch --output RUN/prompts/S001-facts.json --response-json --import-facts RUN/prompts/S001-facts.raw.json
PYTHON scripts/launch.py prompt_skeleton.py --product-form pouch --competitor "桌上的棕色玻璃滴剂瓶与黑色滴管" --stage pouch_standing --output RUN/prompts/S001-skeleton.txt
```

- `--competitor`：逐项按外观描述本段所有可见竞品（颜色、材质、位置、数量），不写竞品品牌名。
- `--stage`：一镜一个，按顺序可选 `pouch_standing`、`pouch_in_hand`、`pouch_flat`、`pouch_pour_softgels`、`softgels_in_hand`、`take_softgels`、`hand_over_pouch`、`pouch_with_softgels_still`、`screen_page`、`ingredient`、`anatomy_gut`、`no_product`（对应关系见 [产品与动作](product-rules.md) 第 1 节）。
- 填【写…】时：每阶段含景别机位、产品动作（骨架固定句不改）、其余动作、**`大小参照：……`**（有自立袋或软胶囊必填，先比人脸再比最近实际物件，禁止比竞品）、"结束时……"收尾；【事件脚本】只写正向；不写画幅、秒数、厘米、勺子、滴管、撕；静音生成不写台词音色；五段写完整不删段。

保存提示词记录（`gpt_review_file`）：

```json
{"segment_id":"S001","review_source":"agent_prompt_record","status":"written","checks":{"source_frames_viewed":true,"product_rules_followed":true,"five_section_complete":true,"skeleton_product_parts_kept":true},"product_reference_assets":["…/pouch-views.png","…/pouch-hand-scale.png"],"final_seedance_prompt":"五段式全文（不含 # 注释行）"}
```

## 4. 提交 100x MiniMax H3、切点对齐与只找穿帮

`generation-manifest.json` 用 **schema_version 5**，每条 job 写 `prompt_source: "agent_five_section"`、`prompt_skeleton`、`gemini_prompt_file`、`gpt_review_file`、`reference_video`、`reference_video_receipt`、`resolution: "768p"`、`size: "9:16"`。视频生成**固定只走 100x 渠道**，默认 **`100x-minimax-h3` / `standard` / `768P`**（禁用外部 APIMART）。提交前程序强制校验五段式、大小参照与骨架一致性。

```text
PYTHON scripts/launch.py workflow.py generate RUN/generation-manifest.json --run RUN/generation --allow-submit --max-active 8
PYTHON scripts/launch.py align_shots.py CANDIDATE.mp4 --source SOURCE.mp4 --source-start START --source-end END --reference-receipt RUN/evidence/S001.reference.json --output RUN/qa/S001-aligned.mp4
PYTHON scripts/launch.py workflow.py prepare-frame-audit RUN/qa/S001-aligned.mp4 --run RUN/qa/audit/S001
```

- **按原片切点对齐**：生成模型照参考片镜头顺序生成，但各镜长短可能有偏差。镜头数一致时逐镜变速对齐原片切点；镜头数不同报 `shot_count_differs`，直接取原生成片并裁掉末尾定帧补齐秒数（`generated_end = 时长 − held_last_frame_seconds`）。`check_shots` 标记变速超 `0.6–1.6×` 的镜头，审片留意动作是否自然。
- Agent 用 `read_file` 看帧板（0.5 秒一帧、16 帧一板）及可疑成片，**只找穿帮**（[产品与动作](product-rules.md) 第 5 节）。

## 5. 有穿帮：只重做那一个镜头

每段默认一次付费生成。首生有穿帮时，**只把出问题的那一镜单独重生成**（同一处最多 3 次）再接回首生：
- 用 `--source-start/--source-end` 单独截出该镜头，按 1–3 节出参考片、骨架与提示词，以新 job（如 `S004-1-R1`）提交，并修正诱因：
  - **3D 动画/深肤色掌心软胶囊特写串入写实浅肤色人手穿帮**：当原片为 3D 动画深肤色人物且挂载 `softgels-hand.png` 发生手部肤色/画风串台时，单镜重制并让 `@视频1` 原片双手同时握住 NutriSecret 自立袋与 2 粒软胶囊（`pouch_and_softgels`），同时在提示词强锚定人物肤色、袖口与 3D 动画质感。
  - **顽固漏换 / 翻面穿帮**（倾斜倒粒、微距、远景或纯桌面静物袋）：单镜拆出并**改用 `pouch_views_only`**（仅挂无手正反面主图，避免手持比例图或软胶囊图干扰或诱发翻到深绿背面），同时在提示词里显式点出 NutriSecret 正面识别锚点——深橄榄绿左右边框、绿底 `OLIVE LEAF` 与橙底 `GINGER` 横条、深橄榄绿 `8,500 mg` 标签条。
- **局部拼回严禁使用带原字幕源片**：用 ffmpeg 按帧拼回其余好帧时，若段内穿插无需重做的无产品镜头，**保留子段必须切自已去字幕的 `.reference.mp4`**（绝不可切自原片 `S###-target.mp4`），否则回剪阶段 `caption_render` 会在原字幕上叠加第二层字幕造成重影；更优做法是在 Stage 1 锁边时就不要跨越 `>=1.5s` 的无产品镜头合并段落。
- 道具上残留旧品牌字（如手机页页头照搬 `LYMPHORIA`）属于文字问题，用 `brand_text_fix.py CLIP --old LYMPHORIA --new "NutriSecret Shop" --icon-left` 改字，不重做、不贴图。
- 3 次后仍有瑕疵的如实记进 `known_defects`，不假装通过。

## 6. 审片记录、编辑计划与渲染母版

在 `RUN/visual-review.json`（`visual-review-v1`）记录每段结论，编辑计划 `RUN/edit-plan.json` 含 `source_video` 与 `replacements`，所有替换项拼接后必须正好覆盖每个检测锁定区间：

```text
PYTHON scripts/launch.py workflow.py render RUN/edit-plan.json --output RUN/visual-master.mp4
```

最后登记 `visual-gate-v2`（`edit_plan`、`review`、`visual_master`、`visual_master_report`）。
