# 固定资产与用途隔离

所有固定参考都在本技能 `assets/` 目录中，由 `assets/manifest.json` 列出并逐个校验 SHA256。严禁寻找外部临时目录或旧任务素材；先由 `asset_registry.py` 校验，缺失或损坏时立即报错，不静默替换。

| 用途 | 内置资产 |
|---|---|
| 自立袋外观（无手正反面） | `product/pouch-views.png`（无手清晰正反面图，生成时固定仅取左侧正面） |
| 自立袋手持比例（真手拿袋） | `product/pouch-hand-scale.png`（真手手持正反面灰底图，仅管袋身与手掌的比例和握法；3D/深肤色画面严禁借用图中写实浅肤色人手） |
| 琥珀软胶囊特写 | `product/softgels-hand.png`（掌心两枚半透明琥珀金色椭圆形软胶囊；3D/深肤色画面严禁借用图中写实浅肤色人手） |
| 成分表事实证据 | `nutrisecret-formula.png`（清晰 Supplement Facts，仅供核对不直接作包装生成参考） |
| 手机商品页重拍 | `nutrisecret-product-detail-page.png`（TikTok Shop `NutriSecret Shop` 商品详情页） |
| 竞品识别与残留质检 | `competitors/lymphoria-bottle-source.jpg`、`competitors/lymphoria-dropper-source.jpg` |
| 原片检测锚点 | `detection/lymphoria-anchor.png` + `detection/gemini-prompt.txt` |
| 品牌、规格、成分、跨品类改词与动作事实 | `product-profile.json` |
| 检测时间码与审计图字体 | `fonts/LiberationSans-Bold.ttf`（仅用于检测烧码与审计，不用于成片补字幕） |

## 隔离规则

- 竞品锚点与 Lymphoria 竞品 JPG 仅用于检测和残留质检，**严禁送入视频生成模型**（脚本按内容哈希拦截，改文件名也无法绕过）。
- 若用户额外提供“仅用于推理产品与人脸实际大小比例”的实拍图，**严禁送入视频生成 `image_urls`**，只将比例结论写入提示词 `大小参照：`。
- 仅识别竞品包装、滴管、标志、竞品商品页与绿色淋巴管网透视动画；角色与场景截图始终从本片当前段提取，不从固定产品图继承手部、桌面或背景。
- 产品外观实拍按 `--product-form`（`pouch` / `pouch_views_only` / `softgels` / `pouch_and_softgels` / `pouch_views_and_softgels` / `screen_page` / `ingredients`）自动加载；成分名与剂量事实以 `product-profile.json` 为准，不自行编造未印刷的功效或素食宣称（本品软胶囊壳含牛明胶）。
- 原片检测与单段画面事实均由当前 Agent 通过 `read_file` 原生看片完成，并用 `--import-candidates` / `--import-facts` 绑定缓存。
