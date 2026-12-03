# 音乐剧-lymphoria淋巴换NutriSecret牛至油（Antigravity 插件）

把英语或西语的 **Lymphoria 淋巴排毒滴剂音乐剧广告**跨品类换成 **NutriSecret® Oil of Oregano（4合1牛至油软胶囊，300 Softgels，8,500 mg Equivalent）** 成片。看片、听音、写五段式提示词与终审均由 Antigravity Agent 原生完成（零外部 Gemini 调用），视频生成走 100x `100x-minimax-h3`（`standard` / `768P` / `9:16`），跨品类唱词重构走 APIMART Suno 短窗嫁接 + 出窗修音，字幕走像素 IoU 标定重绘。

完整流程见 [SKILL.md](skills/lymphoria-oregano-song-swap/SKILL.md)。

## 一键安装

需要先装好 Antigravity 和 Git。在终端运行下面一条命令即可安装（无需重启）：

macOS / Linux：

```bash
git clone https://github.com/894905407zs-wq/lymphoria-oregano-song-swap.git ~/.gemini/config/plugins/lymphoria-oregano-song-swap
```

Windows（PowerShell）：

```powershell
git clone https://github.com/894905407zs-wq/lymphoria-oregano-song-swap.git "$env:USERPROFILE\.gemini\config\plugins\lymphoria-oregano-song-swap"
```

安装后可在 Antigravity 的 Customizations 页面看到 **音乐剧-lymphoria淋巴换NutriSecret牛至油**，在对话中直接说“用 音乐剧-lymphoria淋巴换NutriSecret牛至油 处理这条原片”即可调用。

## 更新与卸载

更新到最新版：

```bash
git -C ~/.gemini/config/plugins/lymphoria-oregano-song-swap pull
```

卸载：在 Antigravity 的 Customizations 页面卸载，或直接删除 `~/.gemini/config/plugins/lymphoria-oregano-song-swap` 文件夹。

## 内置参考图与资产（随仓库完整附带，开箱即用）

仓库已完整内置所有 NutriSecret 牛至油参考图、Lymphoria 滴瓶检测锚点与字体（位于 `skills/lymphoria-oregano-song-swap/assets/`，并由 `assets/manifest.json` SHA256 校验保护）：

| 资产路径 | 用途 |
|---|---|
| `assets/product/pouch-views.png` | 无手正面 + 背面拼接参考图（深橄榄绿配米白正面 NutriSecret 300 粒自立袋） |
| `assets/product/pouch-hand-scale.png` | 实拍真手持袋正反面比例参考图 |
| `assets/product/softgels-hand.png` | 掌心 2 粒琥珀色软胶囊实拍参考图 |
| `assets/nutrisecret-product-detail-page.png` | 手机屏幕下单详情页参考图 |
| `assets/nutrisecret-formula.png` | 产品成分表参考图 |
| `assets/detection/lymphoria-anchor.png`、`assets/competitors/lymphoria-bottle-source.jpg`、`assets/competitors/lymphoria-dropper-source.jpg` | Lymphoria 棕色滴剂瓶与滴管检测锚点（仅用于识别与残留质检，绝不送入生成） |
| `assets/fonts/LiberationSans-Bold.ttf` | 烧时间码、审计与字幕辅助字体 |
| `assets/product-profile.json`、`assets/manifest.json` | 产品规则与资产完整性清单 |

## 首次使用前准备

首次跑片前在本机初始化运行环境（密钥、虚拟环境与模型缓存不随仓库分发）：

| 需要什么 | 用途 | 怎么准备 |
|---|---|---|
| Python 3.10 或更新 | 运行脚本 | 运行一次 `python3 scripts/bootstrap.py`，自动建私有 `.venv` 并准备依赖、FFmpeg 与 Whisper 模型 |
| Demucs（可选推荐） | `audio_seam_polish.py` Suno 出窗人声/伴奏分离精修 | `.venv/bin/pip install demucs` |
| Node.js | 100x 客户端 | 自行安装 |
| 100x MCP 插件和账号 | 视频生成（付费） | 按 [kezd088/100x-mcp](https://github.com/kezd088/100x-mcp) 安装并登录（默认 `~/.codex/plugin-sources/100x-mcp`，或设 `X100_PLUGIN`） |
| APIMART 密钥 | Suno 改词嫁接（付费） | 运行 `scripts/credentials.py set apimart` 存入系统钥匙串 |

初始化命令（在 `skills/lymphoria-oregano-song-swap` 目录下运行）：

macOS / Linux：

```bash
python3 scripts/bootstrap.py --non-interactive --skip-credentials
.venv/bin/pip install demucs
python3 scripts/credentials.py set apimart
.venv/bin/python scripts/launch.py workflow.py doctor
```

Windows（PowerShell）：

```powershell
py -3 scripts\bootstrap.py --non-interactive --skip-credentials
.venv\Scripts\python.exe -m pip install demucs
py -3 scripts\credentials.py set apimart
.venv\Scripts\python.exe scripts\launch.py workflow.py doctor
```

详见 [portable-setup.md](skills/lymphoria-oregano-song-swap/references/portable-setup.md)、[api-and-credentials.md](skills/lymphoria-oregano-song-swap/references/api-and-credentials.md) 与 [THIRD_PARTY_NOTICES.md](skills/lymphoria-oregano-song-swap/THIRD_PARTY_NOTICES.md)。
