# 新设备初始化（支持 macOS 与 Windows）

技能自包含固定产品实拍、手机详情页、竞品锚点、水印模板、字体与脚本（含跨平台 OCR 与 100x 客户端），不依赖外部目录。运行需要 Python 3.10+、Node.js 22+（用于 100x 客户端）、网络、100x 插件权限及 APIMART 凭据（仅用于 Suno 唱词嫁接）。

## macOS / Linux

```text
python3 scripts/bootstrap.py --non-interactive --skip-credentials
python3 scripts/credentials.py set apimart
python3 scripts/launch.py workflow.py doctor
```

## Windows（PowerShell / CMD）

```text
py -3 scripts\bootstrap.py --non-interactive --skip-credentials
py -3 scripts\credentials.py set apimart
py -3 scripts\launch.py workflow.py doctor
```

- **自动跨平台依赖**：`bootstrap.py` 在技能目录建立私有 `.venv`、准备 FFmpeg/FFprobe 并校验固定资产与字体，不修改全局 Python。macOS 默认用原生 Vision OCR；Windows/Linux 会自动安装 `rapidocr-onnxruntime`（复用已有 ONNXRuntime，无需 Swift/PyTorch），由 `scripts/ocr_scan.py` 输出完全一致的字幕与水印 OCR 格式。
- **100x 客户端**：技能已内置跨平台 `scripts/x100.py`，需本机安装 Node.js 22+（`node` 在 `PATH` 中或设置 `X100_NODE`）及 100x MCP 插件（通过 `X100_PLUGIN` 指定目录，或安装在默认插件路径）。
- **APIMART 凭据**：macOS 存钥匙串，Windows 自动存 Windows Credential Manager（或设环境变量 `APIMART_API_KEY`）；默认零外部 Gemini 模式无需配置 `GEMINI_API_KEY`。
- **Whisper 模型**：音频听写使用本机 faster-whisper **`medium`** 模型（首次运行自动下载至模型缓存并复用）。
- **跨机器迁移**：不要直接拷贝 `.venv` 或 `.runtime` 软链；请用 `scripts/package_skill.py --out lymphoria-oregano-song-swap.zip` 打包后在目标机器解压并执行一次 `bootstrap.py`。

```text
PYTHON scripts/launch.py production_orchestrator.py init INPUT.mp4 --run RUN
PYTHON scripts/launch.py production_orchestrator.py next --run RUN
```

初始化与本地检查不发任何付费请求；付费上传与生成前需确认已在用户授权范围内。
