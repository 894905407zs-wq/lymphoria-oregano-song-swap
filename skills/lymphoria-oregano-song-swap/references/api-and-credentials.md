# 接口与凭据接入

本技能采用清晰的服务分工，各渠道严禁混用或静默切换：

| 环节 | 服务渠道 | 说明 |
|---|---|---|
| 原片竞品/成分识别、单段画面事实、水印复核、音频选优与终审 | **Antigravity 原生 `read_file`**（零外部 API） | 默认完全不调用外部 Google Gemini / Flash / Aiberm，无需 `GEMINI_API_KEY` |
| 视频参考生成（换画面） | **仅 100x 渠道**（`--channel x100`） | 默认 **`100x-minimax-h3`** / **`standard`** / **`768P`** / `9:16` / `reference` 模式 / 4～15 整数秒；**禁用外部 APIMART 视频生成** |
| 唱词局部重唱嫁接（Suno） | **仅 APIMART**（`https://api.apimart.ai/v1`） | 仅由 `suno_graft.py` 调用，负责音频上传、`uploadTask` 与 `replaceMusic` |

## 凭据管理

密钥只通过环境变量或系统钥匙串读取，严禁写入明文文件、聊天记录、命令参数、日志或打包产物。

```text
PYTHON scripts/credentials.py set apimart
PYTHON scripts/credentials.py status all
```

- **100x 渠道**：通过本机 `x100` 客户端凭据接入（`X100_CLIENT_DIR` 或默认客户端目录），无需 APIMART Key。单段参考视频限制 **≤19 MB**（100x 硬上限 20 MB，预留余量）。
- **APIMART Suno**：读取 `APIMART_API_KEY` 或钥匙串 `apimart` 凭据。由 `suno_graft.py` 调用：
  1. `POST /uploads/audios?retention_days=3`（multipart，≤15 MB，返回公网 URL）
  2. `POST /music/generations/uploadTask`（仅传 `audioFilePath`；单次上传音频上限 8 分钟，超长视频按 [音频流程](audio-workflow.md) 切 `<8min` 无损段）
  3. `POST /music/generations/replaceMusic`（按改动窗口传 `task_id`、`audio_index=1`、`start_s`、`end_s`、`prompt`、`infill_lyrics`、`tags`、`audio_format=wav`）
  4. `GET /music/tasks/{task_id}` 轮询（结果在 `data.result.music[]`，`cost` 为美元）

## 付费与恢复守则

- `--allow-upload` / `--allow-submit` 仅在用户已授权范围内使用。
- 生成账本（`generation-ledger.json` / `graft-ledger.json`）负责幂等防重；中断后直接在原目录恢复，POST 结果不明时先核对远端状态，绝不以“网络重试”为由盲目二次付费。
- 单段内容重试最多 4 次（首次 + 3 次）；远端查询与重新下载不消耗尝试次数。服务故障（余额/权限/限流/接口报错）与内容不合格分开如实记录。
