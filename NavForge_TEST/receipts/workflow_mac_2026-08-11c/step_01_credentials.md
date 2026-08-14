# 卡 41 · Step 01 · 凭据归位

- 状态：**PASS**。
- 仓库内 `API_KEY.txt` 已移至 `~/.navforge/credentials`；源文件不再存在且从未被 git 跟踪。
- `~/.navforge` 权限 700；credentials 权限 600。
- 仓库只新增 `API_KEY.txt.example`，固定模型说明为 `qwen3.7-flash`。
- 共用加载器 `tools.stage_a.credentials` 只接受环境变量或 `~/.navforge/credentials`；机器回执不会序列化 key、key 哈希或 key 片段。
- 结构化产物：`$WORK/c41_credential_check.json`；检查 `ok=true`。
- 最终 secret scan 将在所有产物与回执写完后执行，避免后续步骤重新引入泄漏。
