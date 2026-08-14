# Step 02 · ProcTHOR / Qwen 成本试点

- 状态：完成
- 设计：verified corpus `pt_scenes`，1 个真哈希 house，1 条 ObjectNav episode。
- 模型：`qwen3.7-flash`；候选只序列化成英文文本；render 调用 0。
- 实测：19 次调用，输入 5430 token，输出 19 token，墙钟 57.985 秒。
- 全量外推：104 条 rollout，约 1976 次调用。
- 费用：约 0.213054 CNY；这是阿里云公开 `qwen-flash` 新加坡价的代理估算，公开页未列精确 `qwen3.7-flash` ID，故不是精确账单。
- 规模决定：成本不构成阻塞；保留四臂，holdout 固定为清单要求的 20 栋。
- 原始产物：`$WORK/c41_cost_pilot.json`。
- 凭据纪律：产物只含来源标签、模型、token/延迟；不含 key、请求头或响应原文。
