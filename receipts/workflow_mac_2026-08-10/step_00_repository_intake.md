# Step 00 · 仓库阅读与执行边界回执

- 时间：2026-08-10T23:29:36+0800
- 状态：**PASS**
- 分支：`navforge/full-snapshot-2026-08-10`
- 起始提交：`1df6ef2`
- 起始工作树：干净

## 已完整阅读

- `README.md`
- `GOALS.md`
- `WORKFLOW_MAC.md`
- 当前最新执行卡 `cards/UBUNTU_RUN_CARD_38A_2026-08-10.md`
- 当前最新执行卡 `cards/UBUNTU_RUN_CARD_38B_2026-08-10.md`
- 最近回执 `receipts/navforge_card37c5_receipt/c37_receipt.md`

## 执行结论

1. 当前机器走 `WORKFLOW_MAC.md`，承担 A 离线采数、C 导航验证与栅格对照；不在 mac 上执行 GRPO 训练。
2. 第一硬闸门是 0.2 自测；低于文档基线时不得进入真实后端放量。
3. R0/R0.5 的近期目标是修数据缺陷，并让 THOR/SPEAR 分别通过 `intervene_api --conformance`，以 10/10 先到者作为主力后端。
4. 不修改 `reference_body.py`、SAGE 源码、冻结先验或闸门阈值；本轮没有触碰这些文件。
5. 每一步在本目录追加独立回执，保留命令、关键输出、判定与阻塞项。

