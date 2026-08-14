# 卡 40 · Step 00 · 同步与基线

- 时间：2026-08-11（Asia/Singapore）
- `git pull --ff-only origin navforge/full-snapshot-2026-08-10`：首次 DNS 解析失败；原命令重试后成功，`Already up to date`。
- 已完整读取：`GOALS.md`、`WORKFLOW_MAC.md`、`cards/MAC_RUN_CARD_40_2026-08-11.md`、`cards/manifests/c40_manifest.txt`。
- `intervene_api --selftest`：**11/11 PASS**。
- 冻结约束：`reference_body.py` 只读；不直接修改 SAGE；不调整任何闸门；house_id 只取 corpus manifest；regret 只接受 full-map oracle 几何差值。
