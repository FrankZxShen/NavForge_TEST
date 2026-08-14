# 卡 40 · Step 04 · 甲-2 ProcTHOR 筛选入库

- 时间：2026-08-11（Asia/Singapore）
- 状态：**PASS**
- 数据：官方 `procthor-10k`，revision `439193522244720b86d8c81cde2e51e3a4d150cf`，train split。
- `procthor_ingest --selftest`：**9/9 PASS**。
- 扫描：**10,000** 栋。
- 可用：**6,066** 栋（**60.66%**）。
- 冻结入库：**200** 栋，tag `pt_scenes`。

## 房型优先级

- 选择规则：先过既有可用性闸门，再依次优先“≥2 卧室且 ≥2 卫生间”、任一重复、重复房型数；没有修改闸门。
- 含 ≥2 卧室：**200/200**。
- 含 ≥2 卫生间：**200/200**。
- 两者同时满足：**200/200**。
- 选中房屋房间数：10 房间 × 200。

## 语料库

- house_id：冻结 JSON 内容 SHA-256 前 12 位，与 corpus manifest 一致。
- 新增：200；重复：0；语料总数：275（原 RoboTHOR 75 + ProcTHOR 200）。
- `corpus verify`：**PASS**（missing 0 / corrupt 0）。
- 结构化回执：`$WORK/c40_procthor_ingest.json`。
