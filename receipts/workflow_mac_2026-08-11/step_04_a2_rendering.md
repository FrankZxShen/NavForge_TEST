# 卡 39 · Step 04 · A2 CG-DATA 渲染与数据必修项

- 时间：2026-08-11（Asia/Singapore）
- 状态：**PASS**
- 输出：`$WORK/CG-DATA-RT`
- 场景：**75/75**（train 60 / val 15）
- seed：**80**（75 个 seed 0，加 5 个试点 seed 1）
- 渲染失败：**0**
- 执行纪律：一个 episode 一个 THOR 进程；失败会单独记账并继续。

## 渲染契约

- 分辨率：512×512，逐帧硬校验。
- FOV：请求 120°，metadata 逐帧读回 120°。
- 三视角：`[(0, ""), (-120, "_120"), (120, "_-120")]`。
- 相机世界坐标 y：约 1.576 m，对应工作流 1.5 m 传感器口径。
- 标签：实例分割真值 `seg`，未用会穿透遮挡的投影结果充当最终标签。
- `house_id`：80/80 来自 corpus manifest；空 hash 0；不同 house_id 75。

## 首批 5 场景 × 2 seed

第一次试点如实得到 8/11：类别名级可见性会被同类另一实例空过，且 projection 标签造成
起点目标可见率虚高。修正为精确 `objectId` 可见性、最近真实可视终点和 seg 标签后，
10/10 episode 全部成功，SAGE 数据闸门全过。

## ★ 答案位置随机置换

SAGE 原逻辑虽先 shuffle，但随后按 Frontier/Memory 分组重新从 0 编号，答案是组内唯一项
时仍会恒为 0。本轮保留 shuffle 后的全局 0–3 ID，分组展示不再重编号。

直接抽样 SAGE 最终 prompt 生成路径的 1322 个样本：

| GT 索引 | 数量 | 占比 |
|---:|---:|---:|
| 0 | 342 | 0.2587 |
| 1 | 315 | 0.2383 |
| 2 | 356 | 0.2693 |
| 3 | 309 | 0.2337 |

- 均匀期望：每项 330.5。
- `n_distinct_gt = 4`。
- `top_index_share = 0.2693`。
- Frontier / Memory：661 / 661。

## ★ 目标类别打散

- 类别数：12。
- `top_goal_share = 0.1073`（要求 ≤0.35）。
- `goal_balance_ok = 1`。
- 目标来自各场景实际存在且经实例分割确认可见的类别；优先级按 episode 在 12 类间轮换。

## 总验收

- SAGE NavDataset：train 900 / val 422；11 条核心闸门 PASS，house split 附加闸门 PASS。
- `derive_facts` 原始语料 split：
  - `n_train_samples = 1100`
  - `n_val_samples = 222`
  - `n_train_houses = 60`
  - `n_val_houses = 15`
  - `disjoint = 1`
  - `contradictions = []`
- 起点可见目标比例：0.0875。

全量首验曾发现 6 条轨迹先经过比终点更近的位置；没有放宽闸门，而是限制路径在
“距目标不小于真实可视终点距离”的可达子图中规划。只重渲这 6 条后，总验收通过。
