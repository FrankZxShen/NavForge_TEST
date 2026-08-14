# 卡 40 · Step 03 · 甲-4 首次效率指标

- 时间：2026-08-11（Asia/Singapore）
- 状态：**PASS**
- 结构化产物：`$WORK/c40_efficiency.json`（9,355,074 bytes）
- 输入：corpus manifest 的 `pt_scenes`；**6 栋真实 ProcTHOR house dict / 36 条 ObjectNav episode**。
- `house_id`：全部为 corpus manifest 中的内容 SHA-256 前 12 位；6/6 可回查，`corpus verify=PASS`。
- 策略：冻结 `selection=semantic_v3`、`semantic_aggregation=max`，未等训练 checkpoint。

## 一级效率指标

以下为 36 条 episode 的算术均值；失败 episode 的 SPL 为 0，SR 单独报告。

| 指标 | 实算值 |
|---|---:|
| SPL | **0.200991** |
| SoftSPL | **0.226624** |
| path_ratio | **3.465365** |
| backtrack_rate | **0.321411** |
| wasted_steps | **11.166667** |
| SR | **0.388889** |

成功 episode 的 `path_ratio` 最小值为 1.0；ObjectNav oracle 分母是起点到任意同类目标的 1 m 成功区域的最短路径，不是到物体中心的路径。

## 几何 regret 与证据

- 定义严格为：`min_target geodesic(chosen_frontier, target) - min_candidate min_target geodesic(candidate_frontier, target)`。
- 这是 rollout 后才计算的 full-map oracle；**没有**从答对/答错推 regret，也没有把 `agent→frontier` 项混入本卡定义。
- 决策级记录：**2,226** 条；每条保留全部候选的 `frontier_to_goal_m`、选择分数、语义 multiplier/lift 与选择结果。
- `regret_positive=2188`；`regret_distinct_values=95`；最大 regret 42.25 m。
- 独立逐行审计：每条 `regret_m == chosen_frontier_to_goal_m - min(candidate frontier_to_goal_m)`，**2,226/2,226 PASS**。

## 执行边界与冻结审计

- 新增独立 runner：`code/tools/stage_a/thor_efficiency.py`。
- 房屋只通过 `corpus.read_manifest/verify` 解析；未 glob 房屋目录。
- 场景加载、可达点与语义对象只经 `intervene_api`；runner 不 import AI2-THOR，也不直接调用 `GetReachablePositions`。
- 冻结执行体在 THOR 返回的四邻域可达图上执行局部 collision step；full-map 图只在 episode 构造和 rollout 后评分使用。目标传感只在局部 1 m 成功区检查图连通，防止隔墙近邻误判成功。
- `reference_body.py` 未修改，运行与产物记录 SHA-256 均为 `e514efaf7990ccecd50de9c937c8a01925ddb344a17ff43a8b065a24a89c15b7`。
- 冻结 semantic prior SHA-256：`48cd8df1bf59d6c804f5342c9c3f3c4e76e965b66e179edf8dc20693a22301b4`。
- runner 自测：**6/6 PASS**；`selftest_body`：**43/43 PASS**；没有修改 SAGE 或任何闸门参数。

## 保真度边界

这是冻结 symbolic `semantic_v3` 在真实 ProcTHOR/THOR 可达图上的首次效率基线，不是训练后 checkpoint，也没有逐步运行视觉模型。局部位移是 THOR 四邻域图 action proxy；可达性与语义对象来自真实已加载场景，失败标签来自该执行 rollout。
