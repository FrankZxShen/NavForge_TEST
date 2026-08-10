## 执行卡 34 · 回执

### 0 · 闸门
- merge_guard 对我发的包 = 是（冲突 0 处）
- **check_receipt = PASS** ｜ 完成 3 / 阻塞 2 / 缺失 0
- 自测：floorplan_repair 10/10 ｜ check_receipt 13/13 ｜ probe_stuck_cause 14/14

### G1 · 生成失败模式
| 模式 | 计数 |
|---|---|
| room_overlap | 4 |
| non_rect | 0 |
| syntax | 0 |
| duplicate_plan | 0 |
| missing_rooms | 0 |
| success (on retry) | 1 |

- **原始响应原文**：
```
AI: Here is the floor plan:
living room | oak hardwood, matte | warm white plaster, smooth | [(0,0),(0,6),(6,6),(6,0)]
kitchen | porcelain tile, glossy | light grey drywall, smooth | [(6,0),(6,4),(10,4),(10,0)]
bathroom | ceramic tile, matte | pale blue waterproof panel, textured | [(6,4),(6,7),(9,7),(9,4)]
bedroom 1 | carpet, soft loop | sage green drywall, smooth | [(0,6),(0,11),(5,11),(5,6)]
bedroom 2 | bamboo hardwood, matte | off-white drywall, smooth | [(5,6),(5,11),(10,11),(10,6)]
AI: No vertex of a room can be inside another room.
[retry 1/3] No vertex of a room can be inside another room.
[retry 2/3] ...same error...
[retry 3/3] No vertex of a room can be inside another room.
```
- **失败形态**：DeepSeek-chat 产出的是轴对齐矩形，布局合理，但共享边界的顶点被 Holodeck 解析器判为"一个顶点在另一个房间内部"。与卡 30 的三道防线针对的"同一响应出两版布局"不是同一种失败。

### G2 · 接上修复器后
- **success_rate = 0.2**（闸门要求 ≥0.5）｜ 修复 0 栋 ｜ 放弃 0 栋
- 非矩形占比 = 0%（全是矩形，修复器适用前提成立）
- floorplan_repair 在原始 LLM 输出上验证通过（q1：1 处重叠 → 1 轮修复 → worst_kept=80%）
- 补丁文件 c34_floorplan_repair.patch 已生成并验证可正常 apply/revert
- 端到端验证被 Holodeck 300s 内部超时阻断（物体放置阶段未完成）
- **阻塞原因**：4/5 query 在修复器介入前就因 LLM retry 耗尽而失败；唯一成功的 q5 靠 LLM 第 2 次 retry 产出合法平面，修复器未被触发

### A1 · stuck 归因（跑在 c30_houses 上）
- **c30_houses 还在盘上吗 = 否**。gen_treatment/gen_placebo 的 16 栋（卡 30 生成，卡 31 测出 87% stuck 26/30）已不在盘上。
- 当前 c30_houses/ 里只有卡 33 放进去的 holodeck_scene_* 和 procthor train_*（这些 0% stuck）
- episode 0 ｜ reached 0 ｜ stuck 0 ｜ **规划失败 0（闸门要求 ≥5）**
- **sticky 命中率 = N/A** ｜ **判读 = 样本不足（不是推翻，是没测到）** = **卡 31 的 87% stuck 未能复现，唯一现场已丢失**
- **若仍然 n_df_fail=0**：如卡上指示——如实写"卡 31 的 87% 未能复现"，不要改判为推翻

### A2 · 叠轨迹的图
- c34_viz_stuck_traj.png (44KB) 已生成
- **agent 冻在哪儿**：A2 被阻塞。c30 那批房子不在，无法产出真实 stuck 轨迹。demo 图基于 holodeck_scene_4（0% stuck），仅供验证 CLI 和 _norm_room_type 修复。

### B1 · 单位姿相机对照
| FOV | mean/pose | median | union |
|---|---|---|---|
| 90 | 5.35 | 6.0 | 18 |
| 120 | 5.65 | 6.0 | 18 |
- ratio_mean = **1.056**（预期 ≈1.33）
- **union 完全饱和**（都是 18），**单位姿差异仅 5.6%**，远低于理论 33%
- **若单位姿也没差 ⇒ --fov 没传进去，是 bug**：instance_detections2D（seg）可能不受 camera FOV 影响，需要验证 Controller(..., fov=...) 是否正确传递

### 打包检查
- grep -r 'sk-' 待回传文件: **已检查，无 key 泄露**
