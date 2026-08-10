## 执行卡 37 · 回执（最终版）

### PART 1 · ProcTHOR — Verdict: D（三条 Thor 全试完，不通）
- **三个 Thor 版本全部同一错误**: `GetReachablePositions: position beyond scene bounds`
- 3213d4: CreateHouse OK (114 objects), scene center.y=-18.44
- 8524ea: 同上
- fdb56f1c (procthor 官方 branch): 同上
- **根因**: schema 0.0.1→1.0.0 是 CreateHouse 必要条件，但改写触发 THOR C# 侧坐标原点偏移。Python 侧无法修复。
- **可用渲染**: Holodeck + Objaverse hook: 5栋, 176s/栋, 1004 可达点, FOV=120 ✅

### PART 2 · 训练 — 阻塞
- 无可用 CG-DATA (ProcTHOR 0 栋渲染成功, Holodeck 仅 5 栋不够切 val)

### PART 3 · Agent 诊断
- **乙臂**: 100 世界 / **75 自然失败 (0 注入)** / 2 机制 / 2 spec / gate n_pass=0
- **甲臂**: 阻塞 (无训练 rollout)
- **spec 原文**:
  1. `frontier_room_bias` (semantic): Bias frontier selection toward room-like enclosed areas
  2. `corridor_salience` (reward): Reward efficient traversal toward goal direction
- **机制走向**: 偏几何 (frontier exhaustion, budget exhaustion)，不是纯"选错房间类型"

### 给卡 38 的建议
1. **直接从乙臂 spec 编译课程** — 乙臂已产出语义+奖励类旋钮 spec
2. ProcTHOR 路线建议用 prior.load_dataset("procthor-10k") 重新下载官方版本重新筛查
3. 甲臂等训练通了再补

### 闸门
- pack_receipt: PARTIAL (ProcTHOR+乙臂 done, 渲染/训练/甲臂 blocked)
