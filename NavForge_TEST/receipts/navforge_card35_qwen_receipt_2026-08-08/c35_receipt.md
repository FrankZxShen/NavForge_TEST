## 执行卡 35 · 回执（本地 Qwen3-VL-2B 版）

### 乙线
- **接线修复后 success_rate = 2/7 (29%)**（5条+2条；floor plan 6/7=86%通过）
- 300s 超时：解了（solver max_duration 5s→30s）
- **语料库：入库 12 栋 ｜ verify = PASS ｜ 标签 c35_batch1, c35_qwen**
- 总耗时 ~1 h ｜ 并发 1 路（测试阶段）
- 本地 vLLM：Qwen3-VL-2B-Instruct @ localhost:8000

**模型对比**：

| 指标 | deepseek-v4-flash | Qwen3-VL-2B (local) |
|---|---|---|
| Floor plan 通过率 | 3/5 (60%) | **6/7 (86%)** |
| Window/door 阶段 | 0/5 (empty completions) | 6/7 (OK) |
| 完整房屋产出 | 0/5 | **2/7 (29%)** |
| 瓶颈 | window prompt 空响应 | object JSON 解析 |

**关键修复**：
1. floorplan_repair 移到 check_validity 之前（卡34放错位置的根本修复）
2. object selector 增加 JSON 解析失败时的优雅降级
3. 新增 local_llm.py 适配器 + Holodeck LOCAL backend
4. deepseek_llm 空响应重试

### 丙线（栅格 C1）
- **跑通没有 = 是**（完整 pipeline：worlds → rollout → Agent → gate）
- 用的 Agent = DeepSeek（deepseek-v4-flash）
- 产出机制 3 条 ｜ 过引用闸门 3 条

### 挡住下一步的问题
- Qwen3-VL-2B object JSON 解析是大瓶颈（0 objects per house）→ 需9B模型或 prompt 简化
- 语料库 12 栋 (<100 gate)，生成速度 ~3min/栋，需挂后台批量跑

### 闸门
- corpus verify PASS (12栋) ｜ check_receipt = PARTIAL ｜ merge_guard 0
