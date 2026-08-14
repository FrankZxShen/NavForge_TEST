# 卡 40 · Step 05 · 甲-3 S1/S2 同屋配对干预

- 时间：2026-08-11（Asia/Singapore）
- 状态：**执行 PASS；S2 的 `office` 房型约束为明确 shortfall**。
- 结构化产物：`$WORK/c40_paired_interventions.json`（704,493 bytes，SHA-256 `1a1de020e96395129c822d5f59c167d8dc9962312d3d2b8898e1591d2484a249`）。
- 输入：卡 37 的 S1/S2 两条 spec；ProcTHOR corpus tag `pt_scenes`。

## 同屋三臂与动作真实性

- 两条 spec 各 20 栋，共 **40 组**；每组 control / treatment / placebo 三臂，共 **120/120** 臂成功。
- 每个 arm 行都显式写入 `house_id`；40/40 组的三臂 ID 相同，40 个 ID 全部可在 corpus manifest 的 `pt_scenes` 中回查。
- 对照臂不改世界；处理和安慰剂都调用 `env.apply_spec()`，实际执行 spawn、移动既有目标并重建可达图，不是从池中换房。
- 40/40 个处理臂的 `semantic_objects()` 数量发生变化；40/40 个处理臂的 `reachable()` 发生变化。
- `ignored_keys=[]`；没有扩充或调低任何闸门。

## 安慰剂与强度配对

- 安慰剂由 `knob_dsl_semantic.derive_placebo` 生成：处理目标 `Toilet`，安慰剂目标 `Chair`；房间组成保持一致。
- S1 每个处理/安慰剂臂：实际 spawn 3 个物体、移动 1 个既有目标 **1.0 m**。
- S2 每个处理/安慰剂臂：实际 spawn 9 个物体、移动 1 个既有目标 **1.0 m**。
- 汇总：处理与安慰剂各 spawn **240**、各移动 **40** 次；**40/40 组强度完全可比**。
- `n_spawn_failures=151` 是 THOR 对静态 prefab 的失败尝试；编译器只在同一锚点、本臂闭合类别池内重试。最终没有少动作，也没有据此筛房。

## S2 房间语义与边界

- 家具锚点由 ProcTHOR `floorPolygon` 与 `reachable()` 联合确定，实际落在卧室、厨房、客厅内部；不再用全屋量化点冒充房间干预。
- 每栋实现 3×卧室、3×厨房、3×客厅家具签名，共 9 个 room-aware spawn。
- 官方 ProcTHOR-10K 本批房屋没有 `office` 房型，因此 S2 请求的第四类房间在 **20/20** 组均记为 `room_constraint_shortfalls.office`；请求 12、实际 9，未用别的房型替代，也未隐瞒为完整四房型实现。

## 代码与冻结审计

- `intervene_api.apply_spec` 现在把闭合 generation vocabulary 落成真实操作；`ThorBackend` 支持移动 `list_objects()` 返回的既有物体，并提供只用于编译的 ProcTHOR 房间锚点。
- `intervene_api --selftest`：契约 **11/11 PASS**；配对 runner 自测 PASS。
- `reference_body.py` 与 SAGE 均未修改。
