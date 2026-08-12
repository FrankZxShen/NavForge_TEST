## mac 卡 43 · 回执

### ① 场景生成
- 第一批 22 栋（30 次尝试）｜12 种房型组合｜单栋成功平均 3.04 min｜失败 8 栋（6 次房间重叠、2 次顶点包含，均为 floor_plan）
- corpus tag `c43_holodeck`，verify = PASS（全库 404 条，missing=0，corrupt=0）

### ② ObjectNav
- 19 栋 × 3 episode = 57 条｜成功 39 / 失败 18
- 另有 2 栋为单点可达图、1 栋 GetReachablePositions 越界；全部保留原始错误
- 目标类别取自 scene JSON 的 object_name = 是；房间取自 roomId = 是；THOR metadata 用于身份 = 否

### ③ ★ 失败原因
- 喂了 18 条失败轨迹给 qwen3.7-flash，18/18 合法 JSON
- 聚出 3 类失败原因，逐条原文与 scene_recipe 见 `step_03.md` 和 `$WORK/c43_failure_clusters.json`

### ④ 定向生成
- 按 3 类原因各尝试 5 栋，共成功 7 / 尝试 15｜corpus tag `c43_targeted`
- 各类成功数 1 / 3 / 3；失败均保留在 `$WORK/c43_generation.jsonl`

### ⑤ 交付
- 第一批包 259,526,103 bytes（22 scenes + 522 外置资产）｜定向包 151,280,119 bytes（7 scenes + 352 外置资产）｜两个 check 均通过
- 可完整记账的 qwen 调用下限 325 次 / 估算费用下限 ¥0.49；Holodeck 多进程房间 worker 的调用未回传 usage，故不伪造精确总数；远低于 ¥30 成本刹车
- 独立生成进程累计墙钟 1.73 h（另含导航、归因与打包）；key 未序列化
