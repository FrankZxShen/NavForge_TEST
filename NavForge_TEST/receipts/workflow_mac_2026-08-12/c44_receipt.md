## mac 卡 44 · 回执

### ① 渲图

- 渲了 9,450 张（18 条失败 episode × 1,058 决策 × 每个记录的候选 frontier）｜512×512、FOV=120、JPEG quality 85｜`$WORK/c44_frames_index.json` 记录 9,450/9,450 完成、错误 0。
- 从 `$WORK/c43_episodes.jsonl` 的已记录 pose 补渲；未重跑导航。

### ② ★ 用图重跑归因

- 1,058 次决策级多视图调用，随后 18 次整轨迹归因、1 次聚类、以及开/关 thinking 各 3 条抽检。决策调用均为 `enable_thinking=false`，最终 API 失败 0。
- 决策调用的实测平均时延约 10.4 s/次（单次先验试点）；服务端未在视觉响应中返 token usage，故不伪造 token/次或精确费用。`enable_thinking=false` 且完整费用远低于 ¥30 成本刹车。
- **开/关 thinking 各 3 条质量对比：** 两组均返回合法 JSON；开 thinking 更常写出全局路线/目标，关 thinking 更短、更贴近局部候选图；按卡要求，全量使用关闭思考模式。原始配对结果在 `$WORK/c44_thinking_ab.json`。
- **聚出 3 类失败原因，逐条原文：**
  1. `Agent enters incorrect adjacent rooms (dead-ends, side rooms, or wrong functional areas) and fails to return to the correct path or target location.`
     - scene_recipe 原文：`Hallways with multiple side rooms, dead ends, and open doorways leading to various functional spaces.`（14 words）
  2. `Agent misorients by facing blank walls, windows, or interior furniture instead of navigating through visible doorways or toward the target object.`
     - scene_recipe 原文：`Rooms with open doorways, large windows, and interior furniture where the target is in an adjacent space or specific corner.`（19 words）
  3. `Agent remains trapped within a single room or suite, failing to exit or orient correctly despite the target being visible or nearby.`
     - scene_recipe 原文：`Bedrooms or studios connected to other rooms, containing the target object within the same suite or adjacent area.`（18 words）
- **和卡 43 三类相比，出现“走错房间类型” = 有。** 第一类原文明确包含 `wrong functional areas`；这是视觉输入后出现的房间/功能区混淆，不是对卡 43 类别的预设复述。

### ③ 定向生成 + 打包

- 短 recipe 生成成功率 14/15（卡 43 为 7/15）；唯一失败保留原始 `floor_plan` 错误：`No vertex of a room can be inside another room.`
- 退化场景剔除 3 栋（两个单点可达图、一个 `GetReachablePositions` 越界）｜场景包 191 MB on disk（资产 184.0 MB）｜`scene_pack check = PASS`，14 scenes、0 missing assets。
- 成功场景均立即 `corpus add --tag c44_targeted`；凭据未入仓库、回执或日志。

