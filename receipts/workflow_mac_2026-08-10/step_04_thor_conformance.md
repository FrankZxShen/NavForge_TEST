# Step 04 · 0.3a THOR 后端回执

- 时间：2026-08-10
- 状态：**PASS（10/10，可当主力后端）**
- 场景：`FloorPlan_Train1_1`
- 环境：`thor-mac`，Python 3.10.20，AI2-THOR 5.0.0
- 构建：`OSXIntel64-f0825767cd50d69f666c7f282e54abfe58f1e917`
- 结构化结果：`thor_conformance.json`

## 0.3a 冒烟

| 项 | 实得 | 判定 |
|---|---:|---|
| reachable | 227 | PASS |
| FOV 读回 | 120.0° | PASS |
| objects | 44 | PASS |
| objectType | 有真实枚举；前 8 类为 AlarmClock / Apple / ArmChair / BaseballBat / BasketBall / Bed / Bottle / Bowl | PASS |

首次启动下载了 775 MB 官方 Intel macOS 构建，并通过 Rosetta 运行。

## 真实 conformance

| 检查 | 结果 |
|---|---|
| load | PASS |
| reachable_nonempty | PASS |
| geodesic_finite | PASS |
| list_objects_nonempty | PASS |
| objects_have_category | PASS |
| spawn | PASS |
| **spawned_in_semantics** | **PASS** |
| move | PASS |
| **intervention_changes_geodesic** | **PASS** |
| remove | PASS |

总计：**10/10**。

决定性干预诊断中，可达点由 227 降为 154；同一对端点的测地由 5.75 m 变为
`inf`。这说明 blocker 不只是视觉装饰，确实进入了适配器使用的可达图。

## A2 渲染 sanity

| 输出 | 实得 |
|---|---|
| RGB | 512×512×3，uint8，非零像素值 786432 |
| depth | 512×512，float32，中位 0.4879 m |
| instance seg | 512×512×3，uint8，4 个颜色 ID |
| FOV | 120.0° |

## 本步骤新增实现

- 新增 `code/tools/stage_a/intervene_thor.py`，实现契约的 load / reachable /
  geodesic / list / spawn / move / remove / rebuild / render / semantics。
- `intervene_api` 增加后端自己的 `conformance_spawn_category`。RoboTHOR 玩家构建没有
  Toilet 模板，因此 THOR 用场景必含且可复制的 `AlarmClock` 验证“spawn 后语义可见”；
  stub 仍使用 `toilet`。检查本身仍要求请求类别与语义表类别一致。
- RoboTHOR 玩家构建的 `CreateObjectOnFloor` / `CreateObjectAtLocation` 缺少运行时 prefab
  catalog，实际返回 variation 越界；改用官方 `SetObjectPoses` 复制场景内同类真实资产，
  同时保留所有已有可动物体。
- `wall_block` 是契约抽象类别，物理层使用场景内大型可碰撞家具复制体；语义层保留
  `wall_block` 逻辑类别。
- 对 `SetObjectPoses` 复制体调用 `RemoveFromScene` 会挂起；本实现使用官方
  `DisableObject` 作为逻辑 remove，使对象从渲染、碰撞和 metadata 中退出。此差异保留在
  结构化回执的 `remove_implementation` 字段，未被隐藏。
- 复验时试过 RoboTHOR 推荐的 `agentMode="locobot"`；当前 5.0 player 在该 action space
  中对 `SetObjectPoses` 返回 `Invalid action`，无法完成动态 spawn 契约。因此实现保持
  `WORKFLOW_MAC.md` 冒烟示例所用的默认 agent mode。geodesic 是基于可达点的四邻接图，
  不把结果解释为 LoCoBot 完整运动学评测。

## 结论

THOR 是本机第一个达到 10/10 的真实后端。0.3b 探测与最终 0.4 决策分别见
`step_05_spear_infinigen_probe.md` 和 `step_06_backend_selection.md`。
