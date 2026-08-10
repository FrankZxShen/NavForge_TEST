# v8 设计草案：约束 DSL + 俯视图证据 + 低成本干预验证

> 2026-07-29 · 起因：PI 指出两个问题——**噪声大**、**Agent 难以理解真实意图**。
> 参考：SceneSmith(arXiv 2602.09153)、Holodeck(arXiv 2312.09067)。
> 状态：**草案，待 PI 拍板（涉及分阶段顺序调整，见 §4）**

---

## 0. 诊断：两个症状同一个病根

| 我们做的 | SceneSmith / Holodeck 做的 |
|---|---|
| 给 Agent 一张**标量特征表**（距离/格数/regret 米数） | SceneSmith 的 critic **看渲染图**；Holodeck 的 LLM **说空间关系** |
| Agent 输出**自由文本** `world_description` | Holodeck 输出**固定词表的空间约束**，求解器可满足/可拒绝；SceneSmith 的 designer 只能通过**工具集**行动 |
| **一次性**：包→LLM→检验→过/不过 | **迭代**：designer↔critic↔orchestrator，三路径含**回滚检查点** |
| 物理/结构可行性靠**预测** | SceneSmith 靠**事后处理**（非穿透投影 + 重力沉降），反应式而非预测式 |

**病根**：我们嘴上要的是**空间推理**，实际给的是**标量统计**；要的是**可执行的生成规格**，实际收的是**没有词表约束的散文**。
Agent 发明 `trap_frequency` 这种不存在的旋钮，不是它的错——**我们从没告诉过它生成器能做什么**。

## 0.1 更根本的一条：验证方式用错了

我们在**真实建筑**上验证机制。真实建筑是**固定、不可干预的样本**——只能观测相关，无法做干预。
于是我们在用**观察流行病学**的方法，研究一个本来**可以做随机对照实验**的问题。

→ 三轮 14 条机制 0 通过，**很可能不是"不存在机制"，而是"这件事没法用观察法确立"**。

---

## 1. 关键简化：验证 frontier 机制**不需要 3D**

这是本设计最省成本的一步。为测 frontier 选择机制，我们真正需要的只有：

| 需要 | 不需要 |
|---|---|
| 平面布局（房间/连通性/门宽） | 逼真资产 |
| 可通行栅格（≈navmesh） | 材质、光照、渲染 |
| 带类别标签的物体位置 | 物理仿真、可交互性 |

**而且：物体是我们自己摆的 → 类别是已知的 → 完全不需要 L2 检测**（连同它 20–30% 的误报一起消失）。

`stage_a/pathfinder_api.GridPathfinder` 已经提供与 habitat `PathFinder` **同一套接口**（`is_navigable / try_step / geodesic / snap_point / random_point`），且 `FrontierBody` 的 24 项自测正是在它上面跑通的。
→ **生成一个世界 ≈ 毫秒级**，对比 Infinigen 单场景 coarse 14–28 分钟。**干预验证从"太贵所以延后"变成"几乎免费"。**

⚠ **外部效度的诚实边界**：栅格世界上的结论不自动迁移到真实扫描。故分工是——
**机制从真实执行中提出（外部效度锚点）→ 在生成世界上做干预检验（因果强度）→ 冻结的旋钮再回到真实/UE 栈部署**。

---

## 2. 约束 DSL（Agent 唯一的输出词表）

学 Holodeck：**LLM 不输出坐标，输出约束**；求解器满足或拒绝。词表**闭合**，凡不在词表内的一律拒收。

```jsonc
{
  "spec_id": "S1",
  "addresses_mechanism": "M1",
  "layout": {
    "rooms": [                          // 房间 = 矩形；求解器负责摆位与不重叠
      {"id": "R1", "role": "start_room",  "area_m2": [9, 16],  "elongation": [1.0, 1.6]},
      {"id": "R2", "role": "target_room", "area_m2": [6, 12],  "elongation": [1.0, 2.0]},
      {"id": "R3", "role": "distractor",  "area_m2": [12, 25], "elongation": [1.0, 1.5]},
      {"id": "C1", "role": "corridor",    "area_m2": [6, 14],  "elongation": [3.0, 8.0]}
    ],
    "connections": [                    // 门 = 边；宽度是可控量
      {"a": "R1", "b": "C1", "door_width_m": [0.8, 1.0]},
      {"a": "C1", "b": "R3", "door_width_m": [1.2, 2.0]},
      {"a": "C1", "b": "R2", "door_width_m": [0.7, 0.9]}
    ],
    "forbid_connections": [{"a": "R1", "b": "R2"}]   // decoy 的表达方式
  },
  "objects": [                          // 学 Holodeck：只说关系，不说坐标
    {"category": "toilet", "in_room": "R2", "count": 1,
     "relations": [{"type": "against_wall"}, {"type": "far_from_door", "min_m": 1.5}]},
    {"category": "couch",  "in_room": "R3", "count": [1, 2],
     "relations": [{"type": "against_wall"}, {"type": "visible_from_room", "room": "C1"}]},
    {"category": "chair",  "in_room": "R3", "count": [2, 4],
     "relations": [{"type": "near", "target_category": "couch", "max_m": 2.0}]}
  ],
  "task": {"target_category": "toilet", "start_room": "R1"},
  "control_condition": {                // **必填**：除机制本身外全同的对照
    "modify": "connections",
    "add": [{"a": "R1", "b": "R2", "door_width_m": [0.8, 1.0]}]
  }
}
```

**词表（v8 冻结版，超出即拒收）**

| 类目 | 允许值 |
|---|---|
| `rooms[].role` | `start_room` / `target_room` / `distractor` / `corridor` / `filler` |
| 房间可控量 | `area_m2` / `elongation`（均为区间，求解器在区间内取值） |
| `connections` | `door_width_m` 区间；`forbid_connections` 表达"贴着但不通" |
| `objects[].relations[].type` | `against_wall` / `in_corner` / `room_center` / `near`(+`target_category`,`max_m`) / `far_from_door`(+`min_m`) / `visible_from_room`(+`room`) / `occluded_from_room`(+`room`) |
| `task` | `target_category`（须在受控家具表内）/ `start_room` |
| `control_condition` | 必填，且只允许改**一处** |

**为什么这样切**：每一项都对应我们**已经能算**的量——房间面积/细长度来自 `navgrid.region_profile`；门宽来自 `build_graph` 的 `gate_width_m`；`visible_from_room` 复用 `semantic_task.line_of_sight`；`forbid_connections` 就是 decoy 的本体。**Agent 说的每句话都能被执行、被拒绝、被度量。**

### 2.1 求解与拒绝（学 SceneSmith 的"反应式"）

不做预测式约束满足，做**生成 + 事后修复 + 拒绝**：
1. 房间矩形布局：随机取值 → 无重叠打包（简单装箱，失败重采样）；
2. 连通性：按 `connections` 开门；`forbid_connections` 强制不开；用区域图**验证**拓扑确实是要求的那样，否则丢弃；
3. 物体：按关系约束采样位置 → **事后修复**（推出墙内/重叠，类比 SceneSmith 的非穿透投影）；
4. 栅格化 → `GridPathfinder` → **可达性校验**（目标必须从起点可达，否则丢弃）。

**丢弃率会很高，不要紧——一个世界毫秒级。**

---

## 3. 俯视图证据（学 SceneSmith 的 critic）

Agent 现在只能看到 `| P1C19 | 7 | 1.0m / 2 | couch | ... |`。**换任何人类专家来也归纳不出空间机制。**

每个高 regret 决策渲染一张俯视 PNG：

| 图层 | 画法 | 是否决策时可观测 |
|---|---|---|
| 已知自由区 / 未知 / 已知障碍 | 三色底图 | ✅ |
| 已走轨迹 | 细线，起点标记 | ✅ |
| 机器人当前位置 | 实心点 | ✅ |
| **候选 frontier** | **编号圆圈**（编号与表格 `#` 一致） | ✅ |
| 已看见的物体 | 小方块 + 类别文字 | ✅ |
| **选中的候选** | 粗边框 | ✅ |
| **事后最优候选** | 虚线边框（**图注标明"机器人当时不知道"**） | ❌ 仅供理解 |
| 目标位置 | ✕（同上，虚线，标明事后） | ❌ 仅供理解 |

**给 VLM 的是「图 + 表」双通道**：图供空间推理，表供精确取值。二者的候选编号必须一致。

⚠ **事后信息在图上必须视觉可区分并在图注声明**，与 `POSTHOC_ONLY` 闸门一致——签名里出现它们仍然拒收。

---

## 4. 需要 PI 拍板：分阶段顺序

原计划 Stage A 过关才进 Stage B（生成器）。但 §0.1 的判断若成立，**这个门槛方向是反的**：
Stage A 在观察设置下可能根本过不了——不是方法错，是被要求用错误的手段证明一件事。

**建议**：把 Stage B 的**最小生成能力**（§1 的栅格世界，不是 Infinigen/UE 全栈）提前，
作为 **Stage A 的验证工具**，而不是 Stage A 的下游奖励。

**代价与风险（诚实）**
- 栅格世界 ≠ 真实扫描，外部效度靠"机制从真实执行中提出"来锚，不如全真实链条硬；
- 与 C3 的 real→calibrate→freeze→apply 方向有张力：这里是 propose-on-real → test-on-generated；
- 但 C1 本来就写着"诊断→**编译**→生成规格"——我们一直卡在诊断那一半，**正是因为生成那一半没建**，只好用观察验证顶替，噪声由此而来。

---

## 5. 落地顺序（若采纳）

1. `world_dsl.py`：DSL schema + 校验 + 求解器（房间打包 → 开门 → 摆物 → 栅格化 → 可达校验）
2. `topdown_render.py`：决策俯视图（matplotlib，无需 3D）
3. 证据包升级为「图 + 表」，`agent_diagnose` 走 VLM 多模态接口（qwen3.7-flash 支持图像输入）
4. `agent_diagnose` 的输出 schema 换成 §2 的 DSL；闸门加 schema 校验（超出词表即拒）
5. **干预检验**：按 spec 生成 N 个世界 + N 个 control，同一冻结 `FrontierBody` 跑，比 `regret_fraction`
6. 加 critic 循环（提议→生成→检验→反馈→修正，带回滚）

**预期收益**：噪声主要来自观察设置下的混杂；干预设置下混杂被**构造**掉，效应量应显著变大。

---
*关联：`idea.md` §7 D7（待拍板）、`research_log_2026-W31.md` §23、`code/tools/stage_a/a3_protocol.md`。*
