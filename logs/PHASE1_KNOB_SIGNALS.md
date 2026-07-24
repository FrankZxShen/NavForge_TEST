# Phase 1 · 旋钮失败信号规格(每旋钮对准 M 的一个预测维度)

> 2026-07-22 · 选项 c 的正式产出 · 作者 Agent(经 PI「全宇宙最耀眼的夏小星」授意)
> 触发:EXP-021 发现"用一把尺子(stall)量所有旋钮"会误判 4/5 个旋钮 → 必须给每个旋钮定义**自己的**失败信号。
> 锚点:`idea.md` §C1(M 预测的 6 个结果维度)+ §4 主指标;不引入新科学主张,只把"旋钮→失败"这条映射精确化。
>
> **✅ PI 决策(2026-07-22,已拍板)**:
> 1. **舍弃 narrow 旋钮**——Route B 造不出窄门(门宽全局常量,EXP-021),不为它提前动 Route A;narrow 从旋钮集移除(不留 Phase 2)。
> 2. **Phase 1 收敛到 deadend + occlusion**(硬失败/卡停族,与现有 branch 流水线兼容)。
> 3. **hub / shortcut 延到 Phase 2**——需"效率测量层"(接 embodied_rollout 量路径比/回溯),Phase 1 不建。
> → 现役旋钮集:Phase 1 = {deadend✅, occlusion⏳};Phase 2 = {hub, shortcut};已弃 = {narrow}。

---

## 0. 一页纸速览

- **旋钮** = 世界生成器上一个可控拨盘,造出一种特定导航结构(dead-end/hub/narrow/shortcut/occlusion)。它是 C1「blindspot 驱动造什么世界」的**动作词汇表**。
- **失败信号** = 这个结构专门让机器人在 **M 的某一个预测维度**上栽的、可测量的失败表现。
- **核心原则**:`idea.md` §C1 说 **M 只预测 6 个 branch 级结果维度**:`goal-progress / dead-end / k步可达 / 碰撞风险 / 目标可见性 / region 类型`。**每个旋钮压测其中一个维度**;量旋钮时**必须量它对准的那个维度的失败信号**,不能一律量 stall(否则 narrow/shortcut/occlusion 会被误判为"0 失败=旋钮坏了")。
- **两类失败信号(重要二分)**:
  - **硬失败/卡停族**(dead-end、narrow、occlusion):"机器人物理上完不成这条 branch"。**当前 branch 流水线(euclid 意图 + step_toward stall + lookahead 可见性)能测**。
  - **软失败/效率族**(shortcut、hub):"机器人能完成、但绕远/走错"。**当前 euclid-意图框架测不出**——需要 policy/A* rollout 量 SPL/路径比/回溯(`embodied_rollout.py` 有此能力,Phase 1 尚未接进 branch 记分)。
- **Route B 能力边界(EXP-021 实测)**:floor_plan 只控**房间形状 + 门位置 + 连通性(拓扑)**,**不控门宽/家具**。→ 拓扑类旋钮(deadend/hub/shortcut)可 Route B;narrow(门宽)只能 Route A;occlusion(家具)best-effort。

---

## 1. 主规格表:旋钮 → M维度 → 失败信号 → 可行性 → 怎么逼机器人遇到它

| 旋钮 | 目标结构 | 压测 M 的维度 | 失败信号(可测量) | 对应 idea.md 主指标 | 失败族 | Route B 能造? | 怎么逼机器人遇到(Option A 类比) | 当前状态 |
|---|---|---|---|---|---|---|---|---|
| **dead-end** | 只有 1 门的口袋房 | `dead-end` | `is_dead_end`:step_toward 撞墙停滞≥2步(深在口袋、意图穿口袋墙) | 回溯率↑ / SR↓ | 硬/卡停 | ✅ 是 | DP 塞进口袋(度=1 leaf 房) | ✅ **已验证**(EXP-020,口袋 dead_end 0→4) |
| ~~**narrow**~~ | ~~净宽临界的窄通道~~ | ~~`碰撞风险`~~ | ~~碰撞/窄口卡停~~ | ~~碰撞率↑~~ | 硬/卡停 | ❌ 否(门宽全局常量) | — | ⛔ **已舍弃**(PI 2026-07-22):Route B 造不出,不动 Route A |
| **occlusion** | 目标被大件家具挡住视线 | `目标可见性` | 可达但语义分割里目标不可见(渲染视图被前景挡) | SR↓ / 可见性=否 | 硬/卡停 | ⚠ best-effort(家具阶段) | agent 拍朝目标视图,查目标ID在语义分割里在不在 | ✅ **已验证**(EXP-022,22/24 可达目标不可见;`occlusion_visibility.py`) |
| **shortcut** | 近路 open + 远路走廊成环 | `goal-progress`/可达效率 | 路径比/regret:实走路 ÷ 最优路;没发现近路=绕远 | SPL↓ / 路径比↑ | **软/效率** | ✅ 是(拓扑) | DP 一端、目标另一端,量走的是近路还是远路 | 🟡 **需新测量层**(euclid-stall 框架测不出,要 A* rollout 量路径比) |
| **hub** | 中心厅接 N(≥4)门 | `region 类型`/岔路 | 岔口走错/回溯:多分支处选错、来回折返,路径比↑ | 回溯率↑ / 路径比↑ | **软/效率**(亦有卡停成分) | ✅ 是(拓扑) | DP 在中心厅,意图射向各外围房(部分错开门→撞墙) | 🟡 **需新测量层**(同 shortcut;或退化用"撞墙 stall"近似,但那与 deadend 同机制、信息量低) |

> 表读法:**"失败族"是关键**——硬失败族的 3 个旋钮当前 branch 流水线就能测;软失败族的 2 个旋钮需要接入 A* rollout 的路径比/回溯度量(`embodied_rollout.py` 已有,未进 branch 记分卡)。

---

## 2. 为什么必须"一旋钮一信号"(用处)

M 预测 6 个维度,每个旋钮是"专门压测其中一个维度"的考题。若用同一个 stall 尺子量全部:
1. **误判**:narrow(碰撞)、shortcut(绕远)、occlusion(看不见)都不靠 stall 失败 → 量出"0 失败" → 冤枉旋钮坏了。
2. **拿不到 blindspot 原料**:blindspot = "M 在某维度上自信预测错"。要算某维度的 blindspot,必须有**那个维度的真值失败信号**去对比 M 的预测。失败信号 = 校验 M 的尺子;尺子对错了,blindspot 就算错。
3. **课程失焦**:C1 循环"blindspot 决定下一个造哪种结构"——不同结构对应不同维度的 blindspot,信号错则课程往错方向补世界。

**对推进实验的意义**:这张表是"5 场景批"不白跑的前提(否则 4/5 场景量错东西);也是把主线 **旋钮 → M 的 6 维预测 → 各维失败信号 → blindspot → 课程** 焊死的那一环——每个旋钮对准 M 的一个预测靶心。

---

## 3. 逐旋钮落地状态与下一步

### 3.1 dead-end —— ✅ 已打通
- Route B 造口袋房(度=1 leaf)、`--structural-regions` 把 DP 塞进口袋、euclid 意图穿口袋墙 → `is_dead_end` stall。EXP-020 口袋 dead_end 0→4。**这是硬失败族的样板,可直接复用。**

### 3.2 occlusion —— ⏳ 硬失败族,机制清楚待实现
- 失败信号=可见性(lookahead 里目标被前景截断),判据器已留可见性代理接口。
- 造法:户型只给"直路+目标",遮挡靠**多 seed 家具事后筛**(Route B 放不了遮挡物,见 workflow §4.5)。
- 下一步:跑几个 seed,用可见性代理筛出"可达但不可见"的样本即算该旋钮成立。**与 branch 流水线兼容,优先级中。**

### 3.3 narrow —— 🔴 阻塞(结构造不出)
- Route B 门宽是全局常量(EXP-021),42cm 窄门被生成成 ~140cm。**Route B 永远造不出窄道。**
- 出路二选一(需 PI 定):
  - (a) 用 Route A 改 `RoomConstants.door_width_ratio`(全局压窄所有门)——是 Phase 2 机制,提前动需评估副作用(所有门变窄)。
  - (b) Phase 1 暂时**搁置 narrow**,承认它不是 Route B 旋钮,留给 Phase 2。
- 失败信号已明确:碰撞率 / 窄口处 stall(将来结构造出后照此量)。

### 3.4 shortcut & hub —— 🟡 需要"效率测量层"
- 这两个是**软失败**:机器人能走到,但绕远(shortcut)/走错(hub),失败体现在**路径比/SPL/回溯率**,不是 stall。
- 当前 branch 框架(euclid 意图 + step_toward)是个 **stall 探测器**,测不出效率失败。
- 出路:接入 `embodied_rollout.py`(Phase 0 已有:agent 实走 A* 路径 + Recast 交叉验证)——从一端导航到另一端,量**实走路径 ÷ 最优路径**。这是 Phase 1 尚未建的测量层。
- 决策点:Phase 1 是否要为这 2 个旋钮建效率测量层?还是先只交付硬失败族(deadend/occlusion),软失败族随 Phase 2 的 π 训练一起?

---

## 4. 这对流水线的改动(交给实现)

1. **branch 记分卡要按旋钮量不同信号**,不能只有 `is_dead_end`。建议在 `build_branches`/probe 产出里补:碰撞标志(narrow)、目标可见性(occlusion,复用 lookahead)、路径比/回溯(shortcut/hub,需 rollout)。
2. **软失败族需接 `embodied_rollout.py`** 到 branch 记分(现在它是独立诊断脚本)。
3. **结构验证分两类**:拓扑类(deadend/hub/shortcut)用 `build_graph_from_floorplan`(dict 精确);**但门宽/家具类(narrow/occlusion)dict 判据 ≠ 生成实际,必须配单场景实测**(EXP-021 教训)。

---

## 5. PI 决策(已拍板 2026-07-22)与下一步

| 决策 | 结论 |
|---|---|
| narrow | ⛔ **舍弃**(Route B 造不出窄门,不动 Route A;从旋钮集移除) |
| shortcut / hub | ⏸ **延 Phase 2**(需效率测量层) |
| Phase 1 收敛范围 | ✅ **= deadend(已验证)+ occlusion** |

**下一步(Phase 1 剩余唯一实现项)= occlusion 旋钮**(硬失败族,与 branch 流水线兼容):
1. 户型只给"直路+目标室"(occlusion 生成器已写,best-effort)。
2. 多 seed 生成同户型(家具由物体求解器随机摆),用 **lookahead 可见性代理**筛出"目标可达但视图中被前景遮挡"的样本。
3. 失败信号 = `目标可见性=否`(可达但 lookahead 不可见);≥1 个合格样本即算该旋钮"结构→失败"成立(类比 deadend 的 EXP-020)。
4. 涉及 Infinigen 生成(治理红线),启动需 PI 点头。
- 之后 Phase 1 = {deadend, occlusion} 两旋钮"生成→按各自信号验收→可训"闭环坐实 → M1.4 收官报告 → D2 请示是否进 Phase 2(届时 hub/shortcut 的效率层 + narrow 的处置作为输入)。

---
*本规格是"旋钮→失败信号"的权威定义;逐旋钮落地时以此为准,与实测冲突则先指出冲突再回写本文件。*
