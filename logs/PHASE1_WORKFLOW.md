# NavForge · Phase 1 完整工作流(生成→验收→可训 闭环可行性)

> 版本 v1.1 · 2026-07-21(修订)· 作者:Agent(经 PI「全宇宙最耀眼的夏小星」授意起草/修订)
> 本文件是 Phase 1 的**唯一执行蓝本**。任何接手的 Agent 冷启动后:先读 memory
> `navforge-gate2-resume-state` + `navforge-env-pitfalls`,再读本文件,然后从 §3「前置门」开始逐任务执行。
> 冲突以盘上 `idea.md / method.md` 为准;本文件是把 idea.md §4 的 Phase 1 一行定义
> 展开成可执行、可自检、可验收的步骤,不引入新的科学主张。
>
> **v1.1 修订记录(相对 v1 的实质性修正,原因见批判分析对话)**:
> 1. §4.5 occlusion 判据方法**推翻重写**——原方案「用 `interior` 字段放家具占位」在代码级不成立(`interiors` 只会切窗洞,不放实体),已改为多 seed 事后筛选法,G1/G8 对该旋钮降级为 best-effort。
> 2. §5 T3 **从「手画死的单场景」升级为「参数化生成器函数」**,吸收原 M1.2·T5,不再分两阶段——见本节末尾专门解答「预定义户型 vs 自定义户型」的问题。
> 3. §5 T4 命令骨架修正 `Solver.floor_plan` 传参——原来写的文件路径**不成立**(`PredefinedFloorPlanSolver` 走 `import_item` 解析,要的是可导入的**点分模块路径**,不是磁盘路径),已改正并补前置条件。
> 4. §5 新增 T3a「gin/import 冒烟测试」,在写 5 个户型前先用官方 `example` 户型跑通一次覆盖语法,避免整批返工。
> 5. §2 G2 措辞降级:不再单独称「灵魂」,只与 G8 合并强调,并说明 Route B 下 G2 的证据强度上限。
> 6. §5 T4 自检/回退新增「小户型 decision-point 采样密度」风险项。
> 7. §3.2/§8.A 补一句:Route B(含参数化版)仍不回答「Route A 打分权重能否被可靠引导」这个 Phase 2 核心风险,该风险本文件不消解,留给 Phase 2 开工前单独探针,写入交付物清单。

---

## 0. 一页纸速览(TL;DR)

- **Phase 1 要证明的唯一命题**:我们能**在生成阶段**(而非运行时硬堵门)按需造出**带指定导航结构**的场景,且该场景能**完整穿过** `生成→USD→UE→navmesh→branch 采样` 全流水线并产出**可训练**的 grounded 分支数据。
- **五个导航结构旋钮**:dead-end(死胡同)/ hub(枢纽)/ narrow(窄通道)/ shortcut(抄近路)/ occlusion(遮挡)。每个旋钮都必须配一个**客观可计算的「结构是否实现」判据**(§4),这是「自我验证」的核心——不靠肉眼看截图。
- **两条控制路线**(§3.2):**Route B 预定义户型**(`Solver.floor_plan`,确定性、可精确落点,Phase 1 主路线)+ **Route A 约束打分权重**(`home.py` score-term / `RoomConstants`,随机、走量,Phase 2 主路线)。**Phase 1 用 Route B**,因为要的是「旋钮→结构」这条映射的**干净标签**,不是多样性。
- **五道验收闸门**(§6,对齐 idea.md §4):verifier pass 率 / navmesh build 率 / reachable 率 / 导入碰撞率 / 生成耗时 —— 外加 Phase 1 特有的**「旋钮实现率」**。
- **治理红线**:Phase 1 全程只做**手写户型 + 小批**(总量 ≤ ~20 场景),**不触发大规模生成/训练**。跨到 Phase 2(走量 + 训 π)的启动**必须 PI 明确拍板**(§7 决策点 D2)。Agent 不得自主放量。
- **产出**:一套参数化生成器 + 一套自检脚本 + 一份收官报告 `PHASE1_REPORT.md`,把「旋钮设定 → 实测结构 → 流水线健康度」逐场景钉死。

---

## 1. Phase 1 在 idea.md 大图中的位置(为什么做这一步)

Phase 0 已收官,已验证的四条(**不要重复验证**):
1. Gate(i):导航效用 U 可由 look-ahead 观测学习。
2. Gate(ii):blindspot 非平凡(需关门 + 意图采样制造真结构性失败)。
3. 混合多场景训练可跨场景泛化(EXP-012,pooled OOF 失败分类 AUC=0.766)。
4. H1' 弱形式成立(OPE/regret 预示 π 后果,r≈0.22–0.25),强形式(高置信误判)反向不成立。
   → **课程信号用 OPE / 结构性失败概率,不叠加置信度加权。**

Phase 0 的场景来自「现成 Infinigen 批产 + **运行时 blocker 硬堵门**」——那是诊断期应急手段:结构不是「生成」出来的,是跑时临时封的,不可控、不可参数化、无法作为课程的「造世界」动作。

**Phase 1 的任务**:把「造什么结构」从运行时应急,升级成**生成阶段的可控旋钮**。这是 C1 主线(blindspot 驱动「造什么世界」)能落地的前提——只有当「给定一个结构目标 → 可靠造出该结构的场景」这条路打通,后续 Phase 2/3 里「让 blindspot 信号去挑该造哪种结构」才有意义。**Phase 1 不碰 blindspot 信号本身,只交付「造得出、验得准、能训」这条工程闭环。**

> 与既有工作的边界(写进报告用):Infinigen 生成器**复用不改核**;NavForge 的增量 = 给它的房间约束层加「导航结构旋钮」+ 一套「结构是否实现」的 grounded 验收。这条边界必须在 `PHASE1_REPORT.md` 讲清,否则 Phase 3 Bake-Off 的贡献点会和 Infinigen 本身混淆。

---

## 2. Phase 1 完成定义(DoD · Definition of Done)

Phase 1 **收官**当且仅当以下全部满足(阈值均为默认值,标 `[PI可调]`):

| # | 验收项 | 判据 | 默认阈值 `[PI可调]` |
|---|---|---|---|
| G1 | **旋钮闭环打通** | 5 个旋钮**各至少 1 个**手写场景,穿过全流水线产出 branch parquet | 5/5 旋钮 |
| G2 | **结构实现率**(证据强度见下方说明) | 生成场景中「实测结构 == 意图旋钮」的比例(§4 客观判据) | ≥ 80% |
| G3 | **verifier pass 率** | Infinigen 求解 + `extract_scene_geometry` footprint 合法(非退化/非 1e23) | ≥ 80% 尝试 seed |
| G4 | **navmesh build 率** | UE 内 `build_level_infinigen` 后 navmesh 成功生成、可 A* | ≥ 90% |
| G5 | **reachable 率** | 除「意图 dead-end」外,可导航区域连通可达 | ≥ 95% |
| G6 | **导入碰撞率** | `collision_analysis` 报告的家具/墙穿模比例 | ≤ 5% |
| G7 | **生成耗时** | 单场景 生成+导出+建 level+采样 端到端墙钟(记录,不卡阈值,给 Phase 2 估算预算) | 记录即可 |
| G8 | **可训性** | 每旋钮至少 1 个场景产出 ≥1 条「意图结构被真实 branch 触碰」的 grounded 样本(dead-end 场景要真能产生结构性失败,不是空跑) | 5/5 旋钮 |
| G9 | **收官报告** | `PHASE1_REPORT.md` 逐场景钉死「旋钮设定→实测结构→G3–G8 指标」;`idea.md`/`Discussion.md`/`LOGS` 回写 | 存在且完整 |

> **G2/G8 是 Phase 1 最重要的两项,但证据强度不对等,别混为一谈**:
> - **G8(可训性)证据强,直接支撑核心命题**——它要求「真实 branch 采样触碰到意图结构」,这一步吃了完整的 生成→导出→UE→navmesh→采样 全链路,任何一环失真都会让它不过,是硬证据。
> - **G2(结构实现率)在 Route B 下证据偏弱,是必要不充分条件**——Route B 的房间/门是我们指定死的,`intent_matched` 大概率通过,主要检出的是「户型画错了 / solidifier 把门吃了」这类**作图与切割正确性**问题,不是「生成系统能被可靠引导」这个更强的命题(那是 Route A 的问题,Phase 1 不检验,见 §3.2/§8.A 末尾)。**G2 通过 ≠ 旋钮系统被验证,只代表意图与产出没有画错。**
> - G3–G7 是工程健康度护栏,不构成核心命题证据。

---

## 3. 前置门 + 路线选型

### 3.1 前置门(开工前必须核验,任一不过就先修,别往下冲)

```bash
# P1. 两个 conda env 在位
conda env list | grep -E "spear-env|infinigen"
# P2. Infinigen 关键控制点文件在位(Phase 1 要动的就是这几个)
ls /mnt/data/joey_tr/zhixuan/infinigen/infinigen_examples/constraints/home.py \
   /mnt/data/joey_tr/zhixuan/infinigen/infinigen/core/constraints/constraint_language/constants.py \
   /mnt/data/joey_tr/zhixuan/infinigen/infinigen/core/constraints/example_solver/room/predefined.py \
   /mnt/data/joey_tr/zhixuan/infinigen/infinigen_examples/configs_indoor/floor_plans/predefined.py
# P3. 确认 predefined 路线的 gin 入口(选择器在 solve.py::Solver.floor_plan)
grep -n "floor_plan" /mnt/data/joey_tr/zhixuan/infinigen/infinigen/core/constraints/example_solver/solve.py
#   预期:floor_plan != "" → PredefinedFloorPlanSolver;== "" → 随机 FloorPlanSolver
# P4. Phase 0 流水线脚本在位(Phase 1 直接复用,不重写)
ls /mnt/data/joey_tr/zhixuan/NavForge_TEST/code/pipeline/{build_level_infinigen.py,astar_navplan.py,qc_navmesh.py,collision_analysis.py,dup_template.py,extract_scene_geometry.py} \
   /mnt/data/joey_tr/zhixuan/NavForge_TEST/code/sim/{build_branches.py,capture_lookahead.py,find_doorways.py}
# P5. level 槽当前场景不确定 —— 用前必须现查(踩坑清单):看最近一次 build_level 日志或跑 SimEnv 自测,别信记忆里的旧场景名
# P6. UE 无头环境变量
echo "$VK_ICD_FILENAMES"   # 应为 /usr/share/vulkan/icd.d/nvidia_icd.json,否则 export
```

### 3.2 两条控制路线 —— 选 Route B 为 Phase 1 主路线

| | **Route A · 约束打分权重(随机)** | **Route B · 预定义户型(确定性)★Phase 1 主用** |
|---|---|---|
| 机制 | 改 `home.py::home_room_constraints` 的 score-term 权重,或 `RoomConstants` 的物理参数,偏置求解分布 | 传 `Solver.floor_plan=<模块.callable 或 .json/.yaml>`,直接给定每个房间 shapely 多边形 + 门/开口 LineString |
| 关键控制点 | `narrowness(constants, thresh)`(w=2000)、`aspect_ratio().log()`、`convexity().log()`、`access_angle()`、Hallway `area` 惩罚;`RoomConstants.door_width_ratio=(0.7,0.8)`、`wall_thickness=(0.2,0.3)`、`n_stories`、`aspect_ratio_range` | `rooms`(房间多边形)、`doors`(可通行 LineString)、`opens`(敞开通道)、`interiors`/`windows`/`entrance`。示例见 `configs_indoor/floor_plans/predefined.py::example` |
| 「旋钮→结构」映射 | 概率性、耦合、难精确落点;同一权重下不同 seed 结构差异大 | **确定性、可精确落点**:死胡同就画一个只有一个门的房间;窄道就把门 LineString 画短;枢纽就让一个房间接 4+ 门 |
| 结构标签质量 | 噪声大(要事后靠 §4 判据反查) | **干净**(意图即标签,仍走 §4 判据核验「造出来没有」) |
| 适用阶段 | **Phase 2 走量 / 多样性 / 训练集混合** | **Phase 1 打通闭环 + 钉死映射** |

**决策(写进报告)**:Phase 1 采 **Route B**。理由——Phase 1 的验收命题(G2/G8)是「旋钮→结构」这条映射本身,需要**确定性、可复现、标签干净**的场景来钉死它;随机 Route A 会把「旋钮没实现」和「求解器抖动」混在一起,污染 G2。Route A 留给 Phase 2(那时要的是量和多样性,能容忍单场景抖动)。**本文件 §5 的手写户型全部走 Route B;§8.A 附一节 Route A 的旋钮参数表,供 Phase 2 直接取用。**

---

## 4. 五个旋钮规范(定义 + Route B 造法 + 客观自检判据)

> 每个旋钮三件套:**定义** / **Route B 怎么画** / **「造出来没有」的可计算判据**。
> 判据全部作用在 `phase1_structure_qc.py`(§5·T2 要建的脚本)从 `geom_<tag>.csv + walls + navmesh + branches` 派生出的**区域邻接图 G**(节点=可导航区域/房间,边=可通行门/开口)与**走廊宽度栅格**上。

### 4.1 Dead-end 死胡同
- **定义**:一个可达但「进去出不来只能原路返回」的口袋区域;是 Phase 0 制造真结构性失败的结构。
- **Route B**:画一个房间,只给它**一个** `door`/`open`,且该房间内部无通往别处的开口。把决策点的 euclid 意图 waypoint 落在口袋深处 → 失败可产生。
- **判据(客观)**:G 中存在**度=1 的叶子节点**(articulation leaf),且移除该节点不增加其余图的连通分量数;该叶子内至少落进 1 条 branch 的意图 waypoint。→ `has_dead_end = (min_degree_leaf_count ≥ 1)`。

### 4.2 Hub 枢纽
- **定义**:一个高连通中枢房间,多条路径经它中转;betweenness 峰值。
- **Route B**:画一个中心房间,四面各开 1 门接 4 个外围房间(度 ≥ 4)。
- **判据**:G 中存在**度 ≥ 4** 的节点,且其**介数中心性**为全图 top-1 且 ≥ 次高的 1.5×。→ `has_hub = (max_degree ≥ 4 and betweenness_top1_ratio ≥ 1.5)`。

### 4.3 Narrow 窄通道
- **定义**:走廊/门口净宽落在「刚够单体通过」的临界带,是碰撞/卡死高发结构。
- **Route B**:两房间之间只留一条短 `door` LineString(长度 ≈ agent 直径 + ε);或 Route A 把 `RoomConstants.door_width_ratio` 压到下限。
- **判据**:走廊宽度栅格上存在连通通道,其**最小净宽 ∈ [2·agent_radius, 2·agent_radius + margin]**(margin 默认 0.15 m `[PI可调]`);且 navmesh 在此处仍连通(没被完全堵死,否则退化成 dead-end)。→ `has_narrow = (min_corridor_width in band and still_connected)`。

### 4.4 Shortcut 抄近路
- **定义**:两区域间同时存在「绕远的常规路径」与「一条直接开口的近路」,考验策略是否发现近路。
- **Route B**:两房间用一条长走廊绕连(常规路),再在两房间相邻墙上开一个 `open`(近路)。
- **判据**:G 中存在一条边 e,**移除 e 后**该对端点最短路长度 ↑ ≥ `shortcut_gain` 倍(默认 1.8× `[PI可调]`)。→ `has_shortcut = (max_edge_detour_ratio ≥ 1.8)`。

### 4.5 Occlusion 遮挡 ⚠(v1.1 推翻重写,best-effort 旋钮)
- **定义**:目标虽 navmesh 可达,但 look-ahead 视线被大件家具/矮墙挡住(Phase 0 里「视觉不可见的死端」那一半的可控化)。
- **v1 方案已证伪**:原计划「用 `interior` 字段放家具占位」**在代码级不成立**——重读 `predefined.py::PredefinedBlueprintSolidifier.make_interior_cutters` 确认,`interiors` 字段只会调 `make_window_cutter` **在墙上切一个窗洞**,不放置任何实体几何。`rooms/doors/opens/interiors/windows/entrance` 这套 floor_plan schema **完全不包含「摆一个遮挡物」这个动作**——家具/道具仍然是生成阶段由 Infinigen 正常的物体约束求解器摆放的,Route B 只锁死了房间形状,并不接管室内摆件。四个几何旋钮(dead-end/hub/narrow/shortcut)靠画房间/门就能「指定即实现」,occlusion **做不到**这一点,机制上不对等。
- **修正方案(降级为 best-effort,不再声称「指定即实现」)**:
  1. 造一个「直路 + 目标」的简单户型(仅控制走廊几何,不试图控制遮挡物),对同一户型跑多个 `factory_seed`(物体摆放阶段的随机性来自 seed);
  2. 每个 seed 跑完后用 §4 判据里的可见性代理筛一遍,挑出「navmesh 可达但 look-ahead 不可见」的 seed 作为该旋钮的有效样本;
  3. 若多个 seed(建议 ≥5)都筛不出一个合格样本,**记为该旋钮工程上暂不可控**,降级 G1/G8 对 occlusion 的要求(不强行凑,不改判据放水),技术债写进 `PHASE1_REPORT.md`,不算阻塞 D2。
- **判据(不变)**:某 branch 的意图目标在 navmesh 上可达,但其 `*_lookahead.npy` 视图中目标区域被遮挡(用 Phase 0 已有的可见性代理:目标方向射线在 depth/mask 上被前景截断)。→ `has_occlusion = (reachable and not visible_in_lookahead)`。

> 这五个判据全部是**布尔 + 少量标量**,可自动跑、可写进 JSON、可在 CI 式循环里逐场景 assert。「自我验证」= 生成后立刻跑 `phase1_structure_qc.py`,`intent_knob == measured_knob` 才算这条 G2 通过。

---

## 5. 工作分解(逐任务:目的/前置/命令/自检/产出/回退)

> 里程碑(v1.1 收窄为四段,原参数化任务已并入 M1.1):**M1.0 脚手架 → M1.1 单旋钮试点(参数化生成器 + 5 场景)→ M1.2 小批联合验收 → M1.4 收官报告 + PI 决策点**。
> 每个任务跑完必须过「自检」才进下一个;自检失败走「回退」,别硬推。

### M1.0 · 脚手架(不碰生成器,先把「验收」建起来)

#### T0 · 建 Phase 1 工作区与配置骨架
- **目的**:隔离 Phase 1 产物,别污染 Phase 0 的 10 场景数据。
- **命令**:
  ```bash
  export P1_ROOT=/mnt/data/joey_tr/zhixuan/spear/examples/lane_b_validate/out/phase1
  mkdir -p $P1_ROOT/{scenes,qc,report}
  # 注意(v1.1):floorplan 生成器模块**不放** $P1_ROOT(纯数据输出目录,不可 import)
  #   而放 NavForge_TEST/code/tools/phase1_floorplans/(需在 PYTHONPATH 上,见 T3a)
  # scenes/      每场景一子目录:usd / geom / walls / navmesh / branches
  # qc/          结构判据 + 流水线指标 JSON
  ```
- **自检**:目录建成;`echo $P1_ROOT` 非空。
- **产出**:`$P1_ROOT` 树。

#### T1 · 流水线健康度采集器 `phase1_metrics.py`
- **目的**:把 G3–G7 五个工程指标做成**一条命令产一个 JSON**,后面每场景都调它。
- **实现要点**(新脚本,放 `NavForge_TEST/code/tools/phase1_metrics.py`):
  - 输入:`--tag T --usd ... --geom ... --navmesh ... --branches ... --t_gen ... --t_export ... --t_build ... --t_sample ...`
  - 逻辑:
    - `verifier_pass` = `extract_scene_geometry` footprint 在 [house 下限, house 上限] 且非退化(复用 README §4.2 的 footprint 合法性检查,1e23 直接判 fail)。
    - `navmesh_build` = navmesh 文件存在且 A* 能在其上跑通至少一对点。
    - `reachable_rate` = navmesh 可达栅格 / 总自由栅格(排除标注为 intended dead-end 的区域)。
    - `collision_rate` = 复用 `collision_analysis.py` 输出的穿模比例。
    - `gen_time` = 四段墙钟之和(记录不卡阈值)。
  - 输出:`$P1_ROOT/qc/metrics_<tag>.json`。
- **自检**:拿 **Phase 0 的一个现成场景**(如 Multi)当回归输入跑一遍,五个字段都算得出、数值合理(Multi 应 reachable≈高、collision≈低)。
- **回退**:若某指标依赖的 Phase 0 脚本接口对不上,先 `grep` 该脚本的实际 CLI/返回,别猜字段名。
- **产出**:`phase1_metrics.py` + 一个 Multi 回归 JSON。

#### T2 · 结构判据器 `phase1_structure_qc.py`(§4 的落地)
- **目的**:把 §4 五个布尔判据做成脚本,是 G2/G8 的裁判。
- **实现要点**(放 `NavForge_TEST/code/tools/phase1_structure_qc.py`):
  - 从 `geom_<tag>.csv` + walls + navmesh 派生**区域邻接图 G**(节点=房间/可导航连通块,边=门/开口;可复用 `find_doorways.py` 的墙栅格→门洞检测 + `ue_bridge` 的连通块标注思路)。用 `networkx` 算 degree / betweenness / 边移除后最短路。
  - 走廊宽度:对自由空间栅格做距离变换(`scipy.ndimage.distance_transform_edt`),取通道骨架上的最小 2× 半径。
  - occlusion:复用 Phase 0 look-ahead 可见性代理。
  - 输入 `--tag T --intent_knob {dead_end|hub|narrow|shortcut|occlusion}`,输出 `$P1_ROOT/qc/structure_<tag>.json`,含每个判据的布尔 + 标量 + `intent_matched: bool`。
- **自检(关键)**:**用 Phase 0 已知场景反标定,且样本量不能只用 1+1**(v1.1 收紧:原来只提「1 个已知 dead-end + 1 个开放场景」,统计上太单薄,一个巧合就骗过判据)——
  - Phase 0 有 10 个现成场景(Multi/M1/Trap1-6/8/9),**先人工在 top-down 叠加图上给这 10 个场景逐一打上「有无 dead-end / 有无 hub / 最窄走廊宽度」的人工标签**(一次性人工工作,~1 小时),作为 ground truth。
  - 判据器跑完这 10 个,与人工标签比,**要求 dead-end/hub 布尔判据混淆矩阵零假阳性、假阴性 ≤1**;窄道宽度标量与人工目测量级一致(±0.2m)。
  - 达不到就调判据/阈值并记录,**别用只过了 1+1 就宣称判据可信**——这是 G2/G8 整个记分卡的地基,地基虚了上面全虚(参考 Phase 0 EXP-013 的教训:构造性判据若不反标定,会得到「自己证明自己」的套套逻辑)。
- **回退**:判据与直觉不符时,先在该场景的 top-down 叠加图(`overlay_topdown.py`)上人工核对邻接图 G 画得对不对,再改判据阈值——**阈值是 `[PI可调]` 的,但改动要记进报告**。
- **产出**:`phase1_structure_qc.py` + 两个反标定 JSON。

> **M1.0 出口**:两个 QC 脚本都在 Phase 0 现成场景上通过回归/反标定。**此时还没生成任何新场景**——先有裁判,再有选手。

---

### M1.1 · 单旋钮试点(每个旋钮 1 个参数化户型生成器,起步共 5 场景)

> **先回答一个绕不开的问题:为什么不直接用「预定义户型」(即 v1 原方案:手画死的固定坐标),要改成「参数化生成器」?两者是同一个机制吗?**
>
> **是同一个机制,区别只在「dict 里的数字从哪来」。** 证据见 `PredefinedFloorPlanSolver.__init__`(`room/predefined.py:114-137`):`floor_plan` 参数支持四种输入——json/yaml/pickle 文件、**一个可调用对象**、或**一个点分模块路径字符串**(内部走 `import_item(floor_plan)(factory_seed)`,`test_utils.py::import_item` 用 `importlib` 按点分路径 `getattr` 出函数)。不管哪种,最终都是拿到一个 **`def plan(factory_seed) -> dict` 函数,用 `factory_seed` 调一次,吃它返回的 dict**。
>
> - **「手画死的」(v1 原方案)**:`plan` 函数体里全是字面量坐标(仿 `configs_indoor/floor_plans/predefined.py::example`),`factory_seed` 参数收了但没用。→ 每个旋钮**永远只有 1 个几何样本**,换 seed 结构和数值完全不变。这是**参数化生成器在「随机化强度=0」时的退化特例**,不是另一套机制。
> - **「真正的自定义户型」**:`plan` 函数体里用 `factory_seed`(+ 一个旋钮强度参数)**在保持拓扑不变的前提下随机化几何**——比如 dead-end 的口袋房尺寸/朝向、hub 外围房数量、narrow 门宽在 band 内的具体值,由 `random.Random(factory_seed)` 或 `np.random.default_rng(factory_seed)` 抽样,但生成代码里**用控制流保证「口袋房只有一个 door」这类拓扑约束**,不是靠随机撞出来的。区别在于:拓扑(决定旋钮类别)由代码逻辑**保证**,几何(尺寸/位置/朝向)由 seed **随机**。这样同一个旋钮能出任意多个「结构相同、长相不同」的独立样本。
> - 这就是为什么直接用 v1 的「手画死的」不够:它只给 G2/G8 提供 N=1 的样本量,既算不出有意义的「实现率」,也没有为 Phase 2 的参数化课程动作空间打基础。而参数化生成器**仍然是 Route B**(不碰约束求解器的打分权重,不产生 Route A 那种「求解器抖动 vs 旋钮没实现」的标签污染),只是把「造一个户型」这个动作从「人手画一次」升级成「写一段带随机性但拓扑受控的生成代码」——工程量比手画 5 个略高,但只高在「把坐标算式化」这一步,不需要碰 Infinigen 内部。
> - **因此 v1.1 把原 T3(手画单场景)与原 M1.2·T5(参数化)合并成一个任务**:一开始就写参数化生成器,「1 个手写场景」自然是「seed=42, level=mid 跑一次」的特例,不再分两阶段返工。

#### T3a · gin/import 冒烟测试(先于写 5 个户型,防止整批返工)
- **目的**:v1 里 `Solver.floor_plan="$P1_ROOT/floorplans/${knob}.py"` 这个传参**是错的**——`import_item` 走 `importlib`,要的是**可被 import 的点分模块路径**(如 `code.tools.phase1_floorplans.deadend.plan`),不是磁盘文件路径,且该模块必须在执行 `generate_indoors` 时的 `PYTHONPATH`/`sys.path` 上可解析,不能随便丢在 `$P1_ROOT`(纯数据输出目录,不是 python 包)。这条在 v1 里只标了个 `⚠ 待核对`,没有实测,是可实施性上最大的一个未知数,必须先用官方自带的 `example` 户型冒烟一次,把语法钉死再批量写。
- **命令**:
  ```bash
  conda activate infinigen
  # 用 infinigen 官方自带的 example 户型(configs_indoor/floor_plans/predefined.py::example)冒烟
  # 关键:传的是点分路径,且该路径必须能被 python -c "import X" 解析
  python -m infinigen_examples.generate_indoors --seed 0 --task coarse \
    --output_folder $P1_ROOT/smoketest/gen \
    -g fast_solve.gin overhead.gin \
    -p compose_indoors.terrain_enabled=False \
       Solver.floor_plan="infinigen_examples.configs_indoor.floor_plans.predefined.example"
  ```
- **自检**:生成的场景房间数/形状应与 `example()` 的两间房(dining-room/kitchen)一致(可用 `extract_scene_geometry.py` 粗看房间数=2),证明 predefined 分支确实被触发,而不是静默 fallback 回随机 `FloorPlanSolver`。**已验证的代码事实(可放心依赖)**:`Solver` 是 `@gin.configurable`、`floor_plan` 是其构造参数(`solve.py:57-85`),故 `-p Solver.floor_plan=...` 是合法 gin 覆盖;`solve_rooms` 把 `scene_seed` 当 `factory_seed` 传给 `plan()`(`generate_indoors.py:186-189`),故 `--seed` 直接驱动户型随机化;房间求解后 `solve_large→solve_objects` 照常摆家具(`generate_indoors.py:206-210`),这也是 occlusion 只能靠多 seed 家具、不能靠 floor_plan 的代码根据。
- **回退**:若报 `ModuleNotFoundError`,说明目标模块不在 infinigen conda env 的 import 路径上 → 后续 T3 的 5 个 floorplan 模块必须放进一个已在 `PYTHONPATH` 上的包(优先放 `NavForge_TEST/code/tools/phase1_floorplans/`,并确认 `NavForge_TEST/code` 是否已加进 infinigen env 的 `PYTHONPATH`,没有就在 T4 命令前 `export PYTHONPATH=...code:$PYTHONPATH`)。若报 gin scope 找不到 `Solver.floor_plan`,回 §3.1·P3 的 grep 结果核对绑定的类名前缀。
- **产出**:一次冒烟通过日志,钉死 T4 命令骨架里 `Solver.floor_plan` 的正确写法。

#### T3 · 写 5 个 Route B 参数化户型生成器
- **目的**:每个旋钮一个 `def plan(factory_seed): -> dict`,拓扑由代码保证、几何由 seed 随机,是 G1/G2 的场景来源,且天然支持 M1.2 的多样本批量(不再需要单独的参数化任务)。
- **位置**:放 `NavForge_TEST/code/tools/phase1_floorplans/{deadend,hub,narrow,shortcut,occlusion}.py`(T3a 已确认该目录可被 import),每个模块一个 `plan(factory_seed)` 入口 + 一个可选 `level: {"low","mid","high"}`(通过闭包/`functools.partial` 或额外 gin 绑定传入,具体方式以 T3a 实测为准)。
- **⚠ 硬约束(v1.1,代码级验证,漏了直接 ValueError 崩)· 房间命名**:每个房间的 key 必须是 `<合法语义>_<层>/<编号>` 格式(如 `bedroom_0/0`、`living-room_0/1`),因为 `room/base.py:116` 的 `room_type(name)` 做 `Semantics(name.split("_")[0])`,前缀必须是合法枚举值。**合法前缀只有这些**:`kitchen / bedroom / living-room / closet / hallway / bathroom / garage / balcony / dining-room / utility / staircase-room`。**不能自造** `pocket-room`、`hub-room` 之类的名字。所以「死胡同口袋房」要挂一个真实房型标签(如 `closet_0/1`),物体求解器会照该房型摆家具——这不影响导航拓扑(旋钮判据只看图结构/门,不看房型),只影响屋里摆什么家具。门/开口的 key(`door`/`open`/`door.001`…)无此限制。
- **实现要点(拓扑由控制流保证,几何由 `rng = np.random.default_rng(factory_seed)` 随机)**:
  - dead-end:主房 + 口袋房,**代码保证**口袋房只生成 1 条 door;口袋房尺寸/位置由 rng 抖动;level 控制口袋房数量(1/2/3,§4 判据数叶子节点数)。
  - hub:中心房 + N 个外围房各一门;**代码保证**中心房 door 数 = N;level 控制 N(4/5/6)。
  - narrow:两房 + 一条 door,**代码保证** door 长度采样自 §4.3 band 内(`rng.uniform(2*r, 2*r+margin)`);level 控制 band 内偏紧/偏松。
  - shortcut:两房 + 长走廊绕连 + 一个 open;**代码保证** open 存在且绕路与近路长度比落在目标区间;level 控制目标 detour ratio(1.8/2.5/3.5×,允许 ±10% 容差,由 rng 微调走廊长度直到落入容差)。
  - occlusion:见 §4.5(降级为 best-effort,不在此处保证拓扑,只保证「直路+目标」几何,遮挡与否交给多 seed 事后筛选)。
- **自检**:纯几何自检——每个 `plan(seed)` 对 `seed ∈ {0,1,2}` 各跑一次,`import shapely` 后能实例化、房间不自交、门 LineString 落在墙上(端点在房间边界 ε 内)、**该旋钮的拓扑不变量(叶子数/中心房度数/door 长度落 band/detour 落容差)对三个 seed 都成立**。写个 `validate_floorplan.py` 小工具批量断言,拓扑不变量这条不过直接判失败,不许进 T4。
- **回退**:门没落在墙上是最常见错误(会被 solidifier 丢弃)→ 打印门端点到最近房间边的距离,>wall_thickness 就调坐标生成逻辑。拓扑不变量偶发不满足 → 说明 rng 抖动范围过宽把拓扑抖没了,收窄抖动范围,不是放宽判据。
- **产出**:5 个 floorplan 模块(每个含 `plan(factory_seed, level="mid")`)+ 三 seed 校验通过日志。

#### T4 · 逐旋钮跑通全流水线(起步 5 场景 × 完整链路,seed=42/level=mid)
- **目的**:G1 + 打通「Route B 户型 → 可训 branch」端到端。
- **命令骨架**(对每个 knob ∈ {deadend,hub,narrow,shortcut,occlusion},`T=P1_<knob>`):
  ```bash
  # (a) infinigen env:预定义求解 + 生成 + USD 导出
  conda activate infinigen
  export PYTHONPATH=/mnt/data/joey_tr/zhixuan/NavForge_TEST/code:$PYTHONPATH   # ← T3a 钉死:floorplans 模块须可 import
  START=$(date +%s)
  python -m infinigen_examples.generate_indoors --seed 42 --task coarse \
    --output_folder $P1_ROOT/scenes/$T/gen \
    -g fast_solve.gin overhead.gin \
    -p compose_indoors.terrain_enabled=False \
       compose_indoors.invisible_room_ceilings_enabled=True \
       Solver.floor_plan="tools.phase1_floorplans.${knob}.plan"   # ← 点分模块路径(import_item 解析),不是文件路径;具体前缀以 T3a 实测为准
  #   floor_plan 也可传 .json/.yaml/.pickle(静态文件),但那样就退化回「手画死的」,失去 seed 随机性
  python -m infinigen.tools.export --input_folder $P1_ROOT/scenes/$T/gen/coarse \
    --output_folder $P1_ROOT/scenes/$T/usd -f usdc -r 1024
  T_EXPORT=$(( $(date +%s) - START ))
  # (b) infinigen env:离线几何/墙/家具提取 + footprint 合法性(verifier)
  python code/pipeline/extract_scene_geometry.py $P1_ROOT/scenes/$T/usd/*.usdc $P1_ROOT/scenes/$T/geom_$T.csv $T
  python code/pipeline/extract_walls.py     $P1_ROOT/scenes/$T/usd/*.usdc $T
  python code/pipeline/extract_furniture.py $T
  # (c) spear-env:UE 建 level(dup_template → build_level_infinigen,后台跑法见踩坑清单)+ navmesh
  conda activate spear-env ; export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
  #   dup_template.py 复制模板 level;build_level_infinigen.py --walls --furniture --lightlm 1200 导入
  #   → 用 run_in_background 的脚本包 setsid nohup,轮询完成标记,别在前台阻塞(踩坑清单)
  python code/pipeline/astar_navplan.py --tag $T           # navmesh 上 A*,验 navmesh_build
  # (d) spear-env:branch 采样 + look-ahead(euclid 意图;Phase 1 目标是不用 --blockers!结构来自生成)
  python code/sim/build_branches.py    --tag $T --dps 12 --wpmode euclid
  python code/sim/capture_lookahead.py --tag $T
  # (e) 自检:两个 QC 裁判
  python code/tools/phase1_structure_qc.py --tag $T --intent_knob $knob
  python code/tools/phase1_metrics.py      --tag $T --t_export $T_EXPORT ...
  ```
- **自检(逐场景必须全绿才算过)**:
  1. `structure_<T>.json.intent_matched == true`(§4 判据,G2)。
  2. `metrics_<T>.json`:verifier_pass、navmesh_build 为 True;reachable ≥ 0.95(dead-end 场景排除口袋);collision ≤ 0.05。
  3. `branches_<T>.parquet` 存在且非空;dead-end 场景**至少 1 条结构性失败**,其余旋钮至少 1 条 branch 触碰意图结构(G8)。
- **回退表**:
  - `Solver.floor_plan` 没走 predefined(还是随机布局)→ 回 §3.1·P3 核对 gin scope 名 / 值是否被求值为空字符串。
  - 门被 solidifier 丢弃 / 房间没连上 → 回 T3 校验门端点贴墙。
  - footprint 1e23 退化 → 换 seed 重生成(Phase 0 已知个别 seed 会退化,不调退化网格,直接换 seed)。
  - UE 重场景 RPC 超时 → 已有 `_capture` 重试 + 逐分支容错,确认后台脚本真在跑(看日志增长,别信 wrapper 退出码)。
  - `intent_matched=false` 但流水线全绿 → 说明**户型没把结构画对**,回 T3 调多边形/门,不是改判据放水。
  - **新增风险(v1.1)· 小户型 decision-point 采样密度不足**:Phase 0 的 `--dps 12` 是在整栋住宅尺度上调出来的;T3 的手写户型可能只有 2-3 个房间,远小于 Phase 0 场景,决策点分布算法可能根本不在口袋房/窄道里放点,导致 `branches_<T>.parquet` 里没有任何 waypoint 落进目标结构——**这不是「旋钮没实现」,是「采样没覆盖到」,先排除这个可能性再判旋钮失败**:检查该场景的 decision-point 坐标是否落进目标房间,没有就调高 `--dps` 或检查采样算法在小场景下的行为,不要误改 §4 判据。
- **产出**:5 个 `$P1_ROOT/scenes/P1_*/`(usd+geom+navmesh+branches)+ 5 对 QC JSON。

> **M1.1 出口 = 满足 G1 + G8**:五个旋钮各有一个 `seed=42/level=mid` 场景,端到端跑通,结构判据通过,且能产出可训 branch(occlusion 按 §4.5 best-effort 标准)。**这是 Phase 1 的最小可交付内核**——到这里就已经证明了核心命题「结构可生成、可验证、能训」。T3 的生成器已经是参数化的,所以后面 M1.2 不再是「从 1 个升级到参数化」(v1 的说法),而是直接进小批统计,见下节。

---

### M1.2 · 小批联合验收(≤ ~15 场景,跑满 G2–G7 统计)

> v1.1 起,原 M1.2「参数化」任务已合并进 T3(生成器本身就是参数化的),原 M1.3 顺延为本节(编号仍用 M1.2,避免全文重排任务号)。

#### T6 · 抽样小批 + 批量流水线
- **目的**:把 G2–G7 从「个例通过」升级为「有分母的通过率」。
- **抽样**:5 旋钮 × 3 档 = 15 个 (knob, level),各 1 seed(总 ~15 场景;若时间紧,PI 可砍成 5 旋钮 × {low,high} = 10)。**仍属手写户型范畴,不是随机走量,不越治理红线。**
- **命令**:仿 Phase 0 的 `batch_remaining_scenes.sh` 写 `phase1_batch.sh`,for 循环 T4 的 (a)–(e),每场景 `wait_kill` 超时保护,状态写 `$P1_ROOT/qc/phase1_batch_status.log`。**后台跑法严格照踩坑清单**(setsid nohup + 轮询标记 + 会话恢复后手动 pkill UE)。
- **自检**:批处理零硬失败完成(单场景失败被 try/except 容错,不拖垮整批);逐场景两个 QC JSON 齐全。
- **回退**:某档位反复 `intent_matched=false` → 该档参数化有问题,回 T3 调该旋钮的强度映射(`rng` 抖动范围/level 分档阈值)。
- **产出**:~15 场景 + 全套 QC JSON + 批处理日志。

#### T7 · 汇总验收 `phase1_rollup.py`
- **目的**:把所有 `structure_*.json` + `metrics_*.json` 汇成 DoD 记分卡。
- **实现**:遍历 `$P1_ROOT/qc/*.json`,算 G2 结构实现率、G3 verifier pass 率、G4 navmesh build 率、G5 reachable 率分布、G6 碰撞率分布、G7 耗时统计;逐旋钮拆分;输出 `$P1_ROOT/qc/phase1_scorecard.json` + 一张对齐 `dataviz` 规范的汇总图(可选)。
- **自检**:记分卡里每道 G 对照 §2 阈值,标 PASS/FAIL;FAIL 的旋钮列出具体场景。
- **产出**:`phase1_scorecard.json`。

---

### M1.4 · 收官 + PI 决策点

#### T8 · 写 `PHASE1_REPORT.md` + 回写研究文档
- **目的**:G9,并把 Phase 1 结论沉淀成 Phase 2 的输入。
- **内容**:
  1. 命题与边界(§1 的「与 Infinigen 边界」段落,防贡献混淆)。
  2. 路线决策(为何 Route B)、五旋钮规范与判据(§4,含最终阈值)。
  3. DoD 记分卡(T7),逐旋钮通过情况。
  4. **参数化旋钮档位表**(T3)——这是交给 Phase 2 的「课程动作空间」定义。
  5. 生成耗时统计 → **Phase 2 走量的算力预算估算**(单场景墙钟 × 目标场景数)。
  6. 未决/技术债、失败旋钮的原因。
- **回写**:`idea.md` 追加 `[2026-07-2x]` Phase 1 收官记录;`Discussion.md` 开 Thread #10(Phase 1 旋钮闭环);`LOGS/2026-Wxx.md` 记 EXP 号;更新 memory `navforge-gate2-resume-state`(状态推进到「Phase 1 收官,待 PI 决策 Phase 2 放量」)。同步 `NavForge_TEST`(用户手动 push)。
- **产出**:`PHASE1_REPORT.md` + 文档回写。

#### D2 · 【PI 决策点】是否启动 Phase 2(走量 + 训 π)
- **触发**:T8 完成、记分卡达 DoD。
- **Agent 动作**:**停下,向 PI 汇报记分卡 + 算力预算,明确请示是否放量**。给出建议但不自主启动。请示要素:
  - Phase 1 记分卡(哪些旋钮达标)、单场景耗时 × 拟生成规模 = 预估机时;
  - Phase 2 的两条子路线建议(Route A 走量 vs Route B 批量实例化参数化户型);
  - 训练 π 的最小配置草案(留到 PI 拍板后再展开)。
- **红线**:**PI 未明确「开始 Phase 2」前,不生成 > Phase 1 小批规模的场景,不启动任何 π 训练。**(治理节奏见 Discussion Thread #4–#9 一贯确认。)

---

## 6. 度量与自检总表(把「自我验证」制度化)

| 层级 | 工具 | 何时跑 | 通过条件 |
|---|---|---|---|
| 几何自检 | `validate_floorplan.py` | 每写/改一个户型 | 房间不自交、门贴墙 |
| 结构自检 | `phase1_structure_qc.py` | 每生成一个场景 | `intent_matched==true`(G2/G8) |
| 工程自检 | `phase1_metrics.py` | 每生成一个场景 | G3–G7 各达阈值 |
| 批次汇总 | `phase1_rollup.py` | 每个小批跑完 | DoD 记分卡全 PASS |
| 回归护栏 | 拿 Phase 0 现成场景做基线 | 判据器/采集器改动后 | 已知场景判据不变 |

**铁律**:任何一个场景,`structure_qc` 与 `metrics` 两个 JSON 不齐全或不达标,**不计入 Phase 1 有效样本**,也不进记分卡分子。自检不是可选步骤,是每场景流水线的最后一段。

---

## 7. 治理与 PI 决策点一览

| 决策点 | 位置 | 谁拍板 | 说明 |
|---|---|---|---|
| D0 | 开工前 | Agent | 前置门 §3.1 全过才开工(无需 PI) |
| D1 | M1.0 出口 | Agent | 两个 QC 裁判在 Phase 0 场景上回归通过才进 M1.1(无需 PI) |
| **D2** | **M1.4 后** | **PI(必须)** | **是否启动 Phase 2 走量 + 训 π —— Agent 停下请示,不自主放量** |

> Phase 1 全程**手写户型 + 小批(≤ ~20 场景)**,属「验证闭环可行性」,不属「大规模生成」,Agent 可自主推进 M1.0–M1.4。**唯一硬性 PI 门是 D2**。若中途发现某旋钮工程上造不出(如 narrow 总是退化成 dead-end),记入报告、降级该旋钮,不擅自扩大生成规模去「碰运气」。

---

## 8. 附录

### 8.A Route A 旋钮参数表(留给 Phase 2 走量,Phase 1 不用)
改 `infinigen_examples/constraints/home.py::home_room_constraints` 的 score-term 权重 / `RoomConstants`:

| 旋钮 | 控制点 | 增强结构的调法 |
|---|---|---|
| narrow | `narrowness(constants, thresh)` w=2000(home.py:445/447)、`RoomConstants.door_width_ratio=(0.7,0.8)`(constants.py:68) | 调低 door_width_ratio 下限;或降 narrowness 惩罚权重容忍窄端 |
| dead-end | 房间图邻接约束(home.py:68/224 `node_gen`)、Hallway 连通项 | 减少 Traverse 邻接约束权重,放任叶子房间 |
| hub | `access_angle` w=5(home.py:350)、LivingRoom/Hallway 多邻接项 | 提高中枢房多邻接约束权重 |
| 房型复杂度 | `convexity().log()` w=5(home.py:398)、`n_verts` w=1(home.py:401)、`aspect_ratio` w=40/50 | 降 convexity/aspect 惩罚 → 更多 L 形/长条房 |
| 物理尺度 | `RoomConstants.wall_thickness=(0.2,0.3)`、`wall_height=(2.8,3.2)`、`n_stories`、`aspect_ratio_range=(0.7,1.0)` | 直接改物理参数分布 |

> ⚠ Route A 是**概率偏置**,同权重不同 seed 结构差异大,必须靠 §4 判据事后反查标签。Phase 2 用它走量时,结构标签质量天然低于 Phase 1 的 Route B,训练/课程要用「实测结构」而非「意图旋钮」当标签。
>
> **v1.1 追加提醒**:本工作流(Route B,含参数化版)全程不触碰这张参数表,因此**Phase 1 收官不代表 Route A 已被验证可行**——「调权重能否稳定引导出目标结构,而不是把整个户型分布搞崩」这个问题,Phase 1 完全没有回答。建议在 D2 请示 PI 时,把「Phase 2 开工前先跑一个小型 Route A 探针(1-2 个旋钮 × 5-10 seed,复用 §4/T2 的判据器,只测方向性命中率,不追求 DoD)」作为子议题一并提出,而不是等 Phase 2 正式走量时才第一次面对这个风险。

### 8.B 关键路径速查
- Route B 入口:`infinigen/core/constraints/example_solver/solve.py::Solver.floor_plan`(非空 → `PredefinedFloorPlanSolver`)。
- 户型 schema:`configs_indoor/floor_plans/predefined.py::example`(rooms/doors/opens/interiors/windows/entrance,值为 shapely 表达式字符串或对象)。
- 求解器实现:`example_solver/room/predefined.py::PredefinedFloorPlanSolver`(门/开口 → cutter → solidify)。
- score-term DSL:`constraint_language/rooms.py`(narrowness/aspect_ratio/convexity/access_angle/...)。
- 物理常量:`constraint_language/constants.py::RoomConstants`。
- 流水线脚本:`NavForge_TEST/code/pipeline/*`(建 level / A* / navmesh / 碰撞 / 提取)+ `code/sim/*`(branch / lookahead / doorways)。

### 8.C 复用 Phase 0 的不变量(别重造)
- 分支定义 v2:`--wpmode euclid`,waypoint = 决策时意图,**不做可达过滤**(可达过滤会系统性滤掉不可行意图 → 造不出失败,这是 Gate(ii) 的方法论教训)。
- Phase 1 目标是**不用 `--blockers`**——结构来自生成,不来自运行时封门。若某旋钮暂时只能靠 blocker 逼近,记为「未完成的生成化」技术债,不算 G1 通过。
- DINOv2 编码走 ModelScope 本地模型 + 特征缓存(`dinov2_feat_cache/`);occlusion 判据复用 Phase 0 的 look-ahead 可见性代理。
- 后台跑 UE:`run_in_background` + setsid nohup + 轮询完成标记 + pkill;判存活看日志增长,别信 wrapper 退出码。

---

## 9. 交付物清单(Phase 1 收官时应存在)

- [ ] `code/tools/phase1_metrics.py`、`code/tools/phase1_structure_qc.py`、`code/tools/phase1_rollup.py`、`validate_floorplan.py`
- [ ] `code/tools/phase1_floorplans/{deadend,hub,narrow,shortcut,occlusion}.py`(每个含参数化 `plan(factory_seed, level)`,T3a 冒烟通过日志)
- [ ] `$P1_ROOT/scenes/P1_*/`(≤ ~15–20 场景:usd/geom/navmesh/branches)
- [ ] `$P1_ROOT/qc/{structure_*,metrics_*}.json` + `phase1_scorecard.json` + `phase1_batch_status.log`
- [ ] `code/orchestrators/phase1_batch.sh`
- [ ] `PHASE1_REPORT.md`(含记分卡 + 参数化档位表 + 算力预算 + occlusion best-effort 结论)
- [ ] `idea.md` / `Discussion.md` / `LOGS` / memory 回写;`NavForge_TEST` 同步(用户手动 push)
- [ ] **D2 请示 PI 是否启动 Phase 2**(不自主放量),请示材料附带:Route A 是否需要一个独立小探针(§8.A 末尾)才能评估 Phase 2 走量可行性——本工作流未验证 Route A 可控性,只验证了 Route B

---
*本工作流的每一步都可被冷启动 Agent 独立执行与自检;遇到与本文件冲突的实测事实,以盘上 `idea.md`/`method.md` 为准并回写本文件。*
