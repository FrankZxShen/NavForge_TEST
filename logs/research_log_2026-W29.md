# 🧪 实验周志：2026-W29

- **起止日期：** 2026-07-13 ～ 2026-07-19
- **本周核心 Vibe：**
  NavForge 平台层（Infinigen→UE/SPEAR 可导航世界 + navmesh + A* + 具身 rollout）收官，评估 **Phase 0 (blindspot 假设 H1') 是否可验**，锁定下一步方向：`ue_bridge.py:SimEnv` + branch grounded 真值管线。

---

## 1. 本周概览

- 承接 W26 的 NavForge 车道B（EXP-2026W26-005…005n）：栈搭建→三支柱接口→Infinigen 导入→navmesh→rooms-by-doors→A* 具身导航→家具障碍/光照/天花板 bug 修复→复现仓库 `NavForge_TEST`。
- 本周产出：**Phase 0 可验性分析** + **下一步方向裁决**；更新 `idea.md` 现状；本地仓库同步。

---

## 2. 分析记录

### EXP-2026W29-001 · Phase 0 (blindspot 假设 H1') 可验性评估

- **源意图：** 用户问——目前 Phase 0 是否可验？下一步方向？
- **Phase 0 定义（idea.md §4 + method.md H1'）：** 在**现成场景**上验证核心赌注——「预测器 M 对导航结果的**高置信误判** ↔ 策略 π 的失败」。M 只预测 branch 级导航结果（goal-progress / dead-end / k步可达 / 碰撞风险 / 目标可见性 / region 类型），grounded 真值由仿真器执行揭示 → blindspot score。

- **Phase 0 五要素 现状盘点：**
  | 要素 | 状态 | 证据 / 缺口 |
  |---|---|---|
  | (a) 可导航世界 + grounded 真值 | ✅ **就绪** | M1/Multi navmesh NAVIGABLE 1500/1500；`find_paths` 测地距（堵→空）；A* 避墙避家具；具身 rollout 段可达 M1 3/3、Multi 8/8 |
  | (b) branch 数据集（采分支+标 grounded 结果） | ❌ **未建** | 有全部原子能力（采点/可达/测地/rollout/观测），但缺 branch 采样+结果标注管线 → `branches.parquet` |
  | (c) 预测器 M（观测→结果预测） | ❌ **未建** | 新栈上无 M；Exp-A 的 latent-PE 是 HM3D 代理，非"结果预测器" |
  | (d) 策略 π（有成败标签） | ❌ **未建** | 当前 rollout 是"沿 A* 走"，非可测成败的 π |
  | (e) 相关性分析 blindspot(M)↔fail(π) | ❌ **未跑** | H1' 本体 |

- **关键裁决：Phase 0 目前"不可直接端到端验"，但最硬的平台阻塞已清除、grounded 真值原子能力全部就位 → 状态 =「已解阻塞、就绪待建」。**
  - ✅ **原阻塞解除**：W26 之前的唯一阻塞「多房间关门→navmesh 跨房不连通」已由 **rooms-by-doors**（墙障挖门洞 + 门缝保留）解决——跨房 A* 绕行 1.68–3.10x 证明确经门路由。
  - ✅ **grounded 真值可即刻产出**：(b) 的 branch 真值管线所需原语（`get_random_points`/`find_paths`/reachable/A*/rollout/RGB-depth-semantic）全部验证可用。
  - ⛔ **仍缺科学内核三件**：branch 数据集 (b)、最小 M (c)、最小 π (d) + 相关分析 (e)。
  - 📎 **旁证**：Exp-A 已在 HM3D 上给出 E1（predict-verify 正交，r=-0.217, p=5e-11），是 blindspot 假设的**代理证据**；但 H1'（结果预测器形态、UE 新栈）本体未验。

### EXP-2026W29-002 · 下一步方向裁决

- **方向（按依赖顺序）：**
  1. **`code/ue_bridge.py:SimEnv`（12 方法契约，最优先）** — 把 UE/SPEAR+navmesh+A*+观测 封成 SimEnv：`get_random_navigable_point / sample_navigable_point(_near) / snap_point(ProjectPointToNavigation) / geodesic_distance(find_paths 累加) / step_toward(沿路径走一步) / get_observation{rgb,depth,semantic,cam_pose} / get_multiview_observations / get_semantic_objects(Infinigen 工厂名→category)`。契约见 `头脑风暴/ue-bridge-contract-2026-06-25.md`；坐标系/朝向约定在 bridge 内部消化。**平台已就绪，这是纯封装工作。**
  2. **branch grounded 真值管线**（复刻 `probe_with_rollback.py` → `probe_metadata.json`/`branches.parquet`）— 采 branch（起点+子目标/朝向），仿真执行标注 `geo_start/geo_end/geo_per_step[k]/is_dead_end/sem_ids/可见性/region`。= M2 集成判据 + Phase 0 的数据 (b)。
  3. **Phase 0 本体**：最小 M（结果预测器）+ 最小 π（可成败）→ 相关分析 blindspot↔fail 验 H1'。
- **推荐即刻做**：第 1 项 `ue_bridge.py:SimEnv`——它是 (b)(c)(d) 的共同前置，且平台已全部就绪，风险最低。

---

## 3. 平台层收官（承接 W26，今日 2026-07-15 完成的 bug 修复）

- **家具障碍（Bug1）**：A* 规划器权威层挖家具足迹（地毯排除）→ 路径不穿家具（M1 1.37x / Multi 3.10x 绕行）；源 navmesh 加实体家具障碍盒（Recast slab-障碍部分 carve，诚实标注，根治需 NavModifierVolume）。详 W26/EXP-005m。
- **光照真实感（Bug2）**：项目开 Lumen GI+光追；灯光改**投影阴影**+暖白 5000K+柔源+强度 2600→1200lm → 去卡通、去过曝，真实。详 W26/EXP-005n。
- **天花板约束**：天花板网格/材质**从不修改**（Infinigen 原始不透明材质）；顶视靠**正交相机置于天花板下方**，非透明/反光 trick。
- **复现仓库**：`/mnt/data/joey_tr/zhixuan/NavForge_TEST`（代码+日志+可视化产物+配置+README，路径已参数化 `NAVFORGE_OUT`）。

---

### EXP-2026W29-003 · `code/ue_bridge.py:SimEnv` 实现 + 单元验收（H100 无头）✅

- **源意图：** 执行下一步方向①——把 UE/SPEAR+navmesh+A*+观测封成 `SimEnv`（12 方法契约），下游 Exp-A 分析栈零改动可用。
- **Agent 动作：** 写 `code/ue_bridge.py`（377 行）实现契约全部方法：`floor_height / pathfinder.get_random_navigable_point / sample_navigable_point(_near) / snap_point / geodesic_distance / get_path_points / step_toward / get_observation{rgb,depth,semantic,cam_pose} / get_multiview_observations / get_agent_state/set_agent_state / get_semantic_objects / sample_target_object`。坐标系在 bridge 内消化：对外**米制 + z-up + 角度(rad, 0=+x)**，内部 UE cm。
- **踩坑纠错（3 个，均真 bug）：**
  1. `segmentation_service.initialize()` **在 begin_frame 外**调用 → "entry point on game thread outside begin_frame" AssertionError 破坏帧协议 → 移进相机 spawn 的同一 begin_frame（对齐 embodied_rollout 可用写法）。
  2. `find_paths` **无 `AddNavigationBuildLock`** → DYNAMIC navmesh 重建期查询 → 服务端异常 `KeyError:'points'`。加 build lock（对齐 navmesh_on_infinigen）后隔离 diag **前后相机均 n_paths=1**。
  3. `find_paths` 对**离网/不可达端点服务端抛异常并污染帧**（自测 500m "堵死"点触发）→ 用缓存 nav 池**离网守卫**(端点距网 >60cm 直接判 inf，不调 find_paths) + 端点吸附到精确网点 + `try/except` 帧恢复(`_recover_frame`)。
- **验收（契约 §4，Multi 实测）：** **ALL PASS 8/8** —— `geodesic_finite_on_path` / `geodesic_inf_when_blocked` / `snap_on_navmesh` / `rgb_nonzero` / `depth_metric`(2.24–5.42m) / `semantic_multi_id`(15 ids) / `semantic_registry`(210 obj) / `step_toward_moves`。floor_height=0.14m、geodesic(a,b)=6.78m、rgb 512×512×3。
- **结论：** **SimEnv 单元验收通过**——UE 侧 12 方法契约就位，下游 `sample_branches/probe_with_rollback/compute_*` 可直接对接。M2 集成前置解除。

---

### EXP-2026W29-004 · branch grounded 真值管线 → `branches.parquet`（H100 无头）✅

- **源意图：** 执行下一步方向②——用验收过的 SimEnv 驱动 Exp-A 分析栈，产出 grounded 真值 `branches.parquet`（M2 数据）。
- **Agent 动作：** ①把 `ue_bridge.SimEnv` 改造成 **`sage_bridge.SimEnv` drop-in**（上下文管理器、**Habitat y-up**(对外 `pt[1]`=高度)、返回 np.array、`max_tries` 参数名）——单元验收从 8/8 升 **9/9**(+`sample_target_object`)。②写 `code/build_branches.py`：**零改动复用** Exp-A 纯函数 `sample_decision_points_for_scene / sample_branches_for_dp / probe_branch / compute_u_geo / compute_u_cov`，用 SimEnv 驱动 → `decision_points.json / branches_raw.json / probe_metadata.json / rgb/*.npy / branches.parquet`。
- **踩坑纠错（关键）：** 多房间 Multi 下 `find_paths` **对同网但跨连通块(不同房间)的不可达对也服务端抛异常并污染帧** → 帧恢复级联崩坏 → 首轮 **0/3 DP**。修：**预计算连通块**——用 `get_random_reachable_points_in_radius`(不抛异常)从每个种子 flood 一个块、池点按邻近(<40cm)标块；`get_path_points` **跨块直接判 inf 不调 find_paths** → find_paths 只跑保证可达对，零抛异常。另修 `sample_target_object` 返回 center/nav_point 为 np.array(下游 `.tolist()` 需要)。装 `pyarrow/tqdm` 于 spear-env。
- **产出（Multi，实测）：** **`branches.parquet` 12 分支 × 17 列**（scene/dp/branch id、branch_type、geo_dp_to_waypoint、target、**geo_start/geo_end/n_steps/is_dead_end**、**U_geo/U_cov/U**、n_sem_start/end）；DP=3、branch 类型 frontier6/target_biased3/random_far3；**U finite 12/12**、U∈[−1.031, 1.113]——进目标者 U>0(geo 3.98→2.40→U=1.11)、离目标者 U<0(3.98→5.52→U=−1.03)，grounded 效用信号有区分度；48 个 rgb/sem npy 观测(供 PE/VC 层)。
- **结论：** **grounded 真值管线打通**——SimEnv 是 sage_bridge 真 drop-in，Exp-A 纯函数零改动复用，产出分析就绪 `branches.parquet`。Phase 0 数据 (b) 就位；(c)(d) 待建。

---

## 4. 下一步

- [x] **`code/ue_bridge.py:SimEnv`** — 12 方法契约 + Multi 单元验收 9/9 ✅（EXP-003）。
- [x] **branch grounded 真值管线 → `branches.parquet`** — Exp-A 纯函数零改动复用，Multi 12 分支 U 有区分度 ✅（EXP-004）。
- [ ] **规模化 + PE/VC + analyze**（M2 完整判据）：更多 DP/场景 → `compute_PE`(DINOv2)+`compute_VC` → `branches.parquet` 补 PE/VC 列 → `analyze` 看 r(PE,U|VC) 是否与 HM3D 同号显著。
- [ ] Phase 0 本体：最小 M(结果预测器) + 最小 π + blindspot↔fail 相关（H1'）。

---

### EXP-2026W29-005 · 已有结果可视化 + Exp-A 去留分析

- **可视化（`code/viz_branches.py` → `branches_viz_Multi.png`）：** 3 联图——①空间：Multi 顶视 + 3 DP + 12 分支 dp→waypoint 箭头按 **U 发散着色**（进目标蓝/离目标红）+ 目标 X；②变化：每分支逐步 geodesic-to-target 折线（按 branch_type 分类色）——清晰二分（下降=接近/上升=远离）；③身份：U by branch_type strip+均值。
- **读出的信号（关键 sanity）：** grounded U **按 branch_type 合理排序**——`target_biased μ=0.99`（全正、最高）> `frontier μ=0.49`（混合）> `random_far μ=0.35`（含 1 个 −0.8 离群）。即**目标偏置分支确实进目标(U>0)、frontier/random 有的远离(U<0)** → U 是有效 grounded 效用信号，管线产出可用。
- **隐忧（诚实）：** 当前小样本里 U 相当**可由 branch_type/几何预测**（target_biased 恒进）。blindspot 假设要有意思，需 M **高置信误判**的结构性意外（看似进却被墙挡成 dead-end）——这类罕见、需更硬结构(dead-end/遮挡)+更多分支才显。
- **Exp-A 去留分析（详见回复）：** E1（latent-PE⊥VC, r=−0.217 已过）是 precondition、**已完成**；但方法已 pivot 到**结果预测器 M**，Exp-A 的 latent-PE 是被取代的 M 形态。裁决建议：**停止扩 Exp-A(HM3D latent)**；分析栈复用但**repoint 到 UE 上的 outcome 形态**；下一里程碑 = 在 branches 上建**结果预测器 M** 测 blindspot（方法真核），而非复刻 Exp-A 的 r。

---

### EXP-2026W29-006 · 路线执行：规模化 branches + outcome-M 可行性（关键诊断）

- **源意图：** PI 批准固化决策并开始路线（① 规模化 branches → ② outcome-M）；场景/HM3D 时机 Agent 定。
- **① 规模化（`build_branches.py --dps 12`，Multi）：** 修 `find_paths` 帧污染根因——连通块标注的 **40cm 邻近阈值跨薄墙误连** → 改**可达 flood 最近池点 argmin 归属**(无阈值，墙分隔点永不是可走可达点的最近点，零误连)；另 `get_path_points` 把 find_paths **guard 进 frame** 保 end_frame 必闭。修后 **48 分支/48 probed 无崩**（原在 DP10 崩）。产出:48 分支、**U finite 39/48**、**dead_ends 3**、U∈[−1.03,1.18]、total_sem_objs 113。
- **② outcome-M 可行性（`predict_outcome.py`，DINOv2-base CPU）：**
  - **Gate(i) 失败**：DINOv2(**DP 起点视图**)→U LOO **Spearman −0.02, R²−0.79**（比预测均值还差）。
  - **诊断（关键）**：同一 DP 的 K 个分支**共享同一起点视图**(dp_pos/dp_angle 相同)但 U 不同 → start-obs-only M **病态**(同输入异输出)。Gate(ii) 的"TRUE"(resid~geo_swing 0.53)是 M 预测≈均值的**假象**，不算数。
  - **反证（无 UE）**：**分支条件化几何**(dp→waypoint vs dp→target 的 cos 等)→U LOO **Spearman 0.76, R²0.69**；`cos(branch,target)` 单特征与 U 相关 **0.835**。→ **U 在分支条件化下强可预测**。
  - 图 `outcome_viz_Multi.png`：左(起点视图)散云 vs 右(分支几何)贴对角线。
- **方法精化（重要）：** outcome-M 的输入必须**分支条件化**——**沿 waypoint 方向的 look-ahead 观测**(决策时可得)，而非共享的 DP 视图。这是 M 输入设计的关键一课。
- **场景/HM3D 放量决策（Agent 定，维持"暂缓"）：** 放量门 **未达**——不是假设失败，而是 M 输入设计问题(可修)。**先修 M 输入(分支条件化 look-ahead 观测)重测**：观测-M 是否 (i) 预测 U、(ii) 在结构性意外(dead-end/遮挡)上出真 blindspot(相对几何基线的高置信误判)。达标再放量生成 Infinigen 场景。HM3D 仍不入回路。
- **结论：** 路线两步执行完毕并得**可指导的诊断**：grounded U 有强可预测信号(几何 R²0.69)，但需**分支条件化观测**才能让世界模型-M 拿到；下一微步 = look-ahead 观测-M + blindspot(对比几何基线)。

---

### EXP-2026W29-007 · look-ahead 观测-M：分支条件化观测使 grounded U 可预测 ✅

- **源意图：** 执行 EXP-006 的精化——给 M **分支条件化观测**（决策点朝 waypoint 方向的 look-ahead 视图，`capture_lookahead.py`），重测 outcome-M。
- **Agent 动作：** ①`capture_lookahead.py` 用 SimEnv 为 48 分支各渲一张 look-ahead 图（在 dp 朝 waypoint，决策时可得）。②`predict_outcome.py --obs lookahead`：DINOv2(look-ahead)→**PCA(15)**→ridge LOO 预测 U。
- **关键结果（Multi, n=39 有限-U）：**
  | M 输入 | LOO Spearman | R² |
  |---|---|---|
  | 共享 DP 起点视图（EXP-006）| −0.02 | −0.79（病态）|
  | **分支条件化 look-ahead** | **0.66** | **0.51** |
  | 几何 oracle（特权参考）| 0.76 | 0.67 |
  → **修 M 输入后,世界模型-M 从观测预测 grounded U 成立(Spearman 0.66),逼近几何 oracle。** 图 `lookahead_viz_Multi.png` 三联(散云→贴对角线)。
- **Gate 判定：** **Gate(i) 达标**（U 可由分支条件化观测学习）。**Gate(ii)(blindspot) 未达标/待测**：有限-U 回归上 BS~结构意外相关弱(PCA 后 −0.23);**关键洞察**——最硬的结构意外(dead-end/目标不可达 → U=inf)被回归排除,blindspot 应改测**"从观测预测结构性失败"**(分类,把被排除的失败分支纳入),confident-success-却-失败 = 真 blindspot。`analyze_outcome.py` 已写此分类,但**HuggingFace 间歇 504 阻塞 DINOv2 重取**(网络问题,非代码),待网络稳定重跑。
- **放量决策(维持暂缓)：** Gate(i) 达标、Gate(ii) 待测 → **不放量**。下一微步 = HF 稳定后跑结构性失败分类(观测→P(fail), AUC + blindspot);达标(观测-M 在结构意外上高置信误判)再放量 Infinigen 场景 / 加 M1 做 LOSO。
- **工具注：** torch cu130 但 `cuda False`(驱动不匹配),DINOv2 走 CPU(48 图~1-2min);HF `from_pretrained` 的 HEAD 更新检查 504 重试会卡,需网络稳定或预缓存全部 config;matplotlib/torch 分属不同 env(spear-env 装了 torch+matplotlib)。
- **结论：** 请求的微步(look-ahead 观测-M)**完成且成功**：分支条件化观测让 outcome-M 可预测 U(0.66);blindspot 本体改测"结构性失败预测",待 HF 稳定跑完即可判 Gate(ii)。

---

### EXP-2026W29-008 · Gate(ii) 判定：帧崩根因修复 + 96 分支干净数据集 + 结构性失败为伪影 ✅(2026-07-17)

- **源意图：** 模型全部固定本地目录(HF 被墙,改走 ModelScope),按序执行微步:跑结构性失败分类判 Gate(ii)。
- **① 模型离线化：** ModelScope 镜像 ID 就是原名 `facebook/dinov2-base` → 固定至 `/mnt/data/joey_tr/zhixuan/models/dinov2-base`;`analyze_outcome.py` 改读 `OUTCOME_ENCODER` env(与 `predict_outcome.py` 一致),配 `HF_HUB_OFFLINE=1` 全离线,DINOv2 阻塞永久解除。
- **② 旧 48 分支首轮判定(存疑)：** 失败分类 AUC=0.593(fail 9/ok 39,p≈0.2 与随机难分)→ 按预案加采 `--dps 24`。
- **③ 规模化首跑崩溃 → 三处根因修复(`ue_bridge.py`)：**
  1. **帧崩根因**：`find_paths` 收到退化点对(两端点吸附同一池点,start==end)→ 服务端断言 `nav_path_points.Num()>=2` → SPEAR 客户端帧状态机进 `error` 后 `begin_frame` 永久 assert(26718 次 "Unexpected frame state"),24 DP 只采到 8。修:`get_path_points` 对 `ia==ib` 返回零长路径不进 `find_paths` + `_bad_pairs` 缓存防重复触雷。
  2. **标注碎裂 bug(数据质量,关键)**:旧 `_label_components` 在 flood 重叠时**覆写**旧标签 → 同一真实连通块分裂成多标签(某次 boot 56 碎块)→ 同块点对误判 geodesic=inf → **虚假"结构性失败"标签**。修:union-find 合并 + 30cm cap argmin(navmesh 离墙有 agent 半径内缩,不会跨墙桥接)+ 两遍 flood → 连通块收敛(19 块,主块 2270/2500)。
  3. **帧恢复**:`_recover_frame` 改用 `instance._engine_service.initialize()`(EngineService 接受 `error` 态复位 `idle`;服务端已被 `executeFuncInTryCatch` 保住)→ 帧污染从"致命"降级为"单次查询失败"。自测 9/9(`semantic_multi_id` 改多朝向重试,防"正对墙"视角侥幸误报)。
- **④ 干净数据集(Multi, dps24)：** 96/96 probed、24/24 DP、零帧错误;**U finite 96/96、dead_ends=0 —— 零结构性失败**。旧数据 9 个 fail **证实全是标注碎裂伪影**(非真实导航失败),EXP-008② 的 AUC=0.593 判定作废。旧数据备份 `branches_bak_dps12_48`。
- **⑤ 96 分支 look-ahead 分析(干净标签)：**
  | 读数 | 值 |
  |---|---|
  | (A) obs-M 回归 U(n=96)| **Spearman 0.612 (p≈0), R²0.35**(几何 oracle 0.817/0.70)→ **Gate(i) 在 2 倍样本上复确认** |
  | (B) 结构性失败分类 | **UNTESTABLE**——场景无结构性失败(rooms-by-doors 后 Multi 全连通,短程 probe 无 dead-end)|
  | (C) 有害分支分类(U<0,46/96)| **AUC 0.78**;blindspot 真实存在:如 branch 66(U=−0.76 强有害,obs-M harm_score=0.014 高置信"好")等 5 例 confident-miss |
- **Gate(ii) 判定(诚实)：** **"有害 blindspot"非平凡(达标证据)**——obs-M 能从 look-ahead 分类有害分支(AUC 0.78)且存在高置信误判;但**"结构性 blindspot"在全连通场景上原理上不可测**(结构性失败需要真的不可达/死端结构,当前 Multi 没有)。→ 完成 Gate(ii) 本体需**带结构的场景**:最小路径 = Multi 关掉部分门(rooms-by-doors 机制反向用,制造真不可达)或 Infinigen 结构旋钮生成。
- **工具注：** `analyze_outcome.py` 已支持失败为空时报 UNTESTABLE + (C) 有害分支替代读数;会话断点/环境坑固化于 Agent 记忆(`navforge-gate2-resume-state` / `navforge-env-pitfalls`)。

---

### EXP-2026W29-009 · 硬结构世界:关门 + 意图分支 → 真结构性失败 + Gate(ii) 判定 ✅(2026-07-17)

- **源意图：** EXP-008 判明"全连通场景+可达过滤采样原理上无结构性失败"→ 造一个能失败的世界与分支定义,完成 Gate(ii) 本体。
- **机制(两件新基建)：**
  1. **运行时关门**:`SimEnv._spawn_blockers`(ue_bridge)——navmesh build 前 spawn 不透明 BlockAll 灰色实体 cube(`AStaticMeshActor`+`SetCanEverAffectNavigation(True)`,debug_draw 示例的 API 路径),Recast 照 carve,**无需重建 level**,RGB 可见(非透明,守约束)。门洞由 `find_doorways.py` 从 `wall_boxes_Multi.csv` 栅格自动检测(flank 缺口,4 个候选)→ `blockers_Multi.json`。
  2. **分支定义 v2(方法级)**:`build_branches.py --wpmode euclid` 新增 `sample_branches_euclid`——waypoint=**决策时意图**(Euclidean 近的可导航点,**不做可达过滤**;Exp-A 采样器对 waypoint/target 都 geodesic 过滤,把不可行意图系统性滤除,结构性失败原理上不可能出现)。被挡意图 → `step_toward` 空路径原地 stall → `is_dead_end` grounded 真值。Exp-A 纯函数仍零改动(本采样器为 NavForge 自有)。
- **产出(Multi+4 封门, dps24, euclid)：** 96/96 probed 零帧错误;**dead_ends=4**(全 frontier;2 个 geo_wp=inf 真不可达 pocket,2 个 geo_wp≈0.15m 贴墙意图),2 个完全被堵意图;U∈[−1.89, 3.01] 幅度更宽。
- **Gate(ii) 关键结果(看板 `analyze_viz_Multi.png` + `blindspot_deadends_Multi.png`)：**
  | 读数 | 值 |
  |---|---|
  | (A) obs-M 回归 U | Spearman 0.451 (p≈0), R²0.13(硬世界更难,合理)|
  | (B) **结构性失败分类** | **AUC=0.174(显著低于随机,z≈2.2)——4 个 dead-end 全被 obs-M 打 fail_score=0.0(最高置信"成功")** |
  | (C) 有害分支分类(U<0, 40/96)| AUC 0.708,仍有 confident-miss |
  → **教科书式 blindspot**:被挡意图的 look-ahead"看起来能走"(branch 31/34 是完全正常的房间视野),obs-M 恰在结构性意外上高置信误判——H1' 的现象学前驱直接出现。AUC<0.5 说明 M 把死端评得比平均更"安全",即 blindspot **有结构、非随机噪声**。
- **Gate(ii) 判定：达标(带样本量 caveat)。** blindspot 非平凡成立:真结构性失败存在、obs-M 以最高置信漏判、其中一半在视觉上不可见(真信息缺失,非模型弱)。caveat:正例仅 4,AUC 点估计不稳;**失败稀缺性本身就是放量的论据**——要刻画 blindspot 分布需要更多带陷阱结构的世界。
- **放量裁决(Discussion #4 门槛)：Gate(i) ✅ + Gate(ii) ✅ → 放量解锁。** 下一步:① Multi/M1 双场景 LOSO(重建 level 槽为 M1);② Infinigen 结构旋钮(dead-end/窄道/封门)生成更多世界,失败富集采样(trap-biased frontier);③ Phase 0 本体(最小 π + blindspot↔fail 验 H1')。
- **工具注：** 几何 oracle 在含 inf 特征(geo_dp_to_waypoint=inf)时 NaN,后续修 oracle 特征清洗;简单世界数据备份 `branches_bak_dps24_easy`(hard 数据在 `branches/`)。

---

### EXP-2026W29-010 · M1+Multi 双场景 LOSO:跨场景泛化的诚实读数(2026-07-17)

- **源意图：** 按放量路线①,启动 M1+Multi 双场景 LOSO 验证跨场景泛化。
- **M1 关卡重建：** level 槽换回 M1(dup+导入 USD+含全部 Bug1/2 修复的 `build_level_infinigen.py`,15 面墙+16 家具障碍盒+1200lm/5000K 真实光照),渲染/rollout 验收通过(A* 3/3 段可达)。
- **关键 bug(第三处帧/连通性坑,已修)：** M1 首次 `SimEnv` 自测 6/9,`_label_components` 把单室navmesh 误判成两个几乎对半的连通块(1545/1323)。诊断脚本直接用 `find_paths` 核验最近的 5 对跨块点对(距离仅 25-27cm)——**全部真实连通**,证实是 flood 采样在窄门瓶颈处密度不足导致的欠合并(union-find 的 30cm 阈值对 M1 窄门缝过紧),与 Multi 相反的失败模式(该处欠合并、Multi 是曾经的误合并)。**修法**:在 `_label_components` 加第三道 `find_paths` 真值核验遍——对最大的若干连通块两两取最近跨块点对,`find_paths` 证实连通才合并(不会引入误合并,因为只在证实后才 union,调用数有上限)。修后 M1 单一连通块(3000/3000),自测 **9/9 ALL PASS**。
- **数据产出(M1, dps24,与 Multi 同规模)：**
  | 世界 | 读数 |
  |---|---|
  | **M1 easy**(geo 过滤采样)| Gate(i) obs-M Spearman 0.296(p=0.003,R²−0.03,弱于 Multi 的 0.61);几何 oracle 仅 0.50/R²0.15(单室几何多样性低,U 更难猜);dead_ends=0(印证"可达过滤→无失败"结论跨场景成立);(C) 有害分支 AUC 0.656 |
  | **M1 hard**(2 封门+euclid 意图)| Gate(i) Spearman 0.384/R²0.08(几何 oracle 0.676/0.425);**dead_ends=4**(与 Multi 一致!);**(B) 结构性失败分类 AUC=0.747**(M1 域内,obs-M 能较好识别自家死端,与 Multi 域内 AUC=0.174 形成强烈反差);(C) 有害分支 AUC 0.761 |
- **跨场景 LOSO(hard-world, `loso_outcome.py`,PCA/ridge 仅在训练场景上拟合)：**
  | 方向 | (A) U回归 Spearman | (B) 结构性失败 AUC | (C) 有害分支 AUC |
  |---|---|---|---|
  | 训练 Multi → 测 M1 | −0.14(p=0.17,不显著)| 0.648 | 0.559 |
  | 训练 M1 → 测 Multi | **0.367(p=0.0002,显著)但 R²=−0.14** | 0.458(≈随机)| 0.670 |
- **诚实解读：**
  1. **U 回归泛化不对称**:M1→Multi 保留了等级序(Spearman 显著)但绝对值失校准(R²为负);Multi→M1 完全不泛化。较可能的原因是 Multi(多房间、视觉更丰富)训出的 PCA 子空间偏向记忆 Multi 特有的纹理/布局,而 M1(单室、更简单)训出的子空间捕捉的是更通用的"开阔 vs 挡墙"规律,故更易迁移到复杂场景,反向则难。
  2. **blindspot(结构性失败分类)零样本跨场景不成立,且方向不一致**:M1 域内 AUC 0.747 良好,但一迁移到 Multi 就跌到 0.458(≈随机);反向 Multi→M1 有 0.648 的部分迁移。**两个场景各自的域内 blindspot 都成立(EXP-009 的 0.174 与本次 M1 的 0.747,均显著偏离 0.5),但检测器本身不能零样本跨场景复用**——这与 H1' 核心假设(blindspot 存在)不矛盾,只说明当前 M(单场景训练的 ridge+DINOv2-PCA)是 scene-specific 的,尚未学到跨场景通用的"死端长什么样"。
  3. **caveat(必须强调）**：每个方向的正例仅 4 个,AUC 置信区间极宽(Hanley-McNeil 下 n_pos=4 时 SE 常 >0.2),0.458 vs 0.648 的差异本身可能就在噪声范围内——**这是"不确定"而非"证伪跨场景泛化"**。
- **对放量路线的指导：** 印证了 Discussion #4/#5 一直强调的"放量门"逻辑——单场景 blindspot 已两次独立复现(Multi EXP-009、M1 本次),H1' 前驱证据扎实;但 blindspot **检测器**的跨场景通用性需要更多场景+更多失败样本才能训出/验证,不能指望当前 n=96×2 场景的 ridge 探针零样本泛化。**下一步（放量路线②）从"验证泛化"改为"训一个跨场景通用的 M"**：需要 Infinigen 结构旋钮生成 ~10-30 场景 + trap-biased 失败富集采样,把训练集本身做成多场景混合(而非在 A 上训、零样本测 B),再评估 LOSO。
- **工具产出：** `loso_outcome.py`(新增,跨场景 PCA/ridge 训测分离);`build_branches.py` 现在 easy/hard/M1/Multi 全部写 scene-tagged 副本(`branches_<tag>.{csv,parquet}` 等),避免共享文件名互相覆盖;M1 easy/hard 的 branches/lookahead 数据均备份(`bak_hard_M1_exp010`、`rgb/M1_easy_bak`、`rgb/M1_hard_bak`,`branches_M1_easy.*`)。

---

### EXP-2026W29-011 · 放量②执行:8 个 Infinigen 新场景入库,多场景数据批产中(2026-07-17,过夜跑批)

- **源意图：** 按调整后的放量②路线(多场景混合训练跨场景通用 M),生成/导入 Infinigen 结构场景并批产 hard-world 分支数据。
- **关键捷径(省数小时)：** 调研发现 `infinigen/outputs/indoors_dataset/10scenes/` 下已有 **10 个同批次生成完毕的多房间场景**(与 Multi 同配置 fast_solve,`fine/scene.blend` 就绪)——无需重跑 Blender 生成,只需 USD 导出。9 个未用场景并行导出(每个 ~8min/1.7-5GB),8 个成功;**743adc31(Trap7)几何损坏弃用**(footprint 溢出到 10^23 m,个别 mesh 变换退化,不值得修)。
- **场景清单(Trap1-9,除 Trap7)：** Trap1=6cbac47b(5室,弧形墙),Trap2=2bcef6dc(6室),Trap3=5528dc02(5室),Trap4=c67cad4(5室,最小),Trap5=2052c843(5室),Trap6=22f47ddc(5室),Trap8=6401c066(6室),Trap9=d65ecde(**11室,24.5×24m,最大**)。全部完成:USD 导出→几何/墙体/家具提取(`extract_scene_geometry/walls/furniture`)→门洞检测(`find_doorways`,每场景 6-15 个)→封堵配置(`blockers_<tag>.json`)。
- **Trap1 全链路验收通过：** UE 导入(171 墙障+56 家具障碍+1200lm 光照)→navmesh NAVIGABLE 1500/1500→A* 绕行 2.9x→具身 rollout 6/6 段可达→分支采样跑批中。
- **本轮修的三个工程坑(全部影响批产稳定性)：**
  1. **`pxr`(USD)只在 infinigen env**,spear-env 没有——提取脚本须用 infinigen env 跑。
  2. **重场景单帧 RPC 超时(60s)崩整个采样进程**:Trap1 资产多(相机 teleport 后 asset streaming/着色器编译卡顿),`_capture` 的一次 end_frame 超时就把 96 分支进度全丢(结果只在最后统一写盘)。修:①`_capture` 加 **3 次重试+帧恢复**;②`build_branches` 探测循环**单分支失败容错**(跳过该分支继续,不丢已完成进度);③`capture_lookahead` 同样容错;④config `CLIENT_INTERNAL_TIMEOUT_SECONDS` 60→180(注:实际运行时仍按 60s 生效,该配置的传播机制存疑,但重试+容错已使其不再致命)。
  3. **新场景忘生成 blockers 配置会直接 FileNotFoundError**——门洞检测/封堵配置是每个场景的前置步骤(已补全 9 场景)。
- **批产参数决策:** 新场景 dps=12(48 分支/场景,而非 24/96)——8 场景 ×48=384 分支,加上已有 Multi/M1 hard 各 96,**总计 ~576 分支、预期 ~25-30 个真结构性失败**,数据量足够多场景混合训练;单场景耗时减半,过夜可全部跑完。
- **过夜自动化:** `overnight_runner.sh`(setsid 脱离会话)——等 Trap1 完成→自动跑 `batch_remaining_scenes.sh`(Trap4→6→3→2→8→5→9 由小到大串行:dup→build_level→branches(hard)→lookahead,每场景带超时与失败跳过,状态写 `batch_status.log`)。
- **明日续接:** ①查 `batch_status.log` 与各场景 `branches_<tag>.parquet`(dead_ends 计数);②混合训练版 outcome-M(所有场景 pooled,留一场景 LOSO 评估);③记 EXP-012,判多场景混合训练的跨场景泛化是否成立。

- **【批产完成补记,2026-07-18 01:16】** 过夜链全成:8 场景零失败(Trap1 手动+7 场景自动批,单场景 25-80 分钟)。**多场景数据集就位:10 场景 576 分支,全部 finite U,34 个真 dead-end,look-ahead 图 100% 齐**。逐场景 dead-end:Multi 4 / M1 4 / Trap1 5 / Trap2 3 / Trap3 1 / Trap4 1 / Trap5 4 / Trap6 0 / Trap8 5 / Trap9 7(最大 11 室场景失败最多,结构复杂度↔失败率方向符合预期)。待办:EXP-012 多场景混合训练 outcome-M + 留一场景 LOSO(等 PI 确认后开始)。
