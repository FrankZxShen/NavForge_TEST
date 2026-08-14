# NavForge: Blindspot-Driven Generation of Verified Navigation Worlds

> 草稿版本：v5.2 ｜ 日期：2026-06-25 ｜ 状态：**进入实施**（双轨并行：Infinigen 出场景 ∥ 在新栈复验 blindspot）｜ 详见 §11–§12
> 前身：idea-draft-v5-2026-06-22 (NavForge v5)。
> v5→v5.1 主要变更：
> ① **定位泛化**：从"室内具身导航"扩到**泛用导航寻物世界生成**(具身 AI 与**游戏 NPC 导航/寻物**通用)；platform、task、predictor 三个维度都做成可替换。
> ② **平台分工明确**：**UE5/SPEAR = 主仿真/训练平台**(游戏引擎→游戏可用性)；**Habitat/HM3D = 仅做跨仿真验证与迁移**。
> ③ **生成器换成 Infinigen-Indoors**(约束求解→场景天然 grounded/合法),**不再在 UE 里手工造场景**(v4/v5 自建布局已两次撞墙:悬空/穿模/布局乱)。
> ④ **novelty 收窄**:核心是 **world-model blindspot 驱动的课程 + grounded verifier 闭环**;**不**把"agentic scene generation"当贡献(已被 Holodeck/ProcTHOR/Infinigen/SAGE'26 覆盖)。
> ⑤ **predictor M 抽象成接口**(navigation-outcome predictor),V-JEPA 只是默认实例;支持非视频 backbone。
> 关联/对照：Infinigen-Indoors(CVPR'24)、Holodeck、ProcTHOR、SAGE'26(agentic scene gen)、SimWorld Studio、TongSIM、UED(PAIRED/PLR/ACCEL)、SPEAR、Habitat-Lab。

---

## 1. 一句话总结

**NavForge 是一个"造什么导航世界最有用"的研究框架:用 grounded verifier 保证生成世界合法可训,用一个可替换的导航结果预测器 M 的"高置信认知盲区"驱动课程,决定下一批要生成的世界结构,从而训练出在未见结构/外观上更鲁棒的导航寻物策略 π——平台(UE/游戏)、任务(PointNav/ObjectNav/GOAT/fetch-quest)、预测器(V-JEPA 或其他)三者均可替换。**

---

## 2. 定位 & 范围(本次澄清的核心)

- **要做的是"通用方法",不是某一栈的工程**。三条普适轴:
  - **平台普适**:核心方法不绑定具体引擎。**主场 = UE5/SPEAR**(它是游戏引擎,生成的世界+策略天然能用于游戏导航/寻物)。
  - **任务普适**:PointNav / ObjectNav / GOAT / 游戏式"取物任务(fetch quest)" 共用同一套 branch-level 预测+偏好学习接口。
  - **预测器普适(可扩展)**:M 是"导航结果预测器"接口;V-JEPA 2 只是默认实例,可换成更轻的学习式预测器或几何/语义特征预测器。贡献在**框架**,不在 backbone。
- **Habitat 的角色 = 仅验证/迁移**:"UE 训练 → Habitat/HM3D 真实扫描评测"作为**跨仿真泛化**卖点;Habitat 不参与生成与训练主回路。
- **诚实边界(判断)**:"可用于游戏"作为**设计普适性论证 + 一个可选 game-nav demo**;严谨指标仍在标准导航 benchmark。不在没有游戏实验时硬 claim 游戏 SOTA。

---

## 3. 核心创新(收窄后,只押真正独有的)

> 已被现有工作覆盖、**不**作为贡献主张:agentic / LLM 驱动的室内场景生成(Holodeck、ProcTHOR、Infinigen、SAGE'26);约束式合法布局(Infinigen、Holodeck)。这些**直接复用**。

- **C1(主):World-model blindspot 作为"造什么世界"的信号。**
  研究假设:**预测器 M 最容易"高置信误判"的导航结构,往往是规划器 π 最需要训练的结构。** M 不预测完整世界,只预测 branch-level 导航结果(goal progress / dead-end 概率 / k 步可达 / 窄通道碰撞风险 / 目标可见性 / region 类型);由 UE/NavMesh grounded 真值校验,形成 blindspot score(预测误差、分支误排序、对 dead-end/shortcut 的过度自信、ensemble 分歧)。
- **C2(支撑):Grounded verifier 闭环。**
  每个生成世界进训练前过 grounded 验收(physics/collision/navmesh/reachability/episode 有效性),真值来自仿真器执行而非生成器自评。**注意**:Infinigen 的约束求解已保证大部分 grounded 合法性,verifier 主要补 navmesh/可达/任务级检查 + 拒收异常。
- **C3(主实验):What-Worlds-to-Build Bake-Off。**
  在相同预算下比较四类课程信号 **Random / Diversity / Policy-regret / M-blindspot**,看谁训出更强的 held-out/OOD 导航策略。这是论文的命门实验,不是只秀生成系统。
- **C4(可选):predictor-agnostic 验证。** 用 ≥2 个不同 backbone 的 M 复现 blindspot 课程,证明结论不依赖 V-JEPA(支撑"可扩展")。

---

## 4. 系统组成(改后)

```text
Curriculum(blindspot) ──设定生成参数/约束──▶ Generator: Infinigen-Indoors(+nav-structure 约束 DSL)
                                                  │  导出 OBJ/FBX/USD
                                                  ▼
                                         Importer ──▶ UE5 / SPEAR(主仿真:渲染/物理/NavMesh/GT/agent rollout)
                                                  │
                              Verifier(grounded 验收) ◀┘
                                                  ▼
                                  Learner: 预测器 M(可替换) + 规划器 π(偏好学习)
                                                  │ M 的 grounded 预测误差
                                                  ▼
                                         Blindspot 分析 ──▶ 回到 Curriculum
                            (旁路)Habitat/HM3D:仅做跨仿真验证/迁移评测
```

- **Generator = Infinigen-Indoors**(Blender,约束 DSL + 求解器,天然 grounded)。**Builder 的真正工作量 = 给它的约束 DSL 增补"导航结构"约束**(dead-end / hub / 窄通道 / shortcut-vs-detour / 遮挡目标 / 相似地标干扰),让 blindspot 信号可以映射成可生成的结构旋钮。
- **UE5/SPEAR = 主仿真/训练平台**:导入 Infinigen 场景 → 渲染 RGB/depth/semantic、build NavMesh、采 episode、agent rollout、抽 branch 真值。**不再在 UE 里手工 spawn 拼房间。**
- **Verifier**:navmesh build / start-goal reachable / 通路不堵 / episode 有效;不合格 → repair/reject。
- **Predictor M(接口化)**:输入 branch 观测,输出导航结果预测 + 不确定度;默认 V-JEPA 2-AC,可换。
- **Planner π**:据观测 + M 预测选 branch/waypoint;偏好学习(UE 给每个候选 branch 的 grounded utility → A≻B 偏好)。
- **Curriculum(blindspot)**:读 M 误差 / π 失败 / verifier 报告 → 决定下一批 Infinigen 生成参数与约束。
- **Valid Level Bank**:所有过验收的世界 + 其 navgraph/episodes/branch GT/轨迹/M 误差,作训练/测试/分析/复现资产。

---

## 5. 关键选择的理由(都对着我们踩过的坑)

- **为什么 Infinigen 而非自建 UE 布局**:我们 v1/v2 在 UE 里手工 spawn → 悬空/穿模/布局无逻辑(根因:无 grounding、无布局规则、无 prefab anchor、墙顶网格误用)。Infinigen 的**约束求解器从定义上保证合法布局**,把这些问题免费解决;且导出 OBJ/FBX/USD 进 UE 是官方支持路径。
- **为什么 UE 主场而非 Habitat 主场**:目标要**泛用到游戏**——UE 是游戏引擎,世界与策略天然可游戏化;且已有 SPEAR 渲染/GT 管线沉淀。Habitat 留作**跨仿真迁移验证**(也是泛化卖点)。
- **为什么 predictor 接口化**:让贡献落在"blindspot 课程框架",不被"用了 V-JEPA"绑死;也便于审稿人相信结论的普适性。
- **为什么 novelty 收窄**:agentic/约束场景生成已是 prior art(Holodeck/ProcTHOR/Infinigen/SAGE'26)。硬 claim 会被一刀砍;独有的是 **blindspot 把"造什么"接进生成回路**。

---

## 6. 实验方案(重排:先验科学内核,再投闭环)

> 排序原则:把 make-or-break 的科学问题(blindspot 是否有意义)放在不需要完整生成闭环的位置,先用现成场景验,成立再投工程。

- **Phase 0 · Blindspot 假设(现成场景,先做,最关键)**
  - 在**现成可导航场景**(Infinigen 现成生成的 / HM3D / ProcTHOR / 我们已有的 apartment_0000)上:训一个 M,用 UE/NavMesh 拿 branch grounded 真值,测 **M 的高置信误差是否与 π 失败/低 SPL/错选 branch 相关**。
  - 判据:`oracle branch > M-guided > no-M`;高置信 M 误差对应更难导航的情形;M 误排序预测 π regret。**不依赖自建生成器。**
- **Phase 1 · 生成→验收→可训 闭环可行性**
  - Infinigen(+nav 约束)生成 50–100 个世界 → 导入 UE → Verifier 验收 → 采 episode。
  - 指标:verifier pass rate、navmesh build 成功率、start-goal reachable 率、导入后碰撞/穿模率、单场景生成耗时。
- **Phase 2 · 生成世界能训出导航策略**
  - 对比:zero-shot / Random level bank / Diversity level bank / oracle-preference 上界。指标:SR/SPL/SoftSPL/碰撞率/路径比/回溯率。
- **Phase 3 · What-Worlds-to-Build Bake-Off(主实验)**
  - 同预算比 **Random / Diversity / Policy-regret / M-blindspot**;主评测:in-dist held-out UE、OOD layout、OOD asset、OOD 视觉风格、Habitat/HM3D 迁移。
  - 主结果:M-blindspot 课程在 OOD(尤其未见导航结构 + 视觉漂移)上更强。
- **Phase 4 · 机制分析**:按导航结构(dead-end/hub/遮挡/相似地标/窄通道/长走廊/shortcut/语义误导)拆解 blindspot 课程偏好的结构 vs π 的 failure mode;与 policy-regret 的选择差异。
- **可选 · predictor-agnostic ablation**(换 backbone 复现 C1/C3)+ **game-nav demo**(在生成的 UE 关卡里跑一个取物任务,证明游戏可用性)+ **生成式资产增强**(Hunyuan3D/HY-World 当视觉/资产 OOD,仅 ablation,不作主线)。

---

## 7. 与现有工作的差异化(诚实)

- **Holodeck / ProcTHOR / Infinigen / SAGE'26**:做"合法 + agentic/约束 室内场景生成"。我们**复用**之(Infinigen 当生成器),**不**与之争"生成"novelty。差异:我们决定**造什么**的信号是 M 的认知盲区,且有 grounded verifier + 导航课程闭环。
- **SimWorld Studio**:UE + 编码 agent + 协同进化(**策略成功率**驱动)。我们用 **blindspot** 驱动,且生成器外置(Infinigen)更可控;用作 policy-success baseline。
- **UED(PAIRED/PLR/ACCEL)**:外环近邻,用 **regret**。我们正面比 regret,主张 blindspot 在导航结构上更高效(C3)。差异化护城河 = `grounded verifier + 导航结构课程 + blindspot 信号`的组合,而非单一信号。
- **TongSIM**:随机多样性 + 人工过滤;我们目标函数相反(主动求让 M 困惑的结构)。

---

## 8. 开放问题 / 待定项(brainstorm,需逐个收敛)

- **Q1**:Infinigen 的约束 DSL 能多大程度表达"导航难度结构"(dead-end/shortcut/窄通道)?需要扩多少?——**这是 Builder 的主要工作量,要早做小验证。**
- **Q2**:Infinigen(Blender)↔UE 每轮往返的吞吐与自动化程度?能否批量、headless、稳定导入 + 自动 build navmesh?
- **Q3**:M 的"接口"具体签名(输入 = branch 局部观测?输出 = 哪几个 navigation outcome?)需固定下来,才能做 predictor-agnostic。
- **Q4**:blindspot score 的具体定义(残差 / 分歧 / 误排序 / 过度自信)用哪个、怎么聚合成"下一批生成参数"?
- **Q5**:"游戏可用性"到底做到哪一步——仅设计论证 + 一个 demo,还是要一个游戏 benchmark?(影响范围与工作量)
- **Q6**:π 用偏好学习(KTO)还是 RL?偏好学习是否足以体现课程差异?

---

## 9. 风险 & 对策

| 风险 | 等级 | 对策 |
|---|---|---|
| 核心赌注不成立(blindspot 与 π 失败无关) | 🔴 | **Phase 0 先在现成场景上廉价验**;不成立则退 regret(撞 UED)或重审 |
| Infinigen 约束 DSL 表达不了导航结构 | 🟡 | Q1 早做小验;退路:在导入后于 UE 侧做结构化扰动(开/堵门、加隔断)补充 |
| Infinigen↔UE 往返管线脆弱/慢 | 🟡 | headless 批处理 + USD 路径;先打通单场景再规模化 |
| novelty 被指 = agentic gen 已有 | 🟡 | 收窄到 blindspot 课程 + verifier(C1/C3);生成器明确"复用非贡献" |
| 范围过大(泛用+游戏+生成式资产) | 🟡 | 主线只押 C1/C3;游戏 demo、生成式资产、predictor-agnostic 均设为可选 ablation |
| 跨仿真迁移(UE→Habitat)不 work | 🟡 | 迁移作为加分卖点而非主结论;主评测在 UE held-out/OOD |

---

## 10. 一句话定位(投稿用)

> **NavForge:不是"又一个场景生成器",而是回答"该造什么世界来教会 agent 导航"——用预测器的认知盲区驱动一个 grounded-verified 的导航世界课程,平台/任务/预测器皆可替换。**

---

## 11. 实施现状盘点（2026-06-25 收敛）

> **关键事实:Phase 0 的科学内核已部分验过(Exp-A)。新栈(UE+Infinigen)需要"复验+扩展",不是从零开始。**

- **已完成 · Exp-A（2026-06-01，HM3D + DINOv2-base）**
  - 验的是 **E1·predict-verify 正交性**:PE(预测误差)在控制视觉变化 VC 后是否仍与 grounded 效用 U 相关。
  - 数据:30 个 HM3D 场景、899 分支。预测器 M = `facebook/dinov2-base`(CLS)+ MLP 头(非 V-JEPA)。
  - **裁决 `GO_LAYER1`**:偏相关 r(PE,U|VC_enc) = **-0.217**(p=5.2e-11);VC_flow 同向;四象限"坏区"各 ≤30%;**LOSO 29/29 同号**。→ blindspot 携带超出视觉变化的 grounded 信息,**C1 的 E1 子假设成立**。
  - **局限(决定下一步)**:① 平台是 Habitat/HM3D,**非 UE**;② 预测器是 DINOv2,**非 V-JEPA**;③ 只验了 E1 正交性,**未验 E2 核心赌注**(导航瓶颈是否真在 M 预测)与 **E4 bake-off**(blindspot 是否胜过 regret)。
- **可复用资产**
  - `Exp-A/exp_a/src/`:`sample_decision_points / sample_branches / probe_with_rollback / compute_PE / compute_U / compute_VC / analyze / decide`——**分析栈平台无关**,只有 `sage_bridge.py` 绑 Habitat。**契约 = `branches.parquet` 的列**(dp/branch id、type、waypoint、target、geo_*、PE、U、VC...)。
  - `Exp-A/SAGE/`:含 verl/GRPO 的 nav-policy RL 训练栈(Qwen-VL),可作 π 训练备选。
- **结论**:在 UE 上"复验 E1"= **写一个 `ue_bridge.py` 替换 `sage_bridge.py`,产出同 schema 的 `branches.parquet`**,其余分析代码原样复用。预测器先沿用 DINOv2(隔离"平台"这个变量),V-JEPA 留作 C4 ablation。

## 12. 双轨实施计划 + 里程碑门

- **汇合点(先锁)= Q3 / M 接口 = `branches.parquet` schema**。两轨都收敛到这个契约。
- **Track A · Infinigen 出场景(Ubuntu,去风险 Q1/Q2)**
  - 装 Infinigen-Indoors → **只跑 `--task coarse`**(布局+几何,跳过 populate/render/fine,省算力)→ `infinigen.tools.export -f usdc` 导出。
  - 单房 coarse ≈ 8–13 min CPU;先出 5–10 个 → 评 navmesh/导入。
  - Q1:读 `infinigen_examples/` 的约束/gin 配置,评估能否表达 dead-end/窄通道/shortcut。先判"现成能表达多少",**暂不扩 DSL**。
  - Q2:导 1 个 USDC 进 UE5 → build RecastNavMesh → 看碰撞/穿模/可达。
- **Track B · 在 UE 复验 blindspot(复用 Exp-A)**
  - 写 `ue_bridge.py`(SPEAR/UE5,提供 `pathfinder.get_random_navigable_point`、`geodesic_distance`、RGB-D 渲染、语义)→ 产出同 schema `branches.parquet`。
  - 复用 `compute_PE/U/VC + analyze + decide` → **在 UE 上复现 E1**;通过后扩 **E2**(oracle / no-M / M-guided π 的 SR/SPL)。
- **里程碑门**
  - **M1**(Track A):Infinigen→USDC→UE→navmesh 单场景跑通(回答 Q2)。
  - **M2**(Track B):UE 上 E1 复现(r(PE,U|VC) 显著、方向与 HM3D 一致)。
  - **M1 & M2 都绿 → 投 E2 / Phase 1 飞轮**。
