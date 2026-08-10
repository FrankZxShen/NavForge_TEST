# 💡 Research Idea: NavForge (v6 · 现行版)

> **Agent Instruction:** 本文件是项目核心。改代码/做实验前必读，确保动作符合研究逻辑。
> **⚠ 冷启动 Agent 必读顺序**：本文 §0(为什么转向) → §2(创新点) → **§9(分阶段执行：只许从 Stage A 起步，不许跳)** → `PHASE1_KNOB_SIGNALS.md` / `PHASE1_REPORT.md`。
> **本文件状态 = v6 现行正式版**（2026-07-27 PI 联合采纳 D3+D4 后生效，取代 v5）。v5 存档见 `idea_v5_archived.md`（其主张"M 高置信 blindspot"**已被 EXP-013/014 证伪**，仅供溯源，**不得据以行动**）。
> 来源：v5.2 + Phase 0/Phase 1 已落地证据 + PI 方法转向（LLM-agent 诊断编译 + SAGE 复用 + agent 自生成旋钮判据 + 真实数据反标定）。
> **相对 v5 的转向一句话**：把"造什么世界"的驱动信号，从 **world-model M 的标量 blindspot**，改为 **工具增强 LLM Agent 对 π 失败机制的结构化诊断 → 自动编译为可验证的世界生成规格**；旋钮集不再预设，改由 agent 生成判据 + grounded 反标定 + 冻结的方式自扩展。
> **每条标注证据强度与来源；不粉饰。凡与盘上实测冲突，先指出冲突再回写。**

---

## 0. 为什么要从 v5 转向 v6（动机，必读）

v5 的主贡献 C1 是"**M 最容易高置信误判的导航结构，往往是 π 最需要训练的结构**"。但 Phase 0 本体实验把这条打穿了：

- **EXP-013/014（W30，两种独立不确定度估计器收敛结论）**：blindspot 的"高置信误判"**强形式不成立，且反向显著**——deep ensemble 下 `conf → fail` 的 AUC=0.247、Spearman=−0.241(p=0.004)：π_M 真走进死胡同时 M **反而更不确定**（校准良好该有的行为），不是"自信地错"。
- 剩下**只有弱形式**成立：M 的**预测误差**（不含置信度）与 π 的 regret 显著相关（r≈0.22–0.25, p<0.01）——**但这本质就是 UED 的 regret 信号**。项目自己的日志早已预警：`不验证清楚强形式，会让 Phase 1-4 全部建立在和已有方法（policy-regret 课程）难辨的信号上`。

**结论：v5 的主差异化已被自己的实验证伪，项目 novelty 悬空。** v6 不是锦上添花，是**用一个未被证伪、且与 UED 范畴不同的机制**替换主贡献。转向的两个支点：

1. **机制诊断 ≠ 标量信号**：不再问"M 在哪个分支上标量误差大"，而是让 LLM Agent 从 π 的**真实执行**（轨迹 + 视觉观测 + 物理指标）里诊断**为什么失败**（结构化机制），再把诊断**编译**成"下一步该造什么世界"的可验证规格。这与 UED"标量 regret → 环境变异"是**范畴差异**。
2. **旋钮集自扩展 ≠ 人工预设**：Phase 1 收敛到只剩 {deadend, occlusion} 两个旋钮，对"自适应课程"而言动作空间太小。v6 不靠人工补旋钮，而是让 **LLM Agent 生成候选判据代码 → 在已知场景 grounded 反标定 → 通过则冻结成确定性代码并纳入旋钮词汇表**，动作空间由观测到的 π 失败**按需生长**。

---

## 1. 核心概述

- **一句话总结：**
  > NavForge 利用**工具增强的 LLM Agent**，从导航策略 π 的仿真轨迹、视觉观测与物理指标中**诊断失败机制**，并把诊断**自动编译为可验证的导航世界生成规格**，形成**自适应训练课程**；平台(UE/SPEAR)、生成器(Infinigen)、策略训练器(SAGE)、诊断 LLM 四者皆可替换，唯一不可替换的是 **grounded verifier 闭环**。

- **一段话摘要：**
  现有场景生成(Holodeck/ProcTHOR/Infinigen/SAGE'26 生成侧)解决"如何造合法场景"，UED(PAIRED/PLR/ACCEL)用标量 regret 变异环境，LLM-环境生成(OMNI-EPIC/Eurekaverse 类)用语言模型**想象**关卡。三者都不回答 NavForge 押的问题：**在真实物理执行的 grounded 证据上，能否让一个工具增强的 LLM Agent 诊断出 π 的失败机制，并把它编译成可被仿真器验证、能拒绝的世界生成规格，驱动一个自扩展的训练课程。** 生成器复用 Infinigen（约束求解→天然 grounded）；策略训练复用 SAGE（sandbox-abstracted experience + GRPO）；真值由仿真器(UE/NavMesh)执行揭示；**LLM Agent 只在设计期出现（诊断 + 提议判据/规格），测量期 100% 是确定性冻结代码 + 仿真器执行**。核心贡献 = **grounded 执行诊断 → 可验证生成规格的编译闭环 + 自扩展的导航结构旋钮词汇表**，不与"生成"和"策略训练"争 novelty。

---

## 2. 创新点(只押独有的)

> 相对 v5 的变化已标注：【重定义】【新增】【保留加固】【降级】。
> **v5→v6 标号映射**（本次合并/单列/重编号）：v5-C1(blindspot) 废；v6-C1 = 原 C1+C1b 合并（诊断→编译→自扩展）；v6-C2 = 原 C2（执行真值）；**v6-C3 = 新单列（真实数据外部效度 + 反标定新方法）**；v6-C4 = 原 C3（Bake-Off）；v6-C5 = 原 C4（agnostic）。

- **C1(主)【重定义 · 合并原 C1/C1b】**：**诊断 → 编译 → 自扩展** 单一闭环。工具增强 LLM Agent 从 π 的 grounded 执行（轨迹 + look-ahead 视觉观测 + 物理指标：stall/碰撞/可见性/路径比/回溯）中**诊断失败机制**（结构化的"为什么"，非标量），把诊断**编译**为设计期两类产物：
  - (a) **可验证的世界生成规格**（旋钮设定 + 参数化户型/家具约束）—— 决定"下一步造什么世界"；
  - (b) **候选验证判据代码**（"该结构是否实现 + 是否产出对应失败"）—— 经真实数据校准（见 **C3**）通过则冻结、纳入**旋钮词汇表**，使生成动作空间**不预设、按需生长**（直接解决 Phase 1"旋钮集只剩 2 个、太小"的矛盾）。
  课程由这些结构化诊断逐轮自适应驱动。
  - **押注**：结构化机制诊断 + 编译成可验证规格/判据，比 UED 的标量 regret 变异**更高效、更可控、更可解释、动作空间可自扩展**（C4 正面比）。
  - **不变式（防循环论证）**：Agent 只在**设计期**出现（诊断 + 提议规格/判据）；判据一旦冻结即**不可变确定性代码**，运行时零 agent 参与；失败标签**永远来自仿真器执行**，agent 诊断**绝不充当真值标签**（EXP-013 套套逻辑的教训）。

- **C2(支撑→护城河)【保留加固】**：**grounded verifier —— 运行期真值只来自执行**。测量期的失败标签**与**结构实现校验，全部来自仿真器执行（physics/collision/navmesh/reachability/episode 有效性/渲染级可见性），**而非生成器自评、也非 LLM 判断**。这是 C1"agent 设计、执行验证"分工的**运行期一半**；与 LLM-环境生成一族的区别之一 = 运行期不信任任何模型判断，只信执行。**全项目唯一不可替换的组件**（平台/生成器/π训练器/诊断 LLM 皆可换，此闸门不可换）。

- **C3(独立创新)【新增 · 本次单列】**：**判据的真实数据外部效度 + 无人工标注的反标定方法**。这是 C1 设计期一半（判据自扩展）的**有效性根基**，单列因为它同时区别于 UED（根本无判据）与 LLM-env-gen（判据靠想象、不可证伪）——**"判据先在真实世界上被证明有效、再拿去验证生成世界"**，是本项目相对整条 LLM-造环境赛道的最硬差异。
  - **目的澄清（重要）**：这一步**不是"找一个新阈值"**，而是"**在真实导航执行中把 π 的失败机制暴露出来 → LLM Agent 把该机制编译成判据代码**"。真实环境是判据被**发现并验证**的地方，不是参数调优台；判据代码是**产物**，阈值（若有）是机制的附属、不是目标。
  - **锚点 = 真实数据，非自生成场景**：判据在 **HM3D 真实扫描 + InteriorGS** 上校准。**⚠ Phase 0 的 10 个 Infinigen 场景不是 GT（既非人工 GT、也非任何 GT），彻底移出校准环节**——它们只是 frozen 判据的**部署目标**；方向恒为 **real → calibrate → freeze → apply-to-generated**，单向不可逆，自生成场景永不回流做校准源。
  - **⚠ 反标定方法更换（丢弃 T2 的"人工标注 + 混淆矩阵"）**：原 `PHASE1_M1_T2_CALIBRATION.md` 的方法 = 人工在 top-down 图上打标签 → 判据跑一遍 → 混淆矩阵——**标签源是人眼目测（不可靠）、场景又是自生成（循环），此方法作废**。**新方法 = 真实数据上的两段 grounded 校验，全程无人工标注**：
    - **A · 结构一致性**：候选判据须与 HM3D/InteriorGS **真实 navmesh/几何的确定性计算参考量**一致（dead-end↔区域图叶子＋可达口袋双重确认；narrow↔真实走廊距离变换净宽；hub↔真实介数…）；参考量**物理派生、非人工**，且用**多源独立确认 + 阈值鲁棒带**（不押单一阈值）。
    - **B · 行为接地（可直接实验，成本低）**：判据宣称的失败信号，须在真实场景上由一个**参考执行体**实测出对应 grounded 失败（stall/碰撞/可见性/路径比），且判据触发与真实失败**在留出真实场景上显著相关**。**Habitat 对 HM3D 已有成熟执行体工具链**（Recast navmesh / geodesic follower / PointNav-ObjectNav-GOAT episode / baseline agent，SAGE 已在用）→ 参考执行体**开箱即用、无需自建**。三条防线：① 参考体**独立于被课程训练的 π**（用冻结 baseline，非训练中的 π）→ 非循环；② 参考体须**观测受限**（像真实 agent 会失败），非全知 oracle 规划器（后者不在可达结构上失败、测不出结构性失败——呼应 Gate(ii)）；③ 判据在**留出真实场景**上验证 → 防过拟合。
    - 两段皆过 → 冻结入词汇表；来源/真实数据切分/参考量定义/阈值带/相关显著性全部记账。
  - **判据两类，标定基座不同（防 EXP-022 渲染坑）**：拓扑/几何类(dead-end/hub/shortcut/narrow) 在真实 navmesh 标（仿真器无关）；渲染类(occlusion 可见性) **必须在其部署基座的渲染里标**（EXP-022 曾被 UE 真实 FOV=73.7°≠90°+过曝坑过）。
  - **⚠ 强绑定 D3**：C3 把 HM3D/InteriorGS 从"可选跨仿真验证"提为**主回路标定的必需基座** → 采纳 C3 ⟺ D3（SAGE 架构 + Habitat 定位）必须同时敲定。详见 §7 D3–D4 绑定行。
  - **诚实保留**：机制发现**受限于真实数据的覆盖**——真实 HM3D 里罕见的失败机制，可用样本少。但这更像**特征而非缺陷**：真实导航里不出现的失败，本就不值得建课程去补（外部效度自带过滤）。收益是**判据锚定真实执行、而非生成意图或人眼阈值**——synthetic 自证循环被打破。

- **C4(主实验)【原 C3】**：**What-Worlds-to-Build Bake-Off**。同预算比 Random / Diversity / Policy-regret(UED) / **LLM-diagnosed(ours)**，看谁训出更强 OOD 导航 π。**关键消融**：`LLM-diagnosed` vs `LLM-random-spec`（不诊断、只随机提规格）——证明起作用的是**诊断**，不是"LLM 瞎提也行"。**四臂 π 训练器完全相同（用 SAGE），变量只有"喂什么世界"。** 论文命门。

- **C5(可选)【原 C4】**：agnostic —— 换 π backbone（SAGE 之外）或换诊断 LLM，复现 C1/C3/C4。

- **M（导航结果预测器）的重定位【降级 · 但不作废】**：M 从 v5 的**课程驱动主角**降为 v6 的**Agent 工具箱里的一个可选诊断工具**（agent 可查询"M 在此分支预测 dead-end、但 π 实际以别的方式失败"作为诊断特征）。Phase 0 的 EXP-012（pooled OOF 结构性失败分类 **AUC=0.766**）证明 M 是**一个可用工具**；但被证伪的"高置信误判"强形式不再是任何下游的承重结构。**Phase 0 的全部工程投资（平台、branch 真值、M、DINOv2 编码）全部保留复用。**

> **创新点依赖结构（便于判断，一并读）**：`C1` 的**设计期**一半（判据自扩展）依赖 `C3` 的真实数据反标定给判据外部效度（否则退回 synthetic 自证循环）；`C1` 的**运行期**一半依赖 `C2` 的执行真值闸门；`C3` 又依赖真实数据/Habitat 落地。故 **D4（是否采纳 C1/C2/C3 转向）与 D3（SAGE 架构 + Habitat 定位）是一个联合决策，不能分开**（见 §7 D3–D4 绑定行）。

---

## 3. 平台分工

- **UE5 + SPEAR = 主仿真 / grounded 真值源**：导入 Infinigen 场景 → 渲染 RGB/depth/semantic、build NavMesh、采 episode、agent rollout、抽 branch grounded 真值、渲染级可见性判据。**这是 C2 的执行层，不可替换。**
- **Infinigen-Indoors = 生成器（复用，非贡献）**：约束求解出合法布局；导出 USDC → UE。NavForge 增量 = 给约束层加"导航结构旋钮" + 一套"结构是否实现 + 是否产出对应失败"的 grounded 验收。**Route B 能力边界（EXP-021 实测）**：floor_plan 只控房间形状 + 门位置 + 连通性（拓扑），**不控门宽（全局常量）、不控家具（物体求解器随机摆）**。
- **SAGE = 策略训练器（复用，非贡献）** 【新增】：SAGE(ICML 2026，本组自有工作) 三阶段 —— Genesis(sandbox 任务/经验合成) → Evolution(GRPO 蒸馏 Qwen3-VL-2B 导航策略，基于 verl) → Navigation(A-EQA / GOAT-Bench 评测)。π 训练器在 idea 里本就是**控制变量**（§C3 四臂一致），复用成熟自有方法降工程风险、增可比性。**⚠ 架构未决（PI 决策点，见 §7-D3）**：SAGE 跑 habitat-sim + HM3D/InteriorGS，NavForge 跑 UE5/SPEAR + Infinigen；两者仿真器/观测表示不同。倾向方案 = **数据契约解耦**（Infinigen 世界 → 导出 Habitat 可读格式(GLB+语义) → SAGE Evolution 训 π / Navigation 评测），而非把任一侧整体迁移。此决策改变下面"Habitat 角色"，须 PI 拍板。
- **Habitat/HM3D = 角色待定** 【原为"仅跨仿真验证，不入主回路"，现因 SAGE 复用可能上升为训练/评测基座，见上】。

---

## 4. 实验设计（先验科学内核，再投闭环）

> Phase 0/1 **已完成**（见 §6 现状）；Phase 1.5 为 v6 新增；Phase 2 定位从"验证步"上升为"闭环必要前置"。

- **Phase 0 · grounded 平台 + M-as-tool（已完成，已重定位）**：平台层收官；branch 真值管线；M 可行性（Gate i/ii + EXP-012 AUC=0.766 弱形式）。强形式 blindspot 证伪 → M 降为工具。
- **Phase 1 · 生成→验收→可训 闭环可行性（已完成，已收敛）**：收敛集 {deadend✅, occlusion✅} 两旋钮"生成→按各自失败信号验收→可训样本"闭环坐实；narrow 弃（Route B 造不出窄门）；hub/shortcut 延（需效率测量层）；产出方法论核心 `PHASE1_KNOB_SIGNALS.md`（一旋钮一信号：旋钮→M 的 6 维预测→各维失败信号）。
- **Phase 1.5 · 旋钮/判据自扩展引导（v6 新增，C1 设计期一半 + C3 反标定新方法的最小验证）**：
  1. **准备真实校准集**（复用 SAGE 的 `process_HM3D_data.py`/`process_InteriorGS_data.py` 工具链）：HM3D 真实 navmesh + InteriorGS；A 段派生几何参考量（叶子/度/走廊净宽，多源+鲁棒带）；**B 段直接用 Habitat 现成执行体**（geodesic follower / baseline agent，冻结、观测受限，非训练中的 π）。
  2. 定义 Agent 的**判据生成接口**（输入：旋钮意图 + 它对准的 M 维度；输出：候选判据代码 + 该判据测的物理量说明）。
  3. **反标定（C3 新方法，无人工标注、无自生成场景）**：候选判据在真实数据上过 **A 结构一致性**（与真实 navmesh 几何参考量一致，拓扑类）**＋ B 行为接地**（判据触发与参考执行体的真实 grounded 失败在留出真实场景上显著相关；渲染类在部署基座渲染上做）。两段皆过才冻结。**10 个自生成场景不参与校准，只在冻结后作为部署目标被验证。**
  4. **冻结**：通过的判据变确定性代码，纳入旋钮词汇表；来源/真实数据切分/参考量/阈值带/相关显著性全部记账。
  5. **最小验证目标**：让 Agent **独立复现** deadend/occlusion 两个已知判据（下界 sanity，走新反标定），再让它**从一段 π 失败轨迹里生成一个新判据**（如 hub 的效率失败/回溯），并通过 A+B 两段——即证明"自扩展 + 真实数据反标定"机制可行。**涉及生成/UE/真实数据处理，启动需 PI 点头。**
- **Phase 2 · 生成世界能训出 π（定位上升为闭环必要前置）**：用 SAGE 训 π（zero-shot / Random / Diversity / oracle 上界对照）。**π 一旦能产轨迹，诊断-编译闭环才真正闭合。**
- **Phase 3 · Bake-Off（C3 主实验）**：in-dist held-out / OOD layout / OOD asset / OOD 视觉 / 跨仿真迁移；四臂 = Random/Diversity/UED-regret/**LLM-diagnosed**；**+ 消融 LLM-diagnosed vs LLM-random-spec**。
- **Phase 4 · 机制分析** + 可选 agnostic / game-nav demo。**LLM 诊断天然产出可读机制解释，与本 Phase 契合。**
- **主指标**：SR / SPL / SoftSPL / 碰撞率 / 路径比 / 回溯率。

---

## 5. 与现有工作差异（诚实）

- **Holodeck/ProcTHOR/Infinigen/SAGE'26 生成侧**：做"合法/agentic 场景生成"——**复用**，不争 novelty。
- **UED(PAIRED/PLR/ACCEL)**：外环用**标量 regret** 变异环境；我们用**结构化失败机制诊断 → 编译成可验证生成规格**，粒度与可解释性不同，正面比（C3）。
- **⚠ LLM-环境生成(OMNI-EPIC/Eurekaverse 类)【新增、最需划清】**：他们用 LLM **凭语言想象**造关卡，**无 grounded 执行诊断、无可拒绝的验证闸门**。NavForge 的差异必须押在三点组合：① 诊断源是**真实物理执行**的轨迹+指标（非文本想象）；② 每条规格/判据**必须过 grounded verifier 才能进课程**（可拒绝、可证伪）；③ **导航结构特定**的自扩展旋钮词汇表 + 一旋钮一失败信号。**表述重心放在 "grounded-verified / diagnosis-compiled"，不放在 "LLM-driven"，否则会被归入这一族。**
- **SimWorld Studio**：用 policy-success 驱动；我们用**失败机制诊断**，生成器 + verifier 外置更可控。
- **与 SAGE 的关系（本组自有工作，姊妹篇）**：SAGE = **怎么训**（sandbox-abstracted experience）；NavForge = **训什么**（该造什么世界）。自然的后续工作，不冲突、互补。

> 护城河 = `grounded 执行诊断 + 可拒绝的 calibrate-freeze verifier 闸门 + 自扩展的导航结构旋钮词汇表` 的组合。

---

## 6. 实施现状（v6 回写 · 截至 2026-07-22）

> **v5 的 §6 只记到平台层；此处补齐 Phase 0 本体收官 + Phase 1 收官（原 idea.md 一直漏写）。**

- **✅ Exp-A(2026-06-01)**：E1 predict-verify 正交性代理证据（r=−0.217, p=5e-11, GO_LAYER1）。其 `exp_a/src` 分支采样/probe/U 计算原语被 `build_branches.py` 复用至今。
- **✅ Phase 0 平台层收官(W26)**：Infinigen→UE5/SPEAR 可导航世界；Recast navmesh 1500/1500；RGB/depth/semantic；自建 A*（避墙避家具）；UE 内具身 rollout；关门→navmesh 不连通阻塞由 rooms-by-doors 解除。
- **✅ Phase 0 本体收官(W29–W30, EXP-008~014)**：
  - Gate(i)✅ U 可由 look-ahead 观测学习；Gate(ii)✅ blindspot 非平凡（域内失败分类 AUC 0.174≪0.5，高置信漏判）。
  - **EXP-012**：10 场景 576 分支混合训练，pooled OOF 结构性失败分类 **AUC=0.766**（跨场景泛化成立）——**M 作为工具的能力上界，v6 保留复用**。
  - **EXP-013/014**：H1' **弱形式成立**（OPE/regret↔π 后果 r≈0.22–0.25）、**强形式（高置信误判）证伪且反向显著**（conf→fail AUC=0.247）。→ **触发 v6 转向**（见 §0）。
- **✅ Phase 1 收官(W30, EXP-015~022)**：
  - 方法论核心产出 `PHASE1_KNOB_SIGNALS.md`（一旋钮一失败信号，对准 M 的 6 维预测；硬失败/卡停族 vs 软失败/效率族二分）。
  - **deadend**✅（EXP-020，选项A 把决策点塞进口袋房、euclid 意图穿墙 stall，口袋 dead_end 0→4，证据强）。
  - **occlusion**✅（EXP-022，渲染级目标可见性，21/23 可达目标不可见；过程挖出相机真实 FOV=73.7°≠90° 真 bug，修正后结论稳；证据中偏强，caveat=杂物遮挡非受控单遮挡物）。
  - **narrow** ⛔ 弃（EXP-021：门宽是 Infinigen 全局常量，Route B 造不出窄门；不为它提前动 Route A）。
  - **hub/shortcut** ⏸ 延 Phase 2（软失败/效率族，需接 `embodied_rollout` 量路径比/回溯的效率测量层，Phase 1 未建）。
  - 收官报告 `PHASE1_REPORT.md`；D2（是否进 Phase 2）待 PI 拍板。
  - **⚠ 技术债**：`navmesh_on_infinigen.py` 报 EDITOR_UPROJECT 断言 → phase1_metrics 的 G4/G5 在 Phase 1 场景暂算不了（非阻塞）。
- **代码资产（本地/仓库已在）**：`code/tools/phase1_floorplans/generators.py`(参数化户型)、`phase1_structure_qc.py`(结构判据，selftest/validate 本地已跑通)、`phase1_metrics.py`、`code/sim/occlusion_visibility.py`(可见性测量层)、`build_branches.py`(--structural-regions/--wpmode euclid)。
- **git 状态提醒**：截至 v6 生效，Phase 1 全部改动**尚未 commit**（HEAD 停在 EXP-014）——**本 v6 是第一份把 Phase 1 写进项目核心的文档**；推送时须一并提交 Phase 1 代码与 logs。

---

## 7. 治理与 PI 决策点

> **决策状态（2026-07-27，PI 拍板）**：**D4 与 D3 作为一个联合决策已采纳**——v6 转向成立；D3 架构取 **数据契约解耦（Infinigen 世界 → 导出 Habitat 可读格式 → SAGE 训练/评测；真实数据 HM3D/InteriorGS 进主回路做判据标定）**。**D2（Phase 2 大规模放量 + 训 π）仍未开，须待 §9 分阶段执行的 Stage A/B 通过后再单独请示。**

| 决策点 | 内容 | 状态 |
|---|---|---|
| **D4** ⛓ | 采纳 v6 转向（C1 诊断-编译-自扩展 / C2 执行真值护城河 / C3 真实数据外部效度 + 反标定新方法 / M 降级）——主贡献重写 | ✅ **已采纳(07-27)** |
| **D3** ⛓ | SAGE 复用架构 = **数据契约解耦**；Habitat/真实数据升为"训练 + 判据标定基座" | ✅ **已采纳(07-27，与 D4 联合)** |
| **⛓ D3–D4 绑定** | **C3 把 HM3D/InteriorGS 真实数据变成主回路标定的必需基座**：判据外部效度靠真实数据反标定（A 结构一致性 + B 行为接地），渲染类判据还须在**部署基座渲染**里标定 → 采纳 C3(D4) ⟺ 必须同时定真实数据/Habitat 架构(D3)。**联合决策，不可拆。** 反面：若否 D3，则 C3 失锚、C1 判据自扩展退回自生成场景 = 重回 synthetic 自证循环 → v6 主贡献不成立。**→ 二者已一并采纳。** | ✅ **锁定** |
| **D2** | 是否启动 Phase 2（走量生成 + 训 π）。输入：§9 Stage A/B 结论 + hub/shortcut 效率层 + Route A 可控性探针 | ⏸ **未开，待 Stage B 后请示** |
| 红线 | Agent 不自主放量生成 / 不自主启动 π 训练 / 不自主用 agent 判断充当失败真值标签 | Agent 自律 |

---

## 8. Agent 追踪专区

- **[2026-07-18~20] Phase 0 本体收官**（EXP-011~014）：见 §6。强形式 blindspot 证伪 → 主贡献承重结构失效，埋下 v6 转向伏笔。
- **[2026-07-21~22] Phase 1 收官**（EXP-015~022）：旋钮集收敛 {deadend, occlusion}；Route B 能力边界坐实；`PHASE1_KNOB_SIGNALS.md`/`PHASE1_REPORT.md` 产出。**（原 idea.md 未回写此段——v6 补齐。）**
- **[2026-07-25] v6 草案起草**（本文件）：PI 指示方法转向——① 主贡献从"M 标量 blindspot"改为"工具增强 LLM Agent 诊断失败机制→编译可验证生成规格"（C1 重定义、M 降级为工具）；② 旋钮集矛盾用"agent 生成判据→grounded 反标定→冻结"的自扩展机制解决（C1b 新增），不预设；③ π 训练复用自有工作 SAGE（ICML 2026），π 训练器为控制变量；④ 新增消融 LLM-diagnosed vs LLM-random-spec。*（当时状态：待 PI 判断 D4+D3；已于 07-27 联合采纳，见下条。）*
- **[2026-07-25b] PI 修正标定锚点**：Phase 0 的 10 个场景是 Infinigen 自生成 + 人工目测，**非 GT**，拿它反标定构成 synthetic-on-synthetic 循环（与 EXP-013 套套逻辑同类）。改为**在 HM3D 真实扫描 + InteriorGS 上反标定**。
- **[2026-07-26] 创新点重排 + 反标定方法更换（PI 指示）**：① **合并原 C1/C1b → 新 C1**（诊断→编译→自扩展 单闭环）；② **真实数据外部效度单列为新 C3**（含反标定新方法），原 C3/C4 顺延为 C4/C5；③ **PI 再次强调 10 场景非人工 GT → 反标定方法整体更换**：丢弃 T2 的"人工标注 + 混淆矩阵"，改为真实数据两段 grounded 校验——**A 结构一致性 ＋ B 行为接地**（参考体≠被诊断 π，防循环）；**10 场景彻底移出校准、仅作部署目标**。
- **[2026-07-27] B 段成本校正 + D3/D4 联合采纳 + 完整工作流可行性判定（PI 指示）**：① **B 行为接地可直接实验**——Habitat 对 HM3D 已有成熟执行体(geodesic follower/baseline agent，SAGE 已用)，参考体开箱即用；目的澄清 = **不是调阈值，是在真实执行中暴露失败机制→编译成判据代码**（§2·C3）。② **D4+D3 联合采纳**：v6 转向成立，D3 架构取数据契约解耦（§7）。③ **完整闭环可行性 = 一把梭不可行、分阶段可行**（§9）：三块大空白（真 π/诊断-编译机器/SAGE 训练桥）→ 首增量 **Stage A**（HM3D+Habitat 内做判据自扩展最小验证，选拓扑类判据 sim-agnostic）可立即上 Ubuntu、低风险。④ **推送前提醒**：远程 `idea.md` 须 = v6，否则 Ubuntu 按已证伪的 v5 blindspot 跑。
- **[2026-07-27b] Stage A 首次执行 → 审计判定「未完成」→ 重写（详见 `STAGE_A_AUDIT.md`）**：Ubuntu 侧交付 3 个脚本（`stage_a_hm3d_deadend.py` / `stage_a_navmesh_qc.py` / `stage_a5_new_criterion.py`），能跑完但**科学结论全部不成立**。三处致命缺陷：① **概念错**——把 navmesh **island**（互不连通的碎片）当 dead-end 口袋，而 dead-end 的定义是**连通且度=1**；② **方法错**——参考执行体内部调 `find_path`（全局测地 oracle），于是「卡停 ≡ 目标不可达」，**与 EXP-013 同一类同义反复**，违反 §2·C3 防线②「参考体须观测受限」；③ **判据空**——所谓"自生成新判据"的 `is_trap = min(2r,0.34) <= 0.34` **恒为真**（已数值穷举 2000 组反例数=0），对照组恒空、零信息量。另：A+B 所需统计量（AUC / held-out split / 阴性对照 / 多源确认 / 鲁棒带扫描）**整体缺席**；`passage_width` 因两处实现错误恒为默认 1.0 → narrow 判据永不触发、shortcut 全误报；且重新引入了 PI 已舍弃的 narrow 旋钮；`logs/` 与 0724 逐字节相同，**无任何实验记录**。→ **处置**：旧脚本移入 `code/tools/deprecated/`（仅溯源，**不得据以行动**）；按 §9.2 + §2·C3 重写为 `code/tools/stage_a/` 包（稠密栅格化→净空腐蚀分区→度=1 判据；`BlindGreedyBody` 只许 `try_step` 并加硬断言 + 源码扫描；A 段漏斗独立确认 + 20 组阈值鲁棒带；B 段 held-out AUC/显著性 + **阴性对照**；判据经 A+B 后连源码 + SHA256 冻结）。**mac 离线自测 ALL PASS**（4 个 GT 已知合成户型上判据 6/4/1/0 全中，门宽读数 0.80/0.96m vs 构造 0.80m）。**Stage A 仍待在 HM3D 上实跑 a1→a2→a3**，手册见 `REPRODUCE_STAGE_A.md`、Agent 规程见 `code/tools/stage_a/agent_protocol.md`。治理上未触碰 D2 红线（全程未放量、未训 π）。

---

## 9. 完整工作流可行性 + 分阶段执行（v6 落地，2026-07-27）

**结论先行：完整闭环无法一次性从当前进度跑通；但存在一条低风险、可立即上 Ubuntu 的关键路径首增量（Stage A）。按分阶段推进可行，一把梭不可行。**

### 9.1 v6 完整闭环的组件建成度

| 闭环环节 | 需要什么 | 现状 |
|---|---|---|
| ① π 在世界里 rollout 出 grounded 执行 | 一个**真** π（非 Phase 0 的贪心 π_M）| ❌ 缺（依赖 SAGE 训练 = Phase 2）|
| ② LLM Agent 诊断失败机制 | 诊断-编译机器（读轨迹→机制→规格/判据）| ❌ **核心新机制，未建** |
| ③ 编译出生成规格 | Route B 参数化户型 | ✅ 已有(`generators.py`) |
| ④ 判据真实数据反标定(A+B) | HM3D/InteriorGS + Habitat 执行体 + 相关性检验 | 🟡 工具现成(SAGE/Habitat)，**校验管线未建** |
| ⑤ 生成世界→冻结判据验收→可训样本 | UE/Infinigen 平台 + frozen 判据 apply | ✅ 平台已有；拓扑类判据可跨栈复用 |
| ⑥ 课程控制器→SAGE 训 π→回①| 课程控制器 + Infinigen→Habitat 导出桥 + SAGE 训练接线 | ❌ 均未建（D3 桥是最大工程） |

**判读**：⑥（SAGE 训练接线 + UE↔Habitat 桥）、②（诊断-编译机器）、①（真 π）是三块大空白。一次性建完整闭环 = 违反项目一贯"诊断→最小解决→再诊断"的纪律，也撞 D2 红线（未经请示放量/训练）。

### 9.2 分阶段执行（每阶段独立可验、前一阶段过了才进下一阶段）

- **Stage A · 判据自扩展最小验证（可立即上 Ubuntu，最低风险，本次推送目标）**
  - **只在 SAGE/Habitat + HM3D 栈内做，不碰 UE↔Habitat 桥、不训 π**。
  - 内容 = §4 Phase 1.5：① 用 Habitat 现成执行体(冻结 baseline，观测受限) 在 HM3D 真实场景上跑；② 让 LLM Agent 先**复现 deadend 判据**（**选拓扑类，sim-agnostic**，navmesh 上定义，避开渲染 mismatch）走通 A+B 新反标定；③ 再让 Agent **从真实失败里自生成 1 个新判据**并过 A+B。
  - **过关 = C1(自扩展) + C3(真实数据反标定) 机制被证明可行**——这是 v6 最risky 的科学主张，且用现成工具最便宜地先验掉。
  - **前置检查（推送前 Ubuntu 侧确认）**：HM3D + InteriorGS 已下载；SAGE `process_HM3D_data.py` 可跑；Claude Code 能在 Ubuntu 上带工具访问 grounded 管线；选定首个自扩展判据为**硬失败/拓扑类**（避免一上来就要效率测量层）。
- **Stage B · 跨栈部署 + 一个旋钮端到端**：把 Stage A 冻结的拓扑判据 apply 到 UE/Infinigen 生成世界（复用 Phase 1 管线），验证"real→freeze→apply-to-generated"对**一个旋钮**端到端成立。开始搭 D3 数据契约桥（Infinigen→Habitat 导出）的最小版。**仍不训 π。**
- **Stage C · 接 SAGE 训 π（= 老 D2 请示点）**：Infinigen 世界经桥喂 SAGE Evolution 训 π；补 hub/shortcut 效率测量层。**须 PI 明确点头放量。**
- **Stage D · 闭合课程回路 + Bake-Off(C4)**：课程控制器把诊断接成自适应课程；四臂对比 + 消融。

### 9.3 可推送结论

- **可以推送并让 Ubuntu 开始 Stage A**——它自洽、低风险、用现成工具、直接验最risky 的主张，且不越 D2 红线。
- **不要让 Ubuntu 侧尝试一次跑完整闭环**——⑥/②/① 三块空白未建，会失败或走偏。idea.md 必须把 §9 分阶段计划带上，Ubuntu 冷启动 Agent 才知道"从 Stage A 起，不许跳"。
- **推送前提醒**：Phase 1 改动仍未 commit；且若推送供执行，**必须让远程 `idea.md` = 本 v6**（否则 Ubuntu Agent 读到 v5 会按已证伪的 blindspot 方向跑）。

---
*本文件（v6 现行版）如实记录 v6 转向的动机（v5 强形式被自身实验证伪）、机制（诊断-编译 + 自扩展判据）、边界与未决（渲染 mismatch、循环论证防线）、以及完整工作流的分阶段落地(§9)。与后续实测冲突时先指出冲突再回写。关联：`PHASE1_REPORT.md`、`PHASE1_KNOB_SIGNALS.md`、`PHASE1_WORKFLOW.md`、`LOGS/2026-W30.md`、SAGE 仓库(github.com/FrankZxShen/SAGE)。*
