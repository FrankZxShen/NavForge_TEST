# 💡 Research Idea: NavForge

> **Agent Instruction:** 本文件是项目核心。改代码/做实验前必读，确保动作符合研究逻辑。
> 来源：`头脑风暴/idea-draft-v5-2026-06-22.md`(v5.2) 收敛而来 + Exp-A 已有证据。

---

## 1. 核心概述

- **一句话总结：**
  > 用导航结果预测器 M 的"高置信认知盲区(blindspot)"驱动一个 grounded-verified 的导航世界课程，决定"该造什么世界"来训练更鲁棒的导航/寻物策略 π；平台(UE/SPEAR)、任务(PointNav/ObjectNav/GOAT)、预测器(M)三者皆可替换。

- **一段话摘要：**
  现有场景生成(Holodeck/ProcTHOR/Infinigen/SAGE'26)解决"如何造合法场景"，但不回答"该造哪些场景最有助于训练导航 agent"。NavForge 的赌注：**M 最容易"高置信误判"的导航结构，往往是 π 最需要训练的结构**。生成器复用 Infinigen-Indoors(约束求解→天然 grounded)，真值由仿真器(UE/NavMesh)执行揭示，blindspot 信号回灌课程，形成闭环。核心贡献是 **blindspot 课程 + grounded verifier 闭环**，不与"生成"争 novelty。

---

## 2. 创新点(只押独有的)

- **C1(主)**：world-model blindspot 作为"造什么世界"的信号。M 只预测 branch-level 导航结果(goal progress / dead-end / k步可达 / 碰撞风险 / 目标可见性 / region 类型)，由 grounded 真值校验 → blindspot score。
- **C2(支撑)**：grounded verifier 闭环(physics/collision/navmesh/reachability/episode 有效性)，真值来自仿真器执行而非生成器自评。
- **C3(主实验)**：What-Worlds-to-Build Bake-Off — 同预算比 Random / Diversity / Policy-regret / **M-blindspot**，看谁训出更强 OOD 导航 π。论文命门。
- **C4(可选)**：predictor-agnostic — 换 backbone 复现 C1/C3。

---

## 3. 平台分工

- **UE5 + SPEAR = 主仿真/训练**：导入 Infinigen 场景 → 渲染 RGB/depth/semantic、build NavMesh、采 episode、agent rollout、抽 branch grounded 真值。
- **Infinigen-Indoors = 生成器(复用，非贡献)**：约束求解出合法布局；导出 USDC → UE。Builder 工作量 = 给约束补"导航结构"旋钮(dead-end/hub/窄通道/shortcut/遮挡)。
- **Habitat/HM3D = 仅跨仿真验证/迁移**(泛化卖点)，不入主回路。

---

## 4. 实验设计(先验科学内核，再投闭环)

- **Phase 0 · blindspot 假设(现成场景，最关键)** —— 见 §6 现状：**部分已完成**。
- **Phase 1 · 生成→验收→可训 闭环可行性**(verifier pass / navmesh build / reachable 率 / 导入碰撞率 / 生成耗时)。
- **Phase 2 · 生成世界能训出 π**(zero-shot / Random / Diversity / oracle 上界)。
- **Phase 3 · Bake-Off(C3 主实验)**：in-dist held-out / OOD layout / OOD asset / OOD 视觉 / Habitat 迁移。
- **Phase 4 · 机制分析** + 可选 predictor-agnostic / game-nav demo。
- **主指标**：SR / SPL / SoftSPL / 碰撞率 / 路径比 / 回溯率。

---

## 5. 与现有工作差异(诚实)

- Holodeck/ProcTHOR/Infinigen/SAGE'26：做"合法/agentic 场景生成"——**复用**，不争 novelty。
- UED(PAIRED/PLR/ACCEL)：外环用 **regret**；我们正面比，主张 blindspot 在导航结构上更高效(C3)。
- SimWorld Studio：用 **policy-success** 驱动；我们用 **blindspot**，生成器外置更可控。护城河 = `grounded verifier + 导航结构课程 + blindspot 信号` 的组合。

---

## 6. 实施现状(2026-07-15 更新)

- **✅ Exp-A(2026-06-01，HM3D + DINOv2)**：验 E1(predict-verify 正交性)。偏相关 r(PE,U|VC)=**-0.217**(p=5e-11)，四象限/LOSO 全过 → 裁决 `GO_LAYER1`。**blindspot 携带超出视觉变化的 grounded 信息，C1 的 E1 子假设成立**（此为 blindspot 假设的**代理证据**）。代码见 `头脑风暴/Exp-A/exp_a/src`。
- **✅ M1 管线**：Infinigen coarse → USDC(单场景 1.26GB) → UE5 渲染成功，布局 grounded 合法。
- **方法决策(2026-06-26)**：弃 Exp-A 的 latent-PE，M 改为**导航结果预测器**(预测 goal-progress/dead-end/可达/碰撞/可见性)，验 **H1'**(高置信结果误判↔π失败)。Exp-A 管线复用、latent 结果留作 sanity。见 `method.md`§2、`Discussion.md`#2。
- **✅ NavForge 平台层收官(W26 EXP-005…005n)**：Infinigen(M1 单室 / Multi 多室) → UE5+SPEAR **可导航世界**；Recast navmesh NAVIGABLE 1500/1500；RGB/depth/semantic 观测；**自建 A* 规划**（避墙+避家具，地毯保留可走）；**UE 内具身 rollout**（agent 实走 A* 路径，段可达 M1 3/3、Multi 8/8，Recast 交叉验证 <4-7% 一致）；家具障碍/光照真实感/天花板封顶 bug 均修（详 W26/EXP-005m,005n）。复现仓库 `NavForge_TEST`。
- **✅ 原唯一阻塞已解除**：多房间关门→navmesh 跨房不连通 → 由 **rooms-by-doors**（墙障挖门洞、门缝保留、跨房 A* 绕行 1.68-3.10x 证经门路由）解决。
- **Phase 0 可验性(2026-07-15 评估)**：**不可直接端到端验，但平台阻塞已清、grounded 真值原子能力全就位 =「已解阻塞、就绪待建」**。就绪：可导航世界+grounded 真值 (a)。仍缺科学内核三件：branch 结果数据集 (b)、最小结果预测器 M (c)、最小可成败 π (d) + 相关分析 (e)。详 `LOGS/2026-W29.md` EXP-001。
- **复用路径(Track B)**：`code/ue_bridge.py` 复刻仿真接口 12 方法(契约见 `头脑风暴/ue-bridge-contract-2026-06-25.md`，与方法无关)；下游把 latent-PE 步骤换成结果预测+OPE/排序。

---

## 7. Agent 追踪专区

- **[2026-06-26]** 项目从 `头脑风暴/` 收敛进本协议；模式 expert。当前瓶颈 = 关门导致 navmesh 不连通(Ubuntu headless)。
- **[2026-07-15]** NavForge 平台层收官（navmesh+A*+具身 rollout+真实光照+封顶）；关门阻塞已由 rooms-by-doors 解除。**Phase 0 = 就绪待建**（缺 branch 数据集/M/π）。方向：① `ue_bridge.py:SimEnv`(12 方法) ✅ → ② branch grounded 真值管线(`branches.parquet`) ✅ → ③ Phase 0 本体。详 `LOGS/2026-W29.md`。
- **[2026-07-15b]** 决策固化(Discussion #4)：**停扩 Exp-A latent-PE**、不复刻其 r；复用分析栈转 **UE outcome-M**（观测→预测 U，测 blindspot=高置信误差，验 H1' 前驱）。**HM3D 暂不入回路**（仅远期跨仿真迁移）；**更多 Infinigen 场景暂缓**，放量门=可行性满足 (i) U 可由观测 LOSO 学习 + (ii) blindspot 非平凡。路线：① 规模化 branches(M1+Multi) → ② outcome-M 可行性。
- **[2026-07-17] 放量门达标,放量解锁(W29 EXP-008/009)。** Gate(i)✅:look-ahead obs-M 预测 U(简单世界 Spearman 0.61/R²0.35,n=96 干净标签;帧崩根因与连通块标注碎裂 bug 已修,旧"结构性失败"全系伪影)。Gate(ii)✅:关门(SimEnv 运行时 blocker,无需重建 level)+ **分支定义 v2**(waypoint=Euclidean 意图,不做可达过滤——可达过滤把不可行意图系统性滤除,是"无失败"的根因)造出真结构性失败(4 dead-end),**obs-M 全部以最高置信漏判(失败分类 AUC 0.174≪0.5)**,其中一半在视觉上不可见 → blindspot 非平凡且有结构。caveat:正例仅 4,失败稀缺性本身=放量论据。**下一步:M1+Multi LOSO → Infinigen 结构旋钮放量 + 失败富集采样 → Phase 0 本体(最小 π 验 H1')**。详 W29 EXP-009。
- **[2026-07-17b] M1+Multi 双场景 LOSO 完成,读数诚实但改变放量②的做法(W29 EXP-010)。** M1 关卡重建(含全部 bug 修复)+ 第三处帧/连通性坑修复(`find_paths` 真值核验遍,解决窄门瓶颈处 flood 采样欠合并导致的假连通块分裂)。M1 hard-world 域内复现 blindspot:dead_ends=4(与 Multi 一致),结构性失败分类 AUC=0.747(良好,与 Multi 域内 0.174 形成对比,说明 blindspot 严重程度场景相关)。**跨场景零样本 LOSO 不成立**:结构性失败 AUC 训 Multi→测 M1=0.648、训 M1→测 Multi=0.458(≈随机);U 回归泛化不对称(M1→Multi Spearman 0.367 显著但 R²为负,反向不显著)。caveat:每方向正例仅 4,AUC 置信区间极宽,不能视为"证伪泛化"。**结论:单场景 blindspot 已双场景独立复现,H1' 前驱证据扎实;但当前 M 是 scene-specific 的,尚未学到跨场景通用的死端特征——放量②的目标从"验证泛化"改为"多场景混合训练出跨场景通用 M"**(需 Infinigen 结构旋钮生成 ~10-30 场景 + 失败富集采样,训练集本身跨场景混合,而非零样本迁移测试)。详 W29 EXP-010。
- **[2026-07-18] 8 场景规模化完成(W29 EXP-011)。** 复用 Infinigen 同批次已生成的 9 个未用场景(省去重跑生成),导出 USD→完整平台+分支管线,8/9 成功(1 个几何损坏弃用)。**10 场景 576 分支、34 个真结构性失败入库**,look-ahead 观测 100% 齐,过夜自动化零失败完成。
- **[2026-07-20] 放量门 B 通过(W30 EXP-012):混合训练的 obs-M 跨场景泛化成立。** `pooled_loso_outcome.py` 做 10 场景留一场景法(pooled 训练,冻结变换零污染评测)。**dataset-wide out-of-fold 结构性失败分类 AUC=0.766**(9/10 折独立优于随机,vs EXP-010 单场景零样本 AUC 0.46-0.65≈随机)——**混合多场景训练确实让 M 学到了跨场景可迁移的"死端长什么样"信号**,不再是记忆单场景视觉花纹,是 C1 核心赌注至今最强的正面证据。**裁决:仍不启动 Phase 1/2/3 大规模生成/训练**——按 idea.md Phase 0 定义,最后一块拼图是最小可成败 π + blindspot↔fail 相关分析验 H1' 本体,这才是放量的下一个门槛。详 W30 EXP-012。
- **[2026-07-20b] H1' 本体检验:弱形式成立,强形式(method.md 原定义的"高置信误判")不成立(W30 EXP-013)。** 定义最小可证伪 π_M(每个决策点贪心选 M 判定失败概率最低的分支,只用预测不用真值决策),grounded regret_π 与二元失败标签均可计算。表层 Test B AUC=1.0 拆解后发现是**构造性套套逻辑**(π 选择规则本身让 fail_hat 对所有分支都逼近 0,导致 OPE 几乎直接编码标签本身);把 blindspot 拆成 OPE(误差)和 conf(置信度,bootstrap-ridge 集成标准差)分别检验:**误差项显著预测 regret(r≈0.22-0.24,p<0.01,弱形式 H1' 成立)**,但**置信度项判别力≈随机(AUC 0.52,p=0.87)甚至与 regret 轻微负相关**——当前 bootstrap-ridge 集成不确定度未捕捉到真正的"自信"信号,method.md §2d 强调的"高置信错判"机制**在此实现下未被证实**。独立正面发现:即便绝对校准差,M 在**同一决策点内 K 个候选的相对排序**上仍优于随机(π_M 失败率 3.5% vs 库内基率 5.9%,方向一致但样本量小、非结论性)。**裁决:放量②仍不满门**——继续推进需要①换更强的不确定度估计(深度集成/MC-dropout)复验强形式,或②接受弱形式定论、课程信号改用纯 OPE/regret(不加置信度权重)。Phase 1 旋钮设计可以开始草拟,但正式启动大规模生成前需 PI 明确二选一。详 W30 EXP-013。
- **[2026-07-20c] 二选一裁决执行完毕:强形式不成立(非"无证据"而是"反向显著"),弱形式稳健,Phase 0 收官(W30 EXP-014)。** 按"对后续实验影响高低"选①(强形式是 C1 区别于 UED/regret 课程的核心论点,不验证清楚会让 Phase 1-4 全部建立在和已有方法难辨的信号上,影响面最大)。换深度集成不确定度估计器(15 个独立初始化+各自 bootstrap 的小 MLP,Lakshminarayanan 配方)复验:**置信度单独对失败的判别力从"≈随机(AUC 0.522)"变成"显著反向(AUC 0.247,Spearman −0.241, p=0.004)**——两种独立方法(线性 bootstrap、非线性深度集成)收敛到同一结论:π_M 真正走进死胡同时,M 反而更不确定(校准良好该有的行为),不是"自信地错"。**method.md §2d 的"高置信误判"强形式不成立**,继续换估计器边际价值低。**弱形式(OPE/regret 预示 π 后果)在两种估计器下都稳健(r≈0.22-0.25, p<0.01)**。**Phase 0 收官**:未来课程信号用 OPE/结构性失败概率(EXP-012 pooled AUC=0.766 那条线),不叠加置信度加权;method.md 待回写简化 BS_b 定义。**下一步是 Phase 1 旋钮设计,但是否/何时启动大规模生成训练仍需 PI 明确拍板**。详 W30 EXP-014。
