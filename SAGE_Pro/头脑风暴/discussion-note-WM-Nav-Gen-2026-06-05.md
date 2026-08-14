# Discussion Note — 世界模型驱动的导航世界生成

> 日期：2026-06-05 ｜ 状态：方向探讨中（顶层框架已定 = 整套方法即一个「世界模型」闭环；待定项见末尾）
> 关联：idea-draft-IPV-Nav-2026-05-25.md（保留其 H\*/predict-verify 内核，重心从「算法」挪到「场景自主生成」）
> 触发：用户直觉 = 在虚拟仿真里搭「自动生成场景→导航建模→跑方法」的 demo（UE5），需先判定它是不是真研究问题 → 经多轮收敛，重构为「方法整体 = 一个世界模型（POMDP 闭环）」。

---

## 0. 一句话中心想法

> **整套方法本身就是一个「世界模型」**——它**生成世界、仿真世界、感知世界、并在自己生成的世界里学会导航**；预测与现实的失配既驱动它学习，也驱动它去生成下一个世界。

画饼语：**「一个自己造世界、自己出标准答案、再在自己造的世界里学会导航的智能体。」**

理论根据（World Labs 三投影 essay）：world model 的本源 = POMDP 闭环 `agent→action→state→observation→back`；renderer/simulator/planner 是同一 loop 的三个投影；其逻辑终点 = unified world model。把整套方法叫「世界模型」是该框架下的正统读法。

---

## 1. 顶层框架（已定）

- **「世界模型」= 整套闭环方法**（对外叙事 / 标题 / 画饼专用此名）。
- 内部组件改名（避免与整体撞名）：
  - **G = 世界生成器**（造世界）
  - **UE5 = simulator + renderer**（持有/转移真值 state，渲染 observation；空引擎，被构造灌满后成 grounded 真值预言机=记账员）
  - **M = 预测器 / simulator-predictor**（从局部观测预测未观测 state；即原「世界模型」组件）
  - **π = 导航策略 / planner**（据预测选 waypoint；**最终交付物**）

---

## 2. 架构：内外双环

```
   ┌────────── 外环 · 世界生成（超出经典 POMDP 的部分）──────────┐
   │   G：生成世界 W（= state 空间本身）                          │
   │   条件 = agent 的认知缺口（M 的预测误差 / 不确定性）         │
   └──────────▲────────────────────────────────────┬────────────┘
              │ 盲区信号                              │ 注入新世界
              │                                       ▼
 ┌────────────┴──── 内环 · 经典 agent–世界闭环（全在 UE5 内）──────┐
 │  action A ─►[UE5=simulator]─► state S ─►[UE5=renderer]─► obs O   │
 │     ▲                                                           ▼ │
 │  [π=planner] ◄── 预测 Ŝ ── [M: O→Ŝ]                              │
 │  O(+Ŝ)→A                       │ verify: Ŝ vs 真 S(UE5)          │
 │                                └─► 误差 = 训 M ＋ 回喂外环盲区   │
 └──────────────────────────────────────────────────────────────────┘
```

**关键升级**：经典 POMDP/世界模型把「世界（state 空间）」当给定；我们把**世界本身变成 loop 里的变量**——系统不仅在世界里 loop，还**生成**世界，且生成方向由 agent 自己的认知缺口决定。

| loop 角色 | essay 投影 | 我们的组件 |
| --- | --- | --- |
| 出/转移 state | simulator | UE5 |
| state→observation | renderer | UE5（渲 RGB-D） |
| observation→隐藏 state | simulator 的学习逼近 | **M 预测器**（predict-verify 在此） |
| observation→action | planner | **π 导航策略**（交付物） |
| **生成 state 空间本身** | （经典 loop 之外） | **G 世界生成器**（novelty 之根） |

---

## 3. 完整工作流（输入 / 过程 / 结果 / 作用）

### 外环 · 世界生成
- **A1 拓扑图生成**：输入=采样配置（首轮）/ 认知缺口规格（后续）；过程=G 出带语义拓扑图（节点+语义、边+属性、目标）；结果=拓扑图 + 图级 GT（连通性/最短路，免费）；作用=定导航难度结构 + 供图级真值。
- **A2 几何实例化+合法性校验**：输入=拓扑图；过程=`拓扑→几何`→灌 UE5→引擎级 validity 自检（碰撞/可达/无自相交）；结果=可交互 UE5 场景（含 navmesh），剔除不合法；作用=抽象图→可观测/可执行/可查真值的世界。
- **A3 语义注入→grounded 真值固化**：输入=UE5 场景+构造规格；过程=按 (i) 注入语义（目标位置/分支 task-relevance），全图算各决策点最优路径与分支效用；结果=完整 grounded 真值 S（几何 from 引擎 + 语义 from 构造）；作用=verify 裁判 + π 监督来源（无专家轨迹/人工奖励）。

### 内环 · 感知–预测–行动（全在 UE5）
- **B1 局部观测**：输入=agent 位姿+场景；过程=UE5 渲 RGB-D，只给可见部分；结果=局部观测 O_t；作用=制造 observation≠state 的缝（预测问题来源）。
- **B2 候选 waypoint 提议**：输入=O_t+记忆/frontier；过程=采样 K 个候选 waypoint；结果=K 候选动作；作用=**waypoint 是被提议的候选，非模型凭空生成**。
- **B3 预测(predict)**：输入=O_t+K 候选；过程=M 对每候选预测「走过去会观测到什么/后果」Ŝ_k + 不确定性；结果=每候选 Ŝ_k+不确定性；作用=想象中比较分支（**H\* 的 predict 半**）。
- **B4 选择与执行**：输入=O_t+{Ŝ_k}+目标；过程=**π 据预测选 w\***，执行 A→UE5 转移 S→S′→新观测；结果=轨迹推进一步+新观测；作用=planner 投影，推进 loop。
- **B5 校验(verify)**：输入=Ŝ_k + UE5 真值 S；过程=比对算残差；结果=predict-verify 残差；作用=**H\* 的 verify 半**；M 的学习信号 + 外环盲区信号源。

### 学习
- **C1 训预测器 M**：输入=B5 残差；过程=监督更新（语义探针分类+几何/后果回归）；结果=更准的 M；作用=让想象更可信。
- **C2 训导航策略 π（交付物）**：输入=UE5 grounded GT（最优路径/分支效用）+ M 预测；过程=grounded 效用打偏好标签→KTO/偏好优化；结果=更强 π（无专家轨迹/人工奖励）；作用=本方法最终产物。

### 外环闭合 · 生成反馈（飞轮）
- **D1 盲区聚合与回喂**：输入=M 预测误差/不确定性按结构维度统计；过程=识别「哪类结构最让 M 困惑」→转生成规格回喂 G（→A1）；结果=下一轮生成条件；作用=**把生成对准 M 盲区（非 π 失败）= 区别 SimWorld 的命门**；课程自推进。

### 部署 / 评测
- **E 部署**：输入=冻结 π（+可选 M 前瞻）+ 新场景（held-out/OOD/UE5 高保真）；过程=每步观测→(可选 M)→π 选 waypoint→执行→重规划；结果=SR/SPL；作用=验证 π 泛化；UE5 高保真做游戏化展示与画饼。

**串联**：G 造世界(A)→UE5 出真值与观测(A3/B1)→M 预测未观测(B3)→π 选 waypoint 并执行(B4)→UE5 校验 M(B5)→残差训 M(C1)、grounded 真值训 π(C2)→残差回喂 G(D1)→循环。**H\* 在 B3↔B5；贡献根在 D1；交付物是 π。**

---

## 3.5 语义 GT schema（已定）：branch/region navigation latent

**粒度甜区**：branch / region 级、**方向索引**的导航 latent——比 room label 丰富，比像素抽象。
**矛盾化解**：纯 latent 无法 verify → latent 必须由 grounded 量定义/锚定（编码器冻结 + 内容由 UE5 揭示）。

对每个候选 branch b（方向 θ_b），M 预测 ĝ(b)，UE5 给真值 g(b)，**三头**：

- **① grounded 标量头（引擎真值，管「决策」，喂 π）**：目标进展 Δgeodesic-to-goal、死胡同度/through-ness、reach horizon、novelty mass。← 原 idea 效用轴。
- **② region-latent 头（V-JEPA 2，管「那边是什么」）**：GT = **冻结 V-JEPA 2 编码器**编码「沿分支走 k 步的真实短 clip（UE5 揭示）」的 pooled 表征；M 条件于 θ_b 预测之。← latent 轴；与短视界 k=2~3 对齐。
- **③ 图结构辅头（图/引擎真值，导航原生）**：度数 / betweenness / hub·走廊·死胡同·交叉口类别 / geodesic-to-goal。补 V-JEPA 2 偏外观之不足。

**M 设计蓝图 = V-JEPA 2-AC**：冻结 V-JEPA 2 编码器（同时编码「决策点一瞥」上下文 + 产出②的 GT 目标）+ 小 action(=θ_b)-conditioned 预测头。决策由①锚定（引擎真值），故闭环不变量不破。
**难度真旋钮 = 可观测比例**（门口可见比例/视锥遮挡）：全可见→平凡、全遮挡→瞎猜、**半揭示一瞥=甜区**；做成显式实验变量。
**三头损失配平 + 盲区信号分头统计**（哪头不准→生成器造对应盲区）。
**latent 已部分压 noisy-TV**（语义空间残差），但不根除→仍需 B/C 家族度量。

---

## 4. 闭环不变量（必须守住，否则塌回自我循环）

> **verify 信号永远来自 UE5 的 grounded state（引擎几何 + 注入语义）；M 永远不给自己的预测打分。** 真相来自构造（写进 UE5），M 只「猜」，UE5 负责「对答案」。

判定：逻辑闭环、自洽，前提 = 守此不变量 + M 的「学」安放在「局部观测→未观测状态预测」上 + 配「部分可观测」设定（否则 (i) 注入会把 novelty 一起消掉）。

---

## 5. 核心赌注 & 差异化（防撞车）

**核心赌注（= novelty 之根，可证伪）**：导航模型的瓶颈在「M 预测准不准」，故「M 猜错的场景 ≈ 导航最该练的场景」。→ 生成器对准 **M 的认知缺口**，而非 π 的失败。

| 对照 | 它怎么驱动生成 | 本文区别 |
| --- | --- | --- |
| **TongSIM**（BIGAI, UE5, 2512.20206） | 随机多样性 + 人工过滤离谱场景 | 我们**反向主动追求**让 M 困惑的场景；目标函数相反 |
| **SimWorld Studio**（UCSD, UE5, 2605.09423） | **策略成功率**驱动课程（+18 SR） | 我们用 **M 的认知不确定性**驱动 = 模型认知边缘，非策略能力边缘 |
| **IMAC / Imagined Autocurricula**（2509.13341, 2025.09，**最近邻**） | 世界模型在**潜空间想象**环境 + **UED regret** 自动课程 | (a) 我们 **UE5 grounded 非循环**（它在想象世界里训，继承世界模型偏差）；(b) **盲区信号 vs regret** |

缝隙：现有布局生成（ProcTHOR/Holodeck/SimWorld/TongSIM）几乎都被**外观/语义合理性**驱动，**不为导航结构而设计**。我们生成「难度可调、自带导航 GT」的关卡。

**⚠ 不利趋势（2025 UED 正在往本地盘漂）**：已有工作（如 *Improving Environment Novelty Quantification for UED*, 2502.05726）指出「regret 驱动会忽略 novelty」，开始把不确定性/novelty 补进 regret。→ 「盲区信号 ≠ regret」**单独不足以立 novelty**。真正稳的差异化 = 独有组合 `grounded UE5 真值 + 导航拓扑免费 GT + 盲区信号`；并在 bake-off 里**把 regret 当家族 D 基线正面比**，证明在本设定下盲区信号比 regret 更涨 π。

**品牌 ≠ 贡献**：整套叫「世界模型」利于画饼，但科学贡献须落在「把世界生成闭进 loop + 用认知缺口（非策略成功率）条件化生成」这一具体新机制上；UE5/π/程序化 G 都是已有件。

---

## 6. 残余风险

1. **生成几何合法性**：AI 几何可能看着对却自相交/错尺度→荒谬物理。→ G 必带引擎级几何 validity 自检（A2，即 SimWorld 的 physics-check）。与语义 GT 是两回事。
2. **sim-to-real gap**：全程 UE5 grounded。UE5 定位=画饼+场景构建+游戏验证 → 可诚实划 scope（「高保真 simulator 内闭环，sim-to-real 留 future work」），不致命。

---

## 7. 已定决策

- 顶层：**整套方法 = 一个世界模型（POMDP 闭环）**；内部改名 G/UE5/M/π（「世界模型」专指整体）。
- 内核主线 = 生成即监督 + 拓扑优先生成；内核「能力边缘自适应」仅作附加旋钮。
- 生成信号 = **M 的认知缺口**（非策略成功率）——区别 SimWorld 命门；接受这是可证伪赌注。
- 最终交付物 = **导航策略 π**。
- 生成粒度 = 整张场景布局；中间表示 = `拓扑图→几何→UE5`（可借现成工具，G 实现不是 novelty）。
- 语义 GT = (i) 构造时注入；几何 GT = 构造/引擎免费（无需 A\*）。
- **语义 GT schema = branch/region navigation latent（三头：①grounded 标量／②V-JEPA 2 latent／③图结构）**；编码器 = **冻结预训练 V-JEPA 2**（JEPA 式）；M 蓝图 = V-JEPA 2-AC（冻结编码器 + θ_b-conditioned 预测头）。详见 §3.5。
- 机制设定 = 必配「部分可观测」（observation≠state），否则 (i) 消 novelty。
- 保留原 idea 的 H\* / predict-verify 内核（升维到状态预测层，B3↔B5）。
- UE5 = **主域（不再非硬约束）**：生成/latent/内环/verify 都在此；**HM3D = 导航泛化验证**（UE5 训练→真实扫描迁移卖点）。
- 工程：**SPEAR**（UE5↔Python 内环/渲染/Gym，Intel Labs，已核实）；**Graph-to-UE 编译器走 Editor Python**（模块 kit + 门框锚点 + 运行时 navmesh 重建 + 语义 GT 用 actor tag/Custom Depth Stencil）；PCG 仅装饰；SimWorld 仅 demo/装饰/policy-success baseline。
- **M 离线训练**（绕 UE5 吞吐）；greybox **带最低限度 PBR 材质**（防 V-JEPA latent 崩）。
- 执行排序：**手搓 1–2 greybox 场景先行**（E0 + mini-E2 + navmesh/SPEAR 验通）→ 过闸再投全套编译器。详见 experiment-plan-Phase0-2026-06-05.md。

---

## 8. 待定项（下一步讨论）

- [ ] **「M 猜得差」的可操作度量（飞轮的轴）= 待 bake-off 的候选家族**（实验定，不先验拍板）：A 原始残差(baseline，含 noisy-TV 风险)／B ensemble 分歧(epistemic)／C 残差化误差(回归掉 VC/复杂度/距离，= residualized blindspot score，接 Exp-A 偏相关)／D regret(对齐金标准+UED 基线)／E 学习进度(误差下降速率，防噪声区)。**金标准 = 朝某量生成后 π 的增益**（量是自变量，π 增益是因变量）。先验排序：B/C 主候选、E 护栏、A baseline、D 上界参照。
- [ ] **语义 GT 注入 schema 的粒度甜区**：太粗→M 学不到非平凡；太细→无可预测、H\* 失效。
- [ ] **核心赌注的验证**：怎样最便宜地验「导航瓶颈确在 M 预测」/「partial-obs→unseen-state 的 predict-verify 在生成场景上有信息量」（原 Exp-A 升级版）。
- [ ] **稀疏真实抽检**：(i) 之外是否加少量 UE5 真实 rollout 防系统性偏差。
- [ ] **借用哪些现成生成工具**：ProcTHOR / Holodeck / Marble / SimCoder 式编码 agent 调研。
- [ ] **相关工作查重（高危区，尽早精读）**：UED 经典（PAIRED/PLR/ACCEL）+ 2025–26 集群（IMAC、regret-guided diffusion、DEGen、novelty-quantification-UED、adversarial world model MARL）——「认知缺口课程」的近邻，差异化命门在此。
- [ ] **G 的初版选型**：先程序化规则跑通管线。
- [ ] **⭐ V-JEPA 2 可分性预检（1 天，先于一切）**：UE5 区域 clip → V-JEPA 2 编码 → 看能否线性区分导航类别（厨房/走廊/死胡同/hub）。能分→推进；不能分→先上 adapter/LN-tune 解域差。把整条 latent 路线最大风险（real-video 编码器 × UE5 渲染域差）前置排掉。
- [ ] **粒度甜区 ablation**：room-label（下界，应信息低）vs branch/region latent（你的）vs 像素/稠密深度（上界，应被 noisy-TV 污染）——证明甜区。

---

## 9. 已参考资料

- **TongSIM**（2512.20206, BIGAI）— UE5 通用具身平台 + 自动程序化场景生成（功能单元重组+扰动+human-in-the-loop）。对照「平台位」。
- **SimWorld Studio**（2605.09423, UCSD）— UE5 + SimCoder 编码 agent 自动生成环境；自进化（编译/物理/VLM 校验）；环境生成与具身学习协同进化（策略表现驱动课程，+18 SR）。对照「生成-学习闭环位」。
- 原 idea：**IPV-Nav**（idea-draft-IPV-Nav-2026-05-25.md）— H\*/predict-verify、双层标签、Dreamer 式想象+真实校准混合。

### 9.1 blindspot-score / 度量经验工作（bake-off 候选的理论支点）
- noisy-TV 与抗噪：**ICM**（Pathak 2017，预测误差当奖励，暴露 noisy-TV）、**RND**（Burda 2018）、**Episodic Curiosity**（Savinov 2019）。
- 分歧/信息增益（B/C 支点）：**Self-Supervised Exploration via Disagreement**（Pathak 2019）、**Plan2Explore**（Sekar 2020，世界模型内 latent disagreement，≈内环模板）、**VIME**（Houthooft 2016）、**BALD**（Houlsby 2011）。
- 后悔/学习进度（D/E + 外环近邻）：**PAIRED**（Dennis 2020）、**PLR/Robust PLR**（Jiang 2021）、**ACCEL**（Parker-Holder 2022）、**ALP-GMM**（Portelas 2020）。
- 不确定性分解：**Kendall & Gal 2017**（epistemic vs aleatoric）。

### 9.3 编码器 / M 架构支点
- **V-JEPA 2 / V-JEPA 2-AC**（2506.09985, Meta, 开源）— 自监督视频世界模型，预测表征非像素；AC 变体 = 冻结编码器 + 300M action-conditioned 预测头，自回归预测下一帧表征。**②头编码器 + M 蓝图**。
- **JEPA**（LeCun）— 冻结目标、latent 预测、防坍缩。
- **Navigation World Models**（Bar 2025）— 方向/动作索引可查询预测。

### 9.2 2025–2026 最新生成/课程集群（查重高危 + 差异化对照）
- **IMAC / Imagined Autocurricula**（2509.13341, 2025.09）— **最近邻**：世界模型潜空间想象环境 + UED 自动课程。差异见 §5 表。
- **Adversarial Environment Design via Regret-Guided Diffusion Models**（2410.19715）— 扩散模型当环境生成器 + regret 引导（G 进阶选型参考）。
- **Improving Regret Approximation for Unsupervised Dynamic Environment Generation / DEGen**（2601.14957, 2026.01）— 更稠密生成奖励，缓解 credit assignment。
- **Improving Environment Novelty Quantification for UED**（2502.05726）— 指出 regret 忽略 novelty，把不确定性补进 regret（**§5 不利趋势来源**）。
- **Learning an Adversarial World Model for Automated Curriculum Generation in MARL**（2509.03771）— 生成攻击者 vs 具身防御者博弈。
- 导航世界模型（M 角色近邻，定位区分用）：**WorldMAP**（2604.07957, VLN 轨迹预测）、**AstraNav-World**（2512.21714, foresight 控制）、**NavForesee**（分层规划+双视界预测）、**Embodied World Models Emerge from Navigational Task**（2504.11419）。
