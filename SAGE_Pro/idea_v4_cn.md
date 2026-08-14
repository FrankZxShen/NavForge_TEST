# SAGE-v2 Idea v4

## 1. 核心贡献表述

**SAGE-v2 turns the sandbox from a static source of successful experience into a reality-calibrated diagnostic arena that identifies policy failures, generates controlled weakness-targeted tasks, and stores both success and failure as spatially actionable experience.**

中文表述：

**SAGE-v2 将 sandbox 从静态成功经验生成器，升级为一个真实分布校准的诊断式训练场：它能够发现策略失败，生成针对弱点的可控任务，并将成功与失败都转化为空间可行动经验。**

1. **可控任务难度**：不是泛泛地生成更多数据，而是按能力维度控制任务。
2. **轨迹级失败诊断**：不是只看最终成功率，而是分析行为从哪一步开始退化。
3. **空间可行动错误建模**：不是只存文本经验规则，而是记录感知、定位、记忆、规划和动作层面的可修复错误。

## 2. 核心启发

SAGE-v2 的 sandbox 不应只问：

```text
我能生成多少任务和经验？
```

而应该问：

```text
这些任务分别诊断了 agent 的哪类 embodied weakness？
失败是由于感知、语义、记忆、规划，还是跨模态对齐？
agent 的行为是在第几步开始退化的？
当前任务难度是否可控、可复现、可分层？
```

这意味着 SAGE-v2 的新主线不是“more sandbox data”，而是“diagnostically controlled sandbox evolution”。

## 3. Contribution 1：Diagnostic Failure-Driven Genesis

### 3.1 贡献表述

**Diagnostic Failure-Driven Genesis.**\
We transform the original open-loop Genesis into a diagnostic, failure-driven generation process. Instead of sampling sandbox tasks only from random start-goal pairs and A\* trajectories, SAGE-v2 diagnoses downstream failures into typed embodied weaknesses and generates controlled tasks along difficulty dimensions such as occlusion, frontier ambiguity, distractor density, memory horizon, and semantic abstraction.

中文：

**诊断式失败驱动 Genesis。**\
SAGE-v2 将原始 open-loop Genesis 转化为 diagnostic, failure-driven generation process。它不再只从随机 start-goal pairs 和 A\* trajectories 中采样 sandbox tasks，而是将下游失败诊断为类型化具身弱点，并沿着遮挡程度、frontier ambiguity、distractor density、memory horizon 和 semantic abstraction 等难度维度生成可控任务。

### 3.2 与原始 SAGE 的区别

原始 SAGE 的 Genesis 主要从随机 start-goal pair 和 A\* shortest path 中生成任务与 IF-THEN 经验规则。这个过程能够产生大量物理可执行经验，但本质上仍是 open-loop synthesis。

任务生成应服务于能力诊断。我们将任务划分为 Simple Interaction、Object Navigation、Dynamic Following 和 Inferential Grounding 等类型，并设置 Easy / Medium / Hard 难度，逐步增加空间随机性、感知复杂度和动态干扰。

迁移到 SAGE-v2 后，Failure-Driven Genesis 不应只生成“相似失败任务”，而应生成 **能力维度可控的诊断任务**。

### 3.3 Navigation Diagnostic Vector

SAGE-v2 可以定义如下任务诊断向量：

```text
Task Diagnostic Vector =
{
  visual ambiguity,
  occlusion level,
  frontier branching,
  object distractor density,
  memory horizon,
  semantic abstraction,
  room-transition uncertainty,
  planner feasibility,
  evidence sparsity
}
```

不同失败类型对应不同生成策略：

- 如果失败来自 **frontier selection error**，下一轮 Genesis 增加 frontier branching 和 distractor frontiers。
- 如果失败来自 **memory misuse**，下一轮 Genesis 增加 long-horizon revisit 和 delayed evidence。
- 如果失败来自 **semantic affordance error**，下一轮 Genesis 增加 function-level instructions，例如 “find something used for drying hands”。
- 如果失败来自 **planner-policy mismatch**，下一轮 Genesis 增加 narrow passage、detour、occlusion 和 obstacle-induced rerouting。
- 如果失败来自 **retrieval overtrust**，下一轮 Genesis 构造“经验规则表面相似但实际不适用”的 hard negative cases。

### 3.4 轨迹退化诊断

现有评估常常只关注 binary task completion，却很少分析 long-horizon interaction 中 action trajectory 如何逐步退化。这对 SAGE-v2 很关键。

SAGE-v2 的 failure diagnosis 不应只记录成功/失败，而应记录：

```text
Where did the trajectory start to degrade?
Which decision first deviated from oracle?
Did the agent make progress but inefficiently?
Did it over-explore, loop, collide, or answer too early?
Was the failure caused by perception, grounding, memory, planning, or actionability?
```

因此，Contribution 1 升级为 “failure-diagnosis-driven”。

### 3.5 可行性分析

该贡献具有较高可行性，因为 SAGE 已经具备：

- A\* oracle trajectory
- Frontier / Memory candidates
- navigation episode logs
- final success / failure results
- path length and planner information
- retrieved experience rules

需要新增的是诊断组织方式：将失败映射到 typed weaknesses 和 diagnostic vector，而不是只记录最终 SR/SPL。

### 3.6 潜在风险

- 失败根因可能不唯一，自动诊断会有噪声。
- 诊断维度过细可能导致每类样本数量不足。
- 如果任务生成只是“更难”而不是“更有诊断性”，贡献会被削弱。

### 3.7 推荐验证方式

对比：

1. Original SAGE。
2. SAGE + random extra sandbox tasks。
3. SAGE + failure replay without diagnosis。
4. SAGE-v2 + diagnostic failure-driven Genesis。

关键证据：

- 在相同新增样本量下，SAGE-v2 对被诊断弱点的修复率更高。
- SAGE-v2 的失败轨迹退化点更晚。
- SAGE-v2 的 residual distance 更小，frontier progress efficiency 更高。

## 4. Contribution 2：Typed Dual Experience Memory

### 4.1 贡献表述

**Typed Dual Experience Memory.**\
We extend SAGE's success-only IF-THEN rules into a typed dual memory that stores both successful decisions and failed trajectories. Each failure memory records the root cause, misleading cues, spatial-actionable mistake, oracle repair, and applicable boundary, enabling the policy to retrieve not only what to do, but also what to avoid and how to recover.

中文：

**类型化双经验记忆。**\
SAGE-v2 将原始 success-only IF-THEN rules 扩展为 typed dual memory，同时存储成功决策和失败轨迹。每条 failure memory 记录失败根因、误导性线索、空间可行动错误、oracle repair 和适用边界，使策略不仅能检索“应该做什么”，还能检索“应该避免什么”以及“如何恢复”。

### 4.2 与原始 SAGE 的区别

原始 SAGE 的经验规则更偏正向路径选择：

```text
IF searching task
AND observing scene description
THEN prioritize this path.
```

但 MDoom 的 error analysis 表明，具身 VLM 的失败不是单一类型。论文将失败归为 Semantic Understanding Error、Perception Error、Cross-Modal Alignment Error、Planning Error 和 Memory Error 等类别。这样的分析比简单记录“agent 失败了”更有价值，因为它能将失败转化成可训练、可检索、可修复的结构化对象。

### 4.3 Failure Memory 的建议结构

SAGE-v2 的 failure memory 不应只是：

```text
This frontier was wrong.
```

而应是：

```text
Failure Type: Perception / Spatial Localization Error
Task: find target object T
Context: target partially occluded by object O
Wrong Belief: model believed T was in front of obstacle
Wrong Action: moved forward
Correct Repair: turn right / collect side-view before committing
Evidence: oracle trajectory reduced distance after viewpoint change
Applicable Boundary: when target is partially occluded and direct forward motion does not reduce distance
```

### 4.4 Spatial Actionability 字段

很多失败并不是“语义不知道”，而是 object identity、distance、occlusion 和 action consequence 没有被正确连接。

因此，SAGE-v2 的 failure memory 应加入一个关键字段：

```text
Spatial Actionability =
{
  object identity,
  relative distance,
  occlusion relation,
  feasible action,
  expected spatial progress
}
```

这使经验不只是“看到厨房就去厨房”，而是回答：

- 当前视觉线索是否足以支持这个动作？
- 目标是否被遮挡？
- 直接前进是否会撞障碍或走入错误区域？
- 是否需要先转向获得侧视角？
- 这个 frontier 是否真的减少到目标或 evidence node 的距离？

### 4.5 成功记忆与失败记忆

**Success Memory**

记录：

- task intent
- positive visual/spatial cues
- recommended frontier/memory node
- supporting evidence
- empirical success confidence
- expected spatial progress

**Failure Memory**

记录：

- wrong decision
- failure type
- misleading cues
- wrong belief
- spatial-actionable mistake
- oracle repair
- applicability boundary
- recurrence statistics

### 4.6 可行性分析

可行性高。SAGE evaluation 自然产生失败 episode；A\* trajectory、Frontier/Memory candidates 和 planner feedback 可以用于构造 oracle repair 或近似 repair。失败记忆可先通过 rule-based + VLM diagnosis 生成，不必一开始完全自动化。

### 4.7 潜在风险

- Failure memory 过多可能引入 retrieval noise。
- Success memory 和 failure memory 可能冲突。
- 错误诊断的 failure memory 可能造成负迁移。

### 4.8 推荐验证方式

对比：

1. success-only memory。
2. failure-only memory。
3. untyped dual memory。
4. typed dual memory。
5. typed dual memory with spatial actionability。

关键指标：

- repeated error rate
- retrieval overtrust rate
- repair success rate
- memory ambiguity success rate
- trajectory degradation point

## 5. Contribution 3：Reality-Calibrated Diagnostic Sandbox

### 5.1 贡献表述

**Reality-Calibrated Diagnostic Sandbox.**\
We use RoomTour-derived real-world priors to calibrate SAGE's sandbox task distribution and diagnostic variables, including room connectivity, object-room affordance, human walking patterns, viewpoint transitions, occlusion, and clutter. This turns the sandbox into a controlled yet reality-aligned training arena that supports both robust policy evolution and fine-grained failure diagnosis.

中文：

**真实校准的诊断式沙盒。**\
SAGE-v2 使用 RoomTour-derived real-world priors 来校准 SAGE 的 sandbox task distribution 和 diagnostic variables，包括 room connectivity、object-room affordance、viewpoint transitions、occlusion 和 clutter。这使 sandbox 成为一个既可控又与真实分布对齐的训练场，同时支持鲁棒策略演化和细粒度失败诊断。

### 5.2 从 RoomTour calibration 到 Diagnostic calibration

原先的 RoomTour-Calibrated Sandbox 强调用真实室内轨迹校准 sandbox 分布。

> RoomTour 不应只作为额外数据源，而应作为参数化 sandbox generator 的真实先验来源。

也就是说，SAGE-v2 不是简单把 RoomTour 轨迹加入训练，而是从 RoomTour 中抽取真实统计，用来控制 Genesis 的采样参数和诊断变量。

### 5.3 RoomTour Priors 到 Sandbox Generation Parameters

```text
RoomTour Priors -> Sandbox Generation Parameters

room connectivity      -> room transition graph
object co-occurrence   -> target/distractor placement
human walking pattern  -> viewpoint transition prior
camera turn behavior   -> frontier observation distribution
clutter/occlusion      -> diagnostic difficulty control
instruction style      -> language generation templates
```

这样，SAGE-v2 的 sandbox 就不只是：

```text
physics-grounded synthetic sandbox
```

而是：

```text
reality-calibrated, diagnostically controllable sandbox
```

> Real-World Grounded Sandbox Expansion

&#x20;

数据来源包括（均需要开源数据集）：

- 房屋 tour 视频；
- Matterport / 3DGS indoor scans；
- 房产网站 floor plan；
- 真实机器人探索日志；
- 开放世界 RGB-D video；
- 用户生成的 room descriptions。

然后将这些数据转换为 semantic scene graph、room-object graph、frontier graph，再进入 Genesis。这样 SAGE 的 sandbox 不再只来自 simulator scenes，而是由真实世界数据持续扩展。

<br />

### 5.4 生成思想对齐

MDoom 的 DoomGen 可以控制 map size、texture、complexity、task type、object/monster pool，并自动生成地图、任务和 reward rules。其启发是：生成环境不仅应多样，还应参数化、可控、可分层。

迁移到 SAGE-v2 后，RoomTour-derived priors 可以用于控制：

- clutter level
- occlusion pattern
- narrow passage
- object distractor density
- viewpoint ambiguity
- room-to-room transition uncertainty
- human-like exploration trajectory
- function-level instruction pattern

这比单纯说“用 RoomTour 缓解 domain gap”更强，因为它同时服务两个目的：

1. **Reality calibration**：让任务更接近真实室内分布。
2. **Controlled diagnosis**：让任务仍然可以精确控制难度和失败类型。

### 5.5 可行性分析

可行性中高。初期不需要复现完整 RoomTour3D pipeline，可以先将 RoomTour-style data 作为统计先验：

- 统计 room transition frequency。
- 统计 object-room co-occurrence。
- 抽取 human viewpoint transition pattern。
- 抽取真实 instruction templates。
- 用这些统计重加权 SAGE Genesis 的采样策略。

### 5.6 潜在风险

- RoomTour 视频不一定提供完整可执行 geometry。
- Web 数据噪声高。
- RoomTour 的语义标签与 SAGE/HM3D/InteriorGS 的标签需要对齐。
- 如果只做频率校准，可能被认为贡献较弱。

### 5.7 推荐验证方式

对比：

1. SAGE sandbox only。
2. SAGE + random additional sandbox。
3. SAGE + RoomTour frequency calibration。
4. SAGE-v2 + RoomTour-calibrated diagnostic variables。

关键指标：

- real-world-like diagnostic split performance
- functional room reasoning
- object-room affordance prediction
- frontier choice accuracy
- clutter/occlusion robustness

## 6. 实验指标增强

**不要只报 SR/SPL，要报告轨迹退化和空间效率指标。**

使用 Success Rate、Step Count、Residual Distance 和 Action Efficiency 等指标。其中 Residual Distance 用 A\* 计算最终位置到目标的剩余最短路径，Action Efficiency 衡量动作是否真正推动 agent 接近目标。

SAGE-v2 可以引入类似指标：

### 6.1 Residual Goal Distance

Episode 结束时，agent 到目标或 evidence node 的最短路径距离。

意义：即使失败，也能区分“几乎成功”和“完全走偏”。

### 6.2 Frontier Progress Efficiency

每次 frontier selection 后，unknown coverage、target likelihood 或 evidence likelihood 是否提升。

意义：衡量 frontier 选择是否真的推动探索，而不是原地循环或走向低价值区域。

### 6.3 Semantic Evidence Gain

每一步是否增加了回答 EQA 或定位目标所需的有效证据。

意义：避免只用 path length 衡量导航，而忽视任务相关语义证据。

### 6.4 Trajectory Degradation Point

第一次明显偏离 oracle frontier / memory node 的时间步。

意义：分析失败是早期感知错误、中期规划错误，还是后期记忆/回答错误。

### 6.5 Repeated Error Rate

相似场景中是否重复同类失败。

意义：衡量 failure memory 是否减少重复错误。

### 6.6 Repair Success Rate

检索 failure memory 后是否能修复原本会失败的轨迹。

意义：直接验证 Typed Dual Experience Memory 的价值。

## 7. Evolution / RL 的额外启发

虽然 SAGE-v2 的三条核心贡献主要围绕 Genesis、Memory 和 RoomTour calibration

MDoom 比较 PPO、GRPO 和 GiGPO，并指出 RL-based methods 均优于 zero-shot，而更细粒度的 step-level credit assignment 在多数任务上表现更好。这对 SAGE 的 AAC/GRPO 有启发：

SAGE-v2 可以进一步引入：

```text
Failure-Type-Aware Credit Assignment
```

即不同失败类型对应不同 credit 信号：

- **perception failure**：降低视觉误判动作的优势。
- **memory failure**：奖励正确调用历史 memory node。
- **planning failure**：奖励 progress-efficient frontier。
- **grounding failure**：奖励与 instruction evidence 对齐的选择。
- **premature answer**：惩罚证据不足时提前终止。

这不一定需要成为独立 contribution，但可以作为 Contribution 1 和 Contribution 2 的训练实现细节，使 failure diagnosis 不只是数据生成信号，也进入 Evolution optimization。

## 8. 更新后的三条 Contribution

### Contribution 1：Diagnostic Failure-Driven Genesis

We transform the original open-loop Genesis into a diagnostic, failure-driven generation process. Instead of sampling sandbox tasks only from random start-goal pairs and A\* trajectories, SAGE-v2 diagnoses downstream failures into typed embodied weaknesses and generates controlled tasks along difficulty dimensions such as occlusion, frontier ambiguity, distractor density, memory horizon, and semantic abstraction.

### Contribution 2：Typed Dual Experience Memory

We extend SAGE's success-only IF-THEN rules into a typed dual memory that stores both successful decisions and failed trajectories. Each failure memory records the root cause, misleading cues, spatial-actionable mistake, oracle repair, and applicable boundary, enabling the policy to retrieve not only what to do, but also what to avoid and how to recover.

### Contribution 3：Reality-Calibrated Diagnostic Sandbox

We use RoomTour-derived real-world priors to calibrate SAGE's sandbox task distribution and diagnostic variables, including room connectivity, object-room affordance, human walking patterns, viewpoint transitions, occlusion, and clutter. This turns the sandbox into a controlled yet reality-aligned training arena that supports both robust policy evolution and fine-grained failure diagnosis.

### 贡献 1：诊断式失败驱动的生成机制

我们将原始的开环 Genesis 转化为一种诊断式、失败驱动的生成流程。SAGE-v2 不再仅仅从随机的起点-终点对和 A\* 轨迹中采样沙盒任务，而是将下游的失败案例诊断为特定类型的具身能力弱点，并围绕遮挡程度、前沿模糊性、干扰物密度、记忆长度和语义抽象等难度维度生成受控的任务。（TLDR：经过第一轮训练后，用当前 policy 的 rollout 弱点反向指导下一轮 Genesis）

### 贡献 2：类型化双重经验记忆（真实场景记忆）

我们将 SAGE 原有的仅存储成功案例的“如果-那么”（IF-THEN）规则扩展为一种类型化双重记忆，同时存储成功的决策和失败的轨迹。每条失败记忆都会记录根本原因、误导性线索、空间-动作错误、标准修复方案（Oracle Repair）以及适用边界。这使得策略不仅能检索“该做什么”，还能检索“该避免什么”以及“如何从错误中恢复”。（TLDR：把 expert 成功决策与 policy 失败 / verified negative candidates 组成对比经验，帮助 agent 学会“该做什么”和“不该做什么”）

### 贡献 3：现实校准的诊断沙盒

我们利用源自 RoomTour 的现实世界先验知识来校准/生成 SAGE 沙盒的任务分布和诊断变量，包括房间连通性、物体-房间示能关系、视点切换、遮挡和杂乱程度。这使沙盒转变为一个既受控又与现实对齐的训练场，能够同时支持鲁棒的策略演化和细粒度的故障诊断。（TLDR：RoomTour 可以作为真实轨迹经验库，即直接从真实场景的视频中学习到经验）

### 贡献4: 用 world model 做 counterfactual sandbox rollouts（可选）

1. 对每个 frontier 做短 horizon imagined rollout；
2. 预测可能进入的 room type、object distribution、semantic coverage gain；
3. 估计每条路线对当前 task 的 utility；
4. 用真实执行结果校正 imagination；
5. 将成功/失败想象存入 experience memory。

我们引入了一个基于世界模型的想象机制，针对每个前沿执行短视距的反事实演化，预测潜在的房间类型、物体分布及语义覆盖增益。该机制能够量化评估不同路径对当前任务的效用，并利用真实执行结果对想象轨迹进行在线校准，将成功与失败的“构想经验”同步存入双重记忆库中。这使得策略能够跨越即时感知的局限，实现基于预判的启发式搜索。（TLDR：在实际行动前利用世界模型进行“脑补”预演，通过对比想象与现实的差距来优化路径决策并丰富经验记忆）

<br />

## 9. 建议论文主线

建议标题：

**SAGE-v2: Reality-Calibrated Diagnostic Sandbox Evolution for Embodied Navigation**

或者：

**DiagSAGE: Diagnostically Controlled Sandbox Evolution for Embodied Navigation**

我更推荐第一个，因为它保留 SAGE 系列延续性，并同时覆盖 reality calibration 与 diagnostic control。

论文主线可以表述为：

> 原始 SAGE 证明了 physics-grounded sandbox experience 可以帮助 open-world embodied navigation；SAGE-v2 进一步证明，一个有效的 sandbox 不应只是静态经验生成器，而应是一个真实分布校准的诊断式训练场，能够识别策略失败、生成针对弱点的可控任务，并将成功与失败都转化为空间可行动经验。

## 10. 推荐摘要草稿

We propose SAGE-v2, a reality-calibrated diagnostic sandbox evolution framework for embodied navigation. While the original SAGE learns from physics-grounded experiences generated from pre-sampled A\* trajectories, its Genesis phase remains largely open-loop and does not explicitly diagnose why downstream navigation policies fail. Inspired by diagnostic embodied evaluation such as MDoom, SAGE-v2 transforms the sandbox into a controlled diagnostic arena. It identifies typed embodied weaknesses from navigation trajectories, generates weakness-targeted tasks along controllable difficulty factors such as occlusion, frontier ambiguity, distractor density, memory horizon, and semantic abstraction, and stores both success and failure traces as spatially actionable experience. To reduce the gap between synthetic sandbox tasks and real indoor navigation, SAGE-v2 further calibrates sandbox generation using RoomTour-derived priors, including room connectivity, object-room affordance, human walking patterns, viewpoint transitions, clutter, and occlusion. This framework enables the agent not only to learn successful navigation rules, but also to recognize failure boundaries, repair repeated mistakes, and evolve under controlled yet reality-aligned diagnostic supervision.

中文摘要草稿：

我们提出 SAGE-v2，一个面向具身导航的真实分布校准型诊断式沙盒演化框架。原始 SAGE 从预采样 A\* 轨迹中生成 physics-grounded experiences，但其 Genesis 阶段整体仍是 open-loop 的，并未显式诊断下游导航策略为何失败。SAGE-v2 将 sandbox 转化为 controlled diagnostic arena。它从导航轨迹中识别类型化具身弱点，并沿遮挡、frontier ambiguity、distractor density、memory horizon 和 semantic abstraction 等可控难度因子生成针对弱点的任务，同时将成功与失败轨迹都存储为空间可行动经验。为了降低 synthetic sandbox tasks 与真实室内导航之间的差距，SAGE-v2 进一步使用 RoomTour-derived priors 校准 sandbox generation，包括 room connectivity、object-room affordance、human walking patterns、viewpoint transitions、clutter 和 occlusion。该框架使 agent 不仅能学习成功导航规则，还能识别失败边界、修复重复错误，并在可控且真实分布对齐的诊断监督下持续演化。

## 11.  Questions

1. 是否应将 diagnostic control 作为核心贡献之一，而不是只作为实验分析？
2. 三条 contribution 中，RoomTour calibration 是否应保留为主贡献，还是降级为 reality-alignment analysis？
3. Typed Dual Experience Memory 是否需要显式区分 perception / planning / memory / grounding / actionability 五类失败？
4. Diagnostic task vector 的维度是否过多？哪些维度最适合第一版实验？
5. 是否需要引入 Residual Goal Distance、Trajectory Degradation Point 和 Frontier Progress Efficiency 作为主要指标？
6. Failure-Type-Aware Credit Assignment 是否应写进方法，还是只作为未来 extension？

## 12. 一句话总结

**SAGE-v2 的核心不是增加更多 sandbox 数据，而是让 sandbox 变成一个真实分布校准的诊断式训练场：它能够控制任务难度、定位轨迹退化、解释失败根因，并把成功与失败都转化为空间可行动的经验。**
