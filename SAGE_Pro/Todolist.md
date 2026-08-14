# SAGE-v2 ToDo List

> 目标：按照 `idea_v4_cn.md`，将 SAGE-v2 从“静态 sandbox 成功经验生成器”升级为 **真实分布校准的诊断式自进化沙盒**：能够发现策略失败、生成针对弱点的可控任务，并将成功与失败都转化为空间可行动经验。
> 更新时间：2026-05-14
> 作者：Frank Shen; Codex

---

## 0. 总体里程碑

- **M0 论文主线与接口冻结（1 周）**
  - 明确三条贡献：Diagnostic Failure-Driven Genesis、Typed Dual Experience Memory、Reality-Calibrated Diagnostic Sandbox。
  - 冻结 Diagnostic Vector、Failure Type、Memory Schema、RoomTour Priors、评测指标的最小可实现版本。
- **M1 失败诊断与日志标准化（1-2 周）**
  - 从现有 AEQA / GOAT-Bench / sandbox evaluation 中抽取可诊断轨迹日志。
  - 建立 trajectory degradation、oracle deviation、frontier progress、residual distance 等基础分析接口。
- **M2 Diagnostic Failure-Driven Genesis（2-4 周）**
  - 将失败类型映射到可控任务生成参数。
  - 构建 weakness-targeted sandbox tasks，并与 random extra sandbox / failure replay 做对比。
- **M3 Typed Dual Experience Memory（2-4 周，与 M2 并行）**
  - 将原 success-only IF-THEN rules 扩展为同时包含 success memory 和 failure memory 的 typed dual memory。
  - 支持检索“应该做什么”“避免什么”“如何恢复”。
- **M4 Reality-Calibrated Diagnostic Sandbox（3-6 周）**
  - 从 RoomTour-style priors 与多源真实世界数据中抽取室内统计，校准 sandbox task distribution 与 diagnostic variables。
- **M5 Counterfactual Sandbox Rollouts（可选，2-4 周）**
  - 用 world model 对候选 frontier 做短视距想象 rollout，预测 room type、object distribution、semantic coverage gain 和 task utility。
- **M6 端到端实证闭环与论文表格（持续迭代）**
  - 完成 ablation、指标可视化、错误案例分析、复现实验脚本和论文级结果表。

---

## 1. Contribution 1：Diagnostic Failure-Driven Genesis

### 1.1 Diagnostic Vector 与失败类型定义

- [ ] 定义 `Task Diagnostic Vector` 的最小版本：
  - [ ] `visual_ambiguity`
  - [ ] `occlusion_level`
  - [ ] `frontier_branching`
  - [ ] `object_distractor_density`
  - [ ] `memory_horizon`
  - [ ] `semantic_abstraction`
  - [ ] `room_transition_uncertainty`
  - [ ] `planner_feasibility`
  - [ ] `evidence_sparsity`
- [ ] 定义 typed embodied weaknesses：
  - [ ] perception / spatial localization error
  - [ ] semantic affordance error
  - [ ] frontier selection error
  - [ ] memory misuse / retrieval overtrust
  - [ ] planner-policy mismatch
  - [ ] cross-modal grounding error
  - [ ] premature answer / insufficient evidence
- [ ] 建立失败类型与生成参数的映射表：
  - [ ] frontier selection error -> frontier branching / distractor frontier
  - [ ] memory misuse -> long-horizon revisit / delayed evidence
  - [ ] semantic affordance error -> function-level instruction
  - [ ] planner-policy mismatch -> narrow passage / detour / occlusion / rerouting
  - [ ] retrieval overtrust -> hard negative experience cases

### 1.2 轨迹退化诊断

- [ ] 从 episode logs 中抽取轨迹级诊断字段：
  - [ ] first oracle deviation step
  - [ ] trajectory degradation point
  - [ ] progress efficiency before / after deviation
  - [ ] over-exploration / loop / collision / early answer flags
  - [ ] retrieved experience id 与实际决策的对应关系
- [ ] 实现 oracle 对齐分析：
  - [ ] 当前 frontier / memory node 与 oracle frontier 的偏离程度
  - [ ] 当前路径 residual distance 到 target / evidence node
  - [ ] 每次 replan 是否缩短最短路径距离
- [ ] 输出 episode-level diagnostic report：
  - [ ] `failure_type`
  - [ ] `degradation_step`
  - [ ] `wrong_decision`
  - [ ] `misleading_cues`
  - [ ] `oracle_repair`
  - [ ] `diagnostic_vector`

### 1.3 Failure-Driven Genesis 任务生成

- [ ] 扩展 Genesis 采样器，使其支持按 diagnostic vector 条件采样任务。
- [ ] 生成 weakness-targeted tasks：
  - [ ] occlusion-focused tasks
  - [ ] frontier ambiguity tasks
  - [ ] distractor density tasks
  - [ ] long memory horizon tasks
  - [ ] semantic abstraction / functional instruction tasks
  - [ ] retrieval hard negative tasks
- [ ] 为每类任务保存可复现 metadata：
  - [ ] scene id / seed
  - [ ] start / goal / target object
  - [ ] diagnostic vector
  - [ ] oracle path
  - [ ] expected failure type
  - [ ] difficulty level: easy / medium / hard

### 1.4 验证与消融

- [ ] 对比 Original SAGE。
- [ ] 对比 SAGE + random extra sandbox tasks。
- [ ] 对比 SAGE + failure replay without diagnosis。
- [ ] 对比 SAGE-v2 + diagnostic failure-driven Genesis。
- [ ] 报告 weakness repair rate、trajectory degradation point、residual distance、frontier progress efficiency。

---

## 2. Contribution 2：Typed Dual Experience Memory

### 2.1 Success Memory Schema

- [ ] 将现有 IF-THEN 经验规则标准化为 success memory：
  - [ ] `task_intent`
  - [ ] `positive_visual_spatial_cues`
  - [ ] `recommended_frontier_or_memory_node`
  - [ ] `supporting_evidence`
  - [ ] `empirical_success_confidence`
  - [ ] `expected_spatial_progress`
  - [ ] `applicability_boundary`
- [ ] 增加 success memory 的统计字段：
  - [ ] 使用次数
  - [ ] 成功次数
  - [ ] 失败反例
  - [ ] 适用场景分布

### 2.2 Failure Memory Schema

- [ ] 定义 failure memory 的结构化字段：
  - [ ] `task`
  - [ ] `failure_type`
  - [ ] `context`
  - [ ] `wrong_decision`
  - [ ] `wrong_belief`
  - [ ] `misleading_cues`
  - [ ] `spatial_actionable_mistake`
  - [ ] `oracle_repair`
  - [ ] `applicability_boundary`
  - [ ] `recurrence_statistics`
- [ ] 增加 Spatial Actionability 字段：
  - [ ] `object_identity`
  - [ ] `relative_distance`
  - [ ] `occlusion_relation`
  - [ ] `feasible_action`
  - [ ] `expected_spatial_progress`
- [ ] 支持 rule-based + VLM diagnosis 的混合生成：
  - [ ] rule-based 生成 oracle repair / residual distance / loop flag
  - [ ] VLM 生成 wrong belief / misleading cues / natural language rationale

### 2.3 双记忆检索与冲突处理

- [ ] 扩展 retrieval，使查询同时返回 success memory 与 failure memory。
- [ ] 设计 success / failure memory ranking：
  - [ ] task similarity
  - [ ] scene / object similarity
  - [ ] diagnostic vector similarity
  - [ ] spatial actionability match
  - [ ] empirical confidence / recurrence statistics
- [ ] 设计冲突处理规则：
  - [ ] success memory 与 failure memory 冲突时，优先检查 applicability boundary。
  - [ ] 高相似 failure memory 触发 avoid / repair suggestion。
  - [ ] 低置信 memory 不直接覆盖 planner，只作为 reranking penalty。
- [ ] 输出决策提示模板：
  - [ ] what to do
  - [ ] what to avoid
  - [ ] how to recover
  - [ ] when this memory does not apply

### 2.4 验证与消融

- [ ] success-only memory。
- [ ] failure-only memory。
- [ ] untyped dual memory。
- [ ] typed dual memory。
- [ ] typed dual memory with spatial actionability。
- [ ] 报告 repeated error rate、retrieval overtrust rate、repair success rate、memory ambiguity success rate、trajectory degradation point。

---

## 3. Contribution 3：Reality-Calibrated Diagnostic Sandbox

### 3.1 真实世界数据源与 RoomTour Priors 抽取

- [ ] 确定第一版 RoomTour-style priors 来源与可用字段。
- [ ] 选定 Real-World Grounded Sandbox Expansion 的开源数据源：
  - [ ] 房屋 tour 视频。
  - [ ] Matterport / 3DGS indoor scans。
  - [ ] 房产网站 floor plan。
  - [ ] 真实机器人探索日志。
  - [ ] 开放世界 RGB-D video。
  - [ ] 用户生成的 room descriptions。
- [ ] 将真实世界数据转换为可进入 Genesis 的中间图结构：
  - [ ] semantic scene graph。
  - [ ] room-object graph。
  - [ ] frontier graph。
  - [ ] viewpoint transition graph。
  - [ ] room connectivity graph。
- [ ] 抽取真实室内统计：
  - [ ] room connectivity / room transition frequency
  - [ ] object-room affordance
  - [ ] object co-occurrence
  - [ ] human walking pattern
  - [ ] viewpoint transition / camera turn behavior
  - [ ] clutter / occlusion distribution
  - [ ] instruction style / functional language templates
- [ ] 建立语义标签对齐表：
  - [ ] RoomTour labels -> HM3D / InteriorGS labels
  - [ ] object categories -> SAGE target / distractor categories
  - [ ] room types -> room-level affordance categories
  - [ ] real-world graph nodes -> SAGE scene graph / memory node schema

### 3.2 Priors 到 Sandbox 参数映射

- [ ] 将 RoomTour priors 映射到 sandbox generation parameters：
  - [ ] room connectivity -> room transition graph
  - [ ] object co-occurrence -> target / distractor placement
  - [ ] human walking pattern -> viewpoint transition prior
  - [ ] camera turn behavior -> frontier observation distribution
  - [ ] clutter / occlusion -> diagnostic difficulty control
  - [ ] instruction style -> language generation templates
- [ ] 实现 reality-calibrated sampling：
  - [ ] frequency calibration baseline
  - [ ] diagnostic variable calibration
  - [ ] controllable easy / medium / hard split
- [ ] 保留可控诊断能力：
  - [ ] 每个任务仍能指定 failure type 和 diagnostic vector。
  - [ ] reality calibration 不覆盖 weakness-targeted generation。
- [ ] 支持真实世界数据持续扩展 sandbox：
  - [ ] 从真实视频 / scans / floor plan 中生成 candidate tasks。
  - [ ] 将真实图结构映射为 sandbox generation constraints。
  - [ ] 区分 executable synthetic tasks 与 real-world-derived diagnostic tasks。

### 3.3 Reality-Aligned Diagnostic Split

- [ ] 构建真实校准评测 split：
  - [ ] real-world-like room transition split
  - [ ] object-room affordance split
  - [ ] clutter / occlusion robustness split
  - [ ] functional instruction split
  - [ ] viewpoint ambiguity split
- [ ] 输出分布报告：
  - [ ] sandbox only vs RoomTour-calibrated sandbox
  - [ ] HM3D / GOAT-Bench vs calibrated sandbox
  - [ ] easy / medium / hard diagnostic distribution

### 3.4 验证与消融

- [ ] SAGE sandbox only。
- [ ] SAGE + random additional sandbox。
- [ ] SAGE + RoomTour frequency calibration。
- [ ] SAGE-v2 + RoomTour-calibrated diagnostic variables。
- [ ] SAGE-v2 + real-world grounded graph expansion。
- [ ] 报告 functional room reasoning、object-room affordance prediction、frontier choice accuracy、clutter / occlusion robustness、real-world-like diagnostic split performance。

---

## 4. Optional Contribution：World Model Counterfactual Sandbox Rollouts

> 该部分作为可选 Contribution 4：在实际行动前，用 world model 对候选 frontier 做短 horizon imagined rollout，通过“想象-现实”差距校准路径效用，并把成功/失败想象经验写入 dual memory。

### 4.1 Counterfactual Rollout 接口

- [ ] 定义每个 candidate frontier 的 imagined rollout 输入：
  - [ ] current observation / pose。
  - [ ] frontier geometry and visual cues。
  - [ ] task instruction / target / evidence need。
  - [ ] retrieved success / failure memories。
  - [ ] local scene graph / room-object graph。
- [ ] 定义 imagined rollout 输出：
  - [ ] predicted room type。
  - [ ] predicted object distribution。
  - [ ] predicted semantic coverage gain。
  - [ ] predicted target / evidence likelihood。
  - [ ] predicted collision / infeasible path risk。
  - [ ] route utility score。
- [ ] 支持短视距 rollout 配置：
  - [ ] horizon length。
  - [ ] number of imagined branches。
  - [ ] uncertainty threshold。
  - [ ] fallback to rule-based heuristic。

### 4.2 想象-现实校准

- [ ] 执行真实动作后记录 rollout prediction error：
  - [ ] room type prediction error。
  - [ ] object distribution prediction error。
  - [ ] semantic coverage gain error。
  - [ ] utility ranking error。
- [ ] 用真实执行结果校正 imagination：
  - [ ] 更新 world model calibration score。
  - [ ] 降低高误差 imagined memory 的检索权重。
  - [ ] 将反事实预测失败转化为 failure memory。
- [ ] 将 imagined experience 写入 dual memory：
  - [ ] successful imagined rollout。
  - [ ] failed imagined rollout。
  - [ ] counterfactual hard negative。
  - [ ] applicability boundary and uncertainty。

### 4.3 决策融合与验证

- [ ] 将 counterfactual utility 接入 frontier ranking。
- [ ] 与 success / failure memory retrieval 联合打分。
- [ ] 对比：
  - [ ] no world model rollout。
  - [ ] rule-based frontier utility。
  - [ ] world model imagined rollout。
  - [ ] calibrated imagined rollout + dual memory。
- [ ] 报告 route utility accuracy、semantic coverage gain、frontier choice accuracy、repair success rate、SR/SPL。

---

## 5. 指标体系增强

### 5.1 原有指标

- [ ] SR。
- [ ] SPL。
- [ ] Path length。
- [ ] Final answer accuracy / EQA correctness。

### 5.2 新增诊断指标

- [ ] **Residual Goal Distance**：episode 结束时到 target / evidence node 的最短路径距离。
- [ ] **Frontier Progress Efficiency**：frontier selection 后 unknown coverage、target likelihood 或 evidence likelihood 的提升。
- [ ] **Semantic Evidence Gain**：每一步是否增加任务相关证据。
- [ ] **Trajectory Degradation Point**：第一次明显偏离 oracle frontier / memory node 的时间步。
- [ ] **Repeated Error Rate**：相似场景中是否重复同类失败。
- [ ] **Repair Success Rate**：检索 failure memory 后是否能修复原本会失败的轨迹。
- [ ] **Retrieval Overtrust Rate**：检索到表面相似但实际不适用经验后导致错误的比例。
- [ ] **Action Efficiency**：动作是否真正推动 agent 接近目标或证据节点。
- [ ] **Counterfactual Utility Accuracy**：world model 想象的 route utility 与真实执行收益的一致性。
- [ ] **Imagination Calibration Error**：想象 rollout 与真实观测 / semantic gain 的偏差。

### 5.3 可视化

- [ ] trajectory vs oracle path overlay。
- [ ] degradation point timeline。
- [ ] success / failure memory retrieval timeline。
- [ ] diagnostic vector heatmap。
- [ ] failure type confusion matrix。
- [ ] residual distance / frontier efficiency 曲线。
- [ ] imagined vs real rollout comparison。

---

## 6. Evolution / RL 增强：Failure-Type-Aware Credit Assignment

> 该部分可作为 Contribution 1 / 2 的训练实现细节，不一定单独作为主贡献。

- [ ] 将 failure diagnosis 接入 AAC / GRPO 训练信号。
- [ ] 按失败类型设计 credit：
  - [ ] perception failure：降低视觉误判动作的 advantage。
  - [ ] memory failure：奖励正确调用历史 memory node。
  - [ ] planning failure：奖励 progress-efficient frontier。
  - [ ] grounding failure：奖励与 instruction evidence 对齐的选择。
  - [ ] premature answer：惩罚证据不足时提前终止。
- [ ] 对比：
  - [ ] no diagnosis credit。
  - [ ] coarse success / failure reward。
  - [ ] failure-type-aware credit assignment。
- [ ] 报告 repair success、repeated error rate、trajectory degradation point、final SR/SPL。

---

## 7. 工程任务清单

### 7.1 配置与数据结构

- [ ] 新增 `cfg/diagnostic_genesis.yaml`。
- [ ] 新增 `cfg/dual_memory.yaml`。
- [ ] 新增 `cfg/reality_calibration.yaml`。
- [ ] 新增 `cfg/counterfactual_rollout.yaml`。
- [ ] 新增统一的 episode diagnostic JSON schema。
- [ ] 新增 success / failure memory JSON schema。
- [ ] 新增 real-world graph schema。
- [ ] 新增 imagined rollout memory schema。

### 7.2 核心脚本

- [ ] `scripts/extract_episode_diagnostics.py`
- [ ] `scripts/build_failure_memory.py`
- [ ] `scripts/build_success_memory.py`
- [ ] `scripts/generate_diagnostic_tasks.py`
- [ ] `scripts/extract_roomtour_priors.py`
- [ ] `scripts/build_real_world_graphs.py`
- [ ] `scripts/build_reality_calibrated_split.py`
- [ ] `scripts/run_counterfactual_rollouts.py`
- [ ] `scripts/calibrate_imagination_with_execution.py`
- [ ] `scripts/evaluate_diagnostic_metrics.py`
- [ ] `scripts/reproduce_sage_v2_main.sh`

### 7.3 日志与结果

- [ ] `results/diagnostics/*.json`
- [ ] `results/memory/*.json`
- [ ] `results/diagnostic_splits/*.json`
- [ ] `results/real_world_graphs/*.json`
- [ ] `results/counterfactual_rollouts/*.json`
- [ ] `results/tables/*.csv`
- [ ] `results/figures/*.png`
- [ ] 自动生成 markdown experiment summary。

---

## 8. 本周优先级

- [ ] P0：冻结最小 `Task Diagnostic Vector` 和 failure type taxonomy。
- [ ] P0：实现 episode diagnostic JSON schema，并从现有 logs 中生成 5-10 个示例 report。
- [ ] P0：定义 success memory / failure memory schema，先手工构造 10 条 failure memory。
- [ ] P1：实现 Residual Goal Distance、Trajectory Degradation Point、Frontier Progress Efficiency 三个指标。
- [ ] P1：实现 first version failure-driven task sampler，至少覆盖 frontier ambiguity 与 memory horizon 两类弱点。
- [ ] P1：设计 RoomTour / real-world graph priors 到 sandbox parameters 的映射表，先实现 frequency calibration baseline。
- [ ] P1：定义 counterfactual rollout 输入输出 schema，先用 rule-based utility 模拟 world model 输出。
- [ ] P2：跑一个小规模消融：success-only vs typed dual memory with failure repair。
- [ ] P2：整理 1-2 个开源真实世界数据源，生成 semantic scene graph / room-object graph 示例。

---

## 9. 论文与实验产出

- [ ] 确定论文标题：
  - [ ] SAGE-v2: Reality-Calibrated Diagnostic Sandbox Evolution for Embodied Navigation
  - [ ] DiagSAGE: Diagnostically Controlled Sandbox Evolution for Embodied Navigation
- [ ] 写 Methods skeleton：
  - [ ] Diagnostic Failure-Driven Genesis
  - [ ] Typed Dual Experience Memory
  - [ ] Reality-Calibrated Diagnostic Sandbox
  - [ ] Diagnostic Metrics
  - [ ] Optional: Counterfactual Sandbox Rollouts with World Model
- [ ] 写 Experiment skeleton：
  - [ ] Main result
  - [ ] Contribution-wise ablation
  - [ ] Diagnostic split analysis
  - [ ] Failure memory repair analysis
  - [ ] RoomTour calibration analysis
  - [ ] Real-world grounded sandbox expansion analysis
  - [ ] Counterfactual rollout analysis
  - [ ] Case studies
- [ ] 准备关键表格：
  - [ ] Main benchmark table
  - [ ] Weakness repair table
  - [ ] Memory ablation table
  - [ ] Reality calibration table
  - [ ] Diagnostic metrics table
  - [ ] Optional world model rollout table

---

## 10. 风险与应对

- [ ] 自动失败诊断有噪声：
  - [ ] 先用 rule-based oracle signals 生成硬标签，再用 VLM 补充自然语言解释。
- [ ] diagnostic vector 维度过多导致样本稀疏：
  - [ ] 第一版只主打 occlusion、frontier ambiguity、memory horizon、semantic abstraction。
- [ ] failure memory 过多引入 retrieval noise：
  - [ ] 加入 applicability boundary、recurrence statistics 和 conflict handling。
- [ ] RoomTour calibration 可能被认为贡献弱：
  - [ ] 强调不是单纯 frequency matching，而是 reality-calibrated diagnostic variables。
- [ ] 真实世界数据噪声高且几何不完整：
  - [ ] 第一版只抽取可验证的 semantic scene graph、room-object graph 和 viewpoint transition priors。
- [ ] 任务变难但不够“诊断式”：
  - [ ] 每个 generated task 必须绑定 expected failure type、diagnostic vector 和 oracle repair。
- [ ] world model 想象 rollout 可能不可靠：
  - [ ] 将其作为可选贡献，加入 uncertainty / calibration error，并用真实执行结果在线修正。

---

## 11. 一句话主线

**SAGE-v2 的核心不是增加更多 sandbox 数据，而是让 sandbox 变成一个真实分布校准的诊断式训练场：它能够控制任务难度、定位轨迹退化、解释失败根因，并把成功与失败都转化为空间可行动的经验。**
