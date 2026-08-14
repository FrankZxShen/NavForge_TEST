# SAGE 现有 Progress

> 更新时间：2026-02-26 
> 作者：Frank Shen; GPT-5.2; Gemini 3.1 Pro
---

## 1. 项目目标（论文主线）

SAGE_Pro 目标是构建**可持续探索的室内视觉导航智能体**：在探索中构建语义记忆（objects / snapshots / frontiers），并把“可回答问题的记忆快照（snapshot）”与“待探索前沿（frontier）”统一交给 VLM 决策；整体闭环由Genesis（经验生成）+ Evolution（策略优化）+ Navigation（在线评测）构成。

---

## 2. 当前代码实现进展

### 2.1 Genesis：数据与经验合成

**入口脚本** 

* `process_HM3D_data.py`
* `batch_process_interiorgs.py`
* `process_InteriorGS_data.py`
* `pipeline_trajectory_and_render.py`

**已实现能力** 

* HM3D 与 InteriorGS 两条数据流。
* A* 轨迹采样、3DGS 多视角渲染（front/left/right）、路径质量过滤。
* 基于检测结果 + 场景关系文本的任务生成（EQA / ObjectGoal）。
* 逐点经验生成（`IF ... AND observing ... THEN prioritize this path` 模式）并写入 **ChromaDB**。
* 自动剔除低质量路径（末点无目标、door/power outlet 等规则）。

**里程碑判断**：Genesis 侧“可生成可检索经验库”的链路已完成。

---

### 2.2 Evolution：策略训练（训练框架已集成，可执行）

**目录 / 脚本入口** 

* `Evolution/`（基于 `verl`）
* `Evolution/examples/qwen3_vl_2b_nav_v3_grpo_mixed.sh`

**已实现能力** 

* 支持 GRPO 等 RL 范式。
* 支持混合训练数据配置（示例：HM3D + InteriorGS = 0.5/0.5）。
* 支持从 Qwen 系列 VL 模型进行导航策略优化。

**里程碑判断**：已具备“经验数据 → 策略优化”的可执行路径。

---

### 2.3 Navigation：在线探索与评测

**入口脚本** 

* `run_aeqa_evaluation.py`
* `run_goatbench_evaluation.py`
* `run_aeqa_llm_match_evaluation.py`

**核心模块映射** 

* 场景图与记忆：`src/scene_aeqa.py`, `src/scene_goatbench.py`
* TSDF/前沿规划：`src/tsdf_planner.py`
* VLM 决策：`src/query_vlm_aeqa.py`, `src/query_vlm_goatbench.py`
* 结果统计：`src/logger_aeqa.py`, `src/logger_goatbench.py`

**在线能力** 

* TSDF 占据地图 + frontier 探索融合。
* 持续更新对象图并聚类为 snapshots（记忆单元）。
* VLM 每步可在 snapshot（回答/利用）与 frontier（继续探索）之间决策。
* A-EQA / GOAT-Bench 的 SR、SPL 等指标输出与聚合。

**里程碑判断**：论文中的“记忆-探索联合决策”机制已有代码承载。

---

## 3. 论文机制 ↔ 代码落点

* **语义记忆构建**：`Scene.update_scene_graph()` + `update_snapshots()` 
* **前沿探索**：`TSDFPlanner.update_frontier_map()` 
* **目标点决策与执行**：`query_vlm_*()` + `TSDFPlanner.set_next_navigation_point()` + `agent_step()` 
* **经验检索增强（ChromaDB）**：`eval_utils_gpt_aeqa.py` 中 `retrieve_experience_from_chroma()` 
* **评测指标聚合**：`logger_aeqa.py` / `logger_goatbench.py` 的 `aggregate_results()` 

> 结论：从 README 可直接验证“Genesis 数据→经验库→Evolution 训练→Navigation 在线评测”的三段式工程拆解已完成主干。

---

## 4. 可复现实验入口

### 4.1 数据生成 

```bash
python process_HM3D_data.py
python batch_process_interiorgs.py
python process_InteriorGS_data.py
```

### 4.2 训练 

```bash
cd Evolution
bash examples/qwen3_vl_2b_nav_v3_grpo_mixed.sh
```

### 4.3 评测 

```bash
python run_aeqa_evaluation.py -cf cfg/eval_aeqa.yaml
python run_goatbench_evaluation.py -cf cfg/eval_goatbench.yaml
python run_aeqa_llm_match_evaluation.py --exp_dir results/<your_exp_dir>
```

---

## 5. 论文结果


### 5.1 A-EQA / GOAT-Bench（汇总对比，论文表 1）

* **SAGE (Qwen3-2B)**：A-EQA **SR=53.2, SPL=37.1**；GOAT-Bench **SR=56.7, SPL=38.9**（开源结果中最优之一）。
* **SAGE (Qwen3-4B)**：A-EQA **SR=60.2, SPL=47.2**；GOAT-Bench **SR=64.8, SPL=44.9**。
* 对比示例：3D-Mem(Qwen3-2B) 在 A-EQA SR=44.3, SPL=19.4；GOAT-Bench SR=46.4, SPL=20.3。


### 5.2 GOAT-Bench 按任务类别对比（论文表 9）

* **SAGE (Qwen3-VL-2B)**：Overall **SR=56.7, SPL=38.9**；在 Object Category、Language、Image 三类任务上均显著高于若干 RL baseline。
* **SAGE (Qwen3-VL-4B)**：Overall **SR=64.8, SPL=44.9**，且在 Image 类别 SPL 达到 **58.1**。

---






