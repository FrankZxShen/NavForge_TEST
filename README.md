# NavForge

> **诊断 → 编译 → 自扩展**：让工具增强的 LLM Agent 从导航策略 π 的真实执行里
> 诊断 frontier 选择的失败机制，编译成可被仿真器拒绝的世界干预规格，组成自适应训练课程。

---

## 一句话

现有工作解决「如何造合法场景」（Holodeck / ProcTHOR / Infinigen）或「用标量 regret 变异环境」（UED）。
NavForge 押的是第三个问题：**能否在真实物理执行的 grounded 证据上，让 Agent 诊断出 π 的高层决策失败机制，
并把它编译成可被仿真器验证、能拒绝的世界生成规格。**

生成器、训练器、仿真平台、诊断 LLM **四者皆可替换**；唯一不可替换的是 **grounded verifier 闭环**。

---

## 核心不变式（红线）

1. **失败标签永远来自仿真器执行**，Agent 诊断绝不充当真值标签
2. **`regret_m` 只能由模拟器 + oracle 算**，不许从答对答错反推
3. **不许调闸门参数去凑过关**
4. **闸门数一律由工具从原始产物实算**，不读手写汇总
5. **对 SAGE 的改动必须具名、可见、可撤、带理由**，放 `patches/` 并记录病症与影响面
6. **产物一律回传并进 git**；key 不进任何回传文件

---

## 仓库结构

```
GOALS.md                最终目标 · 要拿出的四个数 · 三机分工 · 红线
logs/idea.md            研究构想 v7（C1–C5、两次转向、决策记录 D1–D10）
EVAL_PROTOCOL.md        评测协议（冻结）
EXCLUSION_RULES.md      排除规则冻结清单
docs/SAGE_BASELINE.md   ★ SAGE 原版怎么做 vs 我们改了什么
patches/                SAGE 补丁集（具名、可撤）
code/tools/stage_a/     98 个工具，57 个带 --selftest
SAGE/                   训练器 + 评测器（上游代码，见下方「与上游的关系」）
cards/                  50 张执行卡，按时间顺序即完整工作史
docs/RECEIPTS_INDEX.md  实验产物清单（内容因体积移出仓库）
envs/                   三个 conda 环境的 pip freeze
eval_split.json         discovery 18 / held-out 18 场景划分
```

---

## 四个要拿出的数

| # | 命题 | 状态 |
|---|---|---|
| ① | Agent 产出的机制能过引用闸门 | ✅ 卡 37：n_pass=2 |
| ② | 按 spec 干预后 π 在被诊断的机制上确实变好 | ❌ 差一轮 |
| ③ | **诊断课程 > 随机课程** | ❌ 差一轮 |
| ④ | 旋钮词表是长出来的，不是人钦定的 | ❌ 未开始 |

**①②③ 拿到 = 最小可发表单元。**

③ 是论文的立论，也是 D/R 双臂存在的唯一理由：没有 R 臂，
SR 涨了说不清是「诊断有用」还是「合成数据本身有用 / 数据变多 / 多训了几步」。

---

## 与上游的关系

`SAGE/` 是上游代码（Genesis / Evolution / Navigation 三部分）。
**我们的贡献不在 SAGE 里，在 `code/tools/stage_a/` 与 `patches/`。**

对 SAGE 的一切改动都必须走 `patches/`，理由见红线 5。
`docs/SAGE_BASELINE.md` 逐条记录了「SAGE 原版怎么做」与「我们改了什么、为什么」。

### SAGE 原生用法（照抄其 README）

```bash
# 评测（单进程即可；--start_ratio/--end_ratio 是 SAGE 官方的切分方式）
python run_goatbench_evaluation.py -cf cfg/eval_goatbench.yaml

# 训练（入口是 verl.trainer.main，不是 main_ppo）
cd Evolution && bash examples/qwen3_vl_2b_nav_v3_grpo_mixed.sh
```

两个 conda 环境：`sagenav`(py3.9, habitat) 跑评测，`sage`(py3.10) 跑训练。

---

## 补丁清单

**两台机器两条独立补丁线,各自编号,不要混用**:

```
patches/mac/     mac 侧（生成端：造场景、渲 CG-DATA、归因）
patches/a100/    A100 侧（训练端 + 评测端）★ 当前实验实际部署
```

同一个号在两边指不同东西（`0006`/`0007`/`0008` 三处冲突），
说「打了 0008」必须带目录名。完整状态表见 **`patches/README.md`**。

`SAGE/` 目录保持上游原样，**不预先应用任何补丁** —— 每台机器按自己那套 `git apply`。

### A100 侧要点（当前部署）

| 补丁 | 作用 | 状态 |
|---|---|---|
| 0002 决策记录器 | 落 `decisions.jsonl` / `episodes.jsonl` | ✅ |
| 0013 帧落盘 | 候选帧存 256×256（改 `sage_recorder.py`） | ✅ |
| 0014 可视化容错 | 调试图缺帧不再崩进程 | ✅ |
| 0016 Memory 延迟一步 | **PI 红线** + 索引修正（`_visible_ids`） | ✅ |
| 0017 物体裁剪容错 | 物体被去噪删除后不再 KeyError | ✅ |
| 0006/0008/0009/0011/0012 | 训练侧（预切分、有效步数、难度筛、在线过滤） | ✅ |
| **0007 贪心解码** | `temperature 1.0 → 0` | ❌ **未应用** |
| 0015 解析只看第一行 | 防复述示例被误判 | ❌ 未应用 |
| 0010 `--split 0` | held-out 放量到 1334 题时需要 | ❌ 未应用 |

### 训练侧改动（`Evolution/verl/`）

| 文件 | 改动 |
|---|---|
| `trainer/config.py` | 新增 `keep_file` 配置项 |
| `trainer/data_loader.py` | 预切分目录：绕开 NavDataset 按 md5 重切 |
| `trainer/ray_trainer.py` | `effective_group_rate` 统计 + `NoGradientLeft` 早停 |
| `utils/nav_dataset.py` | `keep` 参数：只在难度筛保留的样本上训练 |

---

## ⚠ 已知问题（必读）

### 1. 评测跑在 `temperature=1.0`，噪声地板约 2.2pp

补丁 0007 未应用，`call_openai_api` 仍是 `temperature=1.0, top_p=0.95`。

**实测后果**：同一个 π_0、同一批 139 题，两次评测 43.17% → 41.01%，**差 2.2pp**。

⇒ **任何小于 ~2.2pp 的策略间差异都读不出来，一律标 `INCONCLUSIVE`。**

`EVAL_PROTOCOL.md §1` 要求的确定性验收（π_0 连跑两次逐题按位相同）**从未真正生效过**。

### 2. `keep_file` 静态难度筛传不过去

`NavDataset.__getitem__` 每次重抽干扰项，被筛中「有梯度」的组在训练时**约 72% 没有梯度**。
r1b 实际用的就是静态 keep-list，故 π_D / π_R 的有效训练量低于预期。

在线过滤（`algorithm.online_filtering`）是第二道防线，但 SAGE 默认 `false`。

### 3. 训练指标不在 stdout

`trainer.logger` 默认 `["file", "wandb"]`，`FileLogger` 把每步 metrics 写进
`<save_checkpoint_path>/experiment_log.jsonl`。`effective_group_rate` 在那里，**grep 训练日志找不到**。

`save_limit: 3` 只保留最近 3 个 checkpoint —— 盘上只剩某几个 `global_step_*`
**不能**当作「训练只到那一步」的证据，要看 `experiment_log.jsonl` 的最后一行。

### 4. `save_visualization: false` 会让 SAGE 删掉自己要用的文件

`run_goatbench_evaluation.py` 在每个 subtask / episode 结束时 `rm -r` 自己的输出目录。
设 `false` 曾导致：决策帧被删、`image_goal.png` 被删（image 类任务直接崩）。

⇒ **保持 SAGE 默认的 `true`**。代价是磁盘（139 题约 8 GB 可视化图，不进回传包）。

### 5. 并发评测的三个坑

曾用 3 worker 并发，踩到：共享 `output_dir` 互相覆盖、EGL 上下文冲突、多路挤同一个 vLLM 服务。
**已回退到单进程。** SAGE 官方的并行方式是 `--start_ratio/--end_ratio` 切分**独立**跑，不是共享输出目录。

---

## 当前进度（2026-08-20）

**r1b 轮次 · discovery 18 场景 × 139 subtask**

| 策略 | 状态 |
|---|---|
| π_0（Qwen3-VL-2B 基座） | ✅ 已评测 |
| π_D（诊断驱动课程） | 🔄 评测中 |
| π_R（随机课程对照） | ⬜ 待评测 |

### π_0 结果

| 指标 | 值 |
|---|---|
| SR by distance | 41.01% |
| SPL by distance | 29.59% |
| SR by snapshot | 18.71% |

按 goal_type：object 52.38% / description 36.73% / image 35.42%

outcome 分布：`success` 48 ｜ `fail_wrong_place` 59 ｜ `abort_parse` 29 ｜ `fail_timeout` 3

**归因包**：74 条决策（25 subtask / 14 场景），`regret_m` 0.48–10.93 米（中位 3.42）。
最大单 subtask 占比 6.8%，goal_type 分布均衡。

> ⚠ π_0 这份数据跑在「有 0016、但**尚未**有索引修正」的状态下，
> memory 选择部分可能受索引错位影响，`SR by snapshot` 尤其可疑。
> π_D / π_R 跑在修正之后 —— **三方可比性需在拿到全部数据后重新评估**。

---

## 复现

### 环境

```bash
conda env create -f envs/conda-sagenav.yml     # 评测：habitat-sim 0.2.5 headless, py3.9
conda env create -f envs/conda-szxnzero.yml    # 训练：verl + vLLM, py3.10
```

`envs/` 下还有实测跑通的 `pip freeze` 快照（`*-mac.freeze.txt` 为 mac 侧，
`pip-freeze-*.txt` 为 A100 侧），版本对不上时以这些为准。

外部依赖（不在仓库内）见 `SETUP_EXTERNAL.md`：HM3D 场景、Qwen3-VL-2B 权重、
Holodeck 资产（23 GB objathor）。

### 工具自测

```bash
cd code
for t in eval_compare sage_decisions sage_recorder prompt_parity; do
    python -m tools.stage_a.$t --selftest
done
```

### 评测一个策略

```bash
# 1) 起 vLLM（SAGE 假设服务由你自己起）
CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server \
    --model <权重路径> --served-model-name pi0 --port 31512 \
    --limit-mm-per-prompt '{"image": 128}' --max-model-len 32768

# 2) 跑评测（单进程；决策落盘靠两个环境变量）
export NAVFORGE_RECORD_DIR=<产物目录>/records
export NAVFORGE_CODE=<本仓库>/code
export NAVFORGE_VLM_BASE=http://localhost:31512/v1
export NAVFORGE_VLM_MODEL=pi0
cd SAGE && python run_goatbench_evaluation.py -cf <cfg> --split 1
```

### 出归因包

```bash
python -m tools.stage_a.sage_decisions export \
    --records <records 目录> --frames-root <records>/frames \
    --top 200 --per-subtask-cap 5 --out attrib_pack.json
```

`--records` 收的是**目录**（内部按 `decisions*.jsonl` / `episodes*.jsonl` 两个 glob 找），不是单个文件。

---

## 从哪读起

| 你是谁 | 先读 |
|---|---|
| 想理解「为什么这么做」 | `logs/idea.md`（v7） |
| 要跑实验 | `GOALS.md` → `docs/SAGE_BASELINE.md` → 本文「已知问题」 |
| 要改 SAGE | `patches/README.md`（红线 5） |
| 要复核某个数字 | `cards/` + `docs/RECEIPTS_INDEX.md`（产物需另行索取） |
| 换新机器 | `SETUP_EXTERNAL.md` |

---

## 引用的上游工作

- **SAGE** —— 训练器（Evolution，基于 EasyR1/verl）与导航评测器
- **GOAT-Bench** —— 评测基准（HM3D val_unseen）
- **HM3D** —— 真实扫描场景
- **ConceptGraphs** —— 场景图构建（`src/conceptgraph/`）

各自许可证见 `SAGE/LICENSE` 与 `SAGE/Evolution/LICENSE`。
