# Stage A 工作流 v9（Ubuntu 本机 · 可直接调用）

> 2026-07-29 · 分支 `stage-a/v7-frontier-semantic-search`
> **取代**：`REPRODUCE_STAGE_A.md`（已自标过期）、`HANDOFF_2026-07-29.md` §4 六步（D7 后作废）。
> **不取代**：`MIGRATION_UBUNTU_2026-07-29.md` 的方向判断（D7 结论仍然成立），本文是它的**可执行化**。

---

## 0. 为什么要重做一份工作流

前一份流程是在 **mac** 上长出来的，那台机器的约束塑造了每一个决定：

| mac 的约束 | 由此产生的做法 | 在本机是否还成立 |
|---|---|---|
| habitat-sim 走 Rosetta，单核慢 | 小样本、先探针后放量 | ❌ 128 核，全量普查 10 分钟 |
| 手头只有 20 栋、其中 **6 栋**带标注 | 上 L2 渲染检测覆盖另外 14 栋，代价是 **27–39% 误报** | ❌ 本机 **181 栋**带官方标注 |
| 算力要省着用 | EXP-042 用 150 对做"最小代价"验赌注 | ❌ 放满几乎不要钱 |
| 无 GPU | 渲染类判据一律延后 | ❌ 2×H100 |

**结论：过去半程里"因为贵所以先赌一把小的"这个模式，在本机没有存在理由了。** 本工作流的第一条设计原则就是把它删掉。

---

## 1. 三条设计原则

1. **不做小代价赌注 —— 直接跑满。**
   小样本得到的是噪声区间里的点估计，然后还得重跑一遍（a2 的 0.585 就是 7 栋留出的产物）。本机全量普查 181 栋 ≈ 10 分钟（32 分片），没有任何理由先跑 20 栋。
   *例外只有一种*：当"跑满"的代价是**下载/搭建**而不是**计算**时（如 objathor 资产），先确认接口再决定要不要下全量。

2. **每一步都是幂等 + 可断点续跑 + 带闸门的。**
   `--skip-existing` 让重启只补没跑完的分片；每个 W 阶段末尾是一个**会拦下脏数据的闸门**，不是一句 log。EXP-041 的三处缺陷全部"不报错、只污染统计"——闸门是唯一能早期抓住这类问题的东西。

3. **不新增自建生成（D7 已结案）。**
   `world_dsl.py` 降为参考实现。W3 复现 Holodeck，**在别人已经解决的部分上不重造**。

---

## 2. 阶段表（命令可直接抄）

```bash
source /mnt/data/joey_tr/zhixuan/NavForge_TEST/env.ubuntu.sh
cd $REPO
```

| 阶段 | 命令 | 耗时 | 闸门 |
|---|---|---|---|
| **W0** 环境与不变量自检 | `bash code/tools/stage_a/workflow.sh w0` | ~3 min | numpy=1.23.x / 24 项执行体自测 / 20 项 DSL 自测 / ≥100 栋带标注 |
| **W1** 全量普查 + 缺陷①记账 | `bash code/tools/stage_a/workflow.sh w1` | ~25 min（两臂各 181 栋） | 卡停 p99 ≤ 10、每决策净推进 ≥ 0.30 m、找到率 ≥ 70% |
| **W2** 观察 vs 干预（放满） | `bash code/tools/stage_a/workflow.sh w2` | ~40 min | 换标签零分布落在 0.50±0.02 |
| **W3** Holodeck 复现 | 见 §5 | 见 §5 | MIGRATION §4 四条验收 |

**W0 → W1 → W2 顺序强制**：W1 的闸门不过，W2 的输入就是脏的。

---

## 3. W1 做的事，以及它为什么和原计划不一样

`MIGRATION §3.5` 要求：EXP-041 缺陷① 是正确性 bug，此前**全部** HM3D 结果（33,984 次决策、第三轮 AUC 0.585）都是带着它跑出来的，放量前必须重跑普查，并与 `census_semantic_regret_20b_l2.json` 对比。

**本工作流改了对比方式，因为原方式在本机做不成、而且本来就不干净：**

- 那份 mac 产物（`out_stage_a/`，124 MB）**不在本机**，仓库里也没有（已 gitignore）。
- 就算拿到，它是 **L2 检测**语义（20 栋、27–39% 误报），与本机能跑的 **L1 官方标注**（181 栋、零误报）不是同一批数据 —— 两者相减，混进去的是"语义来源不同"和"场景数不同"，**不是缺陷①**。

**改成同场景、同 seed、同 episode 生成，只换执行体版本的 A/B**：

```
W1a  当前 HEAD 的 FrontierBody          ┐ 181 栋 × 30 episode，seed=0
W1b  git show 5962aa2 的 FrontierBody   ┘ 除执行体外逐行相同的代码树
W1d  两批对比 → 缺陷① 到底挪动了多少
```

这才是"缺陷①的效应"的干净估计，而且**全程可复算**（修复前那一版从 git 取，不靠任何本地残留）。

### 3.1 W1 已跑完的结果（2026-07-29，EXP-043）

两臂 episode 集合**逐条相同**（scene/category/start 三元组，10,097 条）已核验。

| | 修复前 (5962aa2) | 修复后 (HEAD) |
|---|---|---|
| 决策数 | 499,242 | **379,071（−24%）** |
| 找到率 | 74.6% | **82.8%（+8.2 pt）** |
| 卡停 p99 / max | 128 / 132 | **2 / 62** |
| SPL 中位 | 0.259 | 0.285 |
| **决策级 regret 中位** | 0.77 m | **0.78 m** |
| **决策级 regret 有损占比** | 59.1% | **59.5%** |

**两句话判读**：缺陷①对 **episode 级**结果影响很大（多出 12 万次门框打转的伪决策）；但**决策级 regret 的边际分布几乎没动** —— 一~三轮用的因变量本身没有被系统性扭曲。
**但不能据此说"0.585 仍然成立"**：那 24% 的伪决策会影响"特征↔regret"的**条件**关系（边际不动 ≠ 条件不动），且 0.585 是 20 栋 L2 的产物，与本次 181 栋 L1 不是同一批数据。**要判它，得在干净普查上重跑签名分析** —— 输入已备好，见 §6。

**新基线**：10,097 episodes / 338 层 / 181 栋 / **379,071 次决策**（此前 33,984 次 / 20 栋，**11 倍**）。
产物：`out_stage_a/stage_a/census_semantic_regret_fixed041_merged.json`。

---

### 3.2 W2 已跑完的结果（2026-07-29，EXP-044）

150 对 → **600 对**，口径与 EXP-042 完全一致。

| | pilot (n=150) | **放满 (n=600)** |
|---|---|---|
| S1 / S2 干预式 AUC | 0.540 / 0.548 | **0.540 / 0.544** |
| S1 / S2 观察式（同批数据） | 0.710 / 0.773 | **0.706 / 0.758** |
| 换标签零分布 | 0.499 ± 0.012 | **0.500 ± 0.005** |

**点估计基本没动，只有区间收窄一倍多。** EXP-042 §26.3 自己写下的预判（"加数据只收窄区间、
不移动点估计"）被加数据实验证实 → **v8 核心赌注的证伪现在是 4 倍样本下的结论**，D7 转向的依据更硬。

⚠ ①c 安慰剂层放满后仍不干净（0.550/0.535 而非 ≈0.5）。**这是设计问题不是样本问题**——
`focus_in_play` 是治疗后变量，加数据不会解决。别把它读作泄漏。

---

## 4. 为把它变成"可直接调用"而修掉的四处障碍（记账）

前三处都不是设计问题，是**mac 数据布局的痕迹**，在官方 HM3D 目录上一跑就炸——**此前从未在真实 HM3D 目录结构上跑过**。

| # | 症状 | 根因 | 修法 |
|---|---|---|---|
| ① | 每个场景 `RuntimeError: no semantic.txt` | `semantic_task._load_floors` 用 `os.path.join(HM3D_ROOT, name)` 拼语义目录，**少了 `train/`、`val/` 这一段**。mac 的 `datasets/` 是平铺的，所以从没暴露 | `hm3d_scenes.resolve_scene_dir(name)`，目录由 `list_scenes` 扫描时记下，不再靠拼 |
| ② | L1 下 3/4 场景在 extract 阶段抛错 | HM3D-Semantics v0.2 只标了 181/900 栋，没有筛选层 | `list_scenes(annotated_only=True)`；L1 自动启用 |
| ③ | 只能取一个 split，够不到 181 栋 | `HM3D_SPLIT` 只认单值 | 支持逗号分隔 `train,val`（train 145 + val 36 = 181） |
| ④ | `ModuleNotFoundError: trimesh` | `sagenav` 缺 `semantic_scene` 解析 `semantic.glb` 的依赖 | 装 `trimesh==3.23.5` |

另外补的三样（都不改科学口径）：
- `--shard/--n-shards/--skip-existing`：按场景取模分片 + 断点续跑。
- 产物里写 **meta**（语义来源/策略/seed/分片/数据根），日后不必回头猜这批数怎么来的。
- 单场景语义提取失败不再带走整片，只跳过并记录。

依赖侧：`sagenav` 缺 `trimesh`（`semantic_scene` 解析 `semantic.glb` 要用）。已装 `trimesh==3.23.5`，**装后已复验 numpy 仍为 1.23.5** —— 这条复验是强制动作，不是礼貌。

### 4.1 ⚠ 闸门阈值别从合成世界搬到真实建筑（我踩过，写死在这）

`census_merge` 第一版拿**决策数 p99 ≤ 60** 当"打转指纹"，因为 `selftest_dsl` 在合成 DSL 世界里实测 ≤36。**真实 HM3D 上当场误报**：p99=123、max=131，而修复前那条病态 episode 恰好也是 131。

查清后判定不是打转：高决策组**卡停中位 0、最大 1**，**每决策净推进 0.85 m ≈ 低决策组的 0.84 m**（打转时该 →0）；它们只是大房子里诚实的长搜索。
→ 闸门改用与房子大小**无关**的两个量：`n_stuck_events` 与 `path_len / n_decisions`。这与 Phase 1 "户型 dict 上量到门宽 42 cm ≠ 生成场景实际" 是同一类教训。

---

## 5. W3：Holodeck 复现路线（本文最重要的一节）

### 5.1 已确认的事实（本机实地查的，非照抄文档）

- 仓库可达、可克隆：`https://github.com/allenai/Holodeck.git` → `/mnt/data/joey_tr/zhixuan/repro/Holodeck`。
- 包名是 `ai2holodeck`，入口 `ai2holodeck/main.py`。
- 环境是**独立的** `conda create -n holodeck python=3.10` + `torch==1.13.1` —— 与 `sagenav` 的 numpy 1.23.5 **互不干扰**，不会重演"装包顶掉 numpy"那个坑。
- 求解器可以不用 gurobi：`--use_milp False` 走 DFS（README 明说 DFS 布局更好）。
- **产物是 ProcTHOR 式 house JSON**：`rooms` / `walls` / `doors` / `windows` / `objects` / `proceduralParameters`。

### 5.2 由此得到的提速点（W3 的核心判断）

> **`FrontierBody` 只需要两样东西：可通行栅格 + 带类别标签的物体位置。这两样都在 house JSON 里，取它们不需要 Unity、不需要 AI2-THOR、不需要 GPU。**

所以 W3 分两级，**先做不需要渲染的那一级**：

| 级别 | 要什么 | 能拿到什么 | 何时才需要 |
|---|---|---|---|
| **W3-a 布局级**（先做） | 只要 house JSON | 房间多边形 → 栅格；`objects` → 带标签物体位置 → 直接喂现有执行体与统计层 | 现在 |
| W3-b 渲染级（后做） | AI2-THOR + objathor 3D 资产 + headless X | 渲染图，供 SceneSmith 式 critic 看图打分 | 真的需要视觉证据时 |

对应地，资产也分级：`download_annotations` + `download_features`（物体检索用，轻）**是 W3-a 的必需**；`download_assets`（3D 模型，重）**只有 W3-b 需要**。→ 先下前两个。

### 5.3 验收标准（沿用 MIGRATION §4，逐条给出怎么测）

| # | 标准 | 怎么测（W3-a 级别） |
|---|---|---|
| 1 | 按一段文本生成可导航室内场景 | `main.py --query "..." --generate_image False --use_milp False` 产出 house JSON |
| 2 | 导出可通行栅格 + 带类别标签物体位置 | 新写 `holodeck_export.py`：JSON → `GridPathfinder`（签名已定）+ 物体表；**用 `selftest_dsl` 的同一批检查验它**（栅格与 pathfinder 逐格一致、单连通、目标存在可见方位） |
| 3 | 同文本 + 不同 seed → 多个场景 | 跑 N 次，比较 house JSON 的房间数/门位/物体集合，确认确有变化 |
| 4 | **受控改动**（改一处约束，其余尽量不变） | 最关键、最可能不成立的一条。Holodeck 的约束在 `object_selector` / `floor_objects` 层；须实测"改一条约束后其余布局的逐格差异"有多大。**EXP-042 的全部统计功效都来自配对设计，这条不成立则干预实验做不了** |

### 5.4 怎么绕开 LLM 阻塞点、今天就能开工（推荐路径）

仓库里**只有** `empty_house.json` 这个空模板，没有样例场景 → 想验"JSON → 栅格 + 带标签物体"
就得先跑生成，而生成要 LLM key。**但这条依赖是可以绕开的**：

> **Holodeck 的 house JSON 用的就是 ProcTHOR 的 schema**（它的 `requirements.txt` 里直接依赖
> `prior` 和 `procthor`）。ProcTHOR-10k 的房子**只是 JSON、不含 3D 资产**，体积轻、可直接下。

→ 于是 **W3-a 的第 2 条验收（导出栅格 + 带标签物体）可以先在 ProcTHOR-10k 的真实房子上做完并验收**，
把 `holodeck_export.py` 写好、用 `selftest_dsl` 的同一批检查验穿，**完全不碰 LLM 和 objathor 资产**。
等 key 到位后，Holodeck 生成的场景走的是同一个 schema，导出器直接复用。

**顺带的好处**：ProcTHOR-10k 本身就能提供"同一 schema 下的多样房子"，第 3 条验收（多场景）也一并有了着落。
唯一必须等 Holodeck 本体的是**第 4 条：受控改动** —— 那是 Holodeck 约束层特有的能力，也是最关键的一条。

### 5.5 尚未就位的两样东西（诚实记账，不要当已解决）

1. **LLM 后端**。Holodeck 原版用 `gpt-4o` + `openai==0.27.6` + `langchain==0.0.171`（都是老版本，接口是 legacy `openai.ChatCompletion`）。本机 `.env` 不在（mac 上那份 DashScope key 没带过来）。
   → 需要：一个可用 key，或把调用层换到别的后端。**这是 W3 的第一个真实阻塞点。**
2. **objathor 标注/特征包**的实际体积与下载耗时未实测。

---

## 6. 下一步：在干净普查上重跑签名分析（W1 之后的直接后继）

W1 把干净的输入准备好了，但**还没有**回答"AUC 0.585 是否仍然成立"。要回答它，需要在
`census_semantic_regret_fixed041_merged.json` 上重跑第三轮那套流程：

```
证据包（calib 建筑）→ Agent 诊断出机制 → 编成可执行谓词 → held-out 建筑上检验
   evidence_pack.build_trajectory_pack   agent_criteria.py    verify_predictions
   （驱动入口 run_stage_a.py --stage a3-evidence / a3）
```

**但注意两件事**，别直接开跑：

1. **`run_stage_a.py` 的 a3 通路是按 mac 那套 20 栋 L2 数据写的**，`_load_floors` 的三处
   修复只落在 `semantic_task` 上；a3 通路要不要同样接 `annotated_only` / 分片，需先核对。
2. **D8 未决**：π 看不见语义（`_choose` 只用路径距离），任何语义机制对它只能是几何代理
   （EXP-042 §26.5）。**在 D8 拍板前重跑签名分析，最好的结果也只是把一个原理上不可能
   是因果的东西估得更准。** 这是本项目现在最值得先解决的问题，不是数据量。

→ 所以 §6 的 D8 不是"顺带一提"，它**卡在 W1 与"再来一轮诊断"之间**。

---

## 7. 待 PI 拍板（不自主推进）

| 编号 | 问题 | 为什么卡在这 |
|---|---|---|
| **D8** | π 看不见语义（`_choose` 只用路径距离）→ 任何"语义机制"对它只能是几何代理。要不要换一个会用语义的 π？ | 这决定 W1 普查的**用途**：如果 π 永远看不见语义，那么从普查里长出的语义旋钮在原理上就不可能是因果的（EXP-042 §26.5） |
| — | 干预式实验的验收门限 | 0.65 是给**观察式** AUC 标定的；干预式该用配对 `dz` 还是最小可检效应量，没有定 |
| — | 旋钮代码的形态 | Agent 生成 Holodeck 约束片段（闭合词表、安全）vs 生成可执行场景变换函数（表达力强、要沙箱） |

**红线未变**：放量生成 + 训 π 须 PI 明确拍板。W0–W2 是**测量**，W3-a 是**复现基础设施**，均在授权范围内；W3-b 起的渲染放量、以及任何训练，停下请示。

---

## 8. 本机路径与环境

```bash
source $REPO/env.ubuntu.sh      # 不要用 env.sh，那是另一台机器的路径
```

| 项 | 值 |
|---|---|
| 仓库 | `/mnt/data/joey_tr/zhixuan/NavForge_TEST` |
| HM3D | `/mnt/data/joey_tr/zhixuan/data/scene_datasets/hm3d`（900 栋，181 栋带标注） |
| 产物 | `$REPO/out_stage_a/stage_a/`（已 gitignore，可复算） |
| Holodeck | `/mnt/data/joey_tr/zhixuan/repro/Holodeck` |
| conda env | `sagenav`（Stage A，py3.9 + habitat-sim 0.2.5 + numpy **1.23.5**）；Holodeck 另建 py3.10 env |
| 机器 | 128 core / 1 TB RAM / 2×H100 / 42 TB 可用 |

---
*关联：`MIGRATION_UBUNTU_2026-07-29.md`（D7 方向）、`logs/research_log_2026-W31.md` §25–§27、`logs/idea.md` v7。*
