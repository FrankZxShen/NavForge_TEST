# r1b · discovery 评测工作流（A100 执行）

> **给 A100 上干活的 Agent。** 路径一律用你机器上的真实路径，本文只给**做什么、
> 为什么、怎么验、什么时候停**。命令形状里出现的**环境变量名、配置项名、CLI 参数名
> 是事实，不许改**；路径是占位，必须换成你的。
>
> 配套：`cards/A100_RUN_CARD_49_2026-08-18.md`（同一件事的详版）

---

## 一、本轮要干什么

在 **discovery 的 18 个场景**上，跑 **π_0 / π_D / π_R 三个策略各 139 题**，共 417 题。
预计 3–4 小时。

**产出两样**：
1. `attrib_pack.json` —— 从 π_0 的失败里提取的决策级归因包，**本轮核心**，
   决定下一轮造什么场景。
2. 全链路验证 —— 评测 → 决策落盘 → 出数 → 归因 → 打包，六段各走通一遍。

**明确不干**：
- ❌ **held-out 一题不跑。** 它是第 2 轮出「诊断课程 > 随机课程」那个数的干净场地，
  这轮碰了就永久污染。而且 n=139 时最小可检测效应 13.4 pt，π_D 只训了 6.06/100 有效步，
  跑了也读不出。
- ❌ 不出论文主表。状态写 **`DEFERRED`**（没测），**不是 `INCONCLUSIVE`**（测了没结论）。
- ❌ 不做多 seed（r1b 已定为单 seed=47 先导实验）。
- ❌ 本文没写的事一律不做。

---

## 二、三条会毁数据的红线（其余的错都可挽回，这三条不行）

| # | 事 | 后果 |
|---|---|---|
| **1** | **三跑的 `exp_name` 必须互不相同** | `output_dir = output_parent_dir/exp_name`。同名 ⇒ 并发的两跑**互相覆盖且不报错**，数据静默损坏 |
| **2** | **GPU1/2/3 必须全部留给评测 worker** | 详见第五阶段。占了就是自己拖慢自己 |
| **3** | **不许改任何判据/阈值去凑过关** | 闸门不过就是不过，如实报。这个项目已因此作废过四轮训练 |

**另外**：遇到卡住 → **停下来回报**，不要自己想办法绕过去。
不许手改 `SAGE/` 里的文件（所有改动必须是 `patches/` 里具名的补丁）。
不许自己发明命令行参数（见第四阶段）。

---

## 三、阶段 0 · 确认起点

补丁 0002/0004/0005/0006/0007/0008 **应该已经在你的 checkout 里了**（从 0013 的
diff 里能看到它们的痕迹）。**不要重打**，先确认状态：

1. 确认确定性采样已生效：`src/eval_utils_gpt_goatbench.py` 里的
   `NAVFORGE_EVAL_TEMPERATURE` 默认应为 `0.0`、`NAVFORGE_EVAL_TOP_P` 为 `1.0`。
2. 确认 `save_step_frames` 这个配置项在 `run_goatbench_evaluation.py` 与
   `cfg/eval_goatbench.yaml` 里都存在。
3. 确认 `src/const.py` 的端点/模型名读环境变量
   （`NAVFORGE_VLM_BASE` / `NAVFORGE_VLM_MODEL`）。

⛔ **`NAVFORGE_EVAL_TEMPERATURE` 和 `NAVFORGE_EVAL_TOP_P` 这两个环境变量，
计分跑绝对不许设。** 它们只为复现旧数存在。

**0013 不再阻塞。** 已确认它落盘 256×256（不是 1280×1280），不构成性能问题，
与 0006 也不冲突。它的补丁化拆分跑完再补办。

---

## 四、阶段 1 · 停掉 held-out，清干净

1. 杀掉所有还在跑的 `run_goatbench_evaluation` 进程。
2. **`nvidia-smi` 必须看到显存真的释放了。** 没释放就按 PID 逐个 kill ——
   只杀 python **杀不到 habitat/Unity 本体**，会留孤儿进程占着显存（卡 45 的教训）。
3. 已经跑到 86% 的那份 held-out π_0 产物：**原样归档，不要删**，
   目录里放个说明写明「temperature=1.0 产物，新协议下不可用，仅存档」。

> 为什么它不可用：确定性补丁把采样从 `temperature=1.0` 改成了 `0`，
> 绝对值会变。评测协议要求三个策略逐字同条件，旧数不能和新数混用。

---

## 五、阶段 2 · 搭 discovery 场景目录

### 先看清楚这个脚本有哪些参数

`run_goatbench_evaluation.py` 的**全部参数只有四个**：
`-cf/--cfg_file`、`--start_ratio`、`--end_ratio`、`--split`。

**没有 `--scene_filter`、没有 `--ckpt`、没有 `--out`。** 你若在别处看到它们，那是错的。

### 为什么不能用 ratio 挑场景

脚本是 `os.listdir(test_data_dir)` 之后 **`random.shuffle`**，再用 ratio 切片。
**打乱后的切片和 discovery/held-out 的 md5 划分对不上。**

### 正确做法

建一个**只含 18 个 discovery 场景 json 的目录**（符号链接即可），
让 `test_data_dir` 指过去。**不改任何代码。**

- 场景名单读 `eval_split.json` 的 `discovery` 数组，形如 `00800-TEEsavR23oF`；
  源文件在 `data/goat_bench/val_unseen/content/` 下，用**破折号后半段**匹配。
- **一个场景名匹配到 0 个或 ≥2 个文件 ⇒ 停，回报，不许猜。**

✅ **验收**：新目录里正好 **18** 个文件。不是 18 就停。

---

## 六、阶段 3 · 准备三份 cfg

从 `cfg/eval_goatbench.yaml` 复制一份基底，改这四项：

| 配置项 | 值 |
|---|---|
| `test_data_dir` | 阶段 2 建的那个 18 场景目录 |
| `scene_data_path` | 你的 HM3D 路径（原值是占位符 `YOUR_HM3D_PATH`） |
| `save_visualization` | `false` |
| `save_step_frames` | **`true`** ← 归因要决策帧，必须留 |

然后**为三个策略各复制一份**，每份把 `exp_name` 改成互不相同的值
（例如 `r1b_pi0_discovery` / `r1b_piD_discovery` / `r1b_piR_discovery`）。

✅ **验收**：三份 cfg 的 `exp_name` 互不相同（红线 1）；
`test_data_dir` 里没有残留的 `val_unseen/content`。

---

## 七、阶段 4 · 起两个 vLLM，共驻一张卡

**关键事实：之前 GPU0 上那 36.8 GiB 是 vLLM 的预占，不是模型的需要。**
Qwen3-VL-2B 约 4 GB。（你们自己的文档已踩过：训练侧把
`gpu_memory_utilization` 调成了 0.3。）

**而且 VLM 不是瓶颈** —— 每步开销的大头是 ConceptGraph 感知
（YOLO-World + SAM + CLIP，**每步 3 个视角各跑一遍**）加 habitat 渲染。
**为一个非瓶颈让出一整张 A100 是净亏。**

⇒ **π_D 和 π_R 两个服务都塞进 GPU0**，各设 `gpu-memory-utilization` 约 **0.25**，
监听**两个不同端口**。**GPU1/2/3 全部留空给评测 worker**（红线 2）。

> `vllm serve` 的参数随版本变，以你机器上 `--help` 为准。**改了哪个参数记进回执。**

✅ **验收三条**：
1. 两个端点的 `/v1/models` 都有响应。
2. `nvidia-smi`：GPU0 上两个进程合计**远小于** 36.8 GiB；**GPU1/2/3 是空的**。
3. **多图探针必须过** —— GOAT 的 prompt 一次带多张图（egocentric + frontier +
   memory snapshot）。某些 vLLM 版本默认 `--limit-mm-per-prompt image=1`，
   **会直接把请求截断或报错**。发一个带 4 张图的请求试，报错就调大该参数重起。

---

## 八、阶段 5 · 先跑 1 个场景（★ 不许跳过）

**别直接开三跑。** 三件事必须先知道：单场景多久、落盘多大、记录器有没有在写。

用 `--start_ratio 0.0 --end_ratio 0.056`（≈1/18，即 1 个场景）跑一次，计时。
跑之前设好这几个环境变量：

```
NAVFORGE_RECORD_DIR   记录落盘目录（本次用独立的 smoke 目录）
NAVFORGE_RECORD_TAG   本次标签
NAVFORGE_VLM_BASE     指向其中一个端点
NAVFORGE_VLM_MODEL    对应的 served-model-name
```

✅ **验收**：
- `decisions.jsonl` 与 `episodes.jsonl` 都存在**且非空**；
- 抽一条 `decisions.jsonl` 看字段齐不齐；
- 记下落盘体积。

⛔ **把单场景耗时 × 18。超过 6 小时就停下回报** —— 说明还有没查清的性能问题，
别硬跑。低于 6 小时直接进下一阶段。

---

## 九、阶段 6 · 三跑

### π_D 与 π_R 并发

并发不只是省时间：**两臂共享同一时刻的机器状态**（显存压力、温度、调度），
这对配对比较是方法上的加分。

两个跑各自要有**独立的** `NAVFORGE_RECORD_DIR`、`NAVFORGE_RECORD_TAG`、
`NAVFORGE_VLM_BASE`（指各自端口）、`NAVFORGE_VLM_MODEL`、以及**独立的 cfg**（exp_name 不同）。
参数用 `--start_ratio 0.0 --end_ratio 1.0 --split 1`。

**每跑开始前记下三样并存进该跑的目录**：VLM 端点、模型名、**权重文件的 sha256**。
事后无法证明跑的是哪个 π，这跑就白跑了。

### π_0 单独跑

两跑结束后，停掉 D/R 的服务，起 π_0 的服务（同样约 0.25 util），再跑一次。

> **π_0 为什么不能省**：D 和 R 都是训练后的策略。没有 π_0，你只知道谁相对好，
> **不知道两个是不是都比没训练还差** —— 第 1 轮实测正是如此
> （π_0 38.13% > π_D 33.81% > π_R 33.09%）。

✅ **验收**：三跑的 `subtask_id` 集合**完全相等**，且各为 **139**。不等就停。

---

## 十、阶段 7 · 出数

1. **闸门数一律实算，不许手写。** 对三跑各自的 `decisions.jsonl` 跑
   `tools.stage_a.sage_decisions stats`，产出 `decision_facts.json`。

2. **per-subtask 明细必须齐全**，每行七个字段：
   `subtask_id, scene_id, goal_type, success_by_distance, spl_by_distance, n_steps, outcome`。
   缺字段就停，补落盘再跑。

3. **D vs R 配对比较**：用 `tools.stage_a.eval_compare compare`，
   注意 `--group` 要传 `discovery`（它默认是 heldout）。
   报 McNemar 的 b/c、配对 bootstrap CI。
   **结果会是 UNDERPOWERED，如实标注**，不许用「方向性优于」这类措辞绕过去。

> **越界索引的计分口径固定为「判错」，不许丢弃该 subtask。**
> 裸模型会输出 `memory image 4` 这种越界选择，丢弃会系统性高估 π_0。

---

## 十一、阶段 8 · 归因包（本轮核心产出）

**归因源是 π_0 的失败**，不是 D 或 R 的。

用 `tools.stage_a.sage_decisions export`，吃 π_0 的 `decisions.jsonl` 和它的帧目录，
按 `regret_m` 降序取前 200 条，每个 subtask 上限 5 条，导出 `attrib_pack.json`。

✅ **验收**：记录数 > 0，且带 `regret_m`。

⛔ **若为空**：那不是工具坏了，是 **π_0 在 discovery 上没产出可归因的失败**。
**如实报，不许降 `regret_m` 阈值把不相干的决策塞进来。**

> `regret_m` 由记录器调 habitat pathfinder 算出，**不是从答对答错反推的**。
> 真正的归因在 **mac 侧**由 `decision_attribution` 做，A100 只负责导出。

---

## 十二、阶段 9 · 打包回传

打成一个 tar.gz 并出 sha256。**包里必须有这八项，缺一项就是没做完**：

| # | 内容 |
|---|---|
| 1 | 三跑的 per-subtask 原始 JSONL（`episodes.jsonl`） |
| 2 | 三跑的决策级 JSONL（`decisions.jsonl`） |
| 3 | 三跑的 `decision_facts.json`（实算，非手写） |
| 4 | 三跑的 VLM 端点 + 模型名 + 权重 sha256 |
| 5 | `attrib_pack.json` |
| 6 | D vs R 配对比较结果 |
| 7 | `0013_actual.diff`（原始 diff，当回执） |
| 8 | 全部日志 |

> **只回传汇总 md 的轮次无法复算，等于没做。**
> 第 1 轮的复核之所以做得出来，全靠卡 47 留了原始 JSONL。

---

## 十三、跑不动时怎么办

| 症状 | 原因 | 处置 |
|---|---|---|
| 请求 `gpt-4o` / 模型不存在 | 走了 `call_openai_api_gpt4o()`（模型名硬写死） | 确认调用链走的是读 `MODEL_NAME` 的 `call_openai_api()` |
| 显存没释放 | 只杀 python 杀不到 habitat 本体 | `nvidia-smi` 查 PID 逐个 kill |
| 多图请求报错/被截断 | vLLM `--limit-mm-per-prompt` 默认过小 | 调大重起，记进回执 |
| subtask 凭空消失 | 解析失败 → 主循环 `break`，既不算成功也不算失败 | 确认决策记录器的 abort 钩子在记 |
| 两跑结果互相覆盖 | `exp_name` 相同（红线 1） | 停，改 cfg，两跑重来 |
| 单场景耗时 ×18 > 6 h | 未查清的性能问题 | **停，回报**，不要硬跑 |
| 归因包为空 | π_0 没产出可归因失败 | **如实报，不许降阈值** |

---

## 十四、跑完之后（不在本轮范围，先记着）

下一轮买 held-out 放量（n=1334）的前置条件，**三条全部成立才买**：

1. 开训前难度筛落地，每臂 `n_kept ≥ 300`
2. **有效步数 ≥ 100**（现在 6.06 —— 最关键的一条）
3. 评测确定性验收通过（π_0 连跑两次，逐题 outcome 向量按位相同）

**π_D 现在只拿到目标训练量的 6%。在这之前，评测跑得再快也测不出东西。**
