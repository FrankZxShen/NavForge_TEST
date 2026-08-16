# SAGE 补丁集

> `GOALS.md` 红线第 7 条原文是「**不改 SAGE 源码**」。
> 该红线的目的是**防止我们悄悄改动训练器导致结果不可复现、不可与 SAGE 原版对比**。
> 因此这里的规矩不是"不许改"，而是：**改动必须具名、可见、可撤、带理由，并经 PI 批准。**
> 直接埋在 47 MB 的 `SAGE/` 目录里、只有 git diff 才看得见的改动，是被禁止的那一种。

| 补丁 | 状态 | 批准 |
|---|---|---|
| `0001-sage-navdataset-global-choice-index.patch` | **已应用** | **PI 2026-08-11 批准** |
| `0002-sage-decision-recorder.patch` | 待应用（A100） | **PI 2026-08-13 批准** |
| `0004-sage-navdataset-prompt-parity-with-eval.patch` | 待应用（A100） | **PI 2026-08-16 批准** |
| `0005-sage-nav-reward-require-object-index.patch` | 待应用（A100） | **PI 2026-08-16 批准** |

> ⚠ **0004 取代 0001。** 0001 为修「答案恒为 index 0」把候选编号改成了全局，
> 而评测端用的是各类局部编号 —— 修好了塌缩却换来新的训练/评测错配。
> 已打 0001 的 checkout 必须先 `git apply -R patches/0001-...` 再打 0004。
> **0004 与 0005 必须一起打**：0004 让 GT 变成 `Memory Image i, Object j`，
> 而 0005 才让 reward 认这种格式（否则一律判 −10）。
> 验收：`python -m tools.stage_a.prompt_parity check --sage-root $SAGE` 退出码 0。
>
> ★ 编号跳过 0003：早先我把这两个补丁误编成 0002/0003，与既有的
> `0002-sage-decision-recorder` 撞号。**已重编为 0004/0005，编号不复用。**

---

## 0002 · 决策记录器（GOAT-Bench 失败采集）

**为什么要**：SAGE 原生只把 VLM 响应写进**文本日志**，且完全没有记
①当时有哪些候选 ②哪个候选才是对的（无 oracle）③决策↔帧文件的对应
④解析失败被 `break` 掉的 subtask。**事后刨不出来 —— 不打这个 patch，跑一轮等于白跑。**

④ 尤其要命：裸 Qwen3-VL-2B 大概率答不出 `Frontier Image i\nReason:` 的格式，
解析失败直接 `return None` → 主循环 `break`，**subtask 既不算成功也不算失败，凭空消失**。

**改了什么**（纯附加，不动任何原有逻辑分支）：

```
run_goatbench_evaluation.py   一段防御式 import + 5 个钩子
                              （start_subtask / abort×2 / decision / end_subtask）
src/query_vlm_goatbench.py    _nf_stash()，在 VLM 原始响应被丢弃前存一份
```

**安全性**：

- 环境变量开关 `NAVFORGE_RECORD_DIR`，**不设就完全不启用**（零侵入）
- import 失败自动降级成空对象；记录器每个方法整体 try/except —— **不会让评测崩**
- 实测 `git apply` 与 `git apply -R` 双向干净，反向后 `git status` 无残留

**逻辑本体不在 patch 里**，在 `code/tools/stage_a/sage_recorder.py`（15/15 自测），
patch 只有钩子，共 126 行。读记录用 `code/tools/stage_a/sage_decisions.py`（21/21 自测）。

> `regret_m` 由记录器调 **habitat pathfinder** 算出，用的是 SAGE 判成败的同一个
> `calc_agent_subtask_distance` —— **不是从答对答错反推**（红线 2，卡 37 犯过）。

**另需手填三处占位符**（不属于本 patch，但同样要在回执里留 diff）：
`src/const.py` 的 `MODEL_NAME`、两个 yaml 的 `scene_data_path`。

用法见 `WORKFLOW_A100_2026-08-13.md`。

---

## 0001 · NavDataset 全局候选编号

### 病症

`NavDataset.__getitem__` 先 `random.shuffle(candidates)`，**随后**按 Frontier / Memory
分组并**各自 `enumerate` 重新从 0 编号**：

```python
random.shuffle(candidates)                    # 洗牌
...
for i, img in enumerate(frontier_imgs):       # ← 组内重新从 0 编号，洗牌被抹掉
    ... f"Frontier Image {i}" ...
```

⇒ **答案若是所在组的唯一成员，展示编号恒为 0。** 前面的 shuffle 完全失效。

### 后果（卡 36–37 的全部异常都由它解释）

| 现象 | 出处 |
|---|---|
| `ground_truth` 只有 `Frontier Image 0` / `Memory Image 0` 两种取值，442/442 | 卡 37 |
| `Memory.gt_index_hist = {0: 221}` 全部落在 0 | 卡 37 |
| **两个 `lift_given_category` 都是 0.0** —— 类别选对后索引选择与瞎猜一致 | 卡 37 |
| 最后一轮仍偏斜 `{0:231, 1:151, 2:51, 3:9}`（均匀应各 ~110） | 卡 37 续办⑦ |

**"选哪个 frontier"是本项目唯一要训的东西，而这个 bug 让它恒为第一个选项。**
在此之前四轮的训练结论因此全部作废。

### 修法

保留 shuffle 的结果作为**全局 0–3 候选 ID**（`choice_index`）；
分组只改变**展示区块**，不再重新编号。展示与 `ground_truth` 使用**同一个** `choice_index`，
所以标签与展示不会错位。prompt 的说明文字同步改为
"the global candidate index printed next to that image"。

### 修后实测（1322 个样本，直接抽样 SAGE 最终 prompt 生成路径）

| GT 索引 | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| 数量 | 342 | 315 | 356 | 309 |
| 占比 | .259 | .238 | .269 | .234 |

均匀期望 330.5；`n_distinct_gt = 4`；`top_index_share = 0.2693`。

### 影响面（论文里必须声明）

- **改动范围**：只改展示编号与 prompt 说明文字。**不碰**训练逻辑、reward、样本量、切分。
- **可比性**：我们的结果**不再与 stock SAGE 逐位可比**，论文需声明使用了带此补丁的 SAGE。
- **建议**：这是 SAGE 上游的真 bug，值得提 issue / PR。

### 撤销

```bash
git apply -R patches/0001-sage-navdataset-global-choice-index.patch
```
