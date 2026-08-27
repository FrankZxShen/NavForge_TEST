# 评测协议 · 冻结

> **冻结时间：2026-08-16。** 此后改动走 `EXCLUSION_RULES.md §6` 的流程。
>
> 这份文档存在的唯一理由：第 1 轮我们**用一把刻度 ±7 pt 的尺去量 0.7 pt 的差**，
> 而且事前没人知道这把尺有多糙。

---

## 0 · 触发本文的那组数

同一个 π_0、同一份 `eval_split.json`、同一批 139 道 held-out 题：

```
卡 47 原始记录（复算）   43/139 = 30.94%
第 1 轮 A100 重跑        53/139 = 38.13%      差 10 个 episode = 7.19 pt
```

而本轮想报的差：

```
π_D 47/139  vs  π_R 46/139                    差  1 个 episode = 0.72 pt
```

**π_D、π_R 都落在 π_0 两次重跑之间。** 复算脚本：

```bash
python -m tools.stage_a.eval_compare noise \
  --runs pi0_run1.jsonl pi0_run2.jsonl --split eval_split.json --group heldout
```

---

## 1 · 确定性（第一优先）

**噪声来源已在代码里坐实**，不再是推测：

```python
# SAGE/src/eval_utils_gpt_goatbench.py :: call_openai_api
completion = client.chat.completions.create(
    model=MODEL_NAME, messages=message_text,
    temperature=1.0,        # ★ 评测在按 temperature 1.0 采样
    max_tokens=256, top_p=0.95, ...)
```

```
eval 侧采样      temperature = 0，top_p = 1，固定 seed
验收             π_0 连跑两次，逐题 outcome 向量按位相同
                 → eval_compare noise 的 deterministic == true
```

> ⚠ 改这两个数会改变 π_0 的绝对值 —— **三个策略必须在同一设置下全部重跑**，
> 不许拿 temperature 1.0 的旧 π_0 跟 temperature 0 的新 π_D 比。

**做不到确定性**（vLLM 数值不确定 / 并行归约顺序）时，退路是：

```
k ≥ 3 次重复评测，报 mean ± CI
噪声地板 := k 次重复的 SR 极差    ← 论文里必须写出来
```

**不许**只跑一次然后把差值当结论 —— 第 1 轮就是这么错的。

---

## 2 · 报数口径

主指标 `success_by_distance`，辅 `spl_by_distance`。三类 `object / description / image`
**分别报**，且报每类的 n（held-out 是 57 / 42 / 40，样本量差异很大）。

**两个策略比较一律配对**：

```bash
python -m tools.stage_a.eval_compare compare \
  --a piD_heldout.jsonl --b piR_heldout.jsonl \
  --split eval_split.json --group heldout \
  --noise-floor-pt <上一步测出的地板> --out cmp_D_vs_R.json
```

输出必须包含且论文必须报：

| 项 | 为什么 |
|---|---|
| McNemar 的 **b / c / 不一致对数** | 一致的题对差值没有信息；真实样本量是不一致对数 |
| 配对 bootstrap 95% CI | 跨 0 就是没结论 |
| 噪声地板 | 没有它，读者无法判断差值是否有意义 |
| 本 n 下最小可检测效应 | 139 题是 **13.4 pt**；小于它的差不该被讨论 |

**判据**：`|Δ| > 噪声地板` **且** `McNemar p < 0.05` → 可写主表；
否则一律标 `INCONCLUSIVE`，**不许用"方向性优于""趋势上更好"这类措辞绕过去**。

---

## 3 · 样本量 —— ★ 放量 10 倍是免费的（PI 2026-08-16 批准）

`run_goatbench_evaluation.py:97` 是 `scene_data["episodes"][split-1:split]`，
默认 `split=1` ⇒ **每个场景只跑了第 1 个 episode**。而 `data/goat_bench/val_unseen`
里 36 个场景**各有 10 个 episode**：

```
全 36 场景 × 10 ep   2669 subtask   object 991 ｜ description 856 ｜ image 822
held-out 18 × 10 ep  1334 subtask   object 522 ｜ description 420 ｜ image 392
discovery 18 × 10 ep 1335 subtask
```

```
最小可检测效应（80% 功效）
  n= 139（现在，ep0）           13.4 pt
  n= 812（held-out desc+image）  6.0 pt      ← 本轮主表
  n=1334（held-out 全类型）      5.0 pt
```

**不需要新数据、不改协议，只是 `--split 1 … --split 10` 各跑一遍。**

批准的评测预算：

```
held-out   1334 题 × {π_0, π_0 复跑, π_D, π_R} = 5336 subtask
discovery   139 题 × {π_0, π_D, π_R}           =  417 subtask（仅诊断，仍只跑 ep0）
```

π_0 跑两遍是为了测噪声地板（§1），**不是冗余**。

```bash
python -m tools.stage_a.eval_compare power --n 812 --p 0.25
```

---

## 3.5 · ★ 主表口径（r1b，PI 2026-08-16 定）

r1b 训练数据只含 **description + image**，object 停训。因此：

```
主表     held-out · description + image · n = 812      ← 唯一结论来源
对照表   held-out · object · n = 522                   ← 未训练类别，做泛化/遗忘对照
目标     π_D − π_0 > 噪声地板 且 McNemar p < 0.05
        （"达到或超过 SAGE 的效果" = 超过我们自己的 π_0；同骨干、同流水线、
          唯一变量是课程。SAGE 论文数若拿到，另起一行作文献参照并注明骨干不同。）
```

object 这一列是**免费的诊断**：训练只碰 desc/image，object 若同步下滑 ⇒ 灾难性遗忘；
若持平 ⇒ 学到的东西没有破坏原有能力。两种结果都要如实报。

---

## 4 · 三个策略必须同条件

`π_0 / π_D / π_R` 的评测除权重外**逐字相同**：题目集合、采样参数、
step budget、`save_visualization`、resume 与否、SAGE commit、补丁集合。

> 第 1 轮的 `save_visualization: false` 是遇到崩溃后临时加的 —— 这类临时规避
> **必须回填进本文并对三个策略一致生效**，不能只对崩过的那个开。

**越界索引的计分**：裸模型会输出 `memory image 4` 这类越界选择。
口径固定为 **判错**，不许丢弃该 subtask —— 丢弃会系统性高估裸模型。

---

## 5 · 回传要求（红线延伸）

```
★ 必须回传 per-subtask 明细，不是汇总数
  每行：{subtask_id, scene_id, goal_type, success_by_distance, spl_by_distance,
        n_steps, outcome}
```

理由：`R1_ANALYSIS.md §1` 之所以做得出来，是因为卡 47 留了原始 JSONL。
只有汇总 md 的轮次**无法复算，等于没做**（红线："闸门数一律由工具从原始产物算出"）。

---

## 6 · discovery / held-out

见 `eval_split.json`。方法：`scene_id` 的 md5 排序取前后各半 —— 与难度无关。

```
discovery 18   归因与课程生成只用这组
held-out  18   只评测
```

> 诚实边界：**第 1 轮的 recipe 已基于全部 36 场景生成**，故第 1 轮 held-out
> 仅排除"课程直接针对这些房子"这一层。**下一轮真正的闭环迭代起，归因只用 discovery。**
