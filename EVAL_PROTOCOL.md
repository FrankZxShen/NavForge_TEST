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

```
eval 侧采样      temperature = 0，do_sample = false，top_p = 1，固定 seed
验收             π_0 连跑两次，逐题 outcome 向量按位相同
                 → eval_compare noise 的 deterministic == true
```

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

## 3 · 样本量

```
n = 139（每组）  p ≈ 0.345
  80% 功效最小可检测差          13.4 pt
  想测出  8 pt   每臂需  554 题
  想测出  5 pt   每臂需 1417 题
  想测出  3 pt   每臂需 3937 题
```

```bash
python -m tools.stage_a.eval_compare power --n 139 --p 0.345
```

**行动项**：先查清 GOAT-Bench 在现有 HM3D 切分下可用 episode 的上限，
把 held-out 扩到能测出 5 pt 的量级。做不到就在论文里明写功效上限，
**并且不要把 SR 当主结果**（见 `R1_ANALYSIS.md §3②`）。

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
> 仅排除"课程直接针对这些房子"这一层。**第 2 轮起归因只用 discovery。**
