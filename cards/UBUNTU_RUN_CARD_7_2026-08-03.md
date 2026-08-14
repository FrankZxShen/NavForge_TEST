# Ubuntu 执行卡 · 第七张 · 2026-08-03

> **上一轮执行是干净的**：121 栋 / 6753 条 / 五个臂 / 零缺片 / α=0 PASS，
> T1–T4 全部落地，T5 的诊断质量很高（发现最坏两条 episode 上 `semantic_degraded=False`）。
> **问题出在我给的参数上——τ=0.25 是我调错了方向。**
>
> **G1 现在只差"尾部"一条。** 本卡五项就是去关掉它。
>
> **禁止**：批量生成、训练、跑 final-test、改 `group_of` / 冻结先验表。

```bash
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export HM3D_ROOT="<你的 hm3d 路径>"
export HM3D_SPLIT="train,val"
export NAVFORGE_OUT="$NAVFORGE_REPO/out_stage_a"
export STAGE_A_DIR="$NAVFORGE_OUT/stage_a"
```

---

# PART 0 · 🔴 判读更正 #2：τ=0.25 是我调错的

三档门控的完整对照（正数 = 比 FBE 好）：

| | `n_decisions` | `total_regret_m` |
|---|---|---|
| **v2（无门控）** | **+0.799** [+0.346, +1.266] ✅ | +0.748 [**−0.020**, +1.542] ✗ |
| **v3 τ=0.50** | +0.336 [+0.073, +0.590] ✅ | **+0.571** [+0.156, +0.985] ✅ |
| **v3 τ=0.25** | +0.132 [−0.081, +0.337] ✗ | +0.229 [−0.145, +0.596] ✗ |

**τ=0.25 把效应砍掉了三分之二**，两项区间重新跨 0。
而 v2 虽然点估计最大，**区间更宽**——108 次卡停那条灾难把方差抬起来了。

⇒ **τ=0.50 是唯一一个两项主指标 CI 都严格不跨 0 的臂。第二张卡的 0.50 是对的，
第六张卡的 0.25 是我判断失误。**

## 我为什么会错（这条比结论更值得记）

两次调阈值我都用同一个量：`oracle_gain = oracle_cost(FBE候选) − oracle_cost(选中候选)`。
第六张卡里我看到 `[0.25, 0.50)` 桶平均 −0.018，就判"这段是亏的，砍掉"。

**但这个量是单步的。** 它只问"这个 frontier 离目标是不是更近"，
不问"走过去之后地图会揭开多少"。一个按 oracle 代价略差的 frontier，
可能揭开更有价值的区域，让整条轨迹更短。**我用一个近视代理去优化一个非近视目标。**

这与项目自己踩过的坑同源：`reference_body` 里那条注释写着 `regret_m` 与决策的局部尺度
机械耦合；`info_gain` 规则存在的理由正是"FBE 只看距离不看信息增益"。

## 由此得到一个更有价值的重新解读

```
v2 (无门控)   mean_regret Δ = −0.0055  p=0.043   ← v2 每次决策更差
v3 τ=0.50     mean_regret Δ = +0.0026
```

**v2 每一次选择都略差，却用更少的决策找到了目标。**
⇒ 语义的价值不是"挑出更好的 frontier"，而是**"以更好的顺序去探索"**。
这解释了为什么按单步 oracle 收益去门控会毁掉它——被砍掉的那些"看起来亏"的绕路，
正是探索价值的来源。**这句话请原样写进周志（T5）。**

---

# T1 · τ 改回 0.50 并冻结

- `--semantic-gate-m` 的**默认值**改回 `0.50`
- `_d11_v3_t50` 这一臂就是当前候选，**不需要重跑**
- `_d11_v3`（τ=0.25）保留为**已否定的消融**，不要删产物

⚠ 与第六张卡同样的记账要求：**0.50 是从 dev 集选出来的**，
final-test 必须用冻结值，不许再调。

---

# T2 · 定向重跑那两条 episode（**必须在 T3 之前**）

上一轮 T5 查出的关键事实：最坏的两条 episode 上 `semantic_degraded = False` ——
**退化检测根本没触发**。所以 v2 的 108 → v3 的 79 也不是它的功劳；
而且 108（`00712`）和 79（`00878`）**不是同一条 episode**，
灾难是被挪了位置，不是被修好了。

**先看清楚微动力学，再改检测器。** 这件事从第一张卡起卡了六轮，
缺的就是一个能保留轨迹的重跑工具——**随卡附带**：

`code/tools/stage_a/replay_episode.py`（只读生产代码，不修改任何模块）

## 第一步：拿到 episode 身份

```bash
cd "$NAVFORGE_REPO/code"
conda run -n sagenav python -m tools.stage_a.export_delivery_bundle \
  --stage-a-dir "$STAGE_A_DIR" --out-dir "$NAVFORGE_WORK/t2_worst" \
  --baseline _d11_fbe --treatment _d11_v3_t50 --null ""
# → t2_worst/w4_worst20.csv 里有 scene / category / start_x / start_z
```

## 第二步：四臂重跑，保留轨迹与全部决策

```bash
OUT="$NAVFORGE_WORK/t2_replay"; mkdir -p "$OUT"
# 从 w4_worst20.csv 抄 scene/category/start 填进去（下面是示例值，请按实际替换）
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.replay_episode \
  --scene "00878-XB4GS9ShBRE#f0" --category "armchair" \
  --start-x <抄> --start-z <抄> \
  --arms fbe,v2,v3,v3_t50 --out-dir "$OUT" 2>&1 | tee "$OUT/00878.log"

conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.replay_episode \
  --scene "00680-YmWinf3mhb5#f0" --category "stool" \
  --start-x <抄> --start-z <抄> \
  --arms fbe,v2,v3,v3_t50 --out-dir "$OUT" 2>&1 | tee "$OUT/00680.log"
```

脚本会打印每臂一行，并落盘 `replay_summary_<scene>.json`，里面有：

```
reached / n_steps / n_replans / n_stuck_events
semantic_degraded / degradation_step
outcome_hist            ← abandoned / unreachable_frontier / no_frontier_left / planner_no_source 的分布
n_stuck_segments_from_traj + first_stuck_segments   ← 从轨迹反推的卡停 xz 位置
n_gating_applied / n_changed_vs_fbe
```

卡停位置是**从轨迹反推的**（连续 5 步位移 < 2 cm），所以**不需要改执行体**。

## 要回答的三个问题

1. 卡停集中在**一个点**还是散布？集中 ⇒ 补图循环打转（EXP-041 家族）；散布 ⇒ 别的机制。
2. 那段时间 `n_replans` 涨得快不快？**不快就证实 T5 的推断**：
   信号选错了（低重规划率 + 高空转率），检测器看的量根本不动。
3. FBE 臂在同一条 episode 上是什么样？（它 `stuck_max` 只有 16）

**看清楚之前不要动执行体，也不要改检测器。**

---

# T3 · 换退化检测的信号（等 T2 的结果）

现行触发条件 `n_replans / n_steps > 0.55 且 t >= 40` 在最坏的两条上没触发。
按 T2 的结论换信号，候选方向（你们 T5 文档里已经提到，我认同）：

```
n_stuck_events / n_steps          滚动或累计
advance_per_step 的滚动中位        （打转时 → 0，与健康闸门同一指纹）
```

**标定要求与第五张卡 S2 相同**：
- 触发率落在 **1%–3%**
- 对 `stuck>10` 的 episode 召回 **不低于现在的 100%**
- **新增一条**：对 `00878` / `00680` 这两条**必须触发**，且触发步数早于卡停爆发点
  （T2 会给出爆发点在第几步）

**不要为了让它触发就把阈值放松到触发率 >3%。** 那会把正常 episode 也打成 FBE，
第五张卡的 24.8% 就是这么来的。

---

# T4 · 补 τ=0.50 臂的 penalty 分析

上一轮只交付了 τ=0.25 的 `w4_cost_penalty`，G1 的"门控内收益 ≥ +0.10"这一格填不上。

```bash
conda run -n sagenav python -m tools.stage_a.w4_cost_penalty \
  --stage-a-dir "$STAGE_A_DIR" --treatment _d11_v3_t50 \
  --out-dir "$NAVFORGE_WORK/t4_pen_t50" 2>&1 | tee "$NAVFORGE_WORK/t4_pen_t50.txt"
```

**硬不变式**：`penalty max ≤ 0.50`。
**要填的格**：平均 oracle 收益（门槛 ≥ +0.10）与分桶表。

---

# T5 · 周志补两条

## §33.11 · τ 的两次调整与一次方法论教训

```markdown
### 33.11 EXP-2026W31-0XX · 几何门控阈值：0.50 / 0.25 / 无门控 三档对照

121 栋 × 6753 配对，五臂同批（executor_version=4，prior sha 48cd8df1…）。

| 臂 | n_decisions Δ | 95%CI | total_regret_m Δ | 95%CI |
|---|---|---|---|---|
| v2（无门控） | +0.799 | [+0.346, +1.266] | +0.748 | [−0.020, +1.542] |
| v3 τ=0.50 | +0.336 | [+0.073, +0.590] | +0.571 | [+0.156, +0.985] |
| v3 τ=0.25 | +0.132 | [−0.081, +0.337] | +0.229 | [−0.145, +0.596] |

**τ=0.50 是唯一两项主指标 CI 都不跨 0 的臂**，冻结为 v3 的门控值。
τ=0.25 收得过紧，效应被砍掉三分之二 —— **记为已否定的消融**。
v2 点估计最大但区间更宽（`stuck_max=108` 抬高了方差）。

⚠ **方法论教训（比结论更重要）**：τ=0.25 是按每次改变的单步
`oracle_gain = oracle_cost(FBE候选) − oracle_cost(选中候选)` 的分桶符号选出来的，
而该量**只问"这个 frontier 离目标是不是更近"，不问"走过去会揭开多少地图"**。
episode 级结果直接反驳了它。与 `regret_m` 的尺度耦合（reference_body 注释）、
`info_gain` 规则存在的理由（"FBE 只看距离不看信息增益"）是同一类问题：
**用近视代理优化非近视目标。**

⚠ τ=0.50 由 dev 集选出，final-test 必须用冻结值。
```

## §33.12 · 语义到底在贡献什么（重新解读）

```markdown
### 33.12 语义的价值是"探索顺序"，不是"单次选择质量"

| | mean_regret_m Δ（每决策） | n_decisions Δ（每 episode） |
|---|---|---|
| v2（无门控） | **−0.0055**（p=0.043，更差） | **+0.799**（更少） |
| v3 τ=0.50 | +0.0026 | +0.336 |

**v2 每一次选择都略差，却用更少的决策找到了目标。**
⇒ 语义 π 的收益来自**探索顺序**，不是单次 frontier 选择的准确率。
这也解释了为什么按单步 oracle 收益做门控会削弱它：被门控砍掉的那些
"看起来亏"的绕路，正是探索价值的来源。

对后续的影响：v3 之后的机制改进应当针对**探索顺序**（如按方位切分证据），
而不是继续在"这一步选得准不准"上加约束。
```

---

# 两处小事

1. `d11_v2_vs_fbe` 的 null 臂用了 `executor_version=2` 的旧产物
   （报错 `alpha=0 跨臂 meta.executor_version 不同: baseline=4 null=2`）。
   要么补一个 `_d11_v2_a0`，要么这条比较就不带 `--null`。
2. 交付的 `w4_episodes.csv` 只有 18 KB（应为 ~9 MB），明显截断。下次请完整导出。

---

# G1 现状（用 τ=0.50 这一臂）

| 判据 | 门槛 | 实测 | 结果 |
|---|---|---|---|
| 建筑级效应 | ≥1 项 CI 不跨 0 且正向 | **2 项**（n_decisions、total_regret） | ✅ |
| 工程闸门·处理强度 | `attempted_change_rate ≥ 1%` | 2.24% | ✅ |
| 退化触发率 | 1–3% | ~2% | ✅ |
| 门控内收益 | ≥ +0.10 | **T4 待填** | ? |
| 尾部 | `stuck_max ≤ 30` | **79** | ❌ |

**只差尾部一条。** T2 → T3 就是去关它的。

---

# 回执格式

```markdown
## 执行卡 7 · 回执

### T1
- --semantic-gate-m 默认已改回 0.50：是/否
- τ=0.25 产物保留为消融：是/否

### T2 · 定向重跑
| 臂 | reached | n_steps | n_replans | n_stuck_events | degraded | outcome_hist |
|---|---|---|---|---|---|---|
| 00878 fbe / v2 / v3 / v3_t50 | | | | | | |
| 00680 fbe / v2 / v3 / v3_t50 | | | | | | |
- 卡停集中在一点还是散布 =
- 卡停爆发时 n_replans 涨得快不快 =
- FBE 臂在同一条上的表现 =
- 三个问题的判定：EXP-041 家族 / 策略问题 / 其他

### T3 · 换信号（依赖 T2）
- 选定信号与阈值 =
- 触发率 = （目标 1–3%）
- 对 stuck>10 的召回 = （不低于 100%）
- 对 00878 / 00680 是否触发、触发步 vs 爆发步 =

### T4 · τ=0.50 的 penalty
- penalty max（必须 ≤0.50）= ；平均 oracle 收益 = （门槛 ≥+0.10）
- 分桶表 =

### T5 · 周志
- §33.11 / §33.12 已写：是/否

### 小事
- null 臂 version 已统一 / w4_episodes.csv 完整导出：

### G1 复评
| 判据 | 门槛 | 实测 | 结果 |

### 打包
- grep 'sk-' / 包大小 / sha256
```

---

# 本卡不做的事

- ❌ 不重跑五个臂（τ=0.50 那臂已经在手）
- ❌ 不跑 final-test（等 G1 过 + G2 考场合格）
- ❌ **不在 T2 出结果之前改退化检测**
- ❌ 不做扇区切分（等 §33.12 的方向确认后另议）
- ❌ 不批量生成、不训练
- ❌ 不动 `group_of` / 冻结先验表（`48cd8df1…` 必须不变）

---

*关联：`UBUNTU_RUN_CARD_6_2026-08-01.md`、`UBUNTU_RUN_CARD_5_2026-08-01.md`（G1–G5 毕业标准在其 PART B）、
`research_log_2026-W31.md` §32.3 / §33。*
