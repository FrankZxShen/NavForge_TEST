# 执行卡 37 · 续办单 ⑥ · 2026-08-09

> **π 训出来了。剩下的活儿收敛成一件事：从 `global_step_20` 导一份 rollouts。**
> 那一份产物同时解开三样东西 —— 本卡的判据、甲臂、以及"0.30–0.45 是信号还是噪声"。

## 拿下的

**★ 训练第一次真跑完了。** 卡 36 起欠了五轮的那一格：

```
steps_completed 20 ｜ rollout_n 4 ｜ n_gpus 2 ｜ checkpoint global_step_5/10/15/20
format = 1.0（每一步都是）｜ accuracy 0.332 → 0.445 → 0.301
```

**`format = 1.0` 是好消息**：卡 23 的头号风险是格式不合触发 −10.0、
组内标准差归零、GRPO 梯度消失。**现在一次都没有。**

**`goal_balance_ok` 这个新闸门也正常工作了** —— 它没让偏斜的数据蒙混过去：

```
AlarmClock 974 ｜ HousePlant 38 ｜ Bowl 34 ｜ BasketBall 20 ｜ Apple 18
BaseballBat 18 ｜ GarbageCan 18 ｜ Laptop 14      ⇒ top_goal_share 0.8589
contradictions: ["**目标严重偏斜：AlarmClock 占 86%（上限 35%）**"]
```

---

# ① ★★ 导一份 rollouts —— **本单唯一的关键路径**

`c37_probe_after.json` 现在是**空列表 `[]`**，`c37_train_log.json` 里写着
`category_breakdown: "NOT_IN_EXPERIMENT_LOG - need probe_nav_reward run"`。
⇒ **本卡唯一的成功判据到现在还没测过。**

而甲臂要的证据包**也是同一份东西**。所以：

```bash
# 1) 用 global_step_20 的 checkpoint 在 val 上推理，导成 JSONL
#    每行至少： response / ground_truth / group_id
#    再多带四个字段给甲臂用： house_id / objectgoal / all_2d_labels / scene_graph_text
#    → $W/c37_rollouts_after_train.jsonl

# 2) 判据（同一份文件，直接喂）
python -m tools.stage_a.probe_nav_reward --sage-root "$SAGE_ROOT" \
  --responses "$W/c37_rollouts_after_train.jsonl" --out "$W/c37_probe_after.json"

# 3) 甲臂：只挑错的（reward<0 或选中的 index ≠ y_idx）
#    → $W/c37_evidence_thor.jsonl  （要覆盖 ≥8 栋房子）
#    → 真 Agent → $W/c37_mechanisms_thor.json / c37_specs_thor.json
python -m tools.stage_a.agent_gate_cite --mechanisms "$W/c37_mechanisms_thor.json" \
  --decisions "$W/c37_evidence_thor.jsonl" --out "$W/c37_gate_thor.json"
```

## ①-a 判据怎么读

> ★ **`category_breakdown.Memory.category_rate`：0.46 → __**

⚠ 顺手把 **`category_breakdown` 的键原样贴进回执**。
如果打出来是 `AlarmClock / Apple / …` 而不是答案类别，**那是我记错了口径**，
立刻说，这一轮就只当冒烟看。

**同时把这三个数也贴上**（`probe_nav_reward` 本来就会打）：

| 指标 | 为什么这轮特别要看 |
|---|---|
| `lift_over_constant` | accuracy 0.30–0.45、四选一随机基线 0.25 —— **现在只是勉强高于瞎猜**，得知道有没有真判别力 |
| `index_entropy_bits` | 索引塌缩了就说明模型在吃位置偏置，不是在选 frontier |
| `n_dead_stuck` | 组内全错的组才是真问题（`dead_solved` 无害） |

## ①-b 甲臂必答的一句

> **机制是不是"选错区域 / 房间类型"这一类？是 / 否。**

这是 PI 2026-08-07 定的方向，也是卡 38 能不能开的判据。
乙臂在栅格里长不出语义旋钮（已确认），**RoboTHOR 上有真 ObjectType，这里是唯一的机会。**

## ①-c ⚠ 这一轮甲臂的结论要带一个前提

**这个 π 是在 86% AlarmClock 的数据上训的**，本质上是个"闹钟搜索器"。
它的失败模式会偏向单一目标。所以：

- **这一轮甲臂照做**（我们已经欠了五轮，先看到东西比看到完美的东西重要）；
- 但 spec 上**标一行 `trained_on: skewed(AlarmClock 86%)`**；
- **平衡完之后重跑一遍甲臂，那一版才是权威版。**

---

# ② 目标平衡：继续后台补（你们已在做）

`goal_hist` 显示还差得多：除 AlarmClock 外最多的 HousePlant 才 38 条。
**目标 `top_goal_share ≤ 0.35`。** 你们估的 35–40 个换目标 episode 是对的量级。

⚠ **平衡没做完之前，不要把训练步数拉长。** 现在 20 步、accuracy 在 0.30–0.45 之间跳，
说明不了任何事；但**在一个近乎单目标的数据集上练 200 步，只会把偏斜练进模型**。
**顺序是：平衡 → 再拉长训练 → 再跑权威版甲臂。**

# ③ 乙臂：一次重跑，然后封存

prompt 里要求「引用必须跨 ≥2 个 world、每条 ≥3 条」，把每条决策的 `world`
放进证据让 Agent 看得见，重跑一次。**还是 0 就报 0，不许调 `--min-cites`/`--min-houses`。**
跑完乙臂就封存，只当低成本对照。

# ④ 顺手（别单独花时间）

- `split_facts.n_train_samples = 1134` 与 `audit.n_train = 910` 差 224 条，
  两边口径核一下（多半是索引把无效点也算进去了）。
- 掉的那 1 个场景（74/75、val 14/15）查出来是哪个。
- `c37_receipt.md` 重写一份短的。

---

# ⑤ 交付

清单沿用 `c37_manifest_cont5.txt`（**不改**，本单的目标就是把它剩下的三格填掉）。

```bash
python -m tools.stage_a.agent_gate_cite --mechanisms "$W/c37_mechanisms_thor.json" \
  --decisions "$W/c37_evidence_thor.jsonl" --out "$W/c37_gate_thor.json"
python -m tools.stage_a.agent_gate_cite --mechanisms "$W/c37_mechanisms_grid.json" \
  --decisions "$W/c37_evidence_grid.jsonl" --out "$W/c37_gate_grid.json"
python -m tools.stage_a.derive_facts grid  --evidence "$W/c37_evidence_grid.jsonl" \
  --mechanisms "$W/c37_mechanisms_grid.json" --out "$W/c37_grid_facts.json"
python -m tools.stage_a.derive_facts split --index "$W/c37_split_index.jsonl" \
  --out "$W/c37_split_facts.json"
python -m tools.stage_a.pack_receipt --manifest "$REPO/c37_manifest_cont5.txt" \
  --root "$W" --blocked "$W/c37_blocked.txt" --extra "$W/c37_receipt.md" \
  --extra "$CORPUS/manifest.jsonl" --code-dir "$REPO/code/tools/stage_a" \
  --out "$W/navforge_card37c6_receipt.tar.gz"
```

## 回执模板

```markdown
## 卡 37 续办⑥ · 回执

### 判据 ★★
- ★ **category_rate(GT=Memory)：0.46 → __**
- **category_breakdown 的键原样贴出 = __**
- lift_over_constant=__ ｜ index_entropy_bits=__ ｜ n_dead_stuck=__

### 甲臂 ★★★（卡 38 等这个）
- 失败 __ 条 / 覆盖 __ 栋房子 ｜ 机制 __ 条 ｜ **n_pass=__**
- **贴一条 spec 原文（含 evidence_decisions 与 observable_signature）** ｜ type=__
- **机制是不是"选错区域/房间类型"这一类 = 是 / 否**，一句话
- spec 里已标 `trained_on: skewed(AlarmClock 86%)` = 是 / 否

### 目标平衡（后台）
- 补了 __ 个 episode ｜ **top_goal_share = __（要 ≤0.35）** ｜ goal_balance_ok=__

### 乙臂（封存前最后一次）
- 引用跨了 __ 个 world ｜ n_pass=__（真数）
```

# 红线（不变）

`rollout.n ≥ 4`；`steps_completed` 取 verl 真实输出；`regret_m` 只能由模拟器 + oracle 算；
**不许调 `agent_gate_cite` 的 `--min-cites` / `--min-houses`**；
闸门指标一律来自 `derive_facts`；`reference_body.py` 只读；prompt 英文；不提交不推送。

---

# 附 · 卡 37 收官还差什么

| 段 | 状态 |
|---|---|
| ProcTHOR 结案 D ｜ RoboTHOR 通 ｜ 渲染 910/442、disjoint=1 | ✅ |
| **训 π（20 步、rollout.n=4、format 1.0）** | ✅ |
| 乙臂（regret/世界数/derive_facts 全过） | ✅（差一次跨世界重跑） |
| **导 rollouts → 测判据** | ⬅ ① |
| **甲臂出 spec** | ⬅ ① **卡 38 等这一个** |
| 目标平衡 ≤35% | ⬅ ② 后台 |

**①做完，卡 37 就能收官。**
