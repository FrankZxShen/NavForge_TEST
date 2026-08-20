# Ubuntu 下一步执行卡 · 2026-07-31

> **三项，全部不需要 PI 拍板，现在就能开跑。**
> R1、R2 互不依赖，可并行；R3 是代码工作，独立进行。
> **禁止**：批量生成、训练、重跑 W4 三臂、改科学口径。
> 与 [`DECISION_D10_HOLDOUT_2026-07-31.md`](DECISION_D10_HOLDOUT_2026-07-31.md) 的结论**无关** ——
> 那份等 PI 回，这三项不等。

```bash
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export STAGE_A_DIR="$NAVFORGE_REPO/out_stage_a/stage_a"     # census_semantic_regret_d8v2_* 所在
export PROCTHOR_HOUSES="$NAVFORGE_WORK/procthor_houses"
```

---

## R1 · 算出"语义每改变一次选择，付多少几何代价、买回多少 oracle 收益"

**为什么**：`w4_diagnosis.md` 提出的第一项 v3 修复是"几何门控，建议阈值 2 m"。
那个 2 m 是从**一条** episode（`00712-HZ2iMMBsBQ9#f0` 的 8.3 vs 5.2 m）拍出来的。
本次要把它换成 4,494 次改变的**实测分布**，并回答真正决定阈值的问题：
**付这个代价，后见之明看究竟赚没赚。**

同时修掉一处已确认的错误：`w4_diagnosis.md` 写"约 80% 的情况下 semantic 选的
geometric cost 更低"。这在定义上不可能 —— FBE 就是 `argmin(partial_cost)`
（`reference_body.py:626-628`）。`w4_diagnosis.json` 自己的
`first_divergence.cost_penalty_rate = 1.0` 才是对的。那个 80% 来自把
**FBE 轨迹的第 k 次决策**与**语义轨迹的第 k 次决策**对齐比较；两条轨迹一旦分叉，
第 k 次决策发生在不同位置、面对不同候选集，比较无意义。
新脚本只在**语义臂自己的候选表内部**做反事实。

**只读、不重跑实验、几分钟。**

```bash
cd "$NAVFORGE_REPO/code"

conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.w4_cost_penalty \
  --stage-a-dir "$STAGE_A_DIR" \
  --out-dir "$NAVFORGE_WORK/w4_penalty_2026-07-31" \
  2>&1 | tee "$NAVFORGE_WORK/w4_penalty_2026-07-31.log"
```

产物：

```
w4_penalty_2026-07-31/
├── w4_cost_penalty.json        分位数 / 分箱 / 门控曲线 / 修正版 first_divergence
└── w4_changed_decisions.csv    每一次 changed 决策一行（约 4.5k 行，几百 KB）
```

**必须检查的两条不变式**：

- [ ] `负 penalty 计数 = 0`。出现负数说明 telemetry 或 FBE 反事实有 bug，**先查再用**
      （脚本会以退出码 2 停下）。
- [ ] `修正版 first_divergence ... cost_penalty_rate = 1.000`。
      若不是 1.000，同上。

**要看的输出**（脚本会直接打成表）：

```
按 penalty 分箱：penalty 区间(m) | n | 平均 oracle 收益 | 赚的比例 | 净收益合计
门控曲线：      τ(m) | 保留数 | 保留占比 | 平均 oracle 收益 | 净收益合计
```

**怎么读**：找 `平均oracle收益` 由正转负的那一档 —— **那就是几何门控阈值的实测位置**。
如果所有档都是负的，结论就是"当前 scorer 的每一次改变都在亏"，那 v3 的门控应当收到
只允许**平局改写**（`penalty ≈ 0`），而不是 2 m。

**回报**：`w4_cost_penalty.json` 全文 + `w4_changed_decisions.csv` + 日志。
CSV 很小，直接传。

---

## R2 · W3-a 家具 on/off 的受控重跑

**为什么**：家具臂的数字终于拿到了，而且是这批交付里科学价值最高的结果 ——

| | ProcTHOR 无家具 (§30.6) | ProcTHOR 家具 | HM3D 真实 | 补上差距 |
|---|---|---|---|---|
| 找到率 | 92.9% | 86.3% | 82.8% | 65% |
| 每决策推进 | 1.58 m | 1.07 m | 0.84 m | 69% |
| 决策/条 中位 | 8 | 13 | 24 | 31% |
| 有损占比 | 53.6% | 70.4% | 59.5% | **过冲** |

**但这不是受控对照**：无家具臂是 **215 栋 × 30 episode**，家具臂是 **300 栋 × 10 episode**
（`meta.n_per_house = 10`；顺带一提，`PIPELINE_STATUS` 第 4 关写的"300 栋 × 30 episode"
与产物不符，请一并更正）。房子集合和每栋条数都不同，"家具补上 2/3 难度差距"
目前是混杂对照的印象，不是结论。

**做法**：同一批房子、同 seed、同 `n_per_house`，**只翻 `--no-furniture`**。
`files = sorted(glob(...))` 且 `is_fully_connected()` 不依赖家具，
所以两臂选到的是**同一批 300 栋**。分钟级。

```bash
cd "$NAVFORGE_REPO/code"
OUT="$NAVFORGE_WORK/w3a_furniture_ab"
mkdir -p "$OUT"

# A 臂：家具阻挡（与已有产物同口径）
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.holodeck_rollout \
  --houses-dir "$PROCTHOR_HOUSES" \
  --n-houses 300 --n-per-house 10 --seed 0 \
  --out "$OUT/w3a_ab_furniture_on.json" \
  2>&1 | tee "$OUT/log_furniture_on.txt"

# B 臂：只翻这一个开关
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.holodeck_rollout \
  --houses-dir "$PROCTHOR_HOUSES" \
  --n-houses 300 --n-per-house 10 --seed 0 --no-furniture \
  --out "$OUT/w3a_ab_furniture_off.json" \
  2>&1 | tee "$OUT/log_furniture_off.txt"

# 汇总成可传的小文件（不要传两个大 json）
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.export_delivery_bundle \
  --stage-a-dir "$STAGE_A_DIR" \
  --out-dir "$NAVFORGE_WORK/w3a_ab_summary" \
  --baseline "" --treatment "" --null "" \
  --extra-rollout "$OUT/w3a_ab_furniture_on.json" \
                  "$OUT/w3a_ab_furniture_off.json"
```

> 注：R2 这条汇总命令会打印 4 行 `[缺] …w3a_procthor_*.json`——那是脚本在找
> `$STAGE_A_DIR` 下的默认产物，与本次 A/B 无关，**属于预期输出，退出码仍为 0**。

**必须一起报的一条限制**：`build_episodes` 从 `free` 栅格采起点、`_snap_to_free` 定目标，
而 `free` 依赖 `furniture_blocks`。⇒ **两臂的 episode 不是逐条相同的**，
这是**按房子配对**而不是按 episode 配对的设计。这条限制要写进结论，不要含糊过去。

**要的数字**（`w3_rollout_summary.json` 里都有）：

```
found_rate / n_decisions_median / advance_m_per_decision_median /
decision_regret_m_median / decision_frac_suboptimal /
stuck_p99 / stuck_max / n_episodes / n_houses / health_gate_ok
```

**顺带盯一个闸门**：已有家具臂的 `stuck_p99 = 10.0`，而健康闸门是 `p99 <= 10`
（`census_merge.py:34-35`）—— **正好卡在边界过关**。B 臂跑完请明确报出两臂的
`stuck_p99`，若 A 臂这次 > 10，说明这个闸门在带家具的生成世界上已经不适用，
**不要下调阈值让它过**，报回来再议。

---

## R3 · 修 ISSUE-A（Holodeck/ProcTHOR 物体类别）

见 [`ISSUE_HOLODECK_CATEGORY_2026-07-31.md`](ISSUE_HOLODECK_CATEGORY_2026-07-31.md)，
此处只说**为什么它的优先级升高了**：

D10 推荐的方案是把 v3 的 final-test 放到生成世界（HM3D 的 181 栋已经用尽，
121 栋留出集的逐栋效应全部写进了 `w4_diagnosis.json`）。
⇒ **ISSUE-A 从旁支变成关键路径**：不修，语义 π 在生成世界里会静默退化成 FBE
（`group_of` 覆盖率 22.7%，`SemanticScorer` 在 `target_group is None` 时返回 1.0
且不报错），最终测出来的一定是"没差别"。

复现命令、根因、验收判据、以及"**不要顺手改 `group_of`**"的硬约束
（改它会变更冻结先验的 sha256 `48cd8df1…`，作废 W4 三臂）都在那份 issue 里。

---

## 三项的相互关系

```
R1（只读，几分钟）──┐
                    ├─→ v3 的设计输入齐了（门控阈值有实测依据）
R3（修类别缺陷）────┘         ↑
                              └── 等 D10 拍板后，v3 才知道去哪里验证

R2（几分钟）─────────→ 独立的一条科学结论（家具↔真实难度差距），与 v3 无关
```

**不要等 D10。** R1/R2/R3 做完，v3 的实现就可以在 D10 回来的当天开工。

---

## 回执格式

```markdown
## 执行卡 2026-07-31 回执

### R1 · cost penalty
- 负 penalty 计数（必须 0）：
- cost_penalty_rate（必须 1.000）：
- penalty_m: p25/p50/p75/p90/p99 =
- oracle_gain_m: 均值 / 赚的比例 =
- 分箱表里“平均oracle收益”由正转负的档位 =
- 建议的几何门控阈值 =
- 产物：w4_cost_penalty.json / w4_changed_decisions.csv

### R2 · 家具 A/B（同 300 栋 / 同 seed / 同 n_per_house=10）
| 指标 | 家具 ON | 家具 OFF | HM3D 参照 |
|---|---|---|---|
| found_rate | | | 82.8% |
| n_decisions_median | | | 24 |
| advance_m_per_decision | | | 0.84 |
| decision_regret_m_median | | | 0.78 |
| decision_frac_suboptimal | | | 59.5% |
| stuck_p99 / max | | | — |
- 两臂 episode 数 / 房子数：
- health_gate_ok：
- 限制声明（按房子配对、非按 episode 配对）：已写入 / 未写入

### R3 · ISSUE-A
- 状态：未开始 / 进行中 / 已修
- ProcTHOR 侧 ①②③ 是否逐字节相同：
- Holodeck 侧 ④ 覆盖率 修复前 22.7% → 修复后：
- semantic rollout 在生成世界上的 nontrivial/changed 率：
- semantic_prior_sha256 是否仍为 48cd8df1…：

### 记账
- 周志 §33 是否已回写 W4 结论：
- PIPELINE_STATUS 第 4 关 “300×30” 是否已更正为 “300×10”：
- deepseek_api_smoke.py 默认模型是否已从 deepseek-v4-pro 改为 deepseek-chat：
```

---

*关联：`DECISION_D10_HOLDOUT_2026-07-31.md`、`ISSUE_HOLODECK_CATEGORY_2026-07-31.md`、
`DELIVERY_CARD_2026-07-31.md`、`research_log_2026-W31.md` §30.6 / §31.2。*
