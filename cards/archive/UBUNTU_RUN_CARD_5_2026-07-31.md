# Ubuntu 执行卡 · 第五张 · 2026-07-31

> **上一张卡的复盘**：0a 的绝对上限闸门做得很好（阈值有理由，并贴出了在 `_d8v2_sem`
> 上 FAIL 的输出行）；0b/0c/N3/N4 全部完成。
> **但 N1 整批跑在了错的数据集上**（36 栋而非 121 栋），而且那批数据已经足够判定
> v3 的两个机制是失败的。本卡先修机制，再重跑。
>
> **PART A（S1–S5）= 修 + 重跑。PART B = 毕业标准**：到什么指标才允许开始批量生成与训练。
>
> **禁止**：批量生成、训练、跑 final-test、改 `group_of` / 冻结先验表。

---

# PART 0 · 环境防呆（最先做，2 分钟）

上一轮 `HM3D_SPLIT` 与 `NAVFORGE_OUT` 都没设，于是 `semantic_task` 落回默认的
`val`（36 栋），`policy_compare` 落回 `~/navforge_out`。**第四张卡的 export 块漏了这两行，
这是我的疏漏。** 现在补上，并且加一道断言，让同类错误不可能再静默发生。

```bash
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export HM3D_ROOT="<你的 hm3d 路径>"
export HM3D_SPLIT="train,val"                      # ← 上轮漏了，导致只跑 36 栋
export NAVFORGE_OUT="$NAVFORGE_REPO/out_stage_a"   # ← 上轮漏了，产物落到了 ~/navforge_out
export STAGE_A_DIR="$NAVFORGE_OUT/stage_a"
export PROCTHOR_HOUSES="$NAVFORGE_WORK/procthor_houses"
export STAGE_A_SHARDS=32
```

**在 `semantic_task.py` 的 `main()` 里加一道断言**（放在 `_load_floors` 之后）：

```python
    # 防呆：--holdout-only 却只加载到个位数/几十栋，说明 HM3D_SPLIT 没设成 train,val。
    # 2026-07-31 踩过：默认 val 只有 36 栋，整批 N1 白跑。
    if a.holdout_only and len(inst_by) < 100:
        raise SystemExit(
            "[FAIL] holdout-only 只加载到 %d 栋（期望 >=100）。"
            "检查 HM3D_SPLIT 是否为 'train,val'（当前=%r）。"
            % (len(inst_by), os.environ.get("HM3D_SPLIT")))
```

`meta` 里已经记了 `hm3d_split` 和 `n_scenes_loaded`——**以后每次交付前先看这两个字段**。

---

# PART A · S1–S5

## S1 · 🔴 把 ④ 的软聚合换回 max（数据直接指出的方向）

上一轮四个臂在同一子集上互相配对，内部比较有效，结论很不客气：

| | v2 (max) | v3 (距离加权软聚合) |
|---|---|---|
| homogeneous_decision_rate | 58.5% | **67.0%** ↑ |
| multiplier_spread p90 | 1.71 | **1.46** ↓ |
| changed_given_heterogeneous | 3.83% | **1.92%** ↓ |
| 门控内平均 oracle 收益 | （W4 全量预测 **+0.215**） | 实测 **+0.010** |

**三项异质性指标全部反向，门控内收益掉了 20 倍。**

机制清楚：`max` 在离散的 lift 取值之间跳变，天然把不同 frontier 拉开；距离加权**平均**
把所有 frontier 拉向同一个均值。重叠的 5 m 球里本来就是同一批物体，**改权重不改成分——
平滑化正是同质化**。④ 的目标是"让不同 frontier 拿到不同证据"，软聚合做的恰好相反。

### 改法：把聚合方式做成参数，不要删掉软聚合

保留它作为消融证据（这是一个有价值的负结果）：

```python
class SemanticScorerV3(object):
    def __init__(self, affinity, target_category, alpha=DEFAULT_ALPHA,
                 neighborhood_m=None, aggregation="max"):
        ...
        self.aggregation = str(aggregation)   # "max"（默认）| "soft"

    def frontier_multiplier(self, frontier_xz, seen_objects):
        ...
        if self.aggregation == "soft":
            lift = weighted_lift / total_w          # 2026-07-31 实测：反而更同质
        else:
            lift = max(lift_i for ...)              # v2 的做法，实测更能拉开候选
        lift = float(np.clip(lift, LIFT_CLIP[0], LIFT_CLIP[1]))
```

`holodeck_rollout` / `semantic_task` 透传一个 `--semantic-aggregation`，默认 `max`。

### ⚠ 若之后还想解决齐次性，方向不是换聚合函数

已经证明：在**同一批物体**上换聚合函数动不了成分。真要拉开，得让不同 frontier
**吃到不同的物体**——例如按 frontier 相对 agent 的方位切扇区，每个 frontier 只吃
它所指扇区内的观测。**这是下一轮的事，本卡不做。**

## S2 · 重标 ③ 的退化阈值（现在 24.8% 太高）

`n_replans / t > 0.50 且 t >= 20` 在 2250 条里触发了 **557 条（24.8%）**，
中位触发步数 21（刚过保护线）。四分之一时间 v3 就是 FBE，任何效应都会被稀释。

**标定方法**（数据现成，`het_v2/w4_episodes.csv` 里有 `n_replans` 与 `n_steps`）：

```
目标：只覆盖真正的灾难 episode。
参照：W4 全量里 stuck>10 的只有 5/6753 = 0.074%。
做法：取 v2 臂 `n_replans/n_steps` 的分布，
      令触发率落在 1%–3%（而不是 24.8%），
      同时检查 stuck>10 的 episode 是否仍在触发集合内（召回不能丢）。
把选定阈值、触发率、对 stuck>10 的召回率三个数一起写进回执。
```

**同时加一条保护**：触发后至少走完 N 步再允许判定（现在 `t>=20` 太早，
中位触发步数就是 21，说明它基本是"一过 20 就判"）。建议提到 `t >= 40` 并一并标定。

## S3 · 接上 `_last_gating_applied` 的 telemetry

回执写"门控介入次数 = 0"，但 penalty 分布被削平在 `max=0.50`、`[0.50,∞)` 各桶全空、
changed 从 v2 的 1.59% 降到 0.63% —— **门控明明触发了**。是
`_last_gating_applied` 没落到 decision / episode row。

把它接进 `decisions[]` 与 `summarize_regrets`，落盘
`n_gating_applied_decisions` 与 `gating_applied_rate`。**这是 v3 的处理强度证据，
和 `semantic_changed_vs_fbe` 同等重要。**

## S4 · 重跑 N1（这次是 121 栋）

四个必需臂 + 一个消融臂。32 分片下每臂约 15 分钟。

```
nearest_to_agent                      _d10_fbe          几何基线
semantic            (v2 scorer)  α=1  _d10_v2           无门控，隔离门控的贡献
semantic_v3  agg=max              α=1  _d10_v3          ← 本轮候选
semantic_v3  agg=max              α=0  _d10_v3_a0       实现对照，必须精确复现 FBE
semantic_v3  agg=soft             α=1  _d10_v3soft      消融，把负结果记在案（可选）
```

```bash
cd "$NAVFORGE_REPO/code"
for arm in "nearest_to_agent:::_d10_fbe" \
           "semantic::max:_d10_v2" \
           "semantic_v3::max:_d10_v3" \
           "semantic_v3:0:max:_d10_v3_a0" \
           "semantic_v3::soft:_d10_v3soft"; do
  IFS=':' read -r sel alpha agg tag <<< "$arm"
  echo ">>> $sel alpha=${alpha:-default} agg=$agg tag=$tag"
  pids=()
  for i in $(seq 0 31); do
    ex=(); [ -n "$alpha" ] && ex+=(--semantic-alpha "$alpha")
    [ "$sel" = "semantic_v3" ] && ex+=(--semantic-aggregation "$agg")
    ( conda run -n sagenav python -u -m tools.stage_a.semantic_task \
        --semantics l1 --n-per-scene 30 --seed 0 --selection "$sel" \
        --holdout-only --shard "$i" --n-shards 32 --tag "$tag" \
        "${ex[@]}" --skip-existing \
        > "$STAGE_A_DIR/log_census${tag}_s$i.txt" 2>&1 ) &
    pids+=($!)
  done
  fail=0; for p in "${pids[@]}"; do wait "$p" || fail=$((fail+1)); done
  [ "$fail" -ne 0 ] && { echo "[FAIL] $tag 有 $fail 个分片失败"; exit 1; }
done
```

**开跑前先验一片**（省得又白跑一小时）：

```bash
conda run -n sagenav python -u -m tools.stage_a.semantic_task \
  --semantics l1 --n-per-scene 1 --seed 0 --selection nearest_to_agent \
  --holdout-only --shard 0 --n-shards 32 --tag _envcheck 2>&1 | grep -E "楼层数|先验"
# 期望：“先验: 60 栋标定 / … 留出建筑 121 栋”，且不因断言退出
```

### 对比命令（与第四张卡相同，tag 换掉）

```bash
OUT="$NAVFORGE_WORK/s4_v3_dev"; mkdir -p "$OUT"
R="conda run -n sagenav python -m tools.stage_a"

$R.policy_compare --out "$STAGE_A_DIR" --baseline _d10_fbe --treatment _d10_v3 \
  --null _d10_v3_a0 --json-out "$OUT/v3_vs_fbe.json" 2>&1 | tee "$OUT/v3_vs_fbe.txt"
$R.policy_compare --out "$STAGE_A_DIR" --baseline _d10_fbe --treatment _d10_v2 \
  --null "" --json-out "$OUT/v2_vs_fbe.json" 2>&1 | tee "$OUT/v2_vs_fbe.txt"
$R.export_delivery_bundle --stage-a-dir "$STAGE_A_DIR" --out-dir "$OUT/v3_vs_v2" \
  --baseline _d10_v2 --treatment _d10_v3 --null ""
for t in _d10_v2 _d10_v3 _d10_v3soft; do
  $R.export_delivery_bundle --stage-a-dir "$STAGE_A_DIR" --out-dir "$OUT/het${t}" \
    --treatment "$t" --baseline "" --null ""
  $R.w4_cost_penalty --stage-a-dir "$STAGE_A_DIR" --treatment "$t" \
    --out-dir "$OUT/pen${t}" 2>&1 | tee "$OUT/pen${t}.txt"
done
```

### S4 的硬不变式（任一不成立就停下报告）

- [ ] 每臂 **6753** 条 episode、**121** 栋建筑、`meta.hm3d_split == "train,val"`
- [ ] `_d10_v3` 的 `penalty max ≤ 0.5`
- [ ] `_d10_v3_a0` 精确复现 FBE
- [ ] `_d10_v3` 的 `changed_rate ≥ 1%`（工程闸门；不过就不能读效应）
- [ ] `_d10_v3` 的 `stuck_max ≤ 30`

## S5 · N2 重跑并交产物

上一轮 `n2_diagnosis/` 是**空目录**，回执里的表无法核对。命令在第四张卡 N2 节，
原样重跑，把两段 python 的 stdout 存成文件一起打包。

---

# PART B · 毕业标准：到什么指标才允许批量生成与训练

> 这是你问的那个问题。下面是**闸门链**，从当前位置到"可以开始批量生成"共 4 道，
> 到"可以开始训练"再加 1 道。每一道都给了可测的判据；
> 标 **[待 PI 定]** 的是至今没有定过数的，需要你拍。

```
现在 ──G1──> v3 在 dev 上确实有效
        ──G2──> final-test 考场合格（功效够、通道活）
        ──G3──> final-test 通过（一次性）
        ──G4──> paired-intervention harness 验收   ← 最硬的一道
        ══════> 允许批量生成（PI 拍板）
        ──G5──> 允许训练 π（Stage C，另一个 PI 请示点）
```

## G1 · v3 在 dev 上确实有效（本卡 S4 的出口）

全部为可测判据：

| 判据 | 门槛 |
|---|---|
| 工程闸门全过 | `engineering_gates_ok = true`（含配对、`changed_rate ≥ 1%`、α=0、健康闸门 cap=30） |
| 建筑级效应 | 至少一项主指标（reached / SPL / mean_regret）**95% CI 不跨 0 且方向为正**，121 栋为独立单位 |
| 门控内收益 | `w4_cost_penalty` 报的平均 oracle 收益 **≥ +0.10 m/次**（W4 全量预测 +0.215，取一半作门槛） |
| 尾部 | `stuck_max ≤ 30`，且 `stuck>10` 条数 **不高于** FBE 臂 |
| 退化检测 | 触发率 **1%–3%**，且对 `stuck>10` 的召回不为 0 |

⚠ **G1 的结论一律标 `dev-only`**（D10 选项 A）——121 栋已被诊断看过，这里的数字不是无偏估计。

## G2 · final-test 的考场合格（N2 的出口）

**这道闸门是防"第五次踩同一个坑"的**（EXP-041 / EXP-046 / A1 泄漏 / N1 错数据集）。
在一个听不见语义、又统计功效不足的考场上测出"没差别"，什么都证明不了。

| 判据 | 门槛 | 现状 |
|---|---|---|
| 通道活 | 生成世界 `nontrivial ≥ 40%`（HM3D 53.9% 的 3/4） | ProcTHOR **19.4%** ❌ |
| 通道活 | 生成世界 `changed ≥ 1%`（与工程闸门同线） | ProcTHOR **0.9%** ❌ |
| 统计功效 | 见下 | ProcTHOR 50 栋 ❌ |

**功效怎么算（这条很重要，别按 episode 数拍）**：
W4 用 **121 栋**得到的 Δreached 95%CI 半宽约 **0.62 pt**。CI 半宽按 `1/√n` 收缩：

```
要分辨 0.5 pt 的效应 → n ≈ 121 × (0.62/0.5)² ≈ 186 栋
要分辨 0.3 pt 的效应 → n ≈ 121 × (0.62/0.3)² ≈ 517 栋
```

再考虑生成世界的 `changed_rate` 只有 HM3D 的一半（0.9% vs 1.78%），效应本身更小
⇒ **final-test 至少用 500 栋 ProcTHOR，不是 50 栋。**
好消息：71.7% × 10k ≈ 7,200 栋可用，量完全够——这正是 D10 选 C 的一个实打实的好处。

**[待 PI 定]**：要分辨多大的效应？0.5 pt 还是 0.3 pt？这决定考场规模。

## G3 · final-test 通过

| 判据 | 门槛 |
|---|---|
| 只跑一次 | v3 代码 + 参数先冻结、记 commit 与 sha256；跑完不许调参再跑 |
| 主结果 | 建筑级至少一项主指标 CI 不跨 0 且方向为正 |
| 工程闸门 | 与 G1 同一套，全过 |
| 结论必须附带 | R2 的限制原文：**生成世界在"选路难度"上系统性偏易**（家具补上移动难度 2/3，决策质量差距 ≈0） |

## G4 · paired-intervention harness 验收 ← **批量生成的真正闸门**

`WORKFLOW_STAGE_A_v9.md §5.3` 第 4 条自己写着这是"**最关键、最可能不成立的一条**"，
且 "EXP-042 的全部统计功效都来自配对设计，这条不成立则干预实验做不了"。
`UBUNTU_HOLODECK_PREBATCH_CHECKLIST.md` 的最后一扇门也停在这里。

| 判据 | 门槛 |
|---|---|
| 受控性 | 同一基础场景，只改**一个** knob。非目标区域的可通行栅格 IoU **≥ 0.90**（"其余尽量不变"必须量化，不能靠肉眼） |
| 有效性 | 该 knob 确实改变了目标结构（例如 decoy：目标的"欧氏近/测地远"比值按预期变化） |
| 可归因 | 配对下执行体的行为差异（regret / 找到率）可归因到该 knob，且**换标签零分布落在 0.50 ± 0.02**（EXP-044 的口径） |
| 规模 | 配对数足以支撑 G2 那套功效计算 |
| 反例 | **两条不同自然语言分别从空房生成，不算受控配对**（清单原话） |

**[待 PI 定]**：干预式实验的验收门限。`WORKFLOW_STAGE_A_v9.md §7` 至今写着
"0.65 是给**观察式** AUC 标定的；干预式该用配对 `dz` 还是最小可检效应量，没有定"。
**G4 过不了，批量生成就没有意义**——造再多房子也做不了因果实验。

## G5 · 训练 π（Stage C）

`idea.md §9.4` 把它列为独立的 Stage C 与"老 D2 请示点"，`WORKFLOW_STAGE_A_v9.md §7`
的红线是"**放量生成 + 训 π 须 PI 明确拍板**"。前置至少要有：

- G1–G4 全过
- Stage B 的跨栈验证（"real → freeze → apply-to-generated"对**一个 knob**端到端成立）
- 数据契约桥（D3）最小版
- 算力与预算的明确批准

## 一句话回答你的问题

> **批量生成的闸门不是"v3 有效"，而是 G4——受控配对生成器能不能量化地做到
> "只改一处、其余不变"。** v3 有效只是让我们有一个值得被诊断的策略；
> 没有受控配对，造一万栋房子也只是更多的观察式数据，
> 而 EXP-042/044 已经用 600 对证明了观察式 AUC 0.71 与干预式 0.54 的差距是真的。
>
> 现在的位置：**G1 之前**。本卡 S1–S5 做完，才走到 G1 的门口。

---

# 回执格式

```markdown
## 执行卡 5 · 回执

### PART 0 · 环境
- HM3D_SPLIT / NAVFORGE_OUT 已导出：是/否
- semantic_task 断言已加：是/否
- 单片预检输出（应见“留出建筑 121 栋”）：

### S1 · 聚合方式
- --semantic-aggregation 已加，默认 max：是/否

### S2 · 退化阈值重标
- 选定阈值（n_replans/n_steps 与 t_min）=
- 触发率 = （目标 1%–3%，原 24.8%）
- 对 stuck>10 的召回率 =

### S3 · telemetry
- n_gating_applied_decisions / gating_applied_rate 已落盘：是/否

### S4 · N1 重跑（121 栋）
- 每臂 episode 数（应 6753）/ 建筑数（应 121）/ meta.hm3d_split =
| 指标 | _d10_v2 | _d10_v3 | _d10_v3soft |
|---|---|---|---|
| engineering_gates_ok | | | |
| changed_rate | | | |
| homogeneous_rate | | | |
| spread p50/p90/p99 | | | |
| changed_given_heterogeneous | | | |
| penalty max / 平均 oracle 收益 | | | |
| gating_applied_rate | | | |
| 退化触发率 | | | |
| stuck p99/p99.9/max/stuck>10 | | | |
- v3 vs FBE 建筑级 Δreached/ΔSPL/Δmean_regret + CI =
- v3 vs v2 建筑级增量 =
- α=0 精确复现 FBE：PASS/FAIL

### S5 · N2
- 两段 python 的 stdout 已存文件：是/否
- 主因判定 =

### G1 自评（逐条对照 PART B）
- 工程闸门 / 建筑级效应 / 门控内收益 / 尾部 / 退化触发率：

### 打包
- grep 'sk-' / 包大小 / sha256：
```

---

# 本卡不做的事

- ❌ 不跑 final-test（等 G2）
- ❌ 不做扇区切分（S1 的 ⚠ 里那条，下一轮）
- ❌ 不批量生成、不训练
- ❌ 不动 `group_of` / 冻结先验表（`48cd8df1…` 必须不变）
- ⚠ 工程闸门不过时，**不要报告效应方向**（§32.3 判读纪律）

---

*关联：`UBUNTU_RUN_CARD_4_2026-07-31.md`、`DECISION_D10_HOLDOUT_2026-07-31.md`、
`WORKFLOW_STAGE_A_v9.md` §5.3 / §7、`UBUNTU_HOLODECK_PREBATCH_CHECKLIST.md` 最后一扇门、
`logs/idea.md` §9.4、`research_log_2026-W31.md` §33。*
