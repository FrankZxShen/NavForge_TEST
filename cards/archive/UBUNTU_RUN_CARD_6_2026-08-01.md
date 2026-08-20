# Ubuntu 执行卡 · 第六张 · 2026-08-01

> **先读 PART 0：上一轮回执把效应方向读反了。**
> v3 不是"有害"——它在**三项**建筑级指标上 CI 不跨 0 且方向为正。
> 这是本项目第一次拿到方向为正的结果，不要基于错误判读放弃它。
>
> 本卡 6 项：T1–T4 是小改动，T5 是诊断，T6 是完整重跑。
> **禁止**：批量生成、训练、跑 final-test、改 `group_of` / 冻结先验表。

```bash
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export HM3D_ROOT="<你的 hm3d 路径>"
export HM3D_SPLIT="train,val"
export NAVFORGE_OUT="$NAVFORGE_REPO/out_stage_a"
export STAGE_A_DIR="$NAVFORGE_OUT/stage_a"
export STAGE_A_SHARDS=32
```

---

# PART 0 · 🔴 判读更正（必须先看，并写进周志）

`policy_compare` 的输出表头是 **「正数 = 语义 π 更好」**，且 `n_decisions` 与
`total_regret_m` 在 `PRIMARY_FIELDS` 里都是 `higher_is_better=False`
（改善量 = baseline − treatment）。因此上一轮的实际结果是：

| 指标 | Δ | 95%CI | p | 正确读法 |
|---|---|---|---|---|
| `n_decisions` | **+0.2857** | [+0.0099, +0.5614] | 0.0276 | v3 每 episode **少用 0.29 次决策** ✅ |
| `total_regret_m` | **+0.5001** | [+0.0780, +0.9203] | 0.0276 | v3 每 episode **少 0.50 m oracle regret** ✅ |
| `soft_spl` | +0.0018 | [+0.0001, +0.0036] | 0.172 | CI 不跨 0，方向为正（Wilcoxon 不显著，两者不一致，如实并列报） |

回执写的「显著但方向相反」「**v3 是有害的**」**恰好反了**。

**周志请补一条**（§33.10 或新 EXP 号），照实写：

```markdown
### 33.10 ⚠ 判读更正：v3 的效应方向被读反过一次

2026-07-31 的 card5 回执把 policy_compare 的 `n_decisions` / `total_regret_m`
读成了"v3 更差"。这两项在 PRIMARY_FIELDS 里是 higher_is_better=False，
输出表头写明"正数 = 语义 π 更好"，所以 +0.29 / +0.50 是 **v3 更好**。
更正后：v3 在 n_decisions、total_regret_m（p=0.028）与 soft_spl（CI 不跨 0）
三项上方向为正 —— 这是本项目第一次拿到方向为正且区间不跨 0 的策略效应。
⚠ 但工程闸门未通过（缺 7 分片 / changed_rate 0.79% / stuck_max 79），
按 §32.3 判读纪律，上述效应**暂不可采信**，须在 T6 的完整重跑后重判。
```

**最后一句不能省。** 效应方向为正 ≠ 结论成立；工程闸门不过时不采信，是这个项目的纪律。

---

# T1 · 几何门控阈值 0.5 → 0.25

v3 在 100 栋上的 penalty 分桶：

```
[0.00, 0.25)   n=925   平均 +0.149   净 +137.9 m
[0.25, 0.50)   n=625   平均 -0.018   净  -11.3 m     ← 这一段现在是亏的
```

```
τ=0.50（现状）  n=1550  平均 +0.082  净 +126.6   →  G1 收益门槛(≥+0.10) ❌
τ=0.25（收紧）  n= 925  平均 +0.149  净 +137.9   →  G1 收益门槛 ✅
```

**收紧之后净收益反而更高。** 判据仍是第二张卡那条：**看边际桶变号处，不看累计曲线穿零处**。
上次在 W4/v2 全量上变号点在 0.5，这次在 v3 + 100 栋上移到 0.25 ——
**阈值要随 scorer 和数据集重标，不是一次定死。**

## 改法：做成参数，不要写死

```python
# reference_body.py：FrontierBody.__init__ 增加
                 semantic_gate_m=0.25,      # v3 ① 几何门控阈值（米）
...
        self.semantic_gate_m = float(semantic_gate_m)
# _choose 里把 `if penalty > 0.5:` 换成 `if penalty > self.semantic_gate_m:`
```

`semantic_task` / `holodeck_rollout` 透传 `--semantic-gate-m`，**并写进 `meta`**
（和 `semantic_range_m` 一样，日后不必回头猜这批数用的是哪个阈值）。

⚠ **必须记账的一条**：0.25 是从**同一批 100 栋**的数据上选出来的，
再拿这批数据评估它，是选择偏差。按 D10 选项 A，dev 上的数字本来就标 `dev-only`，
所以可以接受，但**周志里要写明"τ=0.25 由 dev 集选出"**，
且 **final-test 必须用冻结后的 τ，不许再调**。

---

# T2 · 修分片断言（我上一张卡的设计错误）

第五张卡我写的防呆是 `len(inst_by) < 100 → SystemExit`，你们按分片适配成
`min_buildings_per_shard = max(2, ceil(100/32)) = 4`。但 121 栋按 `scene % 32`
分片本来就不均匀，尾部几片只有 2–3 栋 ⇒ **断言把分片 25–31 杀了**，
于是 121 栋变成 100 栋、6753 条变成 5569 条。

**是我的设计错，不是你们执行错。** 断言必须与分片无关：

```python
# semantic_task.py main()：放在 _load_floors **之前**，只跑一次，与 shard 无关
from . import hm3d_scenes as H
if a.holdout_only:
    n_ann = len(H.list_scenes(annotated_only=True))
    if n_ann < 100:
        raise SystemExit(
            "[FAIL] 带官方语义标注的建筑只有 %d 栋（期望 >=100）。"
            "检查 HM3D_SPLIT（当前=%r，应为 'train,val'）。"
            % (n_ann, os.environ.get("HM3D_SPLIT")))
```

**把按分片的那条删掉。** 真正该抓漏片的是 `census_merge.validate_shards`——
它这次**确实抓到了**（`[FAIL] 缺分片: [25..31]`），工作正常，不要动它。

---

# T3 · `changed_rate` 闸门对"门控型策略"要换语义

`policy_compare` 的 `--min-changed-decision-rate 0.01` 是为抓**通道饿死**设计的
（EXP-046）。但 v3 的门控**故意**压制改变：changed 从 v2 的 1.78% 降到 0.79%
**正是门控在工作的证据**，不是缺陷。照现在这道闸门，**v3 结构性地永远过不了自己的工程闸门**。

## 改法：闸门改判"处理是否发生"，而不是"处理是否留下"

```
attempted_change_rate = changed_vs_fbe_decision_rate + gating_applied_decision_rate
```

即：**scorer 想改变选择的比例**（不论门控最后有没有放行）。它应当与 v2 的
`changed_rate`（1.78%）同量级。

- 保留 `min_nontrivial_decision_rate = 0.10`（通道活不活）——v3 是 52.7%，健康
- 把 `min_changed_decision_rate` 的判据换成 `attempted_change_rate >= 0.01`
- **两个数都要打印**，别只留一个

⚠ 这一项依赖 **T4**（现在 `gating_applied_rate` 恒为 0，加起来等于没加）。

---

# T4 · 补 `semantic_gating_applied` 的搬运（一行）

现象：`gating_applied_rate = 0.0%`，但 penalty 的 `[0.50,∞)` 各桶全为 0、
changed 从 1.78% 掉到 0.79% —— **门控明明在工作**。

我定位到了具体位置：字段写进了 `decisions[]`（`reference_body.py:703`），
但 `decisions` 会被 `semantic_task.py:228` 丢弃，而 **`decision_regrets()`
构造自己的行时没有搬运这个字段** ⇒ `summarize_regrets` 读到的永远是 `False`。

```python
# reference_body.py，decision_regrets() 里的 out.append({...})
# 紧挨着 "semantic_changed_vs_fbe" 那一行加：
            "semantic_gating_applied": bool(d.get("semantic_gating_applied", False)),
```

改完自查：v3 臂的 `gating_applied_rate` 应当 ≈ `1.78% − 0.79% ≈ 1%` 量级。
**若仍为 0，说明还有第二处断点，报回来。**

---

# T5 · 单独诊断 `stuck_max = 79`（唯一的硬骨头）

退化检测触发率 2.0%、对 `stuck>10` 召回 **100%** —— **抓到了，但没拦住**。
推测：等 `n_replans/n_steps > 0.55` 在 t≥40 成立时，agent 已经在陷阱里了，
回退成 FBE 并不能把已经被污染的部分图修回来。**这更像 EXP-041 那一类（补图循环打转），
不是策略问题 —— 所以不要再往策略上加规则。**

## 第一步：先确认它到底是不是语义造成的

上一轮 `v3_vs_fbe.json` **没随包交付**（只有 `.txt`），所以我看不到 FBE 臂的尾部。
先把这个数拿出来：

```bash
python - <<'PY'
import json, os
d = json.load(open(os.environ["NAVFORGE_WORK"] + "/s4_v3_dev/v3_vs_fbe.json"))
for a in ("baseline", "treatment"):
    h = d["health"][a]
    print(a, {k: h.get(k) for k in
              ("n_episodes","stuck_p99","stuck_p999","stuck_max",
               "stuck_gt_10_count","found_rate")})
    print("   per_building_worst20 前 5:", h.get("per_building_worst20", [])[:5])
PY
```

**判读**：
- FBE 臂 `stuck_max` 也很大 ⇒ **不是语义造成的**，是执行体/场景的问题，
  从 v3 的验收里摘出去，另立 issue（EXP-041 家族）
- FBE 臂 `stuck_max` 小（如 ≤20）而 v3 是 79 ⇒ 是语义造成的，继续下一步

## 第二步：定向重跑那 1–3 条 episode（这件事从第一张卡起就没做过）

从 `w4_worst20.csv` 取 `(scene, category, start, goal)`，**只对这几条**开
`keep_trajectory=True` 且不丢 `decisions`，用**新 tag** 重跑，四个臂各一遍。要回：

- 轨迹坐标 + 每次决策的 `outcome` 序列（`abandoned` / `unreachable_frontier` /
  `no_frontier_left` / `planner_no_source`）
- 卡停发生的 xz 位置与当时的候选集（含 `semantic_multiplier` / `semantic_gating_applied`）
- 退化检测在第几步触发、触发时已经累计了多少次卡停

**这一步的目的不是修，是看清楚。** 看清楚之前不要动执行体。

---

# T6 · 完整 121 栋重跑（T1–T4 全部做完之后）

`reference_body` 又改了（T1 参数化 + T4 搬运）⇒ **`FrontierBody.version` 升到 4**，
四个臂全部重跑。开跑前先做 §T2 的预检。

```
nearest_to_agent                          α=—   _d11_fbe
semantic          (v2 scorer, 无门控)      α=1   _d11_v2        参照
semantic_v3  agg=max  gate=0.25           α=1   _d11_v3        ← 候选
semantic_v3  agg=max  gate=0.25           α=0   _d11_v3_a0     实现对照
semantic_v3  agg=max  gate=0.50           α=1   _d11_v3_t50    消融（可选，留档）
```

```bash
cd "$NAVFORGE_REPO/code"

# 预检：必须看到“留出建筑 121 栋”，且不因断言退出
conda run -n sagenav python -u -m tools.stage_a.semantic_task \
  --semantics l1 --n-per-scene 1 --seed 0 --selection nearest_to_agent \
  --holdout-only --shard 0 --n-shards 32 --tag _envcheck 2>&1 | grep -E "先验|楼层数"

for arm in "nearest_to_agent:::_d11_fbe" \
           "semantic::0.25:_d11_v2" \
           "semantic_v3::0.25:_d11_v3" \
           "semantic_v3:0:0.25:_d11_v3_a0" \
           "semantic_v3::0.50:_d11_v3_t50"; do
  IFS=':' read -r sel alpha gate tag <<< "$arm"
  pids=()
  for i in $(seq 0 31); do
    ex=(); [ -n "$alpha" ] && ex+=(--semantic-alpha "$alpha")
    [ "$sel" = "semantic_v3" ] && ex+=(--semantic-gate-m "$gate" --semantic-aggregation max)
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

对比命令与第五张卡相同，tag 换成 `_d11_*`。

## T6 的硬不变式

- [ ] 每臂 **6753** 条 / **121** 栋 / `meta.hm3d_split == "train,val"` / **无缺片**
- [ ] `_d11_v3` 的 `penalty max ≤ 0.25`
- [ ] `_d11_v3_a0` 精确复现 FBE
- [ ] `_d11_v3` 的 `attempted_change_rate ≥ 1%`（T3 的新闸门）
- [ ] `meta` 里有 `semantic_gate_m` 与 `semantic_aggregation`

## ⚠ 交付时请务必包含（上一轮漏了）

```
s6_*/v3_vs_fbe.json          ← 只有 .txt 看不到 health.baseline
s6_*/v3_vs_v2/w4_episodes.csv
s6_*/pen_*/w4_changed_decisions.csv
```

---

# 回执格式

```markdown
## 执行卡 6 · 回执

### PART 0
- 周志 §33.10 判读更正已写（含"工程闸门不过时不采信"）：是/否

### T1 · 门控阈值
- --semantic-gate-m 已参数化、默认 0.25、写进 meta：是/否
- 周志已注明"τ=0.25 由 dev 集选出，final-test 用冻结值"：是/否

### T2 · 分片断言
- 已改为与分片无关的前置检查、按分片那条已删：是/否
- 预检输出（应见"留出建筑 121 栋"）：

### T3 · 闸门语义
- attempted_change_rate 已实现并作为闸门；两个数都打印：是/否

### T4 · telemetry
- gating_applied_rate = （应 ≈1% 量级，不再是 0）

### T5 · stuck_max 诊断
- FBE 臂 stuck_max / p999 / stuck>10 =
- 判定：语义造成 / 非语义造成（→ 另立 issue）
- 定向重跑（若需要）：轨迹 + outcome 序列 + 退化触发步 =

### T6 · 完整 121 栋
- 每臂 episode/建筑/split/缺片 =
| 指标 | _d11_v2 | _d11_v3 (τ0.25) | _d11_v3_t50 |
|---|---|---|---|
| engineering_gates_ok | | | |
| nontrivial / changed / attempted_change | | | |
| penalty max / 平均 oracle 收益 | | | |
| gating_applied_rate | | | |
| stuck p99/p99.9/max/stuck>10 | | | |
- v3 vs FBE 建筑级 Δ + CI（**注意符号：正数 = v3 更好**）=
- v3 vs v2 建筑级增量 =
- α=0 精确复现 FBE：PASS/FAIL

### G1 自评（对照第五张卡 PART B）
| 判据 | 门槛 | 实测 | 结果 |
- 工程闸门 / 建筑级效应 / 门控内收益(≥+0.10) / 尾部(max≤30) / 退化触发率(1-3%)

### 打包
- grep 'sk-' / 包大小 / sha256 / **三个必带产物是否都在**
```

---

# 本卡不做的事

- ❌ 不跑 final-test（等 G1 过 + G2 考场合格）
- ❌ 不做扇区切分（第五张卡 S1 里那条，仍留在下一轮）
- ❌ 不因为 `stuck_max` 往策略上加新规则（T5 先看清楚）
- ❌ 不批量生成、不训练
- ❌ 不动 `group_of` / 冻结先验表（`48cd8df1…` 必须不变）
- ⚠ 报效应前先确认工程闸门；闸门不过时**只报数不下结论**

---

*关联：`UBUNTU_RUN_CARD_5_2026-08-01.md`（G1–G5 毕业标准在其 PART B）、
`DECISION_D10_HOLDOUT_2026-07-31.md`、`research_log_2026-W31.md` §32.3 / §33。*
