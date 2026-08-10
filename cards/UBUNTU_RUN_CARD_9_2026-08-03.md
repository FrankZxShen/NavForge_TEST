# Ubuntu 执行卡 · 第九张 · 2026-08-03

> **T1/T2 做得很干净，归因完全正确**：四臂 `stuck_max` 一起塌（v2 108→14、v3 79→19、FBE 16→16），
> `found_rate` 83.4→86.5%，`engineering_gates_ok = True` —— **项目第一次**。
> t9/t10 已进自测主链（43 项全 PASS），这一层以后不会再悄悄坏掉。
>
> **但 G1 的判定要更正：通过的是 `_d12_v2`，不是 `_d12_v3`。** 见 PART 0。
>
> 本卡是**路 A 的最后一张**：T1–T3 收尾，T4/T5 转向路 B 与路 C。
>
> **禁止**：批量生成、训练、跑 final-test、改 `group_of` / 冻结先验表。

---

# PART 0 · 🔴 G1 判定更正：过的是 v2

G1 的判据（第五张卡 PART B）是 **「至少一项主指标 95% CI 不跨 0 且方向为正」**。
回执用的是 `p < 0.05`。两者在这批数据上给出**相反**的答案：

**`d12_v3_vs_fbe` —— 七项 CI 全部跨 0：**

| 指标 | Δ | 95% CI | p |
|---|---|---|---|
| n_decisions | +0.296 | [**−0.018**, +0.594] | 0.0075 |
| total_regret_m | +0.399 | [**−0.195**, +0.968] | 0.0062 |
| mean_regret_m | +0.0046 | [**−0.0007**, +0.0100] | 0.023 |

**`d12_v2_vs_fbe` —— 有一项 CI 不跨 0：**

| 指标 | Δ | 95% CI | p |
|---|---|---|---|
| **n_decisions** | **+0.679** | **[+0.223, +1.121]** | **0.00037** |

CI 与 p 的分歧是真实且可解释的：bootstrap CI 打的是**建筑改善量的均值**，
Wilcoxon 打的是**秩**。分布重尾时，少数建筑的大幅恶化撑宽均值区间，
而秩检验仍能测到"多数建筑在改善"。

⇒ v3 的诚实表述是"**改善的建筑多于变差的建筑，但平均改善幅度与 0 不可区分**"。
v2 两个判据都过。**判据不能在看到结果之后从 CI 换成 p** ——
真要改判据，那是 PI 的决定，且必须在看结果之前改。

## 门控现在没有存在理由了

```
v2 vs FBE    n_decisions  +0.679  [+0.223, +1.121]   ← 唯一 CI 不跨 0
v3 vs FBE    n_decisions  +0.296  [−0.018, +0.594]
v3 vs v2     n_decisions  −0.383  [−0.750, −0.012]  p=0.0048   ← v3 显著劣于 v2
尾部          v2 max=14   <   v3 max=19
```

门控当初的全部正当性是"保尾部"。**检测器修好后，无门控的 v2 尾部反而更好。**
门控现在的账是：**花掉 56% 的效应，换来更差的尾部。**

还有一层逻辑一致性：门控阈值是从 `oracle_gain` 分桶符号定出来的，
而第七张卡的结论是"`oracle_gain` 是近视代理，不该做门限"。
回执自己引用这条来解释"门控内收益 +0.061 不应阻挡 G1"——
**既然那个代理不可信，建立在它上面的机制也该一并退役**，
不能只用它免责、不用它否定。

v3 唯一胜过 v2 的是 `mean_regret_m` +0.0103 [+0.0040, +0.0166]（CI 不跨 0）：
**每次决策质量更好，但决策更多**。与 §33.12 一致——语义的价值在探索顺序。

---

# T1 · 冻结 `_d12_v2` 为候选策略

- 记 commit + 参数 sha256 + `executor_version=6` + `semantic_prior_sha256=48cd8df1…`
- 冻结口径：`selection=semantic`（v2 scorer，max 聚合）、`alpha=1`、**无几何门控**
- `_d12_v3`（τ=0.50）保留为**已否定的消融**，与 `_d11_v3`（τ=0.25）并列记档
- **不要删任何 `_d11_*` / `_d12_*` 产物**

⚠ 冻结之后到 final-test 之前，**不许再动策略参数**。

---

# T2 · 确认臂：安全机构是不是免费的

v2 没有退化检测、没有 v3 的尾部处理，却拿到 `stuck_max=14`。
所以问题不是"要不要安全机构"，而是**"加上它要不要花钱"**。

跑一个只关几何门控、保留其余 v3 机制的臂：

```
semantic_v3  agg=max  gate=1e9(等于关闭)  α=1   _d13_v2safe
semantic_v3  agg=max  gate=1e9            α=0   _d13_v2safe_a0
```

`semantic_gate_m` 不在 `policy_compare._cross_batch_errors` 的 `shared` 列表里，
**`executor_version` 也不变（6）** ⇒ 可直接复用现有的 `_d12_fbe` 当基线，
**只需跑这两个臂，约 30 分钟。**

```bash
cd "$NAVFORGE_REPO/code"
for arm in "_d13_v2safe:" "_d13_v2safe_a0:0"; do
  tag="${arm%%:*}"; alpha="${arm#*:}"
  pids=()
  for i in $(seq 0 31); do
    ex=(); [ -n "$alpha" ] && ex+=(--semantic-alpha "$alpha")
    ( conda run -n sagenav python -u -m tools.stage_a.semantic_task \
        --semantics l1 --n-per-scene 30 --seed 0 --selection semantic_v3 \
        --semantic-aggregation max --semantic-gate-m 1e9 \
        --holdout-only --shard "$i" --n-shards 32 --tag "$tag" \
        "${ex[@]}" --skip-existing \
        > "$STAGE_A_DIR/log_census${tag}_s$i.txt" 2>&1 ) &
    pids+=($!)
  done
  fail=0; for p in "${pids[@]}"; do wait "$p" || fail=$((fail+1)); done
  [ "$fail" -ne 0 ] && { echo "[FAIL] $tag 有 $fail 个分片失败"; exit 1; }
done

OUT="$NAVFORGE_WORK/t2_v2safe"; mkdir -p "$OUT"
conda run -n sagenav python -m tools.stage_a.policy_compare \
  --out "$STAGE_A_DIR" --baseline _d12_fbe --treatment _d13_v2safe \
  --null _d13_v2safe_a0 --json-out "$OUT/v2safe_vs_fbe.json" \
  2>&1 | tee "$OUT/v2safe_vs_fbe.txt"

conda run -n sagenav python -m tools.stage_a.export_delivery_bundle \
  --stage-a-dir "$STAGE_A_DIR" --out-dir "$OUT/v2safe_vs_v2" \
  --baseline _d12_v2 --treatment _d13_v2safe --null ""
```

## 判读（三选一，别自己加第四种）

| 情况 | 结论 | 下一步 |
|---|---|---|
| `n_decisions` CI 仍在 [+0.22, +1.12] 附近**且**尾部不退化 | **安全机构免费** | `_d13_v2safe` 作最终候选 |
| 效应明显掉下来 | **退化检测也在伤害探索** | 用纯 `_d12_v2` |
| 尾部退化（`stuck_max > 30`） | 安全机构反而有害 | 停下报告 |

**硬不变式**：`gating_applied_rate` 必须为 **0.0%**（门控已关）；
`α=0` 精确复现 FBE；`penalty max` 不再受限（门控关了，这条不适用）。

---

# T3 · 周志：记检测器修复的影响面 + 门控退役

```markdown
### 33.15 EXP-2026W31-0XX · 检测器修复的影响面，与几何门控的退役

**修复内容**（见 §33.14）：`make_detector` 在成功半径内不查视线；
`line_of_sight` 近距离允许 1 个被挡采样点；`n_steps` 口径与 `keep_trajectory` 解耦。

**影响面（121 栋 × 6753，`_d11` → `_d12`）**：

| | _d11 | _d12 |
|---|---|---|
| `stuck_max` FBE / v2 / v3 | 16 / 108 / 79 | **16 / 14 / 19** |
| `found_rate` | 83.4% | **86.5%**（约 200 条"到了但没登记"被找回） |
| `nontrivial_decision_rate` | 53.9% | **85.3%**（语义传感器此前在系统性漏报近处物体） |
| `engineering_gates_ok` | False | **True（项目第一次）** |

**几何门控退役**：门控的正当性是"保尾部"。修复后无门控的 v2 尾部（14）
反而优于带门控的 v3（19），而门控要花掉 56% 的效应
（`n_decisions` +0.679 → +0.296，`v3 vs v2` = −0.383，CI [−0.750, −0.012]）。
且门控阈值是从 `oracle_gain` 分桶定的，而 §33.11 已判定该量是近视代理、
不应作门限 —— 建立在它上面的机制一并退役。

⚠ **G1 通过的是 `_d12_v2`（朴素 D8 语义策略，无门控），不是 `_d12_v3`。**
判据为"95% CI 不跨 0"；v3 七项 CI 全跨 0，v2 的 `n_decisions`
[+0.223, +1.121] 不跨 0。

**记账教训**：卡 2–卡 8 围绕几何门控做了六轮工作，而它之所以看起来必要，
是因为检测器缺陷制造了假的尾部灾难。**缺陷一修，最简单的那版策略反而毕业了。**
```

同时把 §33.11 / §33.12 的效应数字按 `_d12` 更新（此前标了"待更新"）。

---

# T4 · 进 G2：ProcTHOR 考场的设计决定（**需 PI 定案，不是实验**）

障碍已经查清，不是 bug 是数据性质：

```
n_near_per_candidate p90 = 1（HM3D 是 5）      每栋可用物体 15.9 个
实例级映射率 53.9%                             语义 changed 率 0.9%（HM3D 1.78%）
```

G2 的门槛（第五张卡）：生成世界 `nontrivial ≥ 40%` 且 `changed ≥ 1%`。
**加大房子数解决统计功效，但解决不了信号稀疏。** 三个选项：

| 选项 | 做法 | 代价 |
|---|---|---|
| **A** | 按"可用物体数"筛房（例如只取 ≥25 件可映射物体的） | 可用房子数下降，需先统计分布 |
| **B** | 保持全量，加大每栋 episode 数 + 房子数到 ≥500 | 只提功效不提信号密度；`changed` 仍可能 <1% |
| **C** | 放弃单一 final-test，改"HM3D dev + 生成世界"双报告，各自标注局限 | 诚实但拿不到无偏留出估计 |

**先做一件只读的事再定案**（几分钟，不需要 PI）：
统计 ProcTHOR 全量房子的"**可映射物体数**"分布，看选项 A 还剩多少房子。

```bash
cd "$NAVFORGE_REPO/code"
conda run -n sagenav python - <<'PY' | tee "$NAVFORGE_WORK/t4_density_dist.txt"
import glob, json, os, numpy as np
from tools.stage_a.holodeck_export import object_category, _detect_house_format
from tools.stage_a.semantic_prior import group_of
cnt = []
for p in sorted(glob.glob(os.environ["PROCTHOR_HOUSES"] + "/*.json")):
    if p.endswith("manifest.json"):
        continue
    h = json.load(open(p))
    if not isinstance(h, dict) or "objects" not in h:
        continue
    fmt = _detect_house_format(h)
    cnt.append(sum(1 for o in h["objects"] if group_of(object_category(o, fmt))))
c = np.asarray(cnt)
print("房子 %d 栋；可映射物体数 p10/p50/p90/max = %d/%d/%d/%d，均值 %.1f"
      % (len(c), *np.percentile(c, [10, 50, 90]).astype(int), c.max(), c.mean()))
for thr in (15, 20, 25, 30, 40):
    print("  >=%2d 件的房子：%4d 栋 (%.1f%%) —— 外推到 10k 约 %d 栋"
          % (thr, (c >= thr).sum(), 100.0*(c >= thr).mean(),
             int(10000 * (c >= thr).mean() * 0.717)))
PY
```

**把这份分布连同三个选项一起交回，由 PI 定案。** 本卡不替 PI 选。

---

# T5 · 🔴 路 C：G4 最小验证（**批量生成的真闸门，至今零进度**）

九张卡全在路 A 上。而按第五张卡的闸门链，**放量生成的闸门是 G4，不是 G1**。
`WORKFLOW_STAGE_A_v9.md` §5.3 自己写着这是"最关键、最可能不成立的一条"。

## 先回答一个问题，再谈量化

**Holodeck 到底有没有"改一条约束、其余不变"的接口？**

```bash
cd "$HOLODECK_ROOT"
conda run -n holodeck python -m ai2holodeck.main --help 2>&1 | tee "$NAVFORGE_WORK/t5_holodeck_help.txt"
grep -n "original_scene\|mode\|variant\|constraint" ai2holodeck/main.py | head -30
```

**把 `--help` 原样交回。** 这一步决定 G4 走哪条路：

| 路线 | 做法 | "其余不变"能不能成立 |
|---|---|---|
| **路线 1 · Holodeck 约束层** | 改一条约束让 LLM 重新生成 | ⚠ 生成是随机的，很可能不成立——**这正是要测的** |
| **路线 2 · house JSON 后处理** | 在**已生成**的 house JSON 上做确定性变换（挪一堵墙 / 封一扇门 / 加一个 decoy） | ✅ **按构造成立**，编辑区域外逐格相同 |

⚠ 路线 2 **不违反 D7**：D7 否掉的是"自建**生成器**"，而路线 2 不生成房子，
只编辑别人生成的房子——`world_dsl.py` 的思路用在 Holodeck 的输出上。
如果路线 1 测出来 IoU 很低，**路线 2 是唯一能做因果实验的路**，应当立刻转向。

## 量化：非目标区域的可通行栅格 IoU

无论走哪条路线，判据一样（第五张卡 G4）：**非编辑区域 IoU ≥ 0.90**。

```bash
conda run -n sagenav python - <<'PY'
import json, sys, numpy as np
from tools.stage_a.holodeck_export import export_house
A = export_house(json.load(open(sys.argv[1])), furniture_blocks=True)
B = export_house(json.load(open(sys.argv[2])), furniture_blocks=True)
cell = A["cell"]
assert abs(cell - B["cell"]) < 1e-9, "cell 不一致"
# 对齐到公共世界坐标网格
o = (min(A["origin"][0], B["origin"][0]), min(A["origin"][1], B["origin"][1]))
def place(ex):
    g = np.zeros((0, 0), bool)
    f = ex["free"]
    di = int(round((ex["origin"][0] - o[0]) / cell))
    dj = int(round((ex["origin"][1] - o[1]) / cell))
    return f, di, dj
fa, ia, ja = place(A); fb, ib, jb = place(B)
H = max(ia + fa.shape[0], ib + fb.shape[0]); W = max(ja + fa.shape[1], jb + fb.shape[1])
GA = np.zeros((H, W), bool); GB = np.zeros((H, W), bool)
GA[ia:ia+fa.shape[0], ja:ja+fa.shape[1]] = fa
GB[ib:ib+fb.shape[0], jb:jb+fb.shape[1]] = fb
inter = (GA & GB).sum(); union = (GA | GB).sum()
print("全图 IoU = %.4f   (A free=%d, B free=%d, 交=%d, 并=%d)"
      % (inter / max(union, 1), GA.sum(), GB.sum(), inter, union))
print("⚠ 这是**全图** IoU。G4 判据是**非编辑区域** IoU >= 0.90 —— "
      "请同时给出编辑区域的世界坐标框，并报框外的 IoU。")
PY
```

## 本轮 G4 只要三个数

1. `--help` 里到底有没有受控编辑入口
2. **一次**受控改动的全图 IoU（这算第 2 个明确记账的单场景 smoke，仍在"最多 3 个"的额度内）
3. 编辑区域框外的 IoU

**一天就能知道 G4 成不成立，而它决定后面几个月的方向。**
若路线 1 的框外 IoU 明显 < 0.90，请**立刻报回来**——那意味着要转路线 2，
而路线 2 的第一步是列出"我们能确定性实现的旋钮清单"（decoy 最优先，见 idea v7 §9.3）。

---

# 回执格式

```markdown
## 执行卡 9 · 回执

### PART 0
- G1 判定已更正为"通过的是 _d12_v2"：是/否

### T1 · 冻结
- commit / 参数 sha256 / executor_version / prior sha =
- 冻结口径：selection=semantic, alpha=1, 无几何门控 —— 确认：

### T2 · 确认臂 _d13_v2safe
| 指标 | _d12_v2（无安全机构） | _d13_v2safe（有） |
|---|---|---|
| engineering_gates_ok | True | |
| n_decisions Δ + CI vs FBE | +0.679 [+0.223,+1.121] | |
| total_regret Δ + CI | +0.476 [−0.269,+1.215] | |
| stuck p99 / max / >10 | 1 / 14 / 1 | |
| gating_applied_rate（必须 0.0%） | — | |
| 退化触发率 | — | |
| α=0 精确复现 FBE | — | |
- 三选一判读结论 =

### T3 · 周志
- §33.15 已写 / §33.11 §33.12 已按 _d12 更新：

### T4 · G2 设计决定
- 可映射物体数分布（p10/p50/p90/mean）=
- 各阈值下剩余房子数 =
- 提交 PI 的建议选项 =

### T5 · G4 最小验证
- Holodeck --help 的受控编辑入口（原样粘贴）=
- 走的路线：1 / 2
- 全图 IoU = ；编辑框外 IoU =
- G4 初判：可能成立 / 需转路线 2 / 需要更多信息

### 打包
- grep 'sk-' / 包大小 / sha256
```

---

# 本卡不做的事

- ❌ 不跑 final-test（等 T4 的 PI 定案）
- ❌ 不再调策略参数（`_d12_v2` 冻结后不动）
- ❌ **不做 `generate_multi_scenes` / `generate_variants` / 大 query file**
  （T5 只允许 **1 次**明确记账的受控改动 smoke）
- ❌ 不批量生成、不训练
- ❌ 不动 `group_of` / 冻结先验表（`48cd8df1…` 必须不变）
- ⚠ T2 若出现第四种情况（不在三选一里），停下报告，不要自行解释

---

*关联：`UBUNTU_RUN_CARD_8_2026-08-03.md`、`UBUNTU_RUN_CARD_5_2026-08-01.md`（G1–G5 毕业标准在其 PART B）、
`WORKFLOW_STAGE_A_v9.md` §5.3、`logs/idea.md` §9.3、`research_log_2026-W31.md` §33。*
