# Ubuntu 执行卡 · 第四张 · 2026-07-31

> **上一张卡的复盘**：A1–A4 全部做成，v3 实现质量很好（门控定义正确、退化检测带
> `t>=20` 保护、阈值用了规定的标定方法、α=0 与 FBE 逐指标相同、`executor_version`
> 已从 2 升到 3）。A2 的同 50 栋 FBE 对照做得尤其干净。
>
> **本卡四项**：N1 是主线（v3 在 HM3D 上的开发），N2 是 **final-test 的闸门**，
> N3 补记账，N4 一个决定。N1 和 N2 可并行。
>
> **禁止**：批量生成、训练、跑 final-test、改 `group_of` / 冻结先验表。

```bash
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export STAGE_A_DIR="$NAVFORGE_REPO/out_stage_a/stage_a"
export PROCTHOR_HOUSES="$NAVFORGE_WORK/procthor_houses"
```

---

# 0 · 三处接口不匹配，先修（15 分钟，不修 N1 会静默出空结果）

## 0a · 🔴 尾部闸门抓不住它被设计来抓的那件事

我用真实的 W4 语义臂数据（6753 条）验了你们新加的两道闸门：

```
p99   = 2.0      p99.9 = 5.5      max = 108      stuck>10 占比 = 0.074%
新闸门 p99.9 <= 20      →  PASS
新闸门 stuck>10 <= 1%   →  PASS
```

**那条 108 次卡停的 episode 从两道新闸门底下大摇大摆走过去了。**

原因是数学上的：6753 条里的 1 条 = 0.015%，**任何基于百分位的闸门都看不见单条灾难**。
`per_building_worst20` 你们算了，但它只进了返回字典，没进 `checks`，**不是闸门是报表**。

### 要改成什么

加一条**绝对上限**闸门（百分位闸门留着，它们防的是另一类问题）。阈值请用经验值定，
不要拍：

```
FBE 臂（HM3D 121 栋）  max = 16
ProcTHOR FBE 50 栋      max = 17
HM3D W1 修复后执行体    max = 62
```

**验收判据（这条比阈值本身重要）**：改完之后，把新闸门跑在 `_d8v2_sem` 上，
**必须 FAIL**。一道抓不住已知失败的尾部闸门不算尾部闸门。
请在回执里贴出"新闸门在 `_d8v2_sem` 上 FAIL"的那一行输出。

⚠ 顺带确认一件事：新闸门加进 `census_merge.health()` 后会**追溯作用于旧产物**。
我已经验过 `_d8v2_*` 在 p99.9 / stuck>10 两条下仍然 PASS，所以 §33.1「四道闸门全 PASS」
不受影响。但加了绝对上限之后**会变**——那时要在 §33.1 补一句
「按 v3 的尾部闸门重判，d8v2 语义臂不合格」，**不要偷偷让它继续显示 PASS**。

## 0b · `policy_compare` 会拒绝 v3 臂

`policy_compare.py:188` 与 `:199` 硬校验 `selection == "semantic"`：

```python
if t.get("selection") != "semantic":
    errors.append("treatment selection 不是 semantic: %r" % t.get("selection"))
```

v3 臂的 `selection` 是 `semantic_v3` ⇒ `engineering_gates_ok=False`。
**把这两处放宽成 `in ("semantic", "semantic_v3")`，不要删掉检查。**

## 0c · 我那两个脚本在 v3 上会返回空（已修好，随卡附带）

`w4_cost_penalty.py` 和 `export_delivery_bundle.py` 里都写着
`if d.get("rule") != "semantic": continue`，而 v3 的 `rule` 是 `semantic_v3`
⇒ 两个脚本会**静默返回 0 条决策**。**这是我的疏漏**，已改成
`SEMANTIC_RULES = ("semantic", "semantic_v3")`，用随卡附带的新版覆盖。

---

# N1 · 主线：v3 在 HM3D 上的开发（121 栋，dev-only）

`FrontierBody.version` 已从 2 升到 3，而 `policy_compare._cross_batch_errors`
硬校验跨臂 `executor_version` 相同 ⇒ **旧的 `_d8v2_*` 不能与新臂混用，四个臂全部重跑。**
32 分片下每臂约 15 分钟，总计约 1 小时。

## 四个臂

```
nearest_to_agent          α=—    _d9v3_fbe        几何基线
semantic       (v2)       α=1    _d9v3_semv2      旧 scorer，用来隔离 v3 的增量
semantic_v3               α=1    _d9v3_sem        本轮的主角
semantic_v3               α=0    _d9v3_sem_a0     实现对照，必须精确复现 FBE
```

```bash
cd "$NAVFORGE_REPO/code"
for arm in "nearest_to_agent::_d9v3_fbe" \
           "semantic::_d9v3_semv2" \
           "semantic_v3::_d9v3_sem" \
           "semantic_v3:0:_d9v3_sem_a0"; do
  sel="${arm%%:*}"; rest="${arm#*:}"; alpha="${rest%%:*}"; tag="${rest##*:}"
  echo ">>> $sel alpha=${alpha:-default} tag=$tag"
  pids=()
  for i in $(seq 0 31); do
    aarg=(); [ -n "$alpha" ] && aarg=(--semantic-alpha "$alpha")
    ( conda run -n sagenav python -u -m tools.stage_a.semantic_task \
        --semantics l1 --n-per-scene 30 --seed 0 --selection "$sel" \
        --holdout-only --shard "$i" --n-shards 32 --tag "$tag" \
        "${aarg[@]}" --skip-existing \
        > "$STAGE_A_DIR/log_census${tag}_s$i.txt" 2>&1 ) &
    pids+=($!)
  done
  fail=0; for p in "${pids[@]}"; do wait "$p" || fail=$((fail+1)); done
  [ "$fail" -ne 0 ] && { echo "[FAIL] $tag 有 $fail 个分片失败，停止"; exit 1; }
done
```

## 四组对比

```bash
OUT="$NAVFORGE_WORK/n1_v3_dev"; mkdir -p "$OUT"

# ① 主结果：v3 vs FBE（需要 0b 的放宽）
conda run -n sagenav python -m tools.stage_a.policy_compare \
  --out "$STAGE_A_DIR" --baseline _d9v3_fbe --treatment _d9v3_sem \
  --null _d9v3_sem_a0 --json-out "$OUT/v3_vs_fbe.json" \
  2>&1 | tee "$OUT/v3_vs_fbe.txt"

# ② 复现性 sanity：v2 vs FBE，应当复现 §33.2（±噪声）
conda run -n sagenav python -m tools.stage_a.policy_compare \
  --out "$STAGE_A_DIR" --baseline _d9v3_fbe --treatment _d9v3_semv2 \
  --null "" --json-out "$OUT/v2_vs_fbe.json" 2>&1 | tee "$OUT/v2_vs_fbe.txt"

# ③ v3 相对 v2 的增量（建筑级；export_delivery_bundle 不做 selection 校验）
conda run -n sagenav python -m tools.stage_a.export_delivery_bundle \
  --stage-a-dir "$STAGE_A_DIR" --out-dir "$OUT/v3_vs_v2" \
  --baseline _d9v3_semv2 --treatment _d9v3_sem --null ""

# ④ 异质性：v2 与 v3 各导一份，比的是**极差分布**不是"完全相同"的比例
conda run -n sagenav python -m tools.stage_a.export_delivery_bundle \
  --stage-a-dir "$STAGE_A_DIR" --out-dir "$OUT/het_v2" --treatment _d9v3_semv2 \
  --baseline "" --null ""
conda run -n sagenav python -m tools.stage_a.export_delivery_bundle \
  --stage-a-dir "$STAGE_A_DIR" --out-dir "$OUT/het_v3" --treatment _d9v3_sem \
  --baseline "" --null ""

# ⑤ 门控是否真的生效
conda run -n sagenav python -m tools.stage_a.w4_cost_penalty \
  --stage-a-dir "$STAGE_A_DIR" --treatment _d9v3_sem \
  --out-dir "$OUT/penalty_v3" 2>&1 | tee "$OUT/penalty_v3.txt"
```

## ⚠ 判读纪律：④ 里那个指标是个陷阱

我上一张卡要求"验证 `homogeneous_decision_rate` 下降"。**两点更正**：

1. **那条离线验证做不到**——重算 v3 乘数需要每次决策观测到的物体**类别与坐标**，
   而 W4 产物只存了计数（`n_seen_semantic_objects`）。所以只能靠这次配对重跑来看。
   这是我上一张卡的指令错误。
2. **`homogeneous_decision_rate` 会平凡地掉到接近 0**——v3 用距离加权软聚合，
   浮点数几乎不产生精确相等。**它降到 0 不能证明任何事。**

**真正要看的是 `multiplier_spread_max_over_min` 的分布**（`het_v2` / `het_v3` 两份
JSON 里都有）。v2 的基线是：`p50=1.0, p90=1.99, p99=4.65`。
v3 若只是把 `p50` 从 1.0 挪到 1.02，那是浮点噪声，不是机制修好了 ——
**要看 p50/p90 有没有实质抬升，以及 `changed_rate_given_heterogeneous` 有没有上去。**

## ⑤ 的硬不变式

v3 的几何门控写死在 `penalty > 0.5` 就回退 FBE ⇒
**`w4_cost_penalty` 在 `_d9v3_sem` 上报的 `penalty_m` 最大值必须 ≤ 0.5**。
超过 0.5 说明门控漏了，**停下报告，不要继续解读效果**。

## N1 要回报的

| | v2 (`_d9v3_semv2`) | v3 (`_d9v3_sem`) |
|---|---|---|
| 建筑级 Δreached / ΔSPL / Δn_decisions / Δmean_regret + 95%CI | | |
| nontrivial / changed 率 | | |
| `multiplier_spread` p50 / p90 / p99 | 1.00 / 1.99 / 4.65 | |
| `changed_rate_given_heterogeneous` | 3.91% | |
| penalty max（v3 必须 ≤ 0.5） | — | |
| 门控介入次数（`_last_gating_applied`） | — | |
| 退化回退触发的 episode 数 / 触发中位步数 | — | |
| stuck p99 / p99.9 / max / stuck>10 条数 | | |
| α=0 精确复现 FBE | — | PASS / FAIL |

**所有 HM3D 数字一律标注 `dev-only`**（D10 选项 A）。

---

# N2 · 查清 ProcTHOR 的语义信号密度为什么只有 HM3D 的三分之一 🔴

**这是 final-test 的闸门，不做完不能跑 final-test。**

清掉目标泄漏之后的事实：

| | HM3D 121 栋 | ProcTHOR 50 栋 |
|---|---|---|
| nontrivial | 53.9% | **19.4%** |
| changed | 1.78% | **0.9%** |

叠加 R2 已经证明的"生成世界在选路难度上系统性偏易"，**如果 v3 在那里测出"没差别"，
我们将无法区分"v3 不行"和"考场听不见"** —— 那会是这个项目第四次踩同一个坑
（EXP-041 缺陷不报错、EXP-046 通道饿死、A1 目标泄漏）。

**好消息：不用重跑。** `procthor_semantic_v2.json` 里已经有全部原料。

```bash
cd "$NAVFORGE_REPO/code"
conda run -n sagenav python - <<'PY' | tee "$NAVFORGE_WORK/n2_density.txt"
import json, numpy as np, os
W = os.environ["NAVFORGE_WORK"]
d = json.load(open(W + "/r3_acceptance_v2/procthor_semantic_v2.json"))
rows = d["rows"]
near, seen, ncand, spread = [], [], [], []
for r in rows:
    for x in r.get("decision_regrets", []):
        if x.get("rule") not in ("semantic", "semantic_v3"):
            continue
        c = x.get("candidates") or []
        if len(c) < 2:
            continue
        seen.append(float(x.get("n_seen_semantic_objects", 0)))
        ncand.append(len(c))
        m = np.array([float(y.get("semantic_multiplier", 1.0)) for y in c])
        m = m[np.isfinite(m) & (m > 0)]
        if m.size >= 2:
            spread.append(float(m.max() / m.min()))
        for y in c:
            near.append(float(y.get("semantic_n_near", 0)))
def q(a, name, ref):
    a = np.asarray(a, float)
    print("%-34s p50=%6.2f p90=%6.2f mean=%6.2f   | HM3D: %s"
          % (name, np.percentile(a,50), np.percentile(a,90), a.mean(), ref))
q(near,  "n_near_per_candidate",            "p50=0  p90=5  mean=1.50")
q(seen,  "n_seen_objects_per_decision",     "p50=1  p90=5  mean=1.97")
q(ncand, "n_candidates_per_decision",       "p50=9  p90=16 mean=9.50")
q(spread,"multiplier_spread(max/min)",      "p50=1.00 p90=1.99 mean=1.32")
PY
```

再补一个"密度的分子"——**多少物体实例能进语义通道**（不是多少类别）：

```bash
conda run -n sagenav python - <<'PY'
import glob, json, os
from tools.stage_a.holodeck_export import object_category, _detect_house_format
from tools.stage_a.semantic_prior import group_of
tot = mapped = 0; n = 0
for p in sorted(glob.glob(os.environ["PROCTHOR_HOUSES"] + "/*.json"))[:60]:
    if p.endswith("manifest.json"): continue
    h = json.load(open(p))
    if not isinstance(h, dict) or "objects" not in h: continue
    n += 1
    fmt = _detect_house_format(h)
    for o in h["objects"]:
        tot += 1
        if group_of(object_category(o, fmt)): mapped += 1
print("%d 栋：物体实例 %d，其中能映射到功能组 %d (%.1f%%)，每栋可用物体 %.1f 个"
      % (n, tot, mapped, 100.0*mapped/max(tot,1), mapped/max(n,1)))
PY
```

**判读**：把 19.4% 的缺口拆到下面四项上，哪一项是主因就治哪一项。

| 候选原因 | 看哪个数 |
|---|---|
| 每栋可用物体太少 | 上面第二段的"每栋可用物体数" |
| 41% 的类别仍映射不到功能组 | `group_coverage` 58.8% 的补集 |
| 小房间里 LOS 遮挡更频繁 | `n_near_per_candidate` 相对 HM3D 的落差 |
| 物体摆放更聚集 ⇒ 候选间更同质 | `multiplier_spread` 相对 HM3D 的落差 |

**只做诊断，先别改。** 拿到分解结果再定 final-test 怎么办
（可能的出路：换更大的房子子集 / 提高每栋 episode 数 / 承认功效不足并改用 HM3D dev + 生成世界双报告）。

---

# N3 · 补记账

周志停在 §33.7，两件该记的没记。

## §33.8 · A1 的目标泄漏（请给独立 EXP 编号）

```markdown
### 33.8 EXP-2026W31-0XX · ⚠ 生成世界语义传感器的目标泄漏（发现即修复）

`holodeck_rollout.py` 为生成世界新写的 `_sensor` 绕过了
`semantic_task.make_semantic_sensor:156-190` 明写的两条纪律：
① 排除目标类别、② 视线遮挡。⇒ 目标物体自己被报进语义通道，
`SemanticScorer` 拿到 `lift(目标组|目标组)`（对角 2.0–4.0，全表最强）
施加在目标真实位置附近的 frontier 上 —— **语义通道变成了目标信标**。
泄漏窗口 = detector 量程 3 m 到语义量程 5 m 的环带，且无遮挡时可穿墙。

| ProcTHOR 50 栋 | 修复前 | 修复后 |
|---|---|---|
| nontrivial | 44.9% | 19.4% |
| changed | 3.0% | 0.9% |

**修复后活跃度只剩三分之一，且这是在 A4 把 group_coverage 从 32.4% 提到 58.8%
之后测的** ⇒ 此前报告的生成世界语义活跃度里，**至少三分之二是目标信标**。

与 EXP-041（缺陷不报错只污染统计）、EXP-046（通道饿死被当成 null result）同类：
**看起来在测 A，实际测的是 B。**
```

## §33.9 · v3 的实现

要写进去的：`SemanticScorerV3`（距离加权软聚合，`w=1/(1+d)`，clip 到 [0.25,4.0]）、
几何门控 `penalty>0.5 → 回退 FBE`、退化检测（`n_replans/t > 0.50` 且 `t>=20`，一次性不可逆）、
`FrontierBody.version 2→3`、尾部闸门、以及 **0a 的结论：现有两道尾部闸门抓不住 108**。

## 顺带

§33.7 表里"生成世界 rollout 非平凡率/改变率"那行还写着"见 R3 ⑤"，
数字已变（44.9/3.0 → 19.4/0.9），请填实。

---

# N4 · 一个决定：Holodeck 要不要留在验收路径上

事实：Holodeck 单场景两次测下来 `changed` 都是 **0.0%**（234 次决策、89 次决策各一次）。
`nontrivial` 有 53.8%，说明通道是活的，只是从没翻转过任何选择。
1 栋房、1 个房间，**样本量根本不足以说明任何事**——按 HM3D 的 1.78% 只期望约 4 次。

**我的建议：把 Holodeck 从统计验收路径上摘掉，只保留 ProcTHOR。**
理由：Holodeck 的价值在**受控改动**（"改一条约束、其余尽量不变"，`WORKFLOW_STAGE_A_v9.md`
§5.3 第 4 条），那是 paired-intervention harness 的能力，不是统计量。
拿 1 栋房去凑统计功效没有意义。

**请回一句：同意摘掉 / 还是再造 2 栋**（清单允许"最多 3 个明确记账的单场景 smoke"）。

---

# 回执格式

```markdown
## 执行卡 4 · 回执

### 0 · 接口修正
- 0a 绝对上限闸门阈值 = ；**在 _d8v2_sem 上 FAIL 的输出行**：
- 0a §33.1 是否补了"按 v3 尾部闸门重判 d8v2 不合格"：
- 0b policy_compare 已放宽为 in ("semantic","semantic_v3")：是/否
- 0c 两个脚本已用新版覆盖：是/否

### N1 · v3 dev（HM3D 121 栋，dev-only）
- 四臂 episode 数（应各 6753）/ 分片完整：
- ① v3 vs FBE：engineering_gates_ok= ；Δreached / ΔSPL / Δn_decisions / Δmean_regret + CI：
- ② v2 vs FBE 是否复现 §33.2：
- ③ v3 vs v2 建筑级增量：
- ④ multiplier_spread p50/p90/p99：v2= 1.00/1.99/4.65 → v3=
     changed_rate_given_heterogeneous：v2= 3.91% → v3=
- ⑤ penalty max（必须 ≤ 0.5）= ；门控介入次数=
- 退化回退 episode 数 / 触发中位步数 =
- stuck p99 / p99.9 / max / stuck>10 条数 =
- α=0 精确复现 FBE：PASS / FAIL

### N2 · ProcTHOR 语义密度分解
- n_near_per_candidate  p50/p90/mean = （HM3D 0 / 5 / 1.50）
- n_seen_per_decision   p50/p90/mean = （HM3D 1 / 5 / 1.97）
- n_candidates          p50/p90/mean = （HM3D 9 / 16 / 9.50）
- multiplier_spread     p50/p90/mean = （HM3D 1.00 / 1.99 / 1.32）
- 每栋可用物体数 / 实例级映射率 =
- 主因判定 =

### N3 · 记账
- §33.8（泄漏，EXP 号= ）/ §33.9（v3）/ §33.7 数字已填实：

### N4
- Holodeck 摘掉 / 再造 2 栋：

### 打包
- grep 'sk-' / 包大小 / sha256：
```

---

# 本卡不做的事

- ❌ **不跑 final-test**（等 N2 的分解结果）
- ❌ 不动 `group_of` / `semantic_prior.py` / 冻结先验表（`48cd8df1…` 必须不变）
- ❌ 不批量生成、不训练
- ❌ N2 只诊断，先别改
- ⚠ 照实报退出码与闸门结论；`[FAIL]` 就写 `[FAIL]`

---

*关联：`UBUNTU_RUN_CARD_3_2026-07-31.md`、`DECISION_D10_HOLDOUT_2026-07-31.md`、
`research_log_2026-W31.md` §33。*
