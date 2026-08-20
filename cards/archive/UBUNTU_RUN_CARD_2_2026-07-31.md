# Ubuntu 执行卡 · 第二张 · 2026-07-31

> **上一张卡的复盘**：R1 干得很好，拿到了本项目第一个明确为正的语义结果；
> R3 代码写对了（我已独立验过）；R2 没跑；周志 §33 写了但有三处要改。
> **本卡 = 三处修正（C1–C3）+ 补跑 R2 + 补做 R3 验收。**
> 全部不需要 PI 拍板，预计半天内完成。
>
> **禁止**：批量生成、训练、重跑 W4 三臂、改冻结先验、改 `group_of`。

```bash
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export STAGE_A_DIR="$NAVFORGE_REPO/out_stage_a/stage_a"
export PROCTHOR_HOUSES="$NAVFORGE_WORK/procthor_houses"
export HOLODECK_ONE_DIR="$NAVFORGE_WORK/holodeck_smoke/a_simple_accessible_living_roo"
```

---

# C · 三处必须修正的结论

## C1 · 几何门控阈值：1.0 m → **0.5 m** 🔴

周志 §33.4 写的是「净 oracle 收益在 τ=1.0 m 处由正转负 → 建议阈值 1.0 m」。
**决策规则用错了：该看边际桶，不是累计曲线。**

累计曲线要到 τ≈1.1 才穿零，但那是因为 [0, 0.5) 那段的盈余还在垫底。
你们自己那张分箱表（`console.log` 里就在门控曲线上面）已经写清楚了：

```
[0.00, 0.25)  n=1159  平均 +0.230   净 +266.0
[0.25, 0.50)  n= 732  平均 +0.192   净 +140.5
[0.50, 1.00)  n=1024  平均 −0.317   净 −325.0   ← 这一段本身是亏的
[1.00, 2.00)  n= 812  平均 −1.009   净 −819.0
```

我按 0.05 m 细扫了一遍 `w4_changed_decisions.csv`：

```
τ=0.40  保留 37.1%  净 +361.3 m
τ=0.50  保留 42.8%  净 +406.4 m   ← 最优
τ=0.70  保留 53.7%  净 +275.4 m
τ=1.00  保留 65.9%  净  +81.4 m   ← 你们的建议
τ=1.20  保留 70.7%  净  −78.3 m
```

**τ=1.0 比 τ=0.5 少赚 325.0 m —— 正好等于 [0.50, 1.00) 那一段的亏损。**
把一段确定亏钱的区间放进来，只是在拿前面的盈余填它。

⚠ **为什么这条必须先改再写代码**：如果照 1.0 m 实现 v3，跑出来大概率还是"没改善"，
然后我们会把一个真结论（语义在平局时有效）误判成"语义没用"。
这与 EXP-046「通道饿死被当成 null result」是同一类事故。

> **v3 第 ① 项写：`penalty > 0.5 m 时不允许语义改写 FBE 的选择`。**
> `penalty = chosen 候选的部分图路径代价 − 全部候选中的最小部分图路径代价`。

## C2 · 删掉「最小观察数门控 ≥2」🟡

周志 §33.5 第 ② 项建议「看见 ≥2 个物体才启用语义乘数」。我按已见物体数分层查过，
**四层全是负的**，只是越多越不亏：

```
seen ≤1   n=1215  平均 oracle 收益 −0.831   赚的比例 42.6%
seen =2   n= 987  平均 −0.432   45.2%
seen 3-4  n=1115  平均 −0.374   48.4%
seen ≥5   n=1104  平均 −0.361   45.1%
```

叠加到几何门控上之后：

| 门控 | 保留 | 平均收益 | **净收益** |
|---|---|---|---|
| `penalty≤0.5` | 1891 | +0.215 | **+406.4 m** |
| `penalty≤0.5` 且 `seen≥2` | 1384 | +0.256 | **+354.5 m** |
| `seen≥2` 单独 | 3206 | −0.387 | −1241.0 m |

**加上它每次改变的质量略升，但总收益反降 51.9 m** —— 它砍掉的 507 次里有一批是赚的。
观察数门控不挣钱，**从 v3 必做项里删掉**；要留就留作消融项，别写进冻结策略。

## C3 · 周志 §33 的三处回写

### §33.4 结尾两行替换为：

```markdown
- **净 oracle 收益的最优门控在 τ=0.5 m**（保留 42.8% 的改变，净 +406.4 m）。
  边际桶 [0.50, 1.00) 本身净亏 −325.0 m，故不应纳入；
  τ=1.0 m 的累计值虽仍为正（+81.4 m），是被 [0, 0.5) 的盈余垫起来的。
- **建议 v3 几何门控阈值 = 0.5 m**（判据取边际桶变号处，不取累计曲线穿零处）。
```

### §33.5 第 ② 项替换为：

```markdown
2. ~~最小观察数门控（≥2）~~ —— 按已见物体数分层，四层平均 oracle 收益全为负
   （−0.83 / −0.43 / −0.37 / −0.36）；叠加到 penalty≤0.5 上后净收益由
   +406.4 m 降至 +354.5 m。**不挣钱，降为消融项。**
```

### §33.4 新增一段（`00712` 的因果修正）：

```markdown
### 33.4b ⚠ max stuck=108 的因果链需要修正

`w4_diagnosis.md` 写"语义选了 +60% 代价的 frontier → 被带入不可达区域"。
`w4_changed_decisions.csv` 里那次分歧的实测是：

    penalty_m = 3.16    oracle_gain_m = **+3.47**（正的）
    chosen_multiplier = 1.0（被降权的是 FBE 那个候选）  n_seen = 1

**按全图 oracle，语义选的那个 frontier 反而更近。** 所以灾难不是"选了个更差的目标"，
而是"为此多走 3 m 未探索路段，撞上部分图里没有的障碍，执行体补图循环开始打转" ——
这更接近 EXP-041 那一类，而非"语义过校正"。

结论不变（0.5 m 门控能挡掉这次，3.16 > 0.5），但**门控的作用要重新表述**：
它规避的是**长距离未知路段的风险**，不是提高选择准确率。
这直接影响 v3 第 ③ 项退化检测的设计方向。
```

### §33.7 收敛为可核对的表述（等 R3 验收跑完再填）：

```markdown
### 33.7 ISSUE-A 修复（EXP-2026W31-049）

| 检查 | 修复前 | 修复后 |
|---|---|---|
| Holodeck 伪类别数 / 物体数 | 22 / 24 | （填） |
| 每类别物体数 | 1.09 | （填） |
| assetId 拆分率 | 25.0% | （填） |
| 功能组覆盖率 | 22.7% | （填） |
| ProcTHOR 侧 ①②③ | — | 逐字节相同 / 有变化（填） |
| 300 栋 selftest | — | （填） |
| 生成世界 semantic rollout 非平凡率 / 改变率 | 从未测过 | （填） |
| semantic_prior_sha256 | 48cd8df1… | （填，必须不变） |
```

---

# R2 · 家具 on/off 受控重跑（上一张卡没做）

§33.6 目前只有一句"见 R2 回执"，而回执不存在。这条命令是分钟级的。

**为什么要**：现有的"家具补上 2/3 难度差距"是混杂对照 ——
无家具臂 215 栋 × 30 episode，家具臂 300 栋 × 10 episode，房子集合和每栋条数都不同。

```bash
cd "$NAVFORGE_REPO/code"
OUT="$NAVFORGE_WORK/w3a_furniture_ab"; mkdir -p "$OUT"

conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.holodeck_rollout \
  --houses-dir "$PROCTHOR_HOUSES" --n-houses 300 --n-per-house 10 --seed 0 \
  --out "$OUT/w3a_ab_furniture_on.json" 2>&1 | tee "$OUT/log_on.txt"

conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.holodeck_rollout \
  --houses-dir "$PROCTHOR_HOUSES" --n-houses 300 --n-per-house 10 --seed 0 \
  --no-furniture \
  --out "$OUT/w3a_ab_furniture_off.json" 2>&1 | tee "$OUT/log_off.txt"

conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.export_delivery_bundle \
  --stage-a-dir "$STAGE_A_DIR" --out-dir "$NAVFORGE_WORK/w3a_ab_summary" \
  --baseline "" --treatment "" --null "" \
  --extra-rollout "$OUT/w3a_ab_furniture_on.json" \
                  "$OUT/w3a_ab_furniture_off.json"
```

> 汇总命令会打印 4 行 `[缺] …w3a_procthor_*.json`，那是在找默认产物，**属预期输出，退出码 0**。

**两条必须一起写进结论的限制**：

1. `build_episodes` 从 `free` 栅格采起点、`_snap_to_free` 定目标，而 `free` 依赖
   `furniture_blocks` ⇒ **两臂 episode 不逐条相同**。这是**按房子配对**，不是按 episode 配对。
2. 已有家具臂的 `stuck_p99 = 10.0`，而健康闸门是 `p99 <= 10` —— **正好卡在边界过关**。
   若 A 臂这次 > 10，**不要下调阈值让它过**，报回来再议。

---

# R3 · ISSUE-A 验收（代码已对，缺证据）

我已在 mac 上用你们的 `holodeck_export.py` 独立验过 Holodeck 侧，**[PASS] 退出码 0**：

```
伪类别 22 → 15      每类别物体数 1.09 → 1.60      ✅
拆分率     25% → 6.2%                             ✅
功能组覆盖率 22.7% → 53.3%                        ✅
```

**顺带说明：上一轮那个 `[FAIL] ② 拆分率 6.2%` 是我的判据定错了，不是你们的 bug。**
`577431a070b1…` 同时是 `coffee table` 和 `side table` —— Holodeck 合法地让一个资产
担两个语义角色，两者都对。我已把 `MAX_SPLIT_RATE` 从 `0.0` 放宽到 `0.10`，
并把你们的 `_detect_house_format` 合并进了复现脚本（**用随卡附带的新版覆盖旧版**）。

还缺四项证据：

```bash
cd "$NAVFORGE_REPO/code"
AC="$NAVFORGE_WORK/r3_acceptance"; mkdir -p "$AC"

# ① Holodeck 侧：应当 PASS，退出码 0
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.repro_holodeck_category \
  --houses-dir "$HOLODECK_ONE_DIR" --show-categories \
  --json-out "$AC/repro_holodeck_after.json" 2>&1 | tee "$AC/repro_holodeck_after.txt"

# ② ProcTHOR 零回归：与修复前逐字节比对 ①②③ 三项
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.repro_holodeck_category \
  --houses-dir "$PROCTHOR_HOUSES" --limit 50 \
  --json-out "$AC/repro_procthor_after.json" 2>&1 | tee "$AC/repro_procthor_after.txt"

git -C "$NAVFORGE_REPO" stash            # 临时退回修复前的 holodeck_export.py
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.repro_holodeck_category \
  --houses-dir "$PROCTHOR_HOUSES" --limit 50 \
  --json-out "$AC/repro_procthor_before.json" > /dev/null
git -C "$NAVFORGE_REPO" stash pop

python - <<'PY'
import json, os
d = os.environ["NAVFORGE_WORK"] + "/r3_acceptance"
a = json.load(open(d + "/repro_procthor_before.json"))
b = json.load(open(d + "/repro_procthor_after.json"))
keys = ("n_objects", "n_categories", "objects_per_category",
        "n_assets_split_across_categories", "split_rate",
        "n_categories_covering_multiple_assets")
same = all(a.get(k) == b.get(k) for k in keys)
print("ProcTHOR 侧 ①②③ 零回归:", "PASS" if same else "FAIL")
for k in keys:
    print("  %-38s %s -> %s" % (k, a.get(k), b.get(k)))
PY

# ③ 300 栋导出器 selftest（含新增的 T6「同 assetId 同类别」）
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.holodeck_export \
  --selftest --sample-dir "$PROCTHOR_HOUSES" --limit 300 \
  2>&1 | tee "$AC/selftest_300.txt" | tail -20

# ④ 冻结先验没被碰过
conda run -n sagenav python -c \
  "import hashlib,os; from tools.stage_a.semantic_policy import DEFAULT_TABLE; \
   print(hashlib.sha256(open(DEFAULT_TABLE,'rb').read()).hexdigest())"
```

**④ 必须输出 `48cd8df1bf59d6c804f5342c9c3f3c4e76e965b66e179edf8dc20693a22301b4`。**
不一致 = 有人动了 `group_of` 或先验表 ⇒ W4 三臂作废，立刻停下报告。

### R3 第五项：**这才是 ISSUE-A 真正的验收**

前四项只证明"类别名变好看了"。真正要证明的是**语义通道在生成世界里活了**。
`holodeck_rollout.py:106` 把 `selection` 写死成 `nearest_to_agent`，需要加一个开关：

```
给 holodeck_rollout 加 --selection / --semantic-alpha 两个参数，
透传给 FrontierBody，并按 semantic_task.py:201-210 的方式装配 SemanticScorer
（scorer 只吃冻结先验 + 执行体自己的观测，不碰 oracle）。
```

然后在**修好类别的 Holodeck 单场景 + 若干 ProcTHOR 房子**上各跑一次
`selection="semantic"`，落盘并报出：

```
semantic_nontrivial_decision_rate   （HM3D 上是 53.9%）
semantic_changed_decision_rate      （HM3D 上是 1.78%）
```

**只要这两个数不是 0，ISSUE-A 才算真的关闭。** 若仍为 0，说明还有别的地方在把
语义通道掐断，报回来别自己猜。

---

# 三个小项

1. **把 `main.py` 的 spawn 补丁并入 `holodeck_deepseek.patch`**。
   你们发现的 `multiprocessing.set_start_method("spawn")`（修 fork 下 AI2-THOR Unity 死锁）
   目前只活在 Ubuntu 的工作副本里，补丁文件不含它 ⇒ 下一台机器复现不出来。
   这是本轮最有价值的意外发现之一，别让它丢了。
2. **`PIPELINE_STATUS_2026-07-31.md` 第 161 行**仍写着 `300 栋 × 30 episode`，改成 `10`。
   （第 16、142 行已改，就差这一处。）
3. **`w4_cost_penalty.py` 报的 74 次「标记不一致」**（占 4495 的 1.6%）：
   telemetry 的 `semantic_changed_vs_fbe` 与在同一候选表内重算的结果对不上。
   量小、不影响结论，但请查一句是不是候选截断导致的，**记账即可，不必修**。

---

# 回执格式

```markdown
## 执行卡 2 · 回执

### C · 三处修正
- C1 v3 几何门控阈值已改为 0.5 m：是 / 否
- C2 最小观察数门控已降为消融项：是 / 否
- C3 周志 §33.4 / §33.4b / §33.5 / §33.7 已回写：是 / 否

### R2 · 家具 A/B（同 300 栋 / 同 seed / n_per_house=10）
| 指标 | 家具 ON | 家具 OFF | HM3D 参照 |
|---|---|---|---|
| found_rate | | | 82.8% |
| n_decisions_median | | | 24 |
| advance_m_per_decision | | | 0.84 |
| decision_regret_m_median | | | 0.78 |
| decision_frac_suboptimal | | | 59.5% |
| stuck_p99 / max | | | — |
- 两臂 episode 数 / 房子数：
- health_gate_ok（两臂）：
- 「按房子配对、非按 episode 配对」已写进结论：是 / 否

### R3 · ISSUE-A 验收
- ① Holodeck 侧退出码（应为 0）：
- ② ProcTHOR 零回归（①②③ 逐字节）：PASS / FAIL
- ③ 300 栋 selftest（含 T6）：失败项数 =
- ④ semantic_prior_sha256 = （必须 48cd8df1…）
- ⑤ 生成世界 semantic rollout：nontrivial= / changed= （**都不为 0 才算关闭**）

### 小项
- main.py spawn 已并入 patch：是 / 否
- PIPELINE_STATUS 第 161 行已改：是 / 否
- 74 次标记不一致的原因：

### 打包
- grep 'sk-' 结果 / 包大小 / sha256：
```

---

# 本卡不做的事

- ❌ 不实现 v3（先把 C1/C2 定下来，实现另开一卡）
- ❌ 不重跑 W4 三臂
- ❌ 不碰 `group_of` / `semantic_prior.py` / 冻结先验表
- ❌ 不批量生成、不训练
- ⚠ **v3 的最终验证放在哪，仍等 PI 回 D10** ——
  但 v3 的**实现**不受它阻塞，C1/C2 定完就可以开工

---

*关联：`UBUNTU_NEXT_RUN_2026-07-31.md`（第一张卡）、`DECISION_D10_HOLDOUT_2026-07-31.md`、
`ISSUE_HOLODECK_CATEGORY_2026-07-31.md`、`research_log_2026-W31.md` §33。*
