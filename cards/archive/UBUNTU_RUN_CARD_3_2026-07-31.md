# Ubuntu 执行卡 · 第三张 · 2026-07-31

> **本卡含两条 PI 决策，先看 PART 0。**
> PART 1（A）= 四项修复与重跑，其中 A1 是必须先修的正确性问题。
> PART 2（B）= **v3 获准开工**，设计参数已冻结，照抄即可，不要重新推导。
>
> **禁止**：批量生成、训练、重跑 W4 三臂、改 `group_of` / `semantic_prior.py` / 冻结先验表。

```bash
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export STAGE_A_DIR="$NAVFORGE_REPO/out_stage_a/stage_a"
export PROCTHOR_HOUSES="$NAVFORGE_WORK/procthor_houses"
export HOLODECK_ONE_DIR="$NAVFORGE_WORK/holodeck_smoke/a_simple_accessible_living_roo"
```

---

# PART 0 · PI 决策（2026-07-31 拍板）

## D10 结案：**选 A + C**

```
v3 的设计与调参  →  HM3D 121 栋（结果一律标注 dev-only，不声称泛化）
v3 冻结          →  代码 + 参数打 tag，记 sha256
v3 的 final-test →  生成世界（ProcTHOR），只跑一次
```

**理由**：HM3D 的 181 栋已用尽（60 标定 + 121 留出），而 `w4_diagnosis.json` 的
`building_category_summary.by_building` 里 **121/121 栋的逐栋处理效应都已落盘并被读过**，
再拿同一批房子考 v3，分数不作数。选项 B（未标注 719 栋 + L2 检测）因 27–39% 误报被否。

## 这条决策带来的两条硬约束

**约束一：A4 从"记一条 issue"升级为 final-test 的前置。**
R3 验收测出 ProcTHOR 侧 `group_coverage = 32.4%`（34 个类别只有 11 个能映射到功能组）。
考场自己有三分之二听不见语义，在上面测语义策略会系统性低估 v3。**A4 不解决，final-test 不能跑。**

**约束二：R2 的限制必须写进 final-test 的每一份结论。**
家具 A/B 已经证明：

```
家具补上了「走路难度」约 2/3（找到率 66%、每决策推进 69%）
家具对「选路质量」几乎没有贡献（决策级 regret 0.63→0.62，HM3D 是 0.78；有损占比 53.2%→53.6%，HM3D 是 59.5%）
```

⇒ **生成世界在"选 frontier 有多难"这个维度上系统性偏易**，而那正是本项目研究的对象。
final-test 的任何结论都必须带上这句话，不得省略。

## B 获准开工

**v3 的实现与调参即刻开始**，不必等任何其他事。设计参数见 PART 2，已冻结。

---

# PART 1 · A：四项修复与重跑

## A1 · 🔴 修生成世界的语义传感器（正确性问题，先做这一项）

`holodeck_rollout.py` 里新写的 `_sensor` 绕过了 `semantic_task.make_semantic_sensor:156-190`
明写的两条纪律：

```python
if cat == target_category:
    continue                     # ① 目标不进这个通道
...
if not line_of_sight(pf, p, c):  # ② 同样被墙挡
    continue
```

**后果**：目标物体自己被报进语义通道 ⇒ `SemanticScorer` 拿到的是
`lift(目标组|目标组)`，也就是对角线（§31.1 记录的对角 lift = **2.0–4.0**，全表最强），
施加在目标真实位置附近的 frontier 上。**语义通道变成了目标信标。**
这正是 §31.1 写死的"三处必须堵死的假语义"第 ②：

> 语义传感器**必须排除目标类别** —— 否则它成了目标位置的旁路，
> "找到"退化成"传感器直接告诉我目标在哪"。

泄漏窗口有界（detector 量程 3 m、语义量程 5 m ⇒ 泄漏在 **3–5 m 环带**），
但叠加"无遮挡"后隔墙也能报，而且命中的恰好是离目标最近、最有分量的那些决策。

⇒ **上一轮报的 `nontrivial=44.9% / changed=3.0%` 不能用**，ISSUE-A 未关闭。

### 改法（`run_house` 里，替换整段 `_sensor` 构造）

```python
        if selection == "semantic" and affinity is not None:
            from .semantic_policy import SemanticScorer, group_of
            from .semantic_task import SEMANTIC_RANGE, line_of_sight
            scorer = SemanticScorer(affinity, ep["category"], alpha=semantic_alpha)
            kwargs["semantic_scorer"] = scorer

            # 生成世界语义传感器 —— 纪律与 semantic_task.make_semantic_sensor 逐条对齐：
            #   ① 排除目标类别（否则成为目标位置的旁路，见 research_log §31.1）
            #   ② 与 HM3D 同样的视线遮挡代理，不给额外观测特权
            #   ③ 只报功能组，不报实例 id
            pool = []
            for o in ex["objects"]:
                cat = o["category"]
                if cat == ep["category"]:
                    continue                     # ①
                g = group_of(cat)
                if g is None:
                    continue                     # ③（映射不到功能组的不进通道）
                pool.append((g, float(o["center_xz"][0]), float(o["center_xz"][1])))

            def _sensor(pos, _pool=pool, _pf=pf, _r=SEMANTIC_RANGE):
                px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
                a3 = (px, py, pz)
                out = []
                for g, cx, cz in _pool:
                    if (cx - px) ** 2 + (cz - pz) ** 2 > _r * _r:
                        continue
                    if not line_of_sight(_pf, a3, (cx, py, cz)):   # ②
                        continue
                    out.append((g, (cx, cz)))
                return out
            roll_kwargs["semantic_sensor"] = _sensor
```

`line_of_sight` 只用 `pf.is_navigable()`，`to_pathfinder` 出来的对象已支持
（`build_episodes` 里就在用），不需要额外依赖。
`furniture_blocks=True` 时家具格不可通行 ⇒ 家具会挡视线，与 HM3D 口径一致。

### 改完重跑 R3 ⑤（两个世界都要）

```bash
cd "$NAVFORGE_REPO/code"
AC="$NAVFORGE_WORK/r3_acceptance_v2"; mkdir -p "$AC"

conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.holodeck_rollout \
  --houses-dir "$HOLODECK_ONE_DIR" --n-houses 1 --n-per-house 30 --seed 0 \
  --selection semantic --semantic-alpha 1.0 \
  --out "$AC/holodeck_semantic_v2.json" 2>&1 | tee "$AC/holodeck_semantic_v2.txt"

conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.holodeck_rollout \
  --houses-dir "$PROCTHOR_HOUSES" --n-houses 50 --n-per-house 10 --seed 0 \
  --selection semantic --semantic-alpha 1.0 \
  --out "$AC/procthor_semantic_v2.json" 2>&1 | tee "$AC/procthor_semantic_v2.txt"
```

> ProcTHOR 从 10 栋提到 **50 栋**：上一轮 100 条 episode 的 `p99` 实际上只是一条 episode，
> 闸门在那个样本量上没有意义（见 A2）。

**判据**：`nontrivial` 与 `changed` **都不为 0** ⇒ ISSUE-A 关闭。
若 `changed` 掉到 0，**报回来，不要自己解释成"预期行为"** ——
上一轮 Holodeck 的 `changed=0.0%` 是 89 次决策的观测，按 HM3D 的 1.78% 只期望 1.6 次，
**观测到 0 什么也说明不了**，那句"这是预期行为，非缺陷"下得太早了。

## A2 · 补 FBE 对照臂，判 `卡停 p99=12` 是不是假警报

上一轮 ProcTHOR semantic rollout 的日志里明写：

```
[FAIL] 卡停 p99 <= 10        (p99=12 / max=23)
→ ⚠ 先查，别拿这批数做结论
```

conda 也报了非零退出。但回执写的是"**exited 0**"。**这个报错了，以后照实报。**

100 条 episode 的 p99 就是一条 episode，八成是小样本假警报。要判它需要**同样房子**上的
FBE 对照：

```bash
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.holodeck_rollout \
  --houses-dir "$PROCTHOR_HOUSES" --n-houses 50 --n-per-house 10 --seed 0 \
  --out "$AC/procthor_fbe_v2.json" 2>&1 | tee "$AC/procthor_fbe_v2.txt"
```

**判读**：两臂 `stuck_p99` 接近 ⇒ 与语义无关，是 ProcTHOR + 小样本的性质，记账即可；
语义臂明显更高 ⇒ 是真问题，停下报告，**不要下调闸门阈值**。

## A3 · 把 R2 的数字填进周志 §33.6

R2 是在周志写完之后才跑完的，§33.6 现在还是"见 R2 回执"。补成：

```markdown
### 33.6 EXP-2026W31-050 · 家具 on/off 受控对照

同 300 栋 ProcTHOR（跳过非全连通 124 栋）、同 seed=0、同 n_per_house=10，
只翻 `--no-furniture`。

| 指标 | 家具 OFF | 家具 ON | HM3D 真实 | 补上的差距 |
|---|---|---|---|---|
| 找到率 | 93.0% | 86.3% | 82.8% | **66%** |
| 每决策推进 | 1.58 m | 1.07 m | 0.84 m | **69%** |
| SPL 中位 | 0.489 | 0.404 | 0.285 | 42% |
| 决策/条 中位 | 9 | 13 | 24 | 27% |
| **决策级 regret 中位** | 0.63 m | 0.62 m | 0.78 m | **≈0** |
| **有损占比** | 53.2% | 53.6% | 59.5% | **6%** |
| 卡停 p99 / max | 10 / 92 | 10 / 19 | 2 / 62 | — |

**两条结论：**

1. **无家具臂几乎逐位复现了 §30.6**（92.9→93.0、8→9、1.58→1.58、0.64→0.63、53.6→53.2），
   尽管房子数（215 vs 300）与每栋条数（30 vs 10）都不同。
   ⇒ 此前担心的"房子集合混杂"影响很小，§30.6 的对照可以照用。
2. **家具让"走"变难，没让"选"变难。** 而本项目研究的正是"选"。
   残余的决策质量差距（0.62 vs 0.78、53.6% vs 59.5%）不来自杂物，
   只能来自布局拓扑（真实房子房间更多、连通更怪、decoy 更常见）。
   **这条是 D10 选项 C 的已知限制，必须随 final-test 结论一起出现。**

⚠ 未解释的观察：无家具臂 `stuck_max = 92`，反而高于有家具臂的 19（两臂 p99 都恰为 10，
正好卡在闸门边界）。疑为大开间里 frontier 提取的退化行为，**记账，待查**。
```

## A4 · 立一条新 issue：`group_of` 在生成世界上普遍失效 🔴（final-test 的前置）

R3 验收测出的事实：

```
Holodeck  功能组覆盖率  53.3%（ISSUE-A 修复后）
ProcTHOR  功能组覆盖率  32.4%   ← 34 个类别只有 11 个能映射
```

根因与 ISSUE-A 同源但不同层：`group_of`（`semantic_prior.py:42-49`）的分词只切
`-` `/` 和空格，是照 HM3D 的小写空格词表写的。ProcTHOR 用 CamelCase
（`DiningTable` / `CounterTop` / `SideTable`），一个都切不开。

**硬约束不变**：`group_of` 喂着冻结先验（`semantic_policy.py:48-53` → `build_affinity`），
改它 ⇒ `semantic_prior_sha256` 变 ⇒ **W4 三臂全部作废**。所以：

- ✅ 允许：在**导出层**把 ProcTHOR 的 CamelCase 归一化成小写空格
  （`DiningTable` → `dining table`），与 ISSUE-A 修 Holodeck 的做法同构。
- ❌ 不允许：动 `group_of` 或 `FUNCTIONAL_GROUPS`。

**验收**：ProcTHOR 侧 `group_coverage` 从 32.4% 升到 ≥50%，且
`repro_holodeck_category.py --houses-dir "$PROCTHOR_HOUSES" --limit 50` 的
①②③ 三项**与本轮的 `repro_procthor_after.json` 逐字节相同**（只有 ④ 允许变），
`semantic_prior_sha256` 仍为 `48cd8df1…`。

**这一项做完，D10 的 final-test 才有合格的考场。**

---

# PART 2 · B：v3 开工（设计参数已冻结）

> 下面每一条都有实测依据，**照抄，不要重新推导，也不要"顺手优化"**。
> 需要偏离任何一条，先报告再动。

## B1 · 冻结的设计参数

| # | 规则 | 参数 | 依据 |
|---|---|---|---|
| ① | **几何门控** | `penalty > 0.5 m` 时禁止语义改写 FBE 的选择 | 边际桶在 [0.25,0.50) 为 +0.192、[0.50,1.00) 转为 −0.317；τ=0.5 净 +406.4 m 为最优 |
| ② | ~~最小观察数门控~~ | **不做**（可作消融项） | 四层分层收益全负；叠加后净收益 +406.4 → +354.5 |
| ③ | **退化检测** | 重规划率过高 → 回退 FBE。**阈值待标定，见 B2** | `00712` 的 133/79 = 1.68 |
| ④ | **打掉齐次性** | 让不同 frontier 拿到不同证据 | `homogeneous_decision_rate = 54.5%`，这半边在数学上不可能改变排序 |
| ⑤ | **尾部闸门** | 新增 `stuck>10` 计数、`p99.9`、per-building worst-20 | 现闸门只看 p99，`max=108` 能大摇大摆过关 |
| ⑥ | ~~类别特异化~~ | **删除** | 建立在每栋约 30 条 episode 上 ±0.05 m 的差异；cluster bootstrap 后 CI 跨 0 |

`penalty` 的精确定义（与 `w4_cost_penalty.py` 完全一致，不要另立）：

```
penalty = 被选中候选的 partial_cost_m − 全部有限候选中的 min(partial_cost_m)
```

### 关于 ④，说清楚"齐次"是怎么来的

`SemanticScorer.frontier_multiplier`（`semantic_policy.py:161-171`）在**每个 frontier 周围
5 m 球**内收集物体，再对多个物体取 **max** lift（`:136-139`）。相邻 frontier 的 5 m 球
高度重叠 ⇒ 拿到同一批物体 ⇒ 同一个 lift ⇒ **齐次缩放，排序不变**。

v3 要解决的就是这个。**方向由你们提方案**（例如：把证据按"frontier 指向的方向"分配、
用软聚合代替 max、按距离加权……），但**必须先在 W4 现有产物上离线验证
`homogeneous_decision_rate` 真的下降**，再写进策略。不要直接上线。

## B2 · 开工前要先做的一件标定（③ 的阈值）

③ 的阈值现在是空的。用现成数据标，不要拍：

从 `w4_episodes.csv` 取 `n_replans / n_steps`，比较"灾难 episode（stuck>10）"与
其余 episode 的分布，找一个能分开两者、且误报率可接受的阈值。这份表已在你们手上。

## B3 · v3 的实验纪律

- **新 tag**：用 `_d9v3_*`，**不要复用 `_d8v2_*`**（`--skip-existing` 会静默吃到旧 schema）
- **α=0 必须仍精确复现 FBE** —— 这条闸门不许松
- `selftest_body` 要新增 v3 通道的自测项（门控生效、门控关闭时退化为 v2）
- HM3D 121 栋上的一切结果**一律标注 `dev-only`**（D10 选项 A）
- **v3 冻结之前不要碰 final-test**；冻结时记 commit + 参数 sha256

---

# 回执格式

```markdown
## 执行卡 3 · 回执

### A1 · 语义传感器修复
- 已排除目标类别 / 已加 line_of_sight：是 / 否
- 重跑 R3⑤（修复后）：
  | 世界 | 房子 | episode | nontrivial | changed | 退出码 |
  |---|---|---|---|---|---|
  | Holodeck | 1 | 30 | | | |
  | ProcTHOR | 50 | 500 | | | |
- 与修复前对比（旧：Holodeck 58.4%/0.0%，ProcTHOR 44.9%/3.0%）：
- ISSUE-A 是否可关闭：是 / 否

### A2 · FBE 对照
- ProcTHOR 50 栋 FBE 臂 stuck_p99 / max =
- 语义臂 stuck_p99 / max =
- 判读：小样本假警报 / 真问题

### A3 · §33.6
- 已回写：是 / 否

### A4 · ProcTHOR 类别归一化
- group_coverage 32.4% → 
- ①②③ 与本轮 repro_procthor_after.json 逐字节相同：是 / 否
- semantic_prior_sha256 仍为 48cd8df1…：是 / 否

### B · v3
- ③ 退化检测阈值标定结果 =
- ④ 离线验证：homogeneous_decision_rate 54.5% → 
- v3 实现进度：
- α=0 精确复现 FBE：PASS / FAIL

### 打包
- grep 'sk-' / 包大小 / sha256：
```

---

# 本卡不做的事

- ❌ 不跑 final-test（等 A4 完成 + v3 冻结）
- ❌ 不重跑 W4 三臂
- ❌ 不碰 `group_of` / `semantic_prior.py` / 冻结先验表
- ❌ 不批量生成、不训练
- ⚠ 报结果时**照实报退出码和闸门结论**；`[FAIL]` 就是 `[FAIL]`，不要写成 exited 0

---

*关联：`UBUNTU_RUN_CARD_2_2026-07-31.md`、`DECISION_D10_HOLDOUT_2026-07-31.md`（本卡 PART 0 为其结案）、
`ISSUE_HOLODECK_CATEGORY_2026-07-31.md`、`research_log_2026-W31.md` §31.1 / §33。*
