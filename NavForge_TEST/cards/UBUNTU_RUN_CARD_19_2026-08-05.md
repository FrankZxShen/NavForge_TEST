# Ubuntu 执行卡 · 第十九张 · 2026-08-05

> **卡 18 的确证实验过了，而且是两次独立复现。但 Agent 那一轮，按修好的闸门是 0/8。**
> 两个洞都在我写的闸门里，本卡先修闸门，再走**一轮**修复。
>
> **先做 T0：停掉 Infinigen 生成。**
>
> **禁止**：把 key 写进任何文件/日志；批量调用 DeepSeek（本卡只许再调 **1** 次）；
> 人工修改 Agent 的输出；训练；动 `group_of` / 冻结先验表。

```bash
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

---

# T0 · 停掉 Infinigen（**第一件事**）

```bash
pkill -f generate_indoors ; sleep 2 ; pgrep -af generate_indoors || echo "已停"
```

**理由四条：**

1. **6–8 个场景在统计上什么都做不了。** 我们自己的 ICC 分析说建筑间方差要紧；
   8 栋房子的建筑级 CI 宽到没有判别力。要在第二语料上复现插墙效应，至少 100+ 栋。
2. **Infinigen 要证的事已经证完了**：三条验收全过、`IoU_outside` 精确 1.000000。
   那是**存在性证明**（配对干预机器能搬到另一个语料），**不会因为多几个场景而变强**。
3. **机时现在有更值钱的用途**：Agent 修复轮 + 留出检验在关键路径上（C1 主贡献）。
4. **语料已不是瓶颈**：val+test 刚交付 235 栋可用，train 还有约 100 栋储备没动。

**保留现有 2 个场景与全部 CSV。** 真要放量，应当是一次性排 200+ 场景、挑机器空闲时跑、
单独请 PI 拍板 —— 不是 6 个场景滴滴答答 18 小时。

- [ ] 已停；`gen_44` 的半成品目录保留（**不要删**，将来放量可复用 seed）

---

# PART 0 · 卡 18 的核查结论

## ① 确证通过，两次独立复现

235 栋从未用过的房子（val 114 / test 121），97.5% CI（Bonferroni）：

| | val | test |
|---|---|---|
| **SPL** (B−C) | **−0.0309** [−0.0373,−0.0245] ✅ | **−0.0323** [−0.0388,−0.0260] ✅ |
| **SR** (B−C) | −0.0075 [−0.0185,+0.0033] | **−0.0124** [−0.0248,−0.0003] ✅ |
| `fbe_arms_max_abs_diff` | **精确 0** | **精确 0** |
| 净剂量 | 0.459 | 0.535 |

**两个 split 的 SPL 效应几乎一模一样（−0.031 vs −0.032）。**
按预注册判据 **通过**。语义 decoy 成为继插墙之后**第二把验收合格的旋钮**。

## ② 一条必须记档的瑕疵：安慰剂不是完全惰性的

预注册写"`(C−A)` 应 ≈ 0"，实测 **SPL 上 −0.0057 / −0.0054，CI 不跨 0**。
不影响主结论（B−C 已把它减掉、两臂共享），但**条款技术上被违反**，须如实记。修法见 T4。

## ③ 我的闸门有两个洞（都是我的）

**洞一（更严重）**：**8 条机制没有一条引用 `evidence_decisions`**，而闸门一条问题都没报。
根因：我写的是 `for ref in m.get("evidence_decisions", [])` —— 字段缺失得到空列表，
循环直接跳过。`a3_protocol.md §3.1` 明确要求"每条机制必须引用可回查的决策编号"。
**没有引用的机制 = 没有锚定到证据的臆测。**

**洞二**：整批 pass/fail 的粒度不对。8 条里只有 1 条违规，却把另外 7 条一起挡住。
**闸门应当是筛子，不是开关。**

**顺带纠正回执一处**：违规的是 **M7**（`M7_semantic_lift_ignores_wall_detours`），
不是 M1。M1 的 signature 是干净的。M7 还自己加了句
`"(oracle, but signature uses only observable)"` —— **这句辩解本身说明它知道这是违规**。

## ④ M7 的**主张**是对的，我去查了源码

> **M7**：`lift` 用的是**欧氏 5 米球，不看墙**。墙那边 3 米远（但要绕 15 米才走得到）的
> 物体照样把这个方向的分数抬上去 ⇒ 插墙之后先验就过时了。

`semantic_policy.py:170` 就是一句纯欧氏比较，**没有视线检查、没有测地距离、没有墙**：

```python
if (xz[0] - fx) ** 2 + (xz[1] - fz) ** 2 <= self.radius ** 2:
```

而且**证据包里没写过这件事**（包里只说"5 米内取 max"，没说那 5 米是欧氏的）。

⚠ **但一条正确却没有证据引用的机制，仍然不算结果。** 它可能来自 LLM 的通用先验，
而不是从我们的证据里诊断出来的 —— **区分这两者正是 C1 的全部意义。**
所以 M7 必须走 T2 的修复轮，把 `evidence_decisions` 补上、signature 改成只用可观测量。

---

# T1 · 修好的闸门（随卡附带 `agent_gate_stale.py`）

```bash
cd "$NAVFORGE_REPO/code"
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.agent_gate_stale --selftest        # 应 12/12 PASS

# 用新闸门**重判卡 18 的原始输出**，存档（不改任何东西）
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.agent_gate_stale \
  --raw "$NAVFORGE_WORK/a3_pack/agent_raw.json" \
  --pack "$NAVFORGE_WORK/a3_pack/a3_stale_pack.json" \
  --out "$NAVFORGE_WORK/a3_pack/agent_checked_v2.json" \
  2>&1 | tee "$NAVFORGE_WORK/a3_pack/a3_gate_v2.txt"
```

我本地重判的结果，你们应当复现出同样的：

```
机制 8 条，过闸 **0** 条 ｜ 规格 8 条，过闸 **0** 条 ｜ 可引用决策 40 个
```

**卡 18 那一轮，按正确的闸门，一条都没过。** 这是诚实的记账，不是失败 ——
闸门第一次真正起作用了。

> ⚠ 粒度改动的时机披露：改成逐条过滤是**看过卡 18 结果之后**决定的。
> 但它**同时加严了**（`evidence_decisions` 变硬条件、规格必须声明 `derived_from_mechanism`），
> 卡 18 那 8 条按新闸门一条都过不了。**改的是粒度，不是松紧。**

- [ ] `--selftest` 12/12
- [ ] 重判结果 0/8，`agent_checked_v2.json` 与 `agent_problems.json` 已落盘

---

# T2 · **一轮**修复（critic 循环，`idea §8.1` 早就建议加）

规矩三条，一条都不许破：

1. **只把机器生成的 `agent_problems.json` 原样发回去**；
   **不许附加任何建议、不许暗示 M7 该怎么改、不许人工编辑 Agent 的输出**。
2. **只修一轮。** 修完还不过就如实记「第一轮 Agent 未能产出合规机制」——那也是结果。
3. 原始输出与修复输出**都要留档**，两轮都进回执。

```bash
cd "$NAVFORGE_REPO/code"
conda run --no-capture-output -n sagenav python - <<'PY' 2>&1 | tee "$NAVFORGE_WORK/a3_agent_repair.txt"
import json, os
from tools.stage_a import agent_diagnose as AD
W = os.environ["NAVFORGE_WORK"]
md    = open(W + "/a3_pack/a3_stale_pack.md").read()
prev  = open(W + "/a3_pack/agent_raw.json").read()
probs = open(W + "/a3_pack/agent_problems.json").read()
pack  = json.load(open(W + "/a3_pack/a3_stale_pack.json"))
msgs = [
    {"role": "system", "content":
     "你是设计期的诊断-编译 Agent。你的输出不是失败标签，只是对既成事实的解释与"
     "可被证伪的规格。只输出一个 JSON，含 mechanisms[] 与 generation_specs[]。\n"
     + "\n".join("- " + r for r in pack["hard_rules_for_the_reader"])},
    {"role": "user", "content": md + "\n\n请按契约输出 JSON。"},
    {"role": "assistant", "content": prev},
    {"role": "user", "content":
     "机器可读闸门拒绝了你的输出。下面是**机器生成的问题清单**，没有任何人为建议：\n\n"
     + probs +
     "\n\n请只修正这些问题后重新输出完整 JSON。硬性要求：\n"
     "- 每条机制的 evidence_decisions 必须非空，且只能引用上面证据包里出现过的 decision_id；\n"
     "- observable_signature 只许用『决策时可观测』字段；\n"
     "- 每条 generation_spec 必须声明 derived_from_mechanism，指向你自己的某条机制。\n"
     "如果某条机制你无法用包里的证据支持，**请直接删掉它**，不要编造引用。"},
]
txt = AD.call_agent(msgs, provider="deepseek", temperature=0.2, max_tokens=6000)
open(W + "/a3_pack/agent_raw_repair.json", "w").write(txt)
print(txt[:2000])
PY

conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.agent_gate_stale \
  --raw "$NAVFORGE_WORK/a3_pack/agent_raw_repair.json" \
  --pack "$NAVFORGE_WORK/a3_pack/a3_stale_pack.json" \
  --out "$NAVFORGE_WORK/a3_pack/agent_checked_repair.json" \
  2>&1 | tee "$NAVFORGE_WORK/a3_pack/a3_gate_repair.txt"
```

- [ ] Agent 调用次数 = **1**（加上卡 18 那次，累计 2）
- [ ] 过闸机制数 / 过闸规格数；`agent_problems.json` 原样贴回
- [ ] **特别记**：M7 修复后是否补上了真实的 `evidence_decisions`、signature 是否只用可观测量
- [ ] 一条机制都没过 ⇒ **停在这里**，T3 不做，如实回执

---

# T3 · 留出检验（**只对过闸的机制/规格**）

Agent 从未见过那 37 栋留出房子（`a3_holdout_houses.json`）。对每条**过闸**的规格：
按 `control_condition` 取对照、按 `prediction_metric` 比较、方向须与
`expected_direction` 一致，**统计按建筑分组**。

本卡**只做一件事**：把 `A3_HOLDOUT_PLAN.md` 按**修复后实际过闸的那几条**重写一遍，
每条写清「用留出集的哪个子集 / 对照怎么取 / 指标怎么算 / 判据是什么」。
**脚本我看到过闸的规格再写**（卡 20）。

- [ ] `A3_HOLDOUT_PLAN_v2.md` 已写，只覆盖过闸的规格
- [ ] 若 0 条过闸，写明"无可检验规格"并停

---

# T4 · 安慰剂惰性：**扫描，先不冻结**

PI 问"中性组要不要冻结到 `|lift−1| ≤ 0.02`"。**我的答案是：不要，而且那个约束治不了病。**

## 数据（235 栋 / 6,756 配对，按 `|lift_neutral − 1|` 分层）

| 层 | 配对 | `C−A` (SPL) | `B−C` (SPL) |
|---|---:|---|---|
| ≤0.02 | 2307 | **−0.0036 [−0.0069,−0.0003]** ← 仍显著 | −0.0361 [−0.0436,−0.0286] |
| 0.02–0.10 | 1963 | −0.0013 [−0.0043,+0.0018] 跨 0 | −0.0312 [−0.0400,−0.0228] |
| >0.10 | 2486 | **−0.0088 [−0.0124,−0.0055]** | −0.0263 [−0.0328,−0.0202] |

**最中性的那一层，副作用依然显著；而且不是单调关系。** 收紧治不了病。

## 为什么：`max` 聚合的**下边界效应**

同一件"中性"物体（storage，lift 1.16），在两种上下文里的扰动完全不同：

```
邻域原本 max = 2.86（已看见 bathroom） ⇒ 加它之后 max 不变      场差 = 0.000
邻域原本 max = 0.25（只看见 sleeping） ⇒ 加它把 max 抬到 1.16   场差 = 0.913
```

**`|lift − 1|` 是错的控制变量。** 该约束的是**语义场本身被改动了多少**，不是 lift 偏离 1 多少。

## 顺带：冻结 0.02 的代价大到不可接受

```
保留配对：X=0.02 → 34.1% ｜ X=0.10 → 63.2% ｜ X=0.20 → 100%
且 X=0.02 会**整组排除 bathroom(1646 条) 与 kitchen(840 条)**
```

而 bathroom 恰恰是卡 17 里 staleness harm 最高的类别（+3.48）。
**为了一个治不了病的约束，把最有信息量的目标类别删掉，是赔本买卖。**

## 该做的：扫 `--max-placebo-delta`（**旧房子，只读操纵检验量**）

脚本已加 `placebo_field_delta()` 与 `--max-placebo-delta`（默认 −1 = 不设限）。

```bash
cd "$NAVFORGE_REPO/code"
for EPS in -1 0.30 0.10; do
  OUT="$NAVFORGE_WORK/placebo_eps$EPS"; mkdir -p "$OUT"
  for i in $(seq 0 63); do
    ( conda run -n sagenav python -u -m tools.stage_a.knob_semantic_decoy \
        --houses-dir "$NAVFORGE_WORK/procthor_houses" --n-houses 128 --n-per-house 10 \
        --min-area-m2 100 --seed 0 --house-offset 0 \
        --k-cues 3 --min-dir-contrast 0.5 --max-placebo-delta "$EPS" \
        --shard "$i" --n-shards 64 --out-dir "$OUT" > "$OUT/log_s$i.txt" 2>&1 ) &
  done
  wait
  conda run --no-capture-output -n sagenav python -m tools.stage_a.knob_semantic_decoy \
    --houses-dir "$NAVFORGE_WORK/procthor_houses" --out-dir "$OUT" --merge \
    2>&1 | tee "$OUT/merged_report.txt"
done
```

**只读三个量**（房子是旧的，行为效应不可采信）：
`placebo_max_delta` 的 p10/p50 ／ **接受率** ／ 各目标组还剩多少（**bathroom/kitchen 有没有被整组删掉**）。

**产出 = 一张三行表 + 一句建议**：哪个 ε 能把场差压下去而**不系统性排除任何目标组**。
**本卡不冻结。** 冻结要等：① ε 选定；② 在**新房子**上验证 `C−A` 真被压到跨 0。
（冻结一个未经验证的约束，正是卡 15 那三条判据的教训。）

---

# T5 · 周志 + idea 回写

```markdown
### 33.38 · 语义 decoy 确证通过（235 栋全新房子，两次独立复现）
val/test 两个 split 的 SPL B−C = −0.0309 / −0.0323，97.5% CI 均不跨 0、方向一致；
SR 在 test 上也不跨 0。阴性对照 fbe_arms 两 split 均精确 0。
⇒ 继插墙之后**第二把验收合格的旋钮**，且是语义通道上的第一把。
⚠ 记档：`(C−A)` 在 SPL 上显著（−0.0057/−0.0054），预注册的阴性对照条款技术上被违反；
主结论不受影响（B−C 已减掉），但必须写明。

### 33.39 · 闸门的两个洞，和"没过闸的正确主张仍然不算结果"
① `evidence_decisions` 字段**缺失**时，`m.get(k, [])` 得到空列表 ⇒ 循环跳过 ⇒ 零报错。
8 条机制全部没有证据引用，闸门却判"只有 1 个问题"。
② 整批 pass/fail 粒度不对：8 条里 1 条违规却全部挡住。闸门应当是筛子不是开关。
修好后重判卡 18 输出：**机制 0/8、规格 0/8**。
⚠ 最值钱的 M7（"lift 用欧氏球不看墙"）主张属实——我在 `semantic_policy.py:170` 核过，
那里确实只有一句欧氏比较，无 LOS、无测地。**但它没有证据引用。**
一条正确却未锚定的主张可能来自 LLM 通用先验，而非从我们的证据诊断得出——
**区分这两者正是 C1 的全部意义**，所以它必须走修复轮，不能直接采信。

### 33.40 · `|lift−1|` 是错的控制变量（安慰剂惰性）
按 `|lift_neutral−1|` 分三层，`C−A(spl)` 分别是 −0.0036* / −0.0013 / −0.0088*，
**最中性那层仍显著，且非单调**。根因是 `Affinity.score` 取 max 的**下边界效应**：
邻域原本 max 若低于 1，加一件 lift≈1 的"中性"物会把 max 抬上去——
实测同一件 storage(1.16) 物体，在 max=2.86 的上下文里场差 0.000、
在 max=0.25 的上下文里场差 0.913。
⇒ 该约束的是**语义场的改动幅度**，不是 lift 偏离 1 的幅度。
且冻结 `|lift−1|≤0.02` 只保留 34.1% 配对，并**整组排除 bathroom/kitchen**——
而 bathroom 正是 staleness harm 最高的类别。**代价大、还治不了病。不冻结。**

### 33.41 · 停止 Infinigen 放量的理由
三条验收全过 = 存在性证明已完成，多几个场景不会让它更强；8 栋房子撑不起任何
建筑级统计；机时该给 C1 主线。保留 2 个场景与全部 CSV，放量另行请示。
```

**idea.md 回写**：`§9.3` 语义旋钮行 → **v3 已确证**（235 栋、两 split 复现）；
`§9.1 ②` 维持 🟡 并注明"首轮 0/8，修复轮进行中"；`§7 D9` 补 (b) 线结案。

---

# 回执格式

```markdown
## 执行卡 19 · 回执

### T0 · 停 Infinigen
- 已停 = ／ 生成到第几个 = ／ 半成品目录是否保留 =

### T1 · 闸门
- `--selftest` = （应 12/12）
- 重判卡 18：机制 __/8 过闸、规格 __/8 过闸（应 0/8、0/8）

### T2 · 修复轮
- Agent 调用次数 = （**本卡应为 1**）
- 过闸机制数 = ／ 过闸规格数 =
- **M7 修复后**：evidence_decisions = ／ signature 是否只用可观测量 =
- agent_problems.json / agent_raw_repair.json / agent_checked_repair.json 已打包 =
- 若 0 条过闸 → 是否已停在此处 =

### T3 · 留出方案
- A3_HOLDOUT_PLAN_v2.md 覆盖了哪几条规格 =

### T4 · 安慰剂 ε 扫描
- **三行表**（eps = −1 / 0.30 / 0.10）：placebo_max_delta p10/p50 ／ 接受率 ／ 各目标组存留
- **bathroom / kitchen 是否被整组删掉** =
- 建议的 ε = ／ **本卡未冻结** =

### T5 · 周志与 idea
- §33.38–33.41 已写 = ／ idea.md diff 落点 =

### 打包
- grep 'sk-' = ／ 包大小 = ／ sha256 =
```

---

# 本卡不做的事

- ❌ 不继续生成 Infinigen（T0 已停；放量另行请示）
- ❌ **不人工修改 Agent 的输出**；不给它任何超出 `agent_problems.json` 的提示
- ❌ 不做第二轮修复（只一轮；不过就如实记）
- ❌ 闸门 0 条过时不做留出检验
- ❌ **不冻结中性组约束**（T4 只扫不冻）
- ❌ 不解读 T4 的任何行为效应（房子是旧的）
- ❌ 不动 `group_of` / 冻结先验表；不训练；不上 GPU
- ⚠ `--selftest` 不全 PASS ／ Agent 调用超过 1 次 ／ 检测到留出泄漏
  —— 任一出现就**停下报告**

---

*关联：`tools/stage_a/a3_protocol.md`（三条红线与输出契约）、
`UBUNTU_RUN_CARD_18_2026-08-05.md`（确证与首轮 Agent）、
`logs/idea.md` §2·C1 / §8.1（critic 循环）/ §9.1② / §9.3。*
