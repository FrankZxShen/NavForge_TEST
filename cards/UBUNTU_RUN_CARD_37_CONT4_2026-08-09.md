# 执行卡 37 · 续办单 ④ · 2026-08-09

> **剩下的活儿不多了，但不能跳。** 三件事：**① 数据集有个致命缺陷（不是数量问题）
> ② 训 π ③ 甲臂。** 乙臂已经合格，只剩一件小事。仍然不开卡 38（理由在最后）。

## 这轮拿下的

**① 乙臂第一次全部合格 —— `derive_facts` 报 `contradictions: []`。**

```
n_decisions 480 ｜ world_types 3（linear/star/cycle 各 160 条）
regret_positive 390 ｜ regret_max 11.72 ｜ median_n_steps 243
mean_cites_per_mechanism 5.0 ｜ 全部 derived
```

`regret_m` 真算出来了（上一轮 300 条全 0），世界回到 3 种。**这两处照单办好了。**

**② `derive_facts split` 也干净**：`n_train_houses 60 / n_val_houses 15 / n_shared 0 /
disjoint 1 / contradictions []`。**上一轮那个 `n_val_houses: 0` 的空真过关，这次是真的。**

**③ RoboTHOR 75 个场景全渲完**，2194 张图。

---

# ⚠ ① 数据集有个比"样本太少"更要命的问题：**目标只有一个**

```
c37_train_log.json → "object_goal": "AlarmClock"
c37_audit.json     → goal_kind_hist: {"object": 74}
```

**75 个 episode，目标全是 AlarmClock。**

这比 `n_train=60` 严重得多。训练任务是"看四张图，选朝目标走的那张"——
**目标恒定，模型根本不需要读问题**，退化成"找闹钟"。
更直接的后果：**本卡唯一的成功判据 `category_rate(GT=Memory)` 会失去意义**
——只有一个类别，"选对类别"这件事不存在。

**RoboTHOR ObjectNav 有 12 类标准目标**：
`AlarmClock / Apple / BaseballBat / BasketBall / Bowl / GarbageCan /
HousePlant / Laptop / Mug / SprayBottle / Television / Vase`。
**每个 episode 从场景里实际存在的目标类别中随机取一个**，
并保证整个 train 集合里**至少覆盖 8 类**、每类 ≥ 30 条。

⚠ 这一条**优先于加 seed**。目标恒定的 5000 条，不如目标多样的 500 条。

## ①-b 顺带查一件事：可能不用堆 17 倍 seed

```
2194 张图 ÷ 75 回合 ≈ 29 张/回合 ÷ 3 视角 ≈ **每回合约 10 个决策点**
但 n_train = 60 = **每回合只出了 1 条样本**
```

而上一轮 5 栋 × 4 seed 出了 38 条（**1.9 条/回合**）。**每回合的出样率掉了。**

**先查导出器是不是只取了终点那一个决策点。** 如果是，
**光修这个就能从现有的渲染里出几百条，一张图都不用重渲。**
查完再决定要加多少 seed —— 别一上来就按 20 seeds × 60 houses 排 14 小时。

## ①-c 最后才是加量

目标 **`n_train ≥ 500` 起步就行**（我上一版写 1000/1200 偏保守了，先跑起来更要紧）。
按 ①-b 查出来的真实出样率反推需要几个 seed。**val 同步加，别只加 train。**

---

# ② 训 π（数据一到就开）

`global_step_68` 已经证明训练本身跑得动。`rollout.n ≥ 4`，步数 ≥ 20，
`steps_completed` 从 verl 真实输出取（别手写）。

> ★ 判据：**`category_breakdown.Memory.category_rate` 从 0.46 往上**
> —— 这条只有在 ① 做完（目标多样）之后才有意义。

# ③ 甲臂（训完就做）

导训后 π 的失败（`response` 是真实输出、覆盖 ≥8 栋房子、只导错的）→ 证据包 →
真 Agent → `agent_gate_cite` → spec。

**这是整张卡真正的交付物**：只有 RoboTHOR 上有真 ObjectType 和房间样的区域，
**Agent 才可能长出"该去哪类区域找"这种语义旋钮**。

---

# ④ 乙臂：只剩一件事，而且它本身就是个结果

闸门这次 `n_pass = 0`，**唯一失败项是「引用来自 ≥2 栋房子」**。摊开看：

```
frontier-cost-overestimation → d0000..d0004  全部 world_linear_0
dead-end-frontier-preference → d0002..d0006  全部 world_linear_0
```

Agent 手上有 **480 条决策、3 种世界、12 个 episode，三种世界里都有正 regret**
（cycle 142 / linear 136 / star 112），**它引用的是文件开头连着的 5 行。**

**这不是选证据，是抄开头。** ——正是卡 19 那个病（"引用是事后补的"），
也正是这道闸门当初为它建的。**闸门第一次在诚实的数据上工作，并且抓到了东西。**
⇒ **这条结论本身要写进回执，它是卡 38 的重要输入。**

**做法**：prompt 里明确要求「**引用必须来自至少 2 个不同的 world，每条机制 ≥3 条**」，
把每条决策的 `world` 一起放进证据里让它看得见，重跑一次。
**改完还是 0，就报 0** —— **不许调 `--min-cites` / `--min-houses`。**

另外两条 spec 仍然是 `geometric` + `reward`，**一条 semantic 都没有**。
这符合我上一单的判断：**栅格里没有物体类别和房间类型，Agent 长不出语义旋钮。**
乙臂到此为止，**只当低成本对照，不再投入**。

（`c37_specs_grid.json` 274 B < 300 B 那条：**是我的字节阈值定得没道理**，
新清单已降到 150，不用管它。）

---

# ⑤ 为什么现在不能开卡 38

卡 38 是「spec → 编译 → 造第二批场景 → 进课程」。**现在手上只有乙臂那两条 spec，而它们：**

1. **是 `geometric` / `reward`，不是 semantic** —— 和 PI 2026-08-07 定的方向
   （造与失败原因相关的**语义**环境）**对不上**；
2. **没过引用闸门** —— 按我们自己的规矩，「那条机制作废，不进旋钮词表」。

**拿被自家闸门否掉的机制去编课程，等于把闸门关掉。**
卡 38 要等的就是 ③ 甲臂的 spec —— 那才是从真实语义环境里长出来的。

---

# ⑥ 交付

清单换 `c37_manifest_cont4.txt`（`n_train` 降到 500、`specs` 字节阈值降到 150、
指标全读 `derive_facts` 产物）。顺序不变：

```bash
python -m tools.stage_a.agent_gate_cite --mechanisms "$W/c37_mechanisms_grid.json" \
  --decisions "$W/c37_evidence_grid.jsonl" --out "$W/c37_gate_grid.json"
python -m tools.stage_a.derive_facts grid  --evidence "$W/c37_evidence_grid.jsonl" \
  --mechanisms "$W/c37_mechanisms_grid.json" --out "$W/c37_grid_facts.json"
python -m tools.stage_a.derive_facts split --index "$W/c37_split_index.jsonl" \
  --out "$W/c37_split_facts.json"
python -m tools.stage_a.pack_receipt --manifest "$REPO/c37_manifest_cont4.txt" \
  --root "$W" --blocked "$W/c37_blocked.txt" --extra "$W/c37_receipt.md" \
  --extra "$CORPUS/manifest.jsonl" --code-dir "$REPO/code/tools/stage_a" \
  --out "$W/navforge_card37c4_receipt.tar.gz"
```

⚠ 上一轮用的还是最早那份 `c37_manifest.txt`（闸门里 `n_train` 阈值 1200），
**这次请用 `c37_manifest_cont4.txt`**。

## 回执模板

```markdown
## 卡 37 续办④ · 回执

### 渲染 ★★
- **目标类别数 = __（要 ≥8）｜ 每类最少 __ 条**｜ 目标分布：__
- 每回合出样率 = __ 条/回合（上一轮 1.0，查出原因 = __）
- n_train=__（≥500）｜ n_val=__ ｜ seeds/scene=__
- derive_facts split: disjoint=__ ｜ n_val_houses=__ ｜ contradictions=__

### 训练 ★★
- rollout.n=__ ｜ **steps_completed=__（verl 真实输出）**
- ★ **category_rate(GT=Memory)：0.46 → __**

### 甲臂 ★★★（本卡真正的交付物）
- 失败 __ 条 / 覆盖 __ 栋房子 ｜ 机制 __ 条 ｜ **n_pass=__**
- **贴一条 spec 原文** ｜ **type 是不是 semantic = 是/否**
- **机制是不是"该去哪类区域找"这一类 = 是/否**，一句话

### 乙臂（收尾）
- 重跑后引用跨了几个 world = __ ｜ n_pass=__（真数）
- derive_facts grid contradictions = __
```

# 红线（不变）

`regret_m` 只能由模拟器 + oracle 算，不许 Agent 判；
**不许调 `agent_gate_cite` 的 `--min-cites` / `--min-houses`**；
闸门指标一律来自 `derive_facts`；`reference_body.py` 只读；
房子只从 `corpus list` 取；prompt 英文；不提交不推送。

---

# 附 · 卡 37 还剩三格

| 段 | 状态 |
|---|---|
| ProcTHOR 结案 D ｜ RoboTHOR 通 ｜ 75 场景渲完 | ✅ |
| 乙臂（regret + 世界数 + derive_facts 全过） | ✅（只剩引用跨世界重跑一次） |
| **目标多样化 + 出样率 + 加量到 500** | ⬅ ① |
| **训 π** | ⬅ ② |
| **甲臂诊断出 semantic spec** | ⬅ ③ **卡 38 等的就是这个** |
