# 执行卡 37 · 续办单 ⑤ · 2026-08-09

> **数据够了。现在唯一该做的事是：训 π，然后甲臂。**
> **不要再等目标平衡** —— 理由在 ② 。平衡这件事放后台边训边补。

## 渲染这一段过了，是真过

```
n_train 910 样本 ｜ n_val 442 ｜ 71 train episodes / 14 val episodes
n_train_houses 60 ｜ n_val_houses 14 ｜ n_shared 0 ｜ disjoint 1 ｜ contradictions []
8 类目标 ｜ 12 条数据闸门全 0 坏样本
```

`derive_facts split` 自己算的，不是手写的。**卡 36 起卡了四轮的渲染，这一格拿下了。**

---

# ① ★★ 立刻训 π（**本单唯一必须做的事**）

你们在 `c37_blocked.txt` 里写：

> *"数据已就绪（8类目标 902 train样本），但 steps_completed=0 未启动训练。
> 目标多样性达标但每类样本不足30（除AlarmClock）。"*

**这个谨慎我理解，但这一轮请照我说的做：先训。** 三个理由：

1. **训练循环到今天为止一次都没跑满过 20 步。** 卡 36 是 `global_step_68` 但验证挂了，
   卡 37 四轮全是 0。**"这条管线能不能端到端跑完"本身就是这张卡欠的答案**，
   拖到下一轮只会再欠一轮。
2. **目标偏斜不会让本卡的判据失效。** 判据是
   `category_breakdown.Memory.category_rate` —— 按卡 28/29 的口径，
   这个 `category` 是**四选一问题里的答案类别**，不是 `objectgoal`。
   两者是不同的东西。⚠ **跑完顺手确认一下**：`probe_nav_reward` 打出来的
   `category_breakdown` 的键如果是 `AlarmClock / Apple / …`，那我说错了，
   立刻告诉我，那种情况下这一轮的数只能当冒烟看。
3. **910 条对第一轮足够。** 我们要看的不是最终性能，是**这个数会不会动**。

**参数**：`rollout.n ≥ 4`（组内优势，这条不能省）、步数 ≥ 20、
`steps_completed` 从 verl 真实输出取（别手写）。显存按卡 36 那次能跑的配置来。

> ★ **`category_rate(GT=Memory)`：0.46 → __**
> 涨了 / 平了 / 掉了，**三种结果都算有效交付**，照实写。

# ② 甲臂（训完立刻做）—— **卡 38 等的就是它**

导训后 π 的失败（`response` 是真实输出、覆盖 ≥8 栋房子、只导错的）→ 证据包 →
真 Agent → `agent_gate_cite` → spec。

**这是整张卡真正的产出。** 乙臂那两条 spec 是 `geometric`/`reward`，
在栅格里长不出语义旋钮；**只有 RoboTHOR 上有真 ObjectType，
Agent 才可能说出"该去哪类区域找"。**

回执里必答一句：**这次的机制是不是"选错区域/房间类型"这一类？是 / 否。**

---

# ③ 目标平衡：**后台补，不挡训练**

我上一单的闸门 `n_goal_categories ≥ 8` **是个 presence 指标，挡不住不平衡** ——
8 类是有了，但只有 9 个 episode 换了目标，**AlarmClock 仍占绝大多数**
（你们自己在 `requirements.gap` 里写了"7/8 类 <30 条"）。**这是我的闸门没设好。**

`derive_facts split` 已升级（14/14 自测），现在**直接算占比**：

```
[PASS] ★★ 8 类都在但一类占 90% ⇒ 判不均衡（卡 37 那次 AlarmClock 87%）
[PASS] ★ 索引里没写 objectgoal ⇒ 说缺，不猜
[PASS] ★ 行数 vs 样本数两套口径分开（卡 37 撞过 71 vs 910）
```

**要你们配合两件事：**

1. **`c37_split_index.jsonl` 每行加两个字段**：

```json
{"seed_path": "...", "house_id": "...", "split": "train",
 "objectgoal": "Mug", "n_samples": 13}
```

（现在的索引没有 `objectgoal`，占比算不出来；`n_samples` 是这个 episode 出了几条
NavDataset 样本 —— 没有它就只能按 1 行 1 条算，那正是 `71` 与 `910` 差 13 倍的来源。）

2. **目标占比目标值：单类 ≤ 35%。** 按现在 12.8 条样本/episode 估，
   大约再补 **35–40 个换了目标的 episode** 就能压下去，**不用全量重渲**。

⚠ **THOR 进程不稳**（你们提到的）：**一个场景一个进程、跑完就退**，
失败的记下来重试，别用一个长驻进程扫全部 —— 长驻进程挂一次就丢一批。

---

# ④ 三件顺手的小事（**别单独花时间**）

- `n_houses 74 / n_val_houses 14`，但 RoboTHOR 是 75 / 15 —— **有 1 个场景悄悄掉了**，
  查一下是哪个、为什么（多半就是 THOR 挂的那次）。
- `c37_train_log.json` 里 `train_episodes: 69`，`c37_audit.json` 里 `n_train_episodes: 71`
  —— 两个数对不上，统一口径。
- 回执里 `c37_receipt.md` 一直没更新，还是几轮前那份。这次重写一份短的。

---

# ⑤ 交付

清单 `c37_manifest_cont5.txt`（新增目标平衡这条硬闸门）。顺序不变：

```bash
python -m tools.stage_a.agent_gate_cite --mechanisms "$W/c37_mechanisms_thor.json" \
  --decisions "$W/c37_evidence_thor.jsonl" --out "$W/c37_gate_thor.json"
python -m tools.stage_a.derive_facts split --index "$W/c37_split_index.jsonl" \
  --out "$W/c37_split_facts.json"
python -m tools.stage_a.pack_receipt --manifest "$REPO/c37_manifest_cont5.txt" \
  --root "$W" --blocked "$W/c37_blocked.txt" --extra "$W/c37_receipt.md" \
  --extra "$CORPUS/manifest.jsonl" --code-dir "$REPO/code/tools/stage_a" \
  --out "$W/navforge_card37c5_receipt.tar.gz"
```

## 回执模板

```markdown
## 卡 37 续办⑤ · 回执

### 训练 ★★（本单核心）
- rollout.n=__ ｜ batch=__ ｜ **steps_completed=__（verl 真实输出）**
- ★ **category_rate(GT=Memory)：0.46 → __**
- **`category_breakdown` 的键长什么样 = __**（是答案类别还是 objectgoal？）

### 甲臂 ★★★（卡 38 等这个）
- 失败 __ 条 / 覆盖 __ 栋房子 ｜ 机制 __ 条 ｜ **n_pass=__**
- **贴一条 spec 原文** ｜ type = __
- **机制是不是"选错区域/房间类型"这一类 = 是 / 否**，一句话

### 目标平衡（后台）
- 补渲 __ 个 episode ｜ **top_goal_share = __（要 ≤0.35）** ｜ goal_balance_ok=__
- split_index 是否已加 objectgoal / n_samples = 是 / 否

### 闸门
- pack_receipt=__ ｜ derive_facts contradictions=__ ｜ 掉的那个场景 = __
```

# 红线（不变）

`rollout.n ≥ 4` 不许省；`steps_completed` 取 verl 真实输出；
`regret_m` 只能由模拟器 + oracle 算；**不许调 `agent_gate_cite` 的
`--min-cites` / `--min-houses`**；闸门指标一律来自 `derive_facts`；
`reference_body.py` 只读；prompt 英文；不提交不推送。

---

# 附 · 卡 37 只剩两格

| 段 | 状态 |
|---|---|
| ProcTHOR 结案 D ｜ RoboTHOR 通 ｜ **渲染 910/442、disjoint=1、8 类目标** | ✅ |
| 乙臂（regret 390、3 世界、derive_facts 全过；引用只抄开头 = 已记录的真结果） | ✅ |
| **训 π** | ⬅ ① |
| **甲臂出 semantic spec** | ⬅ ② **卡 38 等这一个** |

**这两格做完，卡 37 收官，卡 38 才有合格的输入。**
