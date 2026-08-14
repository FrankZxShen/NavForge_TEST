# 执行卡 37 · 续办单 ⑦ · 2026-08-09

> **管线全线跑通了 —— 这是真的里程碑。但这一轮的三个数字结论都不成立，
> 而且原因是同一个：数据集里"答案永远是 Image 0"。**
> 本单只做四个数据修复，然后把这一轮**原样重跑一遍**。不开卡 38（理由在最后）。

## 先说真拿下的：**管线第一次全线贯通**

```
渲染 → 训 π（20 步 / rollout.n=4 / format 1.0）→ 导 rollouts（442 条）
  → 证据包（165 条失败 / 22 个场景）→ 真 Agent → 引用闸门 → **semantic spec**
```

**甲臂第一次产出 `type = semantic` 的机制并过闸（n_pass=2）**，
引用是真的（各 7 条、跨 4 个场景、decision_id 都存在），
`metadata` 里也自己标了 `trained_on: skewed(AlarmClock 86%)`。
**M2「模型能说 X 属于房间类型 Y，却不能转化成"朝显示 Y 的那个视角走"」
正是 PI 2026-08-07 要的那类机制。** 这一步办得好。

**下面四条不是否定这些，是说这一轮的数还不能用。**

---

# ★★★ 根因：**答案永远是 Image 0**

`c37_rollouts_after_train.jsonl` 442 条，`ground_truth` **只有两种取值**：

```
"Frontier Image 0\nReason:"  × 221
"Memory   Image 0\nAnswer: " × 221
                    ↑ 442/442 全是 Image 0
```

`probe_nav_reward` 自己也把证据摆出来了：

```
gt_index_hist（两个类别都是）      : {"0": 221}
accuracy_by_gt_index               : 只有键 "0"
best_constant_answer               : "Frontier Image 0"（恒答它 = 0.5）
category_breakdown.Frontier.lift_given_category : **0.0**
category_breakdown.Memory  .lift_given_category : **0.0**
```

**`lift_given_category` 两个都是 0.0** —— 意思是：**类别选对之后，索引选择跟瞎猜一模一样。**
而"选哪个 frontier"正是这个项目要训的东西。**它现在是零。**

⇒ 三个结论连带失效：

| 报告里写的 | 实情 |
|---|---|
| ★ `category_rate(GT=Memory)：0.46 → 1.00` | **不可比**。0.46 是在 GT 索引有变化的数据上量的；这份数据 GT 恒为 0，`category_rate` 退化成"模型有没有说 Memory 这个词"。**不是学会了，是任务塌了。** |
| `grade: OK —— 可以谈放量` | `group_sanity.ok = **false**`，工具自己写着「**27 个组里出现了不止一种 GT ⇒ group_id 打错了，组内统计全部作废**」。`effective_group_rate=1.0` / `n_dead_stuck=0` 全部作废。 |
| 甲臂 2 条机制过闸 | **引用那部分是真的**；但签名那部分是空过 —— 见下面第 ③ 条。 |

⚠ 这个病卡 23/24 修过一次（当时 `GT=1 的 accuracy 0.029 → 0.451`）。
**RoboTHOR 这条新管线上它又回来了。**

---

# 四个修复（**都在数据侧，改完把这一轮原样重跑**）

## ① ★★★ 打散答案位置

正确答案不许恒在第 0 位。**四个选项随机排，`y_idx` 随机落在 0–3。**
改完用 `probe_nav_reward` 自查，要看到：

```
n_distinct_gt ≥ 4 ｜ gt_index_hist 四个索引都有 ｜ accuracy_by_gt_index 四个键都在
```

**在这条修好之前，训练数字和 Agent 诊断都是在诊断这个 artifact，别再跑。**

## ② ★★ `house_id` 是空串的哈希

442 条里 **360 条的 `house_id = "d41d8cd98f00"`**。
那是 **MD5("") 的前 12 位** —— 等于**没写**。全表只有 6 个不同的 house_id。

```python
>>> hashlib.md5(b"").hexdigest()[:12]
'd41d8cd98f00'
```

语料库反查因此是断的（红线第 1 条）。**`house_id` 必须是那栋房子在
`corpus/manifest.jsonl` 里的真实哈希**，取不到就报错，**不许 hash 一个空串糊过去**。

⚠ **我猜到源头了，就在你们自己那个修改里**（我已原样采纳，改得对）：

```python
hidx = build_house_index(house) if (house and not isinstance(house, str)) else {}
```

RoboTHOR 的 `house` 是场景名字符串 ⇒ **`hidx` 恒为 `{}`** ⇒ 下游拿不到房子内容，
`house_id` 就哈希了个空串。**顺带一个更要紧的后果：物体类别 / 房间信息也一起没了**
——而 RoboTHOR 最大的优势恰恰是 `objectType` 是真枚举。

**正确做法：RoboTHOR 走 `event.metadata["objects"]` 建索引**
（那里有真 `objectType`、`position`、`parentReceptacles`），
`house_id` 用场景名对应的语料库存根哈希。**这一条修好，② 和"语义标签"一起解决。**

## ③ ★★ `regret_m` 在 THOR 侧没真算

`c37_evidence_thor.jsonl` 165 条里：**`regret_m = 0.5` 有 163 条，`1.0` 有 2 条。**
这是个占位常数，不是 oracle 算的后悔值。

后果：M1 的签名 `regret_m > 0`、M2 的 `regret_m > 0.3` **在每一行上都恒真**，
所以闸门的「签名在被引用的决策上成立 7/7」是**空过**。

乙臂那边你们已经把 `regret_m` 真算出来了（390 条正值、max 11.72）。
**THOR 侧照同一套做**：`regret_m = cost(选中视角对应的 frontier → 目标)
− min over 所有候选`。**由模拟器 + oracle 算，不许 Agent 判。**

## ④ `group_id` 按 prompt 分，不按 episode 分

现在 `group_id = rt_Train9_5_s0` 这种，一个 episode 一组，组里有 32 条、GT 混着
—— 所以 27 组全是 mixed。**GRPO 的组 = 同一个 prompt 的 n 个 rollout。**
导出时按 prompt 分组（组大小 = `rollout.n`）。

⚠ 顺带确认一件事：**verl 训练时的分组是不是也是这样错的？**
如果是，那 20 步的优势是跨不同 prompt 算的，**那不叫 GRPO**。
看一下 verl 的 dataloader 是按什么键分组的，回执里写一句。

---

# ⑤ 改完重跑（顺序不变）

```
打散答案位置 + 修 house_id + THOR 侧真算 regret_m + group_id 按 prompt
   → 重训 20 步（配置不变）→ 导 rollouts → probe_nav_reward → 甲臂 → 闸门
```

**目标平衡（`top_goal_share ≤ 0.35`）继续后台补**，
补完了就一起进这一轮；没补完不挡重跑 —— **①才是挡路的那个。**

# ⑥ 乙臂：已达标，封存

`n_pass=2`、引用跨 3 个 world、`contradictions=[]`、`regret_positive=390`。
**不用再动了。** 两条机制是 `geometric`/`reward`，符合预期（栅格里没有语义），
**作为低成本对照留档即可。**

---

# ⑦ 为什么还不能开卡 38

甲臂这两条 spec 是我们第一次拿到的 semantic 机制，**但它们诊断的是 artifact**。
看 M1 自己的措辞：

> *"67/133 wrong Frontier choices select Image 3 …
> **suggesting a positional bias** rather than content-based direction selection."*

**Agent 说的是对的 —— 那确实是位置偏置。因为正确答案恒在第 0 位。**
拿这条 spec 去编课程，等于给一个数据 bug 造场景。

**卡 38 要等的是：①–④ 修完之后重跑出来的那一版甲臂 spec。**
到那时如果 M2 那类「语义知道但用不上」的机制还在，**它就是真的**，卡 38 立刻开。

---

# ⑧ 交付

清单换 `c37_manifest_cont7.txt`（新增三条：GT 多样性、组健康、类别内 lift）。

```bash
python -m tools.stage_a.probe_nav_reward --sage-root "$SAGE_ROOT" \
  --responses "$W/c37_rollouts_after_train.jsonl" --out "$W/c37_probe_after.json"
python -m tools.stage_a.agent_gate_cite --mechanisms "$W/c37_mechanisms_thor.json" \
  --decisions "$W/c37_evidence_thor.jsonl" --out "$W/c37_gate_thor.json"
python -m tools.stage_a.derive_facts split --index "$W/c37_split_index.jsonl" \
  --out "$W/c37_split_facts.json"
python -m tools.stage_a.pack_receipt --manifest "$REPO/c37_manifest_cont7.txt" \
  --root "$W" --blocked "$W/c37_blocked.txt" --extra "$W/c37_receipt.md" \
  --extra "$CORPUS/manifest.jsonl" --code-dir "$REPO/code/tools/stage_a" \
  --out "$W/navforge_card37c7_receipt.tar.gz"
```

## 回执模板

```markdown
## 卡 37 续办⑦ · 回执

### 四个修复
- ① **gt_index_hist = __**（四个索引都要有）｜ n_distinct_gt=__（≥4）
- ② house_id 空串哈希已修 = 是/否 ｜ 不同 house_id 数 = __（应≈场景数）
- ③ THOR 侧 **regret_positive=__ ｜ regret_max=__ ｜ 不同取值数=__**（不能是 1–2 个）
- ④ group_id 按 prompt 分 = 是/否 ｜ **group_sanity.ok = __**
- ④-b **verl 训练时按什么键分组 = __**（是不是也错了）

### 重跑后的判据
- ★ **category_rate(GT=Memory) = __**
- ★★ **lift_given_category：Frontier __ ｜ Memory __**（**这个 >0 才算真学到了**）
- accuracy=__ ｜ lift_over_constant=__ ｜ index_entropy=__ ｜ grade=__

### 甲臂（重跑版）
- 机制 __ 条 ｜ n_pass=__ ｜ **签名这一项是不是还靠恒真的 regret 过的 = 是/否**
- **贴一条 spec 原文** ｜ type=__ ｜ 是不是"选错区域/房间类型"这一类 = 是/否

### 目标平衡（后台）
- top_goal_share=__（≤0.35）｜ goal_balance_ok=__
```

# 红线（不变）

`regret_m` 只能由模拟器 + oracle 算；`house_id` 必须是语料库真实哈希、取不到就报错；
`rollout.n ≥ 4`；**不许调 `agent_gate_cite` 的 `--min-cites` / `--min-houses`**；
闸门指标一律来自 `derive_facts` / `probe_nav_reward` 的实算输出；
`reference_body.py` 只读；prompt 英文；不提交不推送。

---

# 附 · 卡 37 收官还差什么

| 段 | 状态 |
|---|---|
| ProcTHOR 结案 D ｜ RoboTHOR 通 ｜ 渲染 910/442 ｜ disjoint=1 | ✅ |
| 训 π 跑通（20 步 / format 1.0） | ✅ |
| 乙臂（n_pass=2、跨 3 world、contradictions=[]） | ✅ **封存** |
| 甲臂管线贯通、产出 semantic spec 并过闸 | ✅ **形式成立** |
| **① 答案位置打散 → 重跑，让数字有意义** | ⬅ 唯一挡路的 |
| ②③④ house_id / regret_m / group_id | ⬅ 同一轮一起改 |
| 目标平衡 ≤35% | 后台 |

**管线这一层已经完成了。剩下的全是数据质量 —— 改完重跑一轮，卡 37 收官，卡 38 开。**
