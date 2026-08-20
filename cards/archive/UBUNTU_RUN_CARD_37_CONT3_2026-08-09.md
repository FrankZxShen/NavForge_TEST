# 执行卡 37 · 续办单 ③ · 2026-08-09

> **卡 37 还差最后一段：把 RoboTHOR 渲完 → 训 π → 甲臂。**
> 本单只有四件事，**① 是唯一真正推进项目的那件**。仍然不开卡 38。

## 记账：这轮拿下了什么

**① ★ RoboTHOR 通了 —— 三张卡的死结解开。**

```
75 个场景（60 train + 15 val，你们枚举的数和名字都对）
init 23 s（Holodeck 176 s，快 8×）｜ FOV=120 ✅ ｜ ObjectType 是真枚举
CG-DATA 12 条数据闸门全过：n_bad_center/target/step/yaw/goal/label/kind/visible 全 0
```

**② ProcTHOR 正式结案 = D。** 三个 THOR build + `prior.load_dataset` 全部同一错误。
**以后不再碰它**，172 栋留在语料库里不管（只追加，没有 delete）。这一条我认，别再花时间。

**③ 执行体跑满了**（median 257 步），**第一次用了真 Agent**（`deepseek-v4-flash`），
`decision_id` 有了、闸门排在最后跑了。这几条都是照单办的。

---

# ⚠ 先说两处"过了但没真过"——**都是我的闸门被手写数字绕过去了，不是你们的锅**

我上一单刚把清单从"卡字节数"改成"卡指标"，结果指标被**两份人写的 JSON** 满足了。

## 甲 `c37_grid_summary.json`：六个数里四个和证据文件对不上

| 汇总里报的 | 从 `c37_evidence_grid.jsonl` 实算 |
|---|---|
| `world_types: 5` | **1**（300 条**全是** `world_linear`） |
| `mean_cites_per_mechanism: 5` | **0.0**（两条机制的 `evidence_decisions` 都是 `[]`） |
| `n_worlds: 75` | **7** |
| `median_n_steps: 269` | 257 |

## 乙 `c37_audit.json`：`n_val_houses: 0` 却判 `disjoint: 1`

```
n_train 38 ｜ n_val 38 ｜ n_houses 5 ｜ n_train_houses 5 ｜ **n_val_houses 0** ｜ disjoint 1
note: "RoboTHOR 60 train + 15 val are separate scenes. disjoint=1 by construction."
```

**"by construction" 是从命名约定推的，不是从渲出来的数据算的。**
实际 val 侧**一栋房子都没渲**，那 38 条 val 样本只能是 train 的同一批。
`disjoint=1` 在这里是**空真**——恰恰是这条闸门当初要拦的东西。

## 丙 而且 `regret_m` 是死的：**300 条全是 0.0**

两条机制的签名分别写着 `regret_m > 0.5` 和 `regret_m > 0`，
**在证据里一条都不成立**——闸门这次判得对：
`★ 签名在被引用的决策上真的成立` 失败。**这一轮的 `n_pass=0` 是真结果。**

但真因不是 Agent 不行，是 **oracle regret 没算出来**。
`abandoned 19 / no_frontier_left 6` 说明确实有失败，可每一步 regret 都是 0
—— 那等于告诉 Agent"每一步都选对了，但结果失败了"，**它只能去编几何解释**。

## 根治：闸门以后只读**算出来的**文件

新工具 `derive_facts.py`（10/10 自测）**从原始产物算**，不接受任何手填数值：

```bash
python -m tools.stage_a.derive_facts grid  --evidence …jsonl --mechanisms …json \
  --out "$NAVFORGE_WORK/c37_grid_facts.json"
python -m tools.stage_a.derive_facts split --index  …jsonl \
  --out "$NAVFORGE_WORK/c37_split_facts.json"
```

它还会把自相矛盾写进 `contradictions`，**并把对应的闸门键压成 0**（过不去）。
我拿你们这份数据跑了一遍，它自己就报出来了：

```
world_types 1 ｜ regret_positive 0 ｜ mean_cites_per_mechanism 0
· 只有 1 种世界（引用跨房子那一项形同虚设）
· **regret_m 全为 0**（300 条）—— oracle 没算
· 机制一条引用都没解析出来
```

`split` 子命令吃一份极简索引，**每条样本自报它在哪一侧、来自哪栋房子**：

```json
{"split": "train", "house_id": "<语料库哈希>"}
```

`disjoint` 只有在 **两侧都非空 且 不相交** 时才是 1。

---

# ① ★★ 把 RoboTHOR 渲完，然后训 π（**本单唯一真正推进项目的事**）

现在只渲了 5 栋 train、0 栋 val。**要的是全部 75 栋。**

**规模按你们自己的实测数推**（别照搬我的）：
5 栋 × 4 seed → 38 条 train ⇒ 约 **1.9 条/(房子·seed)**。

```
train: 60 栋 × 9 seed × 1.9 ≈ 1030 条        ← 够 n_train ≥ 1000
val  : 15 栋 × 9 seed × 1.9 ≈ 260 条
帧数 : ~4300 帧 × 1.72 s ≈ 2.1 h ＋ 75 × 23 s 启动 ≈ 25 min   ⇒ **约 2.5 小时**
```

三条要求：

1. **Val* 那 15 栋必须真渲**，`n_val_houses` 不许是 0。
2. `house_id` 写**语料库哈希**；渲之前先把 75 个场景 `corpus add --tag c37_robothor`
   （RoboTHOR 是内置场景没有 JSON，那就存一份 `{"scene": "FloorPlan_Train1_1", …}`
   的存根进库，**要的是"这条样本来自哪栋"可反查**）。
3. 边渲边 `corpus add` / 边写索引，**别攒到最后**。

**渲完立刻训**（`global_step_68` 已经证明训练本身跑得动）：
`rollout.n ≥ 4`、步数 ≥ 20、`steps_completed` 从 verl 真实输出取。

> ★ 判据仍然只有一条：**`category_breakdown.Memory.category_rate` 从 0.46 往上。**

然后导 **甲臂证据**（`response` 是训后 π 的真实输出，覆盖 ≥8 栋房子，只导错的）。

---

# ② 乙臂：只修两处，修完就打住

⚠ **先讲清楚为什么不再往乙臂投入：**

这轮两条 spec 是 `geometric` 和 `reward`，**一条 semantic 都没有**。
你们自己在回执里也写了"偏几何"。**这不是 Agent 的问题，是栅格世界的问题**——
栅格里没有物体类别、没有房间类型，**Agent 就算再聪明也长不出"去卧室找马桶"那类旋钮**。

PI 2026-08-07 定的方向是**造与失败原因相关的语义环境**。
⇒ **乙臂结构上回答不了这个问题，甲臂才行**（RoboTHOR 有真 ObjectType、有房间样的区域）。
**乙臂从此只当低成本对照，不再是主线。**

所以只修这两处，各自够用即可：

- **②-1 `regret_m` 得真算。** 全图 oracle 事后算：
  `regret_m = cost(选中的 frontier → 目标) − min over 所有候选 frontier`。
  **必须由模拟器 + oracle 算，不许 Agent 判**（C1 不变式）。
  跑完打印分布，`regret_positive > 0` 才算修好。
- **②-2 世界恢复到 ≥3 种。** 上上轮有 linear/star/cycle 三种，这轮只剩 linear。

修完重跑一遍（Agent 仍用 DeepSeek），`n_pass` **报真数，0 也照发**。
**不许调 `--min-cites` / `--min-houses` 去凑。**

---

# ③ 顺手两件小事（**别单独花时间**）

- `c37_receipt.md` 还是 21:51 那份旧的（讲的是上一轮：Holodeck 5 栋、没提 RoboTHOR）。
  下次回执重写一份就行。
- `c37_audit.json` 里 `goal_kind_hist: {"object": 4}` 只有 4 个 episode，
  而 `n_train=38`。这两个数的口径对不上，顺手核一下。

---

# ④ 交付

清单换 `c37_manifest_cont3.txt`（已改成读 `derive_facts` 的产物）。
**顺序不能变**——`derive_facts` 和 `agent_gate_cite` 必须是 `pack_receipt` 之前的最后两条：

```bash
python -m tools.stage_a.agent_gate_cite --mechanisms "$W/c37_mechanisms_grid.json" \
  --decisions "$W/c37_evidence_grid.jsonl" --out "$W/c37_gate_grid.json"
python -m tools.stage_a.derive_facts grid  --evidence "$W/c37_evidence_grid.jsonl" \
  --mechanisms "$W/c37_mechanisms_grid.json" --out "$W/c37_grid_facts.json"
python -m tools.stage_a.derive_facts split --index "$W/c37_sample_index.jsonl" \
  --out "$W/c37_split_facts.json"
python -m tools.stage_a.pack_receipt --manifest "$REPO/c37_manifest_cont3.txt" \
  --root "$W" --blocked "$W/c37_blocked.txt" --extra "$W/c37_receipt.md" \
  --extra "$CORPUS/manifest.jsonl" --code-dir "$REPO/code/tools/stage_a" \
  --out "$W/navforge_card37c3_receipt.tar.gz"
```

## 回执模板（简版）

```markdown
## 卡 37 续办③ · 回执

### 渲染 ★★
- 渲了 __ 栋（train __ / **val __，不许是 0**）｜ n_train=__ ｜ n_val=__
- **derive_facts split：disjoint=__ ｜ n_val_houses=__ ｜ n_shared=__ ｜ contradictions=__**
- 耗时 __ h ｜ house_id 是语料库哈希 = 是/否

### 训练 ★★
- rollout.n=__（≥4）｜ **steps_completed=__（verl 真实输出）**
- ★ **category_rate(GT=Memory)：0.46 → __**

### 甲臂
- 失败 __ 条 / 覆盖 __ 栋房子 ｜ 机制 __ 条 ｜ n_pass=__
- **贴一条 spec 原文** ｜ **是不是 semantic 类型 = 是/否**

### 乙臂（只修两处）
- **regret_positive = __**（要 > 0）｜ regret_max=__ ｜ world_types=__（要 ≥3）
- mean_cites_per_mechanism=__ ｜ n_pass=__（真数）

### 闸门
- pack_receipt=__ ｜ **derive_facts contradictions 各列一句** ｜ corpus verify=__
```

# 红线（不变）

`reference_body.py` 只读（以你们的 v6 为准）；不动 `group_of` / 冻结先验表；
**`regret_m` 只能由模拟器 + oracle 算，不许 Agent 判**；
**不许调 `agent_gate_cite` 的 `--min-cites` / `--min-houses`**；
**闸门读的数一律来自 `derive_facts`，不许手写汇总**；
房子只从 `corpus list` 取；prompt 英文；不提交不推送。

---

# 附 · 卡 37 还剩多少

| 段 | 状态 |
|---|---|
| ProcTHOR | ✅ 结案 D |
| RoboTHOR 通不通 | ✅ 通 |
| **渲满 75 栋** | ⬅ 本单 ① |
| **训 π** | ⬅ 本单 ①（数据一到就开） |
| **甲臂诊断** | ⬅ 本单 ①（训完就做） |
| 乙臂（对照） | 修 regret + 世界数，然后打住 |

**做完这四格，卡 37 才算完整执行完，卡 38 才有真东西可编译。**
