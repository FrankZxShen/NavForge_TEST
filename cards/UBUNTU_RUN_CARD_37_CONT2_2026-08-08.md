# 执行卡 37 · 续办单 ② · 2026-08-08

> **仍然不开卡 38。** 这一轮有真进展，但两块都还差一口气。
> **本单四件事，① 是解卡的那一件，先做它。**

## 先记账：这轮真正推动的东西

**① 执行体跑起来了 —— 这是本轮最大的进展。**

```
上一轮：n_steps = 0 × 75，reached = False × 75      ← 一步没走
这一轮：arrived 151 ｜ running 32 ｜ abandoned 13 ｜ no_frontier_left 4 ｜ step 最大 257
```

**卡 31 起悬了 6 张卡的「100% 卡停」到此为止。** 证据包也从"回合结果"变成了决策级
（`agent_xz` / `chosen_xz` / `n_candidates` / `step` / `outcome`）。

**② Probe1–3 做得干净，而且证伪了我的假设 —— 这条负结果很有价值。**

| 探针 | 结果 |
|---|---|
| Probe1 最低 y 的物体 | **y=0.237**，墙 `[0, 2.917]` —— **全是正的** |
| Probe2 删掉门窗 | `size.y` **纹丝不动** ⇒ **我那个 holePolygon 假设错了，作废** |
| Probe3 材质修 + 不改 schema | **THOR 直接拒收，schema 1.0.0 是 CreateHouse 的必要条件** |

Probe3 尤其关键：它把「不改 schema」这条路**彻底堵死**了。
`size.y=42.7` 既不来自物体也不来自墙也不来自门窗 —— **那就是 C# 侧建出来的东西**，
Python 这边确实没法修。你们这个判断我认。

---

# ① ★★ 换 RoboTHOR —— 这是真正解卡的一步（**先做这个**）

我们已经在"把房子塞进 THOR"这件事上卡了三张卡。**换一个不需要塞的。**

**RoboTHOR 是 AI2-THOR 内置的原生场景**，不走 procedural、不 CreateHouse、
不转格式、不需要 Objaverse hook：

```python
c = Controller(commit_id=THOR_COMMIT_ID, scene="FloorPlan_Train1_1",
               fieldOfView=120, width=512, height=512, ...)
ev = c.step(action="GetReachablePositions")     # 就这样，没有别的步骤
```

它一次解掉我们所有卡点：

| 我们的卡点 | RoboTHOR |
|---|---|
| 格式转换 / schema | **不存在**，原生场景 |
| `objectType` 是 `Undefined`（卡 22 查了一整张卡） | **真枚举**：`Bed` / `Toilet` / `Television` |
| `house_split.disjoint` 一直是 0 | **train/val 本来就是不同房子**，自动 1 |
| 只有 5 栋能渲 | **~60 train + ~15 val** |
| 启动 176 s（Objaverse 运行时编译） | 原生资产，快得多 |

而且它**就是 ObjectNav 的标准 benchmark**，我们的数字将来可以和别人比。

**场景名**：`FloorPlan_Train{1..12}_{1..5}`、`FloorPlan_Val{1..3}_{1..5}`。
⚠ **这个数字请你们自己枚举确认**（挨个 `reset` 试一遍，能起来的记下来），
**别信我报的数**——我没在你们那台机器上跑过。

**做法（约 2 小时）：**

1. **先起 2 栋**：确认能 reset、`metadata["fov"]==120`、`GetReachablePositions` 有点。
   —— **这一步过不了就立刻告诉我，别往下堆。**
2. 过 `check_navdataset` 那 11 条闸门（`thor_render_poses` 的渲染管线**一行不用改**，
   只是 `strategies()` 里换成直接 `scene="FloorPlan_..."`，不走 `CreateHouse`）。
3. **枚举可用场景 → 全部 `corpus add --tag c37_robothor`**（红线：只从 `corpus list` 取）。
4. **按房子切**：Train* 全进 train，Val* 全进 val ⇒ `n_shared=0`、`disjoint=1`。
5. 批量渲 **60 栋 × 20 seed ≈ 1200 条**，`house_id` 写**语料库哈希**。
6. 渲完 ⇒ **PART 2 训练立刻解锁**（`global_step_68` 已经证明训练本身跑得动）。

**RoboTHOR 的语义结构够不够？** 它是多区域公寓、12 类标准目标物体，
「该去哪个区域找」这件事成立 —— **够训第一轮。**
语义花样不如 ProcTHOR 丰富（多卧室多卫生间那种 decoy 少），
但**60 栋能训 vs 172 栋渲不出来，先要能训。**

---

# ② ProcTHOR 最后 30 分钟：Probe4 从来没真跑过

三处对不上，得先说清楚：

| 文件 | 说法 |
|---|---|
| `c37_receipt.md` | **verdict D**，三个 THOR 全试完，fdb56f1c 同样报错 |
| `c37_procthor_verdict.json` | **verdict B**，`tried` 里 fdb56f1c 写着 *downloading*，Probe4 *timed out* |
| `c37_train_log.json` | fdb56f1c *downloaded, **pending test*** |

⇒ **Probe4（`prior.load_dataset`）到现在为止一次都没跑完。**
而它恰恰是唯一绕得开 Probe3 那个死结的路径 —— **官方分发的房子本来就是 schema 1.0.0，
根本不需要改写**，而"改写 schema"正是你们判定的根因。

```python
import prior
d = prior.load_dataset("procthor-10k")
h = d["train"][0]
print(h["metadata"]["schema"])                  # 期望本来就是 1.0.0
c.reset(scene=h); c.step(action="TeleportFull", **h["metadata"]["agent"])
print(len(c.step(action="GetReachablePositions").metadata["actionReturn"]))
```

**30 分钟。通了就是意外之喜（172 栋回来了）；不通就写 `verdict: "D"` 结案，
以后不再碰 ProcTHOR。** 这一条**排在 ① 后面，别抢时间**。

---

# ③ 乙臂第三次：三个洞一起补，别再分轮

## ③-1 ★ 闸门比机制文件早了 33 分钟

```
c37_gate_grid.json      20:54
c37_mechanisms_grid.json 21:27      ← 晚 33 分钟
```

闸门输出里 `mechanism_id: "?"`，而机制文件里明明是 `frontier-exhaustion-complex`
—— **闸门判的是被覆盖前的旧文件**。⇒ **`n_pass=0` 连续第二轮不是真结果。**

`pack_receipt` 挡不住这种"产物之间互相过期"（它只保证"闸门看的 = tar 里装的"）。
**规矩：`agent_gate_cite` 必须是 `pack_receipt` 前的最后一条命令。**

## ③-2 `evidence_decisions` 得是 decision_id 列表，不是数字

```
证据行里： "evidence_decisions": 4        ← 和 n_candidates 一样，是个计数
机制里：   "evidence_decisions": 75 / 0   ← 也是计数
闸门要的： ["d0007", "d0031", "d0144"]     ← 引用哪几条决策
```

而且**证据行现在没有 `decision_id` 字段**，所以根本无从引用。
先给每条决策一个稳定 id，机制再引它。

## ③-3 签名在当前证据格式下**永远不可能过**

闸门的 `SIGNATURE_PATTERNS` 只认 regret 类可判定谓词
（`regret 高` / `regret 为零` / `选了非最优`），
而证据行里**没有 `regret_m`**。你们写的
`"exhausted_frontiers=True after all frontier cells visited"` 它读不懂，判不可核。

**两条路选一条**（我建议前者）：
- **证据行补 `regret_m`**（全图 oracle 事后算：这一步选的 frontier 与最优 frontier 的代价差），
  签名写成 `"regret_m > 0 at chosen frontier"`；
- 或把签名改写成闸门词表里已有的形式。

⚠ `regret_m` 必须由**模拟器 + oracle 事后算**，**不许让 Agent 判**（C1 不变式）。

## ③-4 世界窄了

```
上一轮：world_linear / world_star / world_cycle 各 25 seed
这一轮：**只有 world_linear**，seed 0–4
```

「引用来自 ≥2 栋房子」现在是**空集判 true**，是假过。
**至少 3 种世界 × 各 ≥10 seed。**

## ③-5 还是没用 Agent

两条机制仍是手写的，第二条自己写着 `evidence_decisions: 0` —— **零证据的机制**。
**卡 37 PART 3 要回答的就是「Agent 能不能自己从失败里长出旋钮」，
手写的回答不了这个问题。** DeepSeek 或本地 Qwen3-VL-2B 都行，prompt 英文，换了写一句。

---

# ④ 用新清单

这轮用的还是旧的 `c37_manifest.txt`（`c37_grid_summary.json` 没出）。
**换成 `c37_manifest_cont.txt`**（上一单里发过，本单再附一份），
它把乙臂改成卡内容：`median_n_steps ≥ 1`、`n_decisions ≥ 100`、
`mean_cites_per_mechanism ≥ 3`。`n_pass` 仍然**报真数，0 也照发**。

新增两条（本单已加进清单）：

```
渲染 :: metric :: $WORK/c37_audit.json :: n_train :: 1000
渲染 :: metric :: $WORK/c37_audit.json :: house_split.disjoint :: 1
```

---

# 优先级（**按这个顺序，别并行铺开**）

| 序 | 事 | 时长 | 为什么排这儿 |
|---|---|---|---|
| **1** | **RoboTHOR 起 2 栋** | 30 min | **解卡的那一步**，成了后面全通 |
| 2 | RoboTHOR 枚举 + 入库 + 切分 + 批量渲 | ~2 h | 直接喂 PART 2 |
| 3 | **训 π**（数据一到就开） | 数小时 | 三张卡在等这个 |
| 4 | ProcTHOR Probe4 | 30 min | 唯一没试的路径，通了是白赚 |
| 5 | 乙臂第三次（③-1…③-5） | ~2 h | 不依赖上面任何一格，等渲染时穿插 |

**1 过不了就立刻停下告诉我**，把 `reset` 的报错原样贴上来 —— 那说明 THOR 本身有问题，
不是场景的问题，得换个方向想。

# 红线（不变）

不改 `reference_body.py`（我这边已换成你们的 v6，以你们为准）；
不动 `group_of` / 冻结先验表；**不许调 `agent_gate_cite` 的 `--min-cites` / `--min-houses`**；
`regret_m` 只能由模拟器 + oracle 算，不许 Agent 判；房子只从 `corpus list` 取；
prompt 英文；不提交不推送。
