# 执行卡 37 · 续办单 · 2026-08-08

> **卡 37 没有结束。不开卡 38。** 本单只做两件事：
> **① 把乙臂重做一遍（它现在什么都没测到）；② PART 1 还剩三个没试的探针。**
> 训练 / 甲臂**照旧 blocked，不用管**——它们确实卡在渲染上。

## 先说做得好的

PART 1 这一轮是**合格的排障**：按 1.0 → 1.1 → 1.2 → 1.3 → 1.4 顺序走，
四个数全给了，`verdict.json` 字段完整，`tried` 列了 7 条。
**读数 B 成立**：`objects=114`、房子建起来了、agent 在 bounds 里。这比卡 36 前进了一大截。

`pack_receipt` 也用上了，`_check.json` 是这一次跑出来的、和 tar 里的产物对得上——
**连着三张卡的"闸门读旧产物"到此为止。**

顺带一条大好消息：卡 36 的 checkpoint 是 **`global_step_68`**。
**训练跑得动，68 步。** 显存那一整节（PART 2.3）作废，**只差数据**。

---

# 甲 · 乙臂必须重做（**三处独立缺陷，现在等于没测**）

`pack_receipt` 把乙臂判成 `done` 了。**那是我的清单太松，不是你们的错**——
我只卡了"文件在不在"和 `n_pass ≥ 0`。摊开看内容，三处都空：

## 甲-1 ★★ 75 个"自然失败"全部 `n_steps == 0`

```
reached : False × 75
n_steps : 0 × 75          ← 全部
world   : world_linear 25 ｜ world_star 25 ｜ world_cycle 25
```

**策略一步都没走。** 这不是"frontier 选错了"，是**根本没开始跑**。
三种世界 × 25 seed，无一例外——**这是执行体/世界接线断了，不是策略的失败。**

⚠ 这正是卡 31「87% stuck」那个形状，也是 v7 转向时定过的判据：
**卡停 100% 是稻草人执行体的产物，不是可训信号。**
所以在这份数据上生成的那两条机制
（`frontier_exhaustion_complex_topology`「所有 frontier 都探完了」、
`exploration_inefficiency`「策略偏好近处 frontier」）——
**agent 一步没走，这两件事都没有发生过。**

**先修这个。在 `n_steps` 有正常分布之前，乙臂后面全是空转。**
排查从这两处入手：世界构造出来有没有可达的 frontier（`world_dsl` 生成即拒绝那一层过了没）；
`reference_body` 拿到的 `PartialMap` 初始观测是不是空的（空 ⇒ 第一步就 `planner_no_source`）。
**`reference_body.py` 是冻结的，不许改**——要改就是世界那一侧。

## 甲-2 证据包给的是"回合结果"，不是"决策记录"

```
现在的字段： group_id / world / seed / reached / mode / n_steps
```

`agent_gate_cite` 要核的是**一条条决策**：`decision_id`、`arm`、`regret_m`、
选了哪个 frontier、最优是哪个。这些**一个都没有**，所以它无从核起。

**别自己写导出器**——`evidence_pack.py` / `evidence_pack_stale.py` 就是干这个的，
卡 19 起一直在用，prompt 也已经全英文。**用现成的。**

## 甲-3 `n_pass = 0` 是字段名对不上，不是真结果

`c37_gate_grid.json` 里 `引用数 ≥ 3` 报 `(false, 0)`，
可 `c37_mechanisms_grid.json` 里明明写着 `"cites": [0,1,2,3,4]` —— **五条**。
闸门读的是**别的键**：

| 闸门读 | 你们写的 |
|---|---|
| `evidence_decisions` | `cites` |
| `observable_signature` | **没有这个字段** |
| `mechanism_id` | `mechanism` |

所以两条机制都是"零引用 + 签名不可核"被判掉的。**这个 0 不能当结论用。**
（另外 `cites: [0,1,2,3,4]` 是**下标**，而 `by_id` 要的是**决策 ID**——
证据包按甲-2 重做之后，引用要写真实的 `decision_id`。）

## 甲-4 这一轮**没有用 Agent**

回执写着 `用的 Agent = 无 (failure analysis based mechanism generation)`。
那两条机制是手写的。**而卡 37 PART 3 要回答的问题就是"Agent 能不能自己长出旋钮"**
—— 手写的机制回答不了它。

**DeepSeek 或本地 Qwen3-VL-2B 都行，换了写一句就完事。prompt 必须英文。**

## 甲-5 重做后要交的东西

新增一个 `c37_grid_summary.json`（闸门会读它，见新清单）：

```json
{"n_episodes": 0, "n_fail": 0, "median_n_steps": 0, "n_decisions": 0,
 "mean_cites_per_mechanism": 0.0, "agent_model": "deepseek-… | Qwen3-VL-2B",
 "n_injected_failures": 0}
```

三条硬线：**`median_n_steps ≥ 1`**（不许再全 0）、**`n_decisions ≥ 100`**、
**`mean_cites_per_mechanism ≥ 3`**（证明闸门真的读到了引用）。
`n_pass` 仍然**报真数，0 也照发**——我要的是真信号，不是过关。

---

# 乙 · PART 1 还剩三个探针（**都是分钟级**）

## 乙-1 ★ `sceneBounds.size.y = 42.7` —— 你们盯了 center，没盯 size

```
size   = (x 11.7, y 42.7, z 7.8)      ← x/z 是正常房子，y 是 42.7 米
center = (5.13, -18.44, 3.78)
⇒ y ∈ [-39.8, +2.9]                   ← 天花板 2.9 m 完全正常，
                                          但**有东西伸到地板下面 40 米**
```

bounds 烂了，navmesh 就烤在一个荒唐的盒子里，`GetReachablePositions` 报什么都不奇怪。
**先找出是谁**（一行）：

```python
ys = [(o["objectId"], o["position"]["y"]) for o in ev.metadata["objects"]]
print(sorted(ys, key=lambda t: t[1])[:5])
print(sorted(ys, key=lambda t: t[1])[-3:])
```

**我的首要嫌疑：你们转换器里合成的 `holePolygon`。** `convert_procthor.py` 和
`_ensure_thor_compat` 在门窗缺 `holePolygon` 时用 boundingBox 的**世界绝对坐标**补：

```python
win["holePolygon"] = [{"x": bbmin.x, "y": bbmin.y, "z": bbmin.z},
                      {"x": bbmax.x, "y": bbmax.y, "z": bbmax.z}]
```

但 THOR 的 `holePolygon` 是**墙面局部二维坐标**（沿墙偏移 + 高度），不是世界坐标。
喂世界坐标进去，洞会开到墙外几十米——**恰好长成 42.7 米高的 bounds**。

**5 分钟验**：先打印这次合成了几个 `holePolygon`（0 个 ⇒ 假设不成立，跳过）；
非 0 就**把 doors/windows 整段删掉再建一次**，看 `size.y` 会不会掉回 ~3。
掉回去了 ⇒ 就是它，改成局部坐标或干脆不合成。

## 乙-2 1.2 没有按我写的做

我写的是「**把 schema 那一句注掉，其余转换保留**」。
你们做的是 `Schema 0.0.1 without conversion`（整个转换都去掉）→ 报 material 格式错。
**「材质修、schema 不改写」这个组合从来没跑过**，而它恰恰是最可能有信息的那一格。补跑一次。

## 乙-3 1.4 官方加载路径从没试过

`verdict.path = "raw_json"`。你们试的是 `procthor.House.validate()` 和
`Controller(scene=house)`，**都还是那批磁盘 JSON**。

`train_00002.json` 只有 6.8 KB，`train_00001.json` 有 79 KB——**差一个数量级**，
这批转储的来源基本可以认定不一致。**别再修转换器去迁就它们。**

```python
import prior
d = prior.load_dataset("procthor-10k")
house = d["train"][0]                       # 官方分发，与 THOR 版本配套
c.reset(scene=house)
c.step(action="TeleportFull", **house["metadata"]["agent"])
```

**官方路径能起来 ⇒ 用官方数据集重新筛查入库**（`procthor_ingest.inspect()` 本来就只吃 dict）。
`c36_procthor` 那 172 条留库里不管（只追加，没有 delete）。

## 乙-4 第三个 THOR build

`procthor branch fdb56f1c` 下完了就试。**它和乙-1/乙-3 谁先出结果都算数。**

## 乙-5 出口不变

四条（乙-1…乙-4）走完仍不通 ⇒ **`verdict: "D"`，停下发回执**，
把 `objects` / `sceneBounds`（**这次连 size 一起**）/ agent 位置 / 最低 y 的那几个物体贴上来。
**别再往下猜。**

---

# 丙 · 不用做的事

- **训练**：确实卡在渲染上，`c37_blocked.txt` 已声明，**照旧**。
  （`c37_train_log.json` 顺手补一下 `note`：卡 36 checkpoint 是 `global_step_68`，
  说明训练本身跑得动——这条别丢，卡 38 要用。）
- **甲臂**：依赖训练，**照旧 blocked**。
- **PART 2.3 那个显存阶梯**：`global_step_68` 已经证明不需要了，**作废**。

---

# 丁 · 交付

清单换成 `c37_manifest_cont.txt`（乙臂那几条已经改成卡内容，不再卡字节数）：

```bash
python -m tools.stage_a.pack_receipt \
  --manifest "$NAVFORGE_REPO/c37_manifest_cont.txt" \
  --root "$NAVFORGE_WORK" \
  --blocked "$NAVFORGE_WORK/c37_blocked.txt" \
  --extra "$NAVFORGE_WORK/c37_receipt_cont.md" \
  --extra "$CORPUS/manifest.jsonl" \
  --code-dir "$NAVFORGE_REPO/code/tools/stage_a" \
  --out "$NAVFORGE_WORK/navforge_card37_cont_receipt.tar.gz"
```

回执补充这几行即可（**别重写整份**）：

```markdown
## 卡 37 续办 · 回执

### 乙臂重做
- median_n_steps = __（**要 ≥1**）｜ n_episodes=__ ｜ n_fail=__ ｜ n_decisions=__
- n_steps 全 0 的根因 = __（世界那侧 / 观测那侧）
- 证据包用的是 evidence_pack.py = 是/否
- Agent = __ ｜ 机制 __ 条 ｜ mean_cites_per_mechanism=__ ｜ **真闸门 n_pass=__**
- **贴一条机制原文（含 evidence_decisions 和 observable_signature）**
- 机制是不是"选错房间/区域类型"这一类 = __

### PART 1 续
- 乙-1 最低 y 的物体 = __ ｜ 合成了 __ 个 holePolygon ｜ 删掉门窗后 size.y = __
- 乙-2「材质修 + schema 不改写」结果 = __
- 乙-3 prior 官方数据集 = 通 / 不通 ｜ 报错 = __
- 乙-4 第三个 build = 通 / 不通
- **最终 verdict = B / C / D**
```

# 戊 · 红线（不变）

不改 `reference_body.py`；不改 `group_of` / 冻结先验表；**不许调 `agent_gate_cite`
的 `--min-cites` / `--min-houses` 去凑过关**；房子只从 `corpus list` 取；
进模型的 prompt 一律英文；不提交不推送。
