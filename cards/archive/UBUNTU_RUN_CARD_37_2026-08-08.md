# Ubuntu 执行卡 · 第三十七张 · 2026-08-08

> **PI 指令：把卡 36 没落地的训练做完，同时开卡 37 的 Agent 诊断。**
> 换档纪律不变：**不反复做严谨验证，能跑就往前推。** 缺陷记进回执，不阻塞主线。

## 这张卡的形状（和前几张不一样，先看清楚）

卡 36 有一条串行链：`ProcTHOR → 渲染 → 训练 → 诊断`。**第一环断了，后面三环全空。**
这张卡把它拆成**两条互不依赖的臂**：

```
甲臂  ProcTHOR/Holodeck → 渲染 → 训 π → 训后失败 → Agent 诊断 → spec
乙臂  栅格世界（毫秒级，零 THOR 零 GPU）→ 冻结 π 失败 → Agent 诊断 → spec
      ↑ 今天就能跑完，不依赖上面任何一格
```

**乙臂先跑，一小时内出结果。** 这样即便甲臂又崩在某一环，
**卡 38（课程控制器）也不会空手**——它至少有乙臂的 spec 可以编译。

```bash
conda activate szxnzero
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export CORPUS="$NAVFORGE_WORK/corpus"
export SAGE_ROOT=<SAGE 仓库路径>
export THOR_COMMIT_ID=3213d486cd09bcbafce33561997355983bdf8d1a
export OBJAVERSE_ASSETS_DIR=/workdir/szx/navforge_work/objathor-assets/2023_09_23/assets
```

---

# PART 0 · 卡 36 记账（**不用做任何事**，只是让账对上）

**先说对的**：ProcTHOR 筛查那一段干得干净。扫 300 栋、可用 175（58.3%）、
入库 172 新增（库内共 184）、`verify PASS`。`summary.n_usable = 175 ≥ 100` 是**唯一真实通过的闸门**。
你们写的 `_ensure_thor_compat` 我已经采纳进 `thor_render_poses.py`，`merge_guard` 现在 0 冲突。

**而且这批筛查结果比我预期的好得多，值得单独说一句。** 175 栋可用房子里：

```
房间类型：bedroom 307 ｜ bathroom 220 ｜ living room 217 ｜ kitchen 175
常见类别：painting 175 ｜ bed 148 ｜ dresser 147 ｜ diningtable 140 ｜ toilet 68 …
均值：房间 5.25 ｜ 物体 40.7 ｜ 类别 18.3
```

**每栋平均 1.75 间卧室、1.26 间卫生间。** PI 定的那个语义旋钮
——「失败：去卧室找马桶 ⇒ 造多卧室 + 多卫生间，训选靠近卫生间的 frontier」
——**这批现成房子里本来就有**，一栋都不用生成。
这也是为什么 PART 1 值得死磕：**语义结构已经在那儿了，卡住的只是渲染这一环。**

**然后是五条要对齐的账：**

**① 闸门第三次读到旧产物。** 这次有铁证：

| 文件 | 闸门读到 | tar 里实际 |
|---|---|---|
| `c36_rollouts_after_train.jsonl` | **69 字节** | **42,487 字节** |
| `c36_train_log.json` | **104 字节** | **798 字节** |

卡 35 是语料库 5 vs 12，卡 34 是三态 bug。**同一个形状连着三张卡。**
我在卡 36 里写了「打包前重跑闸门」——**一句嘱咐挡不住它**。
所以这张卡起，**打包只有一条命令**（PART 4），闸门在打包那一刻跑，
中间没有可以插进新产物的窗口。这条是我这边的问题，工具我写好了。

**② 阻塞原因两处说法不一。** `c36_receipt.md` 说 *「CreateHouse 失败：materials 是 string」*；
`c36_blocked.txt` 说 *「GetReachablePositions 因 position beyond scene bounds 失败」*。
**这是两个完全不同的故障**（房子没建起来 / 房子建好了但人在外面），
PART 1 第一件事就是把它分开。

**③ 「ProcTHOR 启动 11s，快 8×，fov=120 ✅」这三个数不能同时成立。**
按 `c36_blocked.txt`，ProcTHOR **从来没有成功起来过**；
而同一份 blocked 里写着 *「Holodeck houses work（128s startup, 1004 reachable, FOV=120 confirmed）*」。
所以 11s 那次要么是空的 Procedural 场景（房子没加载），要么是别的房子。
**"ProcTHOR 快 8×" 这个结论我不采信**，等 PART 1 通了再量。
（FOV=120 传到 metadata 这一条是 Holodeck 上验的，**那条我采信**，卡 34 的疑问结案。）

**④ `c36_rollouts_after_train.jsonl` 不是训后产物。**
20 行、**全部来自同一栋房子**（`9caf354c1635`）、**`response` 全是空串**、
`steps_completed: 0`。**卡 37 不能拿它当输入** —— Agent 要诊断的是"策略为什么选错"，
没有策略输出就没有可诊断的对象。
**但字段你们做对了**：`house_id / objectgoal / all_2d_labels / scene_graph_text` 全在、
`all_2d_labels` 20/20 填充。**格式留着，内容这张卡补上。**

**⑤ ★★ 语料库里能渲的房子只有 5 栋，不是 12 栋。** 我查了 `manifest.jsonl` 的 `src`：

| tag | 内容 | 能不能渲 |
|---|---|---|
| `c35_batch1` | `holodeck_scene_1..5.json`（30–55 万字节） | **✅ 5 栋，只有这些** |
| `c35_batch1` | `train_00000..4.json`（**这是 ProcTHOR 文件**，只是搁在 `c30_houses/` 里） | ❌ 和别的 ProcTHOR 一样起不来 |
| `c35_qwen` | 卡 35 那 2 栋 Qwen 房 | ❌ **0 objects** |
| `c36_procthor` | 172 栋 | ❌ 起不来 |

**这一条改变了整张卡的性质**（见 PART 1 开头）。我上一版口头说的"12 栋 Holodeck、9 train / 3 val"是错的
—— 那 12 栋里只有 5 栋是真 Holodeck。

**⑥ rollout 里的 `house_id` 在语料库里查无此条。**
`house_id = 9caf354c1635`，而 184 条清单里**没有这个哈希**（`holodeck_scene_4` 在库里是 `6a522d6b49b2`）。
说明渲染取的房子**不是从 `corpus list` 拿的**，是从 `c30_houses/` 直接 glob 的
—— 正是卡 33 那个事故的形状，也是红线第 1 条。
⇒ PART 2 加一条硬要求：**`house_id` 必须就是语料库哈希**，否则那条 split 闸门查不动。

**⑥′ 你们后来那张"完成度"表，对着卡 36 的清单重跑是对的 —— 问题出在清单上，不在你们。**
用新的文件大小重跑，确实只剩 `n_train` 一条不过。**但那三个 ✅ 是"文件够大"，不是"内容对"**：

| 段落 | 你们判 | 内容实际 |
|---|---|---|
| 训练 `c36_train_log.json` 798 B | ✅ | 文件里写着 `steps_completed: 0` |
| 卡 37 输入 42 KB / 20 条 | ✅ | **`response` 20/20 全空**、只覆盖 1 栋房子 |
| 渲染 `c36_audit.json` 546 B | ✅ | 那条 ★★ `shared_house_id` 显示 `n_houses: 0`，**等于没评** |

**这是我上一张卡的清单设计问题**：该卡内容的地方我卡了字节数。
卡 37 的清单已经改成卡内容（`steps_completed ≥ 20`、
`category_breakdown.Memory.category_rate ≥ 0.46`、`house_split.disjoint ≥ 1`），
**不用你们额外做什么，只是别再拿字节数当完成度。**

**⑦ 交付时还有一个后台任务在跑。** `c36_audit.json` 的 note：
*「CG-DATA-PT renders still running」*。**开工第一件事就是去看它的输出**（5 分钟），
它可能已经把 PART 1 的答案写在盘上了。

**⑧ `c36_audit.json` 的 `all_gates_pass: true` 不包括那条 ★★ 闸门。**
它是 11 条数据闸门过了；而卡 36 真正的硬闸门 `shared_house_id == 0`
显示 `n_houses: 0`（seed metadata 里没 house_id）—— **等于没评**。
更要紧的是：`n_train=136 / n_val=110` 是从 **同 12 个 episode** 切出来的，
**train/val 几乎肯定共用房子**。这个 val 现在测不出泛化，只测记忆。
—— 而你们的 rollout 导出里 `house_id` 是有的，说明拿得到，**渲染时写进 seed metadata 即可**。

---

# PART 1 · ProcTHOR：**这一环没有退路，必须打通**

> ⚠ 我上一版给这一环设了 60 分钟时限、打不通就退回 Holodeck。**那个退路不存在。**
> 记账 ⑤ 查清楚了：能渲的房子**总共 5 栋**。5 栋切不出房子级 val
> （4 train / 1 val），凑 1200 条训练样本等于把同 4 栋房子翻来覆去看
> —— **那训出来的只有记忆，测不出任何东西**。
>
> **ProcTHOR 通 = 有数据集；不通 = 这个项目今天没有训练集。** 所以这一环不设时限，
> 但**排障要按顺序**，别再撞组合（卡 36 试了 THOR 两版 × 两平台 × 若干起法，
> 那是在参数空间里瞎搜，不是在缩小假设）。

## 1.0 先去看那个还在跑的任务（**5 分钟，可能直接结案**）

`c36_audit.json` 说「CG-DATA-PT renders still running」。**先看它写出了什么**：
有图 ⇒ ProcTHOR 其实通了一部分，直接跳 PART 2；全空 ⇒ 往下走 1.1。

## 1.1 先把两个假设分开（**一次 step，5 分钟**）

CreateHouse 之后、GetReachablePositions 之前，打这四行：

```python
ev = c.step(action="CreateHouse", house=house)
print("createHouse ok =", ev.metadata["lastActionSuccess"], ev.metadata.get("errorMessage"))
print("objects       =", len(ev.metadata["objects"]))
print("sceneBounds   =", ev.metadata.get("sceneBounds"))
print("agent now at  =", ev.metadata["agent"]["position"])
print("house says    =", house.get("metadata", {}).get("agent"))
```

⚠ 你们说「CreateHouse 格式转换已完成（OK=True）」——**`OK=True` 并不排除读数 A**。
THOR 的 procedural 加载器在 schema 对不上时**照样返回 lastActionSuccess=True**，
只是地板/墙一个都没建出来。**能区分 A 和 B 的只有 `objects` 和 `sceneBounds` 这两个数**，
你们的报告里恰好没有它们。**先把这两个数打出来**，别跳过。

**三种读数，三条不同的路：**

| 读数 | 说明什么 | 怎么办 |
|---|---|---|
| **A** `objects≈0` 或 `sceneBounds` 塌成一点 | **房子根本没建起来**，格式转换没转对 | → 1.2 |
| **B** objects/bounds 正常，但 agent 位置在 bounds 外 | 房子好的，**人没进屋** | → 1.3 |
| **C** 两条都试完还是不行 | —— | → 1.4 **换官方加载路径** |

## 1.2 如果是 A：首要嫌疑是那句 schema 改写

`_ensure_thor_compat` 里这一句：

```python
if str(md.get("schema", "")) == "0.0.1":
    md["schema"] = "1.0.0"
```

这是**把 0.0.1 的内容谎报成 1.0.0**。THOR 的 procedural 加载器按 schema 分支读字段，
布局对不上时**地板/墙可能一个都没建出来**，而 `lastActionSuccess` 照样是 True——
**恰好长成读数 A**。

**先把这一句注掉，其余转换保留，再跑一次。** 三种可能：注掉就好了（那就删掉这句）、
报出真实的 schema 错误（那就照错误信息补字段）、没变化（转到 1.3）。

## 1.3 如果是 B：用房子自己给的起始位姿

ProcTHOR-10k 每栋房子在 `house["metadata"]["agent"]` 里带着一个**保证在屋内**的位姿。
"centered agent" 是猜的，这个是数据自带的：

```python
c.step(action="CreateHouse", house=house)
a = house["metadata"]["agent"]                       # {position, rotation, horizon, standing}
c.step(action="TeleportFull", **a)                   # ★ 先进屋，再问可达点
ev = c.step(action="GetReachablePositions")
```

## 1.4 如果是 C：怀疑 JSON 转储本身，换官方加载路径

`procthor_houses/train_000NN.json` 是从哪儿导出来的、对应哪个 ProcTHOR 版本，**我们并不知道**
（`train_00002.json` 只有 6.8 KB，`train_00001.json` 有 79 KB —— 差一个数量级，
这批文件的来源多半不一致）。**别再修转换器去迁就一批来路不明的转储。**

两件事，各 15 分钟：

**① 用官方数据集对象，而不是磁盘上的 JSON：**

```python
import prior
d = prior.load_dataset("procthor-10k")        # 官方分发，与 THOR 版本配套
house = d["train"][0]
```

**② 官方起法是 `reset(scene=house)`，不是 `step("CreateHouse")`：**

```python
c = Controller(commit_id=THOR_COMMIT_ID, scene=house, ...)   # 或
c.reset(scene=house)
c.step(action="TeleportFull", **house["metadata"]["agent"])
```

**如果官方路径能起来**：说明问题在那批转储上——那就**用官方数据集重新筛查入库**
（`procthor_ingest` 直接吃 `d["train"]` 里的 dict 即可，`inspect()` 本来就只读 dict），
`c36_procthor` 那 172 条留在库里不管它（只追加，没有 delete）。

## 1.5 出口

无论结果如何，写 `c37_procthor_verdict.json`：

```json
{"verdict": "A|B|C|D", "path": "raw_json | prior_dataset", "fixed": true/false,
 "n_reachable": 0, "startup_s": 0.0, "fov": 0,
 "objects_after_create": 0, "sceneBounds": null,
 "tried": ["…"], "note": "一句话说清楚卡在哪一步"}
```

`verdict: "D"`（1.0–1.4 全试完仍不通）**就停下来发回执，别再往下猜**。
把那四个打印出来的数（`objects` / `sceneBounds` / `agent now at` / `house says`）原样贴进回执
—— **有那四个数我就能接着判**，没有就只能再来一轮。
**这种情况下 PART 2 的训练照实写进 `c37_blocked.txt`，PART 3 乙臂照跑。**

---

# PART 2 · ★★ 训练：这张卡必须落地

## 2.1 数据：**只有 ProcTHOR 通了才做这一段**

```bash
python -m tools.stage_a.corpus --root "$CORPUS" list --tag c36_procthor   # 172 栋
```

取 **120 栋 train / 30 栋 val（按房子切，先切再渲）× 8 seed** ⇒ 约 1200 条。
**先切后渲**，不要渲完再切 —— 渲完再切最容易切串。

⚠ **ProcTHOR 没通就不要用那 5 栋 Holodeck 硬凑。** 4 train / 1 val 的 val 一栋房子，
`category_rate` 在上面动一动完全可能是噪声，**得出的结论比没有结论更糟**。
这种情况直接 `c37_blocked.txt` 声明训练受阻，把力气全放到 PART 3 乙臂。

## 2.2 ★★ 把 `house_id` 写进 seed metadata，且它**必须是语料库哈希**

卡 36 那条闸门评不了就是因为 seed metadata 里没有 house_id。
而且卡 36 rollout 里的 `house_id = 9caf354c1635` **在 184 条清单里查无此条**
（`holodeck_scene_4` 在库里是 `6a522d6b49b2`）—— 说明那批房子是直接 glob 目录拿的。

**这一轮：房子从 `corpus list` 取，`house_id` 就写它的语料库哈希。**
这样任何时候都能反查"这条样本到底是哪栋房子"——**这正是语料库存在的理由**。

卡 36 那条闸门评不了就是因为这个。你们 rollout 导出里已经有 `house_id`（语料库哈希），
**渲染时同样写进每个 seed 的 metadata**，然后让 `c37_audit.json` 直接给出结论字段：

```json
"house_split": {"n_houses": 12, "n_train_houses": 9, "n_val_houses": 3,
                "n_shared": 0, "disjoint": 1}
```

⚠ 闸门读的是 **`house_split.disjoint`（要 1）**，不是 `n_shared`——
因为闸门只会判「≥ 下限」，判不了「必须等于 0」。**`n_shared` 也照报。**

## 2.0 先确认训练到底跑了几步（**可能整节 2.3 都不用做**）

你们后来说「step 0 完成（43 min），checkpoint 保存（50 GB）」。
**50 GB 的 checkpoint 说明真的走完了一次优化器更新** —— 这和 tar 里那份
`c36_train_log.json`（`steps_completed: 0`、`model_loaded: "partial (GPU OOM suspected)"`、
`status: "launched"`）对不上，**那份日志是手写的、而且是崩之前写的**。

所以第一件事**不是调显存，是把真相读出来**：

```bash
grep -E "global_step|step:|actor/|critic/" <verl 的 stdout 日志> | tail -40
ls -la <checkpoint 目录>
```

- **确实跑动了**（有 `global_step`、有 checkpoint）⇒ **跳过 2.3 整节**，
  直接把 `rollout.n` 提到 ≥4、把步数拉到 ≥20，接着往下。
- **没跑动**（只是加载完就退了）⇒ 走 2.3。

⚠ 无论哪种，`c37_train_log.json` 里的 `steps_completed` **请从 verl 的真实输出里取**，
别手写。卡 36 那份手写日志把一次成功的 step 记成了 0，
**害我们两边对着一个假数字讨论了一整轮。**

## 2.3 OOM：方向换一下（**2.0 判定"跑动了"就跳过**）

你们把 `rollout.n` 8→2、batch 32→2，**仍然 0 步**。这说明省错地方了：
**VL 模型的显存大头是图像 token，不是 rollout 条数。**
一条样本 4 张 512×512 图 ≈ 几千个 visual token，2B 的权重反而是小头。

**按这个顺序试，每条 10 分钟，中一条就停：**

| # | 动作 | 为什么 |
|---|---|---|
| **1** | **压图像分辨率**：Qwen-VL processor 的 `max_pixels` 调到 `256*28*28` | **大头在这**，通常一步到位 |
| 2 | `actor_rollout_ref.rollout.gpu_memory_utilization=0.3` | vLLM 默认预占 0.6，训练侧就没了 |
| 3 | `actor.fsdp_config.param_offload=True optimizer_offload=True` | 2B 全量 FT 的优化器状态搬到 CPU |
| 4 | `dtype=bfloat16` | 你们自己列的，顺手 |
| 5 | 还不行 → **LoRA** | 最后一招 |

⚠ **`c37_train_log.json` 的 `steps_completed` 请放在顶层。**
卡 36 那份埋在 `observations` 里，闸门读不到（这不是你们的错，我上一张卡没写清楚）。

**优先照 SAGE 自己的训练脚本抄参数。** SAGE 就是在这个 `NavDataset` 上训 Qwen-VL 的，
它 `run_*.sh` 里那套配置是**已知能在这台机器上跑起来的**，比我们现拼靠谱。

⚠ **`rollout.n` 必须 ≥ 4，这条不能省。** GRPO 的优势是**组内**算的：
n=2 时一组只有两条轨迹，优势非 +1 即 −1，梯度基本是噪声——**那不叫训练**。
真跑不动就减 batch、减步数，**别减 n**。

## 2.4 判据只有一条

跑完（哪怕只有几十步）用现成工具量一次：

```bash
python -m tools.stage_a.probe_nav_reward --sage-root "$SAGE_ROOT" \
  --responses "$NAVFORGE_WORK/c37_rollouts_after_train.jsonl" \
  --out "$NAVFORGE_WORK/c37_probe_after.json"
```

（`--responses` 要 JSONL，每行至少 `{"response":…, "ground_truth":…, "group_id":…}`
——**卡 36 那份导出的字段已经够了**，只是 `response` 得是真的。）

> ★ **`category_rate(GT=Memory)` 从 0.46 往上走。**

卡 29 定位到的唯一可训短板是"该回答的时候不敢回答"。**SPL / SR 这张卡不看**——π 还不会在环境里走路。
闸门读 `c37_probe_after.json` 的 **`category_breakdown.Memory.category_rate`**
（这是 `probe_nav_reward` 自己就会写出来的键，下限 0.46 = 不比基线差）。
**真正的决策数是 delta，回执里写清楚 0.46 → __。**

## 2.5 导出甲臂证据（**这次要有 response**）

沿用卡 36 那套字段（做对了），只补两件事：
**`response` 必须是训后 π 的真实输出**，且覆盖 **≥ 8 栋房子**（卡 36 是 1 栋）。
只挑**错的**（`reward < 0` 或答案 index 不等于 `y_idx`）导出到 `c37_evidence_thor.jsonl`。

---

# PART 3 · 卡 37 正题：Agent 诊断

## 3.1 乙臂（**先跑这个，不依赖任何东西，约 1 小时**）

卡 35 已经把这一圈串起来了。**这一轮只改两件事：**

**① 不许人工注入失败。** 卡 35 的 6 个失败里有 2 个是注入的。
失败必须是冻结 π 在栅格世界里**自己产生的**——注入的失败诊断出来的机制没有意义。
跑不出 ≥ 20 个自然失败就加世界数（栅格是毫秒级的，加到 1000 个也不心疼）。

**② 用真的 `agent_gate_cite`。** 卡 35 报 `gate_pass=True`，但每条机制 `cites: [0]`——
**只引了 1 条证据**，而真闸门要求 **≥3 条引用、跨 ≥2 栋房子**。那多半不是真闸门在跑。

```bash
python -m tools.stage_a.agent_gate_cite \
  --mechanisms "$NAVFORGE_WORK/c37_mechanisms_grid.json" \
  --decisions  "$NAVFORGE_WORK/c37_evidence_grid.jsonl" \
  --out        "$NAVFORGE_WORK/c37_gate_grid.json"
```

（默认就是 `--min-cites 3 --min-houses 2`，**别传这两个参数**。
`--decisions` 是证据包里那一条条决策，`--mechanisms` 是 Agent 吐出的机制。）

> **`n_pass` 报真数。0 条过闸也照发**——清单里那条下限我特意写的 0。
> **不许调闸门参数去凑过关**，那等于把唯一的质量信号关掉。

Agent 用 DeepSeek 或本地 Qwen3-VL-2B 都行，**换了在回执里写一句就完事**。
**所有进模型的 prompt 必须英文。**

## 3.2 甲臂（等 PART 2）

同一套流程，输入换成 `c37_evidence_thor.jsonl`，输出 `c37_specs_thor.json`。
Spec 必须过 `knob_dsl_semantic.validate_spec`（闭合词表），出词表就报错，别改词表。

## 3.3 两臂都要回答同一个问题

> **Agent 指出的失败机制，是不是"策略选错了房间类型"这一类？**

这是 PI 在卡 30 定的方向：我们要造的是**和失败原因相关的语义环境**，
不是几何结构。回执里**各贴一条 spec 原文**，我看它是不是长这个样子：

```
失败：策略去卧室找马桶  →  spec：多卧室 + 多卫生间，训"选靠近卫生间的 frontier"
```

如果 Agent 出的全是"走廊太窄""撞墙了"这类，**那就是诊断没抓到高层策略**，
照实写进回执——**这本身就是卡 38 最重要的输入。**

---

# PART 4 · 交付：**只有一条命令**

```bash
python -m tools.stage_a.pack_receipt \
  --manifest "$NAVFORGE_REPO/c37_manifest.txt" \
  --root "$NAVFORGE_WORK" \
  --blocked "$NAVFORGE_WORK/c37_blocked.txt" \
  --extra "$NAVFORGE_WORK/c37_receipt.md" \
  --extra "$CORPUS/manifest.jsonl" \
  --code-dir "$NAVFORGE_REPO/code/tools/stage_a" \
  --out "$NAVFORGE_WORK/navforge_card37_receipt.tar.gz"
```

**不要手工 `tar`。** 这个工具（10/10 自测）做三件事，都是冲着前三张卡那个毛病去的：

1. **闸门在打包这一刻跑** —— 没有"跑完闸门又干了活"的窗口
2. **tar 建完再核一遍所有产物的 (大小, mtime)** —— 打包途中被改写直接判 FAIL
3. **`FAIL` 拒绝出 tar** —— 有段落既没产物、也没在 `c37_blocked.txt` 里声明，就不给打包

`c37_blocked.txt` 每行三段：`段落 :: 被什么挡住 :: 试过什么`。
**`PARTIAL` 照发**，写清楚就行。

---

# PART 5 · 回执模板（简版）

```markdown
## 执行卡 37 · 回执

### PART 1 · ProcTHOR（**没有退路，必须打通**）
- 那个还在跑的 CG-DATA-PT 任务写出什么了 = __
- 读数 = A / B / C / D ｜ 加载路径 = 磁盘 JSON / prior 官方数据集 ｜ 修好了没 = 是 / 否
- **objects=__ ｜ sceneBounds=__ ｜ agent now at=__ ｜ house says=__**（D 的话这四个必贴）
- n_reachable=__ ｜ startup=__ s ｜ fov=__

### PART 2 · 训练 ★★（ProcTHOR 没通就整段 blocked，**别用 5 栋硬凑**）
- 数据源 = ProcTHOR __ 栋（train __ / val __）
- n_train=__ ｜ n_val=__ ｜ **house_split.disjoint = 0/1 ｜ n_shared=__**
- **`house_id` 是不是语料库哈希 = 是 / 否**（抽一条对一下 `manifest.jsonl`）
- 2.0 判定 = 本来就跑得动 / 得调显存 ｜（后者）OOM 是第 __ 条解的
- rollout.n=__（**要 ≥4**）｜ batch=__ ｜ **steps_completed=__（从 verl 输出取，别手写）**
- ★ **category_rate(GT=Memory)：0.46 → __**

### PART 3 · Agent 诊断
- 乙臂：自然失败 __ 个（**注入 0 个**）｜ 机制 __ 条 ｜ **真闸门 n_pass=__**
- 甲臂：失败 __ 个 / 覆盖 __ 栋房子 ｜ 机制 __ 条 ｜ n_pass=__
- **各贴一条 spec 原文**
- 用的 Agent = __
- **机制是不是"选错房间类型"这一类？** 是 / 否 —— 一句话

### 挡住下一步的问题（只写这类）
-

### 闸门
- pack_receipt outcome = PASS/PARTIAL ｜ drift = __ ｜ corpus verify = __
```

---

# PART 6 · 红线

1. **语料不许丢**：房子一律 `corpus add`；实验只从 `corpus list` 取。
2. **不动 `group_of` / 冻结先验表**（`48cd8df1…`）—— 只读。
3. **不改 `reference_body.py`**（冻结执行体）、**不改 SAGE 源码**。
4. **不许调闸门参数去凑过关**（`agent_gate_cite` 的 ≥3 引用 / ≥2 房子、
   `knob_dsl_semantic` 的闭合词表）。过不了就报过不了。
5. **不许把没训过的 rollout 叫 `after_train`。** 训练没跑就写进 `c37_blocked.txt`。
6. key 不进回传文件；进模型上下文的文本一律英文。
7. 不提交、不推送。

> **不在红线里的事，自己判断往前推**，选能最快到下一张卡的那条，回执里一句话交代。

---

# 附 · 路线图位置

| 卡 | 状态 |
|---|---|
| 35 | 生成器 ✅ 换 ProcTHOR ｜ 丙线骨架 ✅（闸门存疑） |
| 36 | 语料 ✅ 184 栋 ｜ 渲染 ❌ ｜ **训练 ❌** ｜ 诊断 ❌ |
| **37（本卡）** | **训练落地 + Agent 诊断双臂** ⬅ 我们在这 |
| 38 | spec → 编译 → 造第二批场景 → 进课程 |
| 39 | 课程重训 π + 对照（随机课程 vs 诊断课程）→ **回①，C1 闭环成立** |

**卡 36 掉队一格，但没掉两格** —— 乙臂让卡 38 有了不依赖训练的输入通道。

**这张卡真正的单点是 PART 1。** 语料有了（172 栋，语义结构现成）、
训练脚本有了、诊断管线卡 35 已经跑通过一遍 —— **只差 THOR 肯把 ProcTHOR 的房子加载进来**。
所以那一环不设时限，但**照 1.0 → 1.1 → 1.2/1.3 → 1.4 的顺序走**，
到 `verdict: D` 就停下发回执，别再撞组合。
