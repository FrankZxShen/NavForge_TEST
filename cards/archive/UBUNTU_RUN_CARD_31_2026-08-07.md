# Ubuntu 执行卡 · 第三十一张 · 2026-08-07

> **PI 选了 (乙)：A 线（旋钮补考）与 B 线（放量前置）并行。**
>
> **卡 30 那 12 个 bug 你们抓得很扎实，尤其"执行前静态审查查出 3 处"这个习惯。
> 但 A 线没能出结论，卡在两处**我的**设计错误 + 一处第四次发作的命名 bug。
> 这张卡先把三个根因治掉。**
>
> 🚩 **PI 新要求**：**回执必须附生成场景的可视化图像**，不能只交数字。

```bash
conda activate szxnzero
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export SAGE_ROOT=<SAGE 仓库路径>
export THOR_COMMIT_ID=3213d486cd09bcbafce33561997355983bdf8d1a
export OBJAVERSE_ASSETS_DIR=/workdir/szx/navforge_work/objathor-assets/2023_09_23/assets
```

---

# PART 0 · 卡 30 的账 + PI 问的三个问题

## ① 你们做得好的

- **执行前静态审查查出 3 处致命 bug**（房间编号、绕过先验、chair 不中性）——
  尤其 `chair` 那条：我在卡里举的例子就是 chair，**你们查了先验表发现 ratio 1.86 ≫ 1.25，
  换成了 cabinet**。这正是闭合词表该起的作用。
- **PIPE 缓冲死锁 + 262 线程 futex 死锁** 两个都定位准确、修法正确。
- `run_card30_task2.py:161` 用 `e["category"] == target` **把 episode 限定到目标类别** ——
  我原本担心目标被稀释，你们已经处理了。

## ② `rank=` 那一列暴露了我的设计错误

日志里每栋都报了卫生间的测地排名：

```
placebo   : 5, 5, 5, 5, 3, 3, 5, 5
treatment : 2, 6, 6, 5, 5, 2, 5, 5      （通过的两栋都是 rank=6）
```

我的 `far` 要求**严格排最后**。而卫生间**一贯很远，就是不是最远那个**。

| | 严格最远（卡 30） | 若改三分位 |
|---|---|---|
| treatment 通过 | 2/8 = **25%** | **6/8 = 75%** |

**更要紧的是：卫生间从不排前二 ⇒ `near` 臂对"马桶"几乎永远填不满 ⇒ 2×2 根本凑不齐。**

⇒ **正确做法：别拿几何做拒绝，把 rank 当协变量记录下来。** 已加 `geometry_arm="record"`。

## ③ placebo 全军覆没 = **同一类命名 bug 的第四次**

| 卡 | 症状 |
|---|---|
| 22 | `objectgoal = "Undefined"` |
| 26 | 目标名与 seg 标签对不上（查了整整一张卡） |
| 30 | `cabinet` 散成 `pantry_cabinet` / `shoe_cabinet` / … |
| 30 | **验收用子串说"有 toilet"，造 episode 用精确说"没有"** |

**前三次都是各自打补丁，所以第四次照样发作。** 这次根治（见 PART 1）。

## ④ PI 的三个问题，源码给的答案

### Q1 · 相机高度与 FOV：**和 SAGE 不吻合，而且不吻合的那项很关键**

`SAGE/process_HM3D_data.py:1101-1105` vs 我们的 `thor_render_poses.py`：

| | SAGE | 我们（卡 21–30） |
|---|---|---|
| 分辨率 | **1280×1280** | 256×256 |
| 水平 FOV | **120°** | **THOR 默认 90°（从没设过）** |
| 相机高度 | **1.5 m** | THOR 默认（~1.5–1.6 m），从没设过 |
| 三视角 | 0 / −120 / +120 | 同（照抄了） |

**SAGE 取 ±120° 正是因为 hfov=120 —— 三张图刚好无缝拼成 360°，零死角。
我们抄了角度没抄 FOV：**

```
3 × 90° = 270°   ⇒   每个决策点有 90°（1/4 的方向）从来没被拍到
```

这解释了一串之前想不通的结果：卡 28 的"只有 27–75% 物体可见"、卡 26 holo_1 的 0%，
以及"模型要选往哪探索，而 1/4 方向没有图"。**这条是我的疏漏，本卡改。**

### Q2 · 机器人怎么导航：**现在有两个"机器人"，它们从不见面**

| | 卡 30 跑 SPL 的 | 卡 21–29 训练管线的 |
|---|---|---|
| 是什么 | 冻结 `FrontierBody` / `_d13_v2safe` | Qwen3-VL |
| 在哪跑 | `export_house` 出的 **2D 占据栅格**（cell 0.05 m） | 离线 `NavDataset` |
| 怎么动 | 步长 0.25 m、预算 400 步 = 100 m、成功半径 0.4 m；增量建图→提 frontier→语义打分→部分图 A* | **不动**。轨迹是 BFS 预先算好的 |
| 用图吗 | **完全不用**。语义来自冻结先验表 | 用图，但只做四选一 |

⇒ **一个会走路但不看图，一个看图但不走路。现在没有任何东西是"用视觉在生成场景里导航"。**
这对 C1 是真缺口（C1 要诊断 π 的 grounded 执行）。**闭合它排在首轮训练之后**——
做法是训完的 VLM 在 THOR 里闭环：渲三视角 → 它选方向 → 真走一步 → 重复。

### Q3 · SPL 为什么 0 和 NaN：**两个不同原因，都查到了**

**NaN = 这栋房子一条 toilet episode 都没造出来。**

```python
# run_card30_task2.py:161   精确匹配
eps = [e for e in eps if e["category"] == target]
# holodeck_export.py:185    类别 = oid.split("|")[0]
#   Holodeck 的 id 是 "toilet-0"，不含 "|"  ⇒ 类别 = "toilet-0" ≠ "toilet"
```

**而验收那边用子串（`"toilet" in "toilet-0"` ⇒ True）。两个匹配器不一致。**

**SPL = 0.000 = 有 episode，但每一条都没到达**（`reference_body.py:1026`：
`spl = ... if reached else 0.0`，**没到达就是 0，没有中间值**）。

**能排除一条**：`build_episodes` 要求测地距离**有限**且 ≥3 m，
所以"卫生间被封死"不成立——**目标确实走得到**。剩三种，执行体内部都记了，
**只是驱动没报出来**：`budget_exhausted`（100 m 走完没找到，far 臂最可能）/
`exhausted_frontiers` / `stuck`（会规划的执行体出现这个就是 bug）。

---

# PART 1 · 随附四个模块（全部自测通过）

| 模块 | 自测 | 干什么 |
|---|---|---|
| **`category_names.py`** 🆕 | **10/10** | **唯一的命名规范化入口**——根治那四次 bug |
| `knob_dsl_semantic.py` | 25/25 | 匹配器统一 + `record` 协变量臂 + **同栋房内安慰剂** |
| `thor_render_poses.py` | 49/49 | **`fieldOfView=120`、512×512**，对齐 SAGE |
| **`viz_house.py`** 🆕 | **6/6** | 俯视图 + 三视角拼图（PI 要的可视化） |

## `category_names.py` —— 根治，不是补丁

```
"toilet-0"                          → "toilet"
"abstract_painting-1 (living room)" → "abstract painting"
"Bed|4|2"                           → "bed"
"20de33c317ce49a687b9fe8075d60e8a"  → ""            （哈希不是人话）
```

**16 个真实样本全部来自卡 22/26/28/30 的实测产物，不是编的。**
`holodeck_export.object_category` 和 `knob_dsl_semantic._match` **现在都走它，精确相等，不许子串**。

```
[PASS] ★ cabinet 规范化后是 4 个不同类别，不是 1 个（歧义显式化）
       got=['counter cabinet with sink', 'floor cabinet', 'pantry cabinet', 'shoe cabinet']
[PASS] ★ 词表只收「每栋都恰好 1 个实例」的类别（bed 有 2 个 ⇒ 排除）
```

**`realizable_vocab()` 从房子里长出词表** —— 这就是那个该冻结的交集词表：
`(冻结先验的类别) ∩ (Holodeck 每栋恰好 1 个实例的类别)`。

## 同栋房内安慰剂 —— 生成量直接砍半

卡 30 是"treatment 房 vs placebo 房"，**8 栋 placebo 全部验收失败，5 小时里一半白花**。

改成：**同一栋房子 H，treatment 目标 = toilet，placebo 目标 = H 里某个先验中性的物体**。

```
[PASS] ★ 同栋房内挑安慰剂：挑出唯一且先验中性的那个      got=('mirror', 1)
[PASS] ★ 多实例的物体不当安慰剂（目标不唯一 ⇒ 最短路不唯一）  got=['bed']
[PASS] ★ 不中性的物体不当安慰剂                    got=[('bathtub', '不中性 ratio=150.00')]
```

四条好处：零额外生成成本；**完美配对**（同一栋，不是同 seed）；绕开 cabinet 问题；
这是 `world_dsl.py` 纪律②的极限形式。

⚠ 顺带纠一条：回执建议换 `bathtub` / `towel_rack` 当安慰剂——**这两个都不行**，
先验强烈指向卫生间，**一点都不中性**（自测里 bathtub 的 ratio 是 150）。

---

# PART 2 · A 线（旋钮补考）

## A1 · 自测 + 从数据里长出目标词表

```bash
cd "$NAVFORGE_REPO/code"
for m in category_names knob_dsl_semantic agent_gate_cite viz_house thor_render_poses; do
  python -m tools.stage_a.$m --selftest ${SAGE_ROOT:+--sage-root "$SAGE_ROOT"} | tail -1
done

# ★ 用卡 30 造的 16 栋房子长出词表
python -m tools.stage_a.category_names --dump-vocab --min-houses 3 \
  --houses $NAVFORGE_WORK/c30_houses/*/*.json \
  --out "$NAVFORGE_WORK/c31_vocab.json" 2>&1 | tee "$NAVFORGE_WORK/c31_vocab.txt"
```

**回执写**：可当目标的类别数、前 20 个类别、**被"多实例"排除的前 15 个**。
**`toilet` 在不在里面？** 不在的话说明它在 Holodeck 侧也不稳定，要换目标。

## A2 · 复用卡 30 的 16 栋房子重跑验收（**不重新生成**）

三处都改了，**旧房子直接能用**：匹配器统一、几何改 `record`、安慰剂改同栋。

```bash
# spec 把 geometry_arm 改成 "record"
python -m tools.stage_a.knob_dsl_semantic --spec c31_spec.json \
  --verify-house <house.json> --geo <geo.json> --out <verify.json>
```

**回执写**：**新的通过率**（卡 30 是 12%）、失败原因分布、每栋的 `rank` 与房间数。

## A3 · 冻结执行体重跑，**报四个计数不是只报 SPL**

```
reached / budget_exhausted / exhausted_frontiers / stuck     ← 四个都要
到达者的 SPL 分布（不是只报均值）
用掉的步数 / 400 的比例
```

**判据（预注册，只跑一次）**：

```
① 同栋配对的 B−C（toilet − 中性物体）95%CI 不跨 0 且为负     ← 语义效应
② B−C 随 rank 增大而增大（回归斜率 CI 不跨 0）              ← 几何调节，取代原来的 2×2
③ 阴性对照：中性物体自己 A−C 的 CI 跨 0
```

⚠ **若 `reached` 接近 0**：那是地板效应，B−C 恒为 0，什么也测不出。
**停下回传**，先把预算/难度调到有动态范围。

## A4 · ★ 可视化（PI 要求）

```bash
python -m tools.stage_a.viz_house --house <house.json> \
  --geo <geo.json> --out "$NAVFORGE_WORK/c31_map_<id>.png"
```

**回执必须附**：

| 图 | 至少几张 | 要能看出什么 |
|---|---|---|
| **俯视图** | 通过验收的 **3 栋** + 失败的 **2 栋** | 房间类型配色、卫生间在哪、马桶在哪、轨迹怎么走的、分叉点通向哪类房间 |
| **失败案例俯视图** | SPL=0 的那栋 **1 张**，叠上轨迹 | **它到底走到哪儿去了** —— 这是判断"旋钮起效"还是"管线坏"最直接的证据 |

---

# PART 3 · B 线（放量前置，**不依赖 A 线**）

## B1 · ★ 相机设定对照：FOV 90 vs 120、分辨率 256 vs 512

**这是本卡最有价值的一个实验，因为它可能一次性改善所有下游指标。**

同一栋房子（用卡 28 的 `holo_4`，可见比例最高那栋），四种配置各扫一次：

```bash
for fov in 90 120; do for px in 256 512; do
  python -m tools.stage_a.thor_render_poses --scan-only --n-scan 40 \
    --platform cloudrendering --gpu-device 0 --fov $fov --width $px --height $px \
    --house <holo_4.json>
done; done
```

**回执写一张表**：

| FOV | 分辨率 | 可见物体数 M | 占候选 N 的比例 | 扫描耗时 | ms/帧 |
|---|---|---|---|---|---|

**这张表决定放量用什么参数。** 若 120°/512 把可见比例从 75% 推到 90%+，
那卡 21–30 的所有渲染数据都该重来（**现在只有 12 episode，是最便宜的时候**）。

## B2 · 并发上限重测

两个死锁根因（PIPE 缓冲、262 线程）都已修，**8 路大概率不会再挂**。
从 2 → 4 → 8 → 16 递增，**每档造 2 栋**，报每栋耗时和是否挂。

**回执写**：安全并发上限、该档下的 min/栋、**以及 16 栋里有几栋触发了房间重叠重试**
（DeepSeek 的重叠率是 18 min/栋 的可疑贡献者，若比例高，换后端可能比加并发更省）。

## B3 · 放量 query 多样性集合

⚠ **卡 30 的 16 栋全用同一句 query**，房间组成几乎一样。**训练数据不能这样。**

写一个 query 集合（**10–15 条**），覆盖：户型规模（1–3 卧）、房间类型组合、
有无走廊/餐厅/书房。**每条 query 造 1 栋试跑**，报房间数与可见物体数的分布。

## B4 · val 切分纪律

`NavDataset` 按 **eps 目录名 md5** 切 train/val。放量后一栋房子会出**几十个 seed**，
**按 episode 切会严重泄漏**。

⇒ **必须按房子切**：同一栋房子的所有 seed 落在同一侧。
写进 `check_navdataset` 或驱动脚本，**回执写清怎么实现的**。

---

# PART 4 · 做完 A+B 就停

```
❌ 本卡仍不放量（A2 复用卡 30 的旧房子；B3 每条 query 只造 1 栋试跑）
❌ 不训练
❌ 不跑 Agent
❌ 判据不许临时放宽
```

**A 线三条判据 + B 线四个数出来之后，下一张卡就是放量方案。**

---

# PART 5 · 回执模板

```markdown
## 执行卡 31 · 回执

### A1 · 自测 + 目标词表
- category_names __/10 ｜ knob_dsl_semantic __/25 ｜ agent_gate_cite __/10
  ｜ viz_house __/6 ｜ thor_render_poses __/49
- 可当目标的类别 __ 个；前 20：
- 被「多实例」排除的前 15：
- **toilet 在词表里吗** = ____

### A2 · 复用旧房子重跑验收
- **新通过率 = __%**（卡 30 是 12%）
- 失败原因分布：
- 每栋 rank 与房间数：

### A3 · 冻结执行体
- reached __ ｜ budget_exhausted __ ｜ exhausted_frontiers __ ｜ stuck __
- 到达者 SPL 分布：｜ 步数/400 的中位：
- **① B−C = __ CI [__, __]** ｜ **② rank 斜率 = __ CI [__, __]** ｜ **③ A−C CI = [__, __]**
- 三条判据各自过没过 = ____

### A4 · ★ 可视化（必附）
- 通过的 3 张俯视图、失败的 2 张、SPL=0 那栋 1 张（叠轨迹）
- 看图看出了什么（**用自己的话写一句**）：

### B1 · ★ 相机设定对照
| FOV | 分辨率 | 可见 M | 占 N 比例 | ms/帧 |
|---|---|---|---|---|
| 90 | 256 | __ | __% | __ |
| 90 | 512 | __ | __% | __ |
| 120 | 256 | __ | __% | __ |
| 120 | 512 | __ | __% | __ |
- **结论：放量该用哪档** = ____

### B2 · 并发
- 安全上限 = __ 路 ｜ 该档 min/栋 = __
- 16 栋里触发房间重叠重试的 = __ 栋

### B3 · query 多样性
- __ 条 query，各造 1 栋：房间数分布 __ ｜ 可见物体数分布 __

### B4 · val 按房子切
- 怎么实现的：

### 打包检查
- grep -r 'sk-' code/: __
```

---

# PART 6 · 红线（红线 1 和 4 已由 PI 解除，其余不变）

1. ~~key 不进任何文件~~ → **PI 已解除**；`credentials.json` 放 `code/` 之外，
   **但发日志前仍要 `grep -R 'sk-'` 确认没混进要回传的文件**。
2. **本卡不放量、不训练**。
3. **不动 `group_of` / 冻结先验表**（sha256 `48cd8df1…`）——只**读**。
4. ~~不改 Holodeck 源码~~ → **PI 已解除**；但 `rooms.py` 的改动**必须固化成幂等脚本**
   （像 `verl_patch/` 那样），别留在工作目录里，否则换机不可复现。
5. **不改 SAGE 源码**。
6. **任何进入模型上下文的文本一律英文**（G4）。
7. **只在 `szxnzero` 里装包，不动 base。**
8. **判据预注册、只跑一次**；改判据要写明发生在看数据之前还是之后。
9. **不提交、不推送。**

---

# 附 · 状态

```
命名规范化           ✅  根治（四次发作，这次是唯一入口）
相机对齐 SAGE        ⬅  B1（FOV 90→120 补上 1/4 盲区；256→512）
旋钮补考             ⬅  A1–A4（几何改协变量、安慰剂改同栋、报四个计数）
可视化               ✅  PI 要求，本卡起每次回执必附
放量前置             ⬅  B2–B4（并发、query 多样性、val 按房子切）
放量 + 训 π          🟢  A/B 出数后即安排
两个机器人不见面      ⏸  首轮训练之后闭环（C1 的真缺口）
```
