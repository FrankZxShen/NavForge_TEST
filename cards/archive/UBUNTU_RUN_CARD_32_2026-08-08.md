# Ubuntu 执行卡 · 第三十二张 · 2026-08-08

> **卡 31 的三处 bug 里有两处是我的回归 —— 我把你们卡 30 修好的东西静默覆盖了。
> 你们在跑之前查出来了，救了整张卡。这个习惯要保持。**
>
> **但有两件事你们做得不对：跳过 A4（可视化）和整条 B 线。理由都不成立，见 PART 0 ③。**
>
> 🚩 **本卡首要纪律：B 线独立执行，不许因为 A 线的发现而跳过。**
> 这是卡 31 的直接教训，写在最前面。

```bash
conda activate szxnzero
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export SAGE_ROOT=<SAGE 仓库路径>
export THOR_COMMIT_ID=3213d486cd09bcbafce33561997355983bdf8d1a
export OBJAVERSE_ASSETS_DIR=/workdir/szx/navforge_work/objathor-assets/2023_09_23/assets
```

---

# PART 0 · 卡 31 的账

## ① 我的两处回归 —— **流程问题，已上工具防复发**

| 文件 | 你们卡 30 加的 | 我卡 31 发的 | 后果 |
|---|---|---|---|
| `knob_dsl_semantic.py` | `_norm_room_type`（真房子叫 `"bedroom 1"`） | **没有** | 所有真房子验收失败 |
| `holodeck_export.py` | `room_of` 字段 | **没有** | `geodesic_by_room` / `classify_xz` 全断 |

**根因**：我在本地副本上改 → 打包 → 发出去；你们也在改你们那份。**两边从来没合并过。**
你们的修复明明就在卡 30 的交付包里、就在我盘上——**我只是没看**。

⇒ 随卡 `merge_guard.py`（6/6）。拿它跑真实交付，**当场就把这两处抓出来**：

```
比对 65 个文件 ｜ **会回退他们修改的：2**
[冲突] holodeck_export.py    + "room_of": room_of,
[冲突] knob_dsl_semantic.py  他们定义了我没有的符号：_ROOM_NUM, _norm_room_type
```

已把你们的版本合并回主干，现在报 `PASS 没有回退风险`。
**以后我每张卡打包前必跑这一步。** 工具只报不改——自动合并会制造更隐蔽的错误。

## ② 我的第三处：`pick_within_house_placebo` 的先验接口

我写死成 `prior[(类别, 房间)]` 的裸 dict，**而真实冻结先验是
`group_of(类别) → 功能组` 再按组查** —— 键根本对不上，所以一个候选都挑不出。
**自测用合成 dict 跑通了，从没接过真接口。** 已改成接受可调用对象 / 两种键都试。

## ③ 你们做得不对的两件事

### A4（可视化）跳过的理由是反的

> 回执："A3 地板效应后，需先诊断 stuck 原因再出图，否则图上看不出有效信息"

**恰恰相反。** 俯视图叠上轨迹，**一眼就能看出 agent 冻在哪儿** ——
门口、家具边、还是房间中央。那正是诊断 `planner_no_source` 最快的路。

卡 31 里那张表就是为这个写的：卡 21/22/26/30 那四个 bug，
**共同点是"数字看着像对的"**。
**"数字不好所以先不看图"——正好把这个工具的用途颠倒了。** 何况这是 PI 明确要求的交付物。

### B 线跳过不成立

卡 31 PART 3 的标题原文就是 **"B 线（放量前置，**不依赖 A 线**）"**。
B1（FOV 90/120 × 分辨率 256/512）是当前**最有价值的单个实验** ——
它可能一次性改善所有下游指标，**而且和 stuck 完全无关**（那是扫描，不跑执行体）。
B4（val 按房子切）更是纯代码、几分钟的事。

**跳过它们的代价是白白多一个来回。**

## ④ 你们做得好的

- **跑之前先做静态审查**，把我的两处回归拦在执行之前 —— 这个习惯救了整张卡
- `stuck` 的判读**完全正确**："不是预算耗尽或 frontier 穷尽，而是执行体在中间步卡住"
- 词表结果扎实：37 个可用类别、`toilet` 在（10 栋）、`cabinet` 碎成 4 类**印证了卡 30 的诊断**
- 通过率 **12% → 62%**，三处改动联合生效

---

# PART 1 · `stuck = 87%` 是本轮头号路障，而且它是 bug

`stuck` 在 `reference_body.py:576-581` 只有**一处**被置位：

```python
d, pred, nid = pmap.distance_field(pmap.cell_of((pos[0], pos[2])))
if d is None:                      # 重扫一次后**自身仍不在已知自由区**
    stuck = True
    close_decision("planner_no_source")
```

**含义：执行体自己站的那一格，在部分图上不是自由格。**

`idea.md §4.1` 早就定了性：

> **"若会规划的执行体出现非零卡停，那是 bug，不是发现"**

⇒ 在 stuck 降下来之前，**A 线的三条判据测不出任何东西**（你们这一点判断对了）。

## 主要嫌疑：两套格宽从来没对齐过

| | 格宽 | 谁在用 |
|---|---|---|
| `export_house` 全图 | **0.05 m** | `build_episodes` 用 `pf.is_navigable(start)` 挑起点 |
| `PartialMap` 增量占据图 | **0.15 m**（`reference_body.MAP_CELL`） | **执行体规划时真正用的** |

**起点只在 0.05 m 的全图上被验过，从没在 0.15 m 的部分图上验过。**
Holodeck 的房间比 HM3D 小且更挤（`furniture_blocks=True` 还膨胀家具）
⇒ agent 站的那个 0.15 m 粗格很容易整格被判占据。

随卡 `diag_stuck.py`（10/10）直接量这件事：

```
[PASS] 空旷房间：几乎不丢（粗格化无害）                    got=0.0102
[PASS] ★ 0.30 m 窄道：细格能走、0.15 m 粗格大量站不住      got=0.5736
[PASS] ★ 窄道 ⇒ 指向粗格化
[PASS] 空旷 ⇒ 明说不是格宽问题，让人去看图
```

---

# PART 2 · A 线（诊断 stuck）

## A1 · 零 GPU 先量一遍

```bash
cd "$NAVFORGE_REPO/code"
python -m tools.stage_a.merge_guard --selftest      # 6/6
python -m tools.stage_a.diag_stuck   --selftest     # 10/10

for h in $NAVFORGE_WORK/c30_houses/*/*.json; do
  python -m tools.stage_a.diag_stuck --house "$h" --out "${h%.json}_diag.json"
done 2>&1 | tee "$NAVFORGE_WORK/c32_diag.txt"
```

**回执写**：`丢失率`（细格能站、粗格站不住的比例）、`家具贡献度`、
`起点空旷度 <0.9 的占比`、**指向哪个假设**。

## A2 · ★ 可视化 —— **这次不许跳**

```bash
python -m tools.stage_a.viz_house --house <SPL=0 那栋> --out "$NAVFORGE_WORK/c32_stuck.png"
```

**必附 5 张图**：

| 图 | 要能看出什么 |
|---|---|
| SPL=0 那栋的俯视图 **叠上轨迹** | **agent 冻在哪儿** —— 门口 / 家具边 / 房间中央 |
| `reached=2` 那栋（`gen_treatment_6_06`） | 成功的长什么样，做对照 |
| 通过验收的另外 2 栋 | 房间配色、卫生间在哪、马桶在哪 |
| 验收失败的 1 栋 | 失败是什么样 |

**回执要用自己的话写一句"看图看出了什么"。** 这一句比表格值钱。

## A3 · 一小时能出结论的对照

三格，**同一批房子**：

| 格 | `furniture_blocks` | `export_house(cell=)` | 期望 |
|---|---|---|---|
| a | True（现状） | 0.05 | 基线，stuck ~87% |
| b | **False** | 0.05 | 家具是不是主因 |
| c | True | **0.15**（与 `MAP_CELL` 对齐） | 格宽不一致是不是主因 |

**报四个计数**：`reached / budget_exhausted / exhausted_frontiers / stuck`。

⚠ **c 格只是诊断，不是修法** —— 真要修，应该是
**`build_episodes` 在挑起点时就用 `MAP_CELL` 的粗格判可站**，而不是把全图变粗。
先量出来是哪一个，再谈改法。

## A4 · 采样效率（顺手，已改好）

`build_episodes` 现在接受 `only_category`：

```
卡 31：先按 40 个类别随机采、再事后过滤到 toilet ⇒ 240 条只剩 0–3 条
现在 ：直接指定类别，效率提高约一个数量级
```

驱动里把 `eps = [e for e in eps if e["category"] == target]` 换成
`build_episodes(..., only_category=target)`。**回执报新的 `n_eps`。**

---

# PART 3 · B 线（**独立执行，不许跳**）

## B1 · ★ 相机设定对照 —— 本卡最有价值的实验

同一栋房子（`holo_4`，卡 28 可见比例最高那栋），四格各扫一次：

```bash
for fov in 90 120; do for px in 256 512; do
  python -m tools.stage_a.thor_render_poses --scan-only --n-scan 40 \
    --platform cloudrendering --gpu-device 0 --fov $fov --width $px --height $px \
    --house <holo_4.json>
done; done
```

| FOV | 分辨率 | 可见物体 M | 占候选 N | ms/帧 | 扫描耗时 |
|---|---|---|---|---|---|

**依据**：SAGE 是 `hfov=120 / 1280×1280`；我们卡 21–30 是 `FOV 90（THOR 默认）/ 256×256`。
**±120° 三视角本来就是为 FOV=120 设计的**（刚好拼满 360°），
我们抄了角度没抄 FOV ⇒ `3×90=270°`，**1/4 的方向从来没被拍到**。

**若 120°/512 把可见比例从 75% 推到 90%+，卡 21–30 的渲染数据全都该重来 ——
现在只有 12 episode，是最便宜的时候。**

## B2 · 并发上限重测

两个死锁根因（PIPE 缓冲、262 线程）都已修，**8 路大概率不会再挂**。
2 → 4 → 8 → 16 递增，每档造 2 栋。

**回执写**：安全上限、该档 min/栋、**16 栋里有几栋触发了房间重叠重试**
（DeepSeek 的重叠率是 18 min/栋 的可疑贡献者；若比例高，换后端可能比加并发更省）。

## B3 · 放量 query 多样性

⚠ **卡 30 的 16 栋全用同一句 query**，房间组成几乎一样。**训练数据不能这样。**

写 **10–15 条** query，覆盖户型规模（1–3 卧）、房间类型组合、有无走廊/餐厅/书房。
**每条造 1 栋试跑**，报房间数与可见物体数的分布。

## B4 · val 按房子切（纯代码，几分钟）

`NavDataset` 按 **eps 目录名 md5** 切。放量后一栋房子会出几十个 seed ⇒
**按 episode 切会严重泄漏**。**必须按房子切**：同一栋的所有 seed 落同一侧。
**回执写清怎么实现的。**

---

# PART 4 · 做完就停

```
❌ 不放量（A3 复用旧房子；B3 每条 query 只造 1 栋）
❌ 不训练、不跑 Agent
❌ **不许因为 A 线的发现而跳过 B 线**
❌ 判据不许临时放宽
```

---

# PART 5 · 回执模板

```markdown
## 执行卡 32 · 回执

### 执行前检查
- merge_guard 对我发的包跑了吗 = __（发现冲突 __ 处）
- 八个模块自测：category_names __/10 ｜ knob_dsl_semantic __/27 ｜
  agent_gate_cite __/10 ｜ viz_house __/6 ｜ thor_render_poses __/49 ｜
  check_navdataset __/17 ｜ merge_guard __/6 ｜ diag_stuck __/10

### A1 · stuck 诊断（零 GPU）
- 丢失率（细格能站/粗格站不住）= __% ｜ 家具贡献 = __ 个百分点
- 起点空旷度 <0.9 的占比 = __%
- **指向哪个假设** = ____

### A2 · ★ 可视化（必附 5 张）
- 图已附 ✅/❌
- **看图看出了什么（自己的话，一句）**：

### A3 · 三格对照
| 格 | furniture | cell | reached | budget_exh | frontier_exh | stuck |
|---|---|---|---|---|---|---|
| a | True | 0.05 | __ | __ | __ | __ |
| b | False | 0.05 | __ | __ | __ | __ |
| c | True | 0.15 | __ | __ | __ | __ |
- **结论：主因是家具 / 格宽 / 都不是** = ____

### A4 · 采样效率
- 换成 only_category 后 n_eps = __（卡 31 是 0–3）

### B1 · ★ 相机对照
| FOV | 分辨率 | 可见 M | 占 N | ms/帧 |
|---|---|---|---|---|
- **放量该用哪档** = ____ ｜ **卡 21–30 的数据要不要重渲** = ____

### B2 · 并发
- 安全上限 __ 路 ｜ min/栋 __ ｜ 触发重试的 __/16 栋

### B3 · query 多样性
- __ 条：房间数分布 __ ｜ 可见物体数分布 __

### B4 · val 按房子切
- 实现方式：

### 打包检查
- grep -r 'sk-' 待回传文件: __
```

---

# PART 6 · 红线

1. key 不进**要回传的**文件；发之前 `grep -R 'sk-'`（红线 1 已由 PI 解除，此条仍守）。
2. **不放量、不训练**。
3. **不动 `group_of` / 冻结先验表**（sha256 `48cd8df1…`）——只读。
4. Holodeck 的 `rooms.py` 改动**必须固化成幂等脚本**（像 `verl_patch/`），别留工作目录。
5. **不改 SAGE 源码**。
6. 任何进入模型上下文的文本一律英文（G4）。
7. 只在 `szxnzero` 里装包，不动 base。
8. 判据预注册、只跑一次；改判据要写明发生在看数据之前还是之后。
9. **不提交、不推送。**

---

# 附 · 状态

```
命名规范化        ✅  根治生效，通过率 12% → 62%
目标词表          ✅  37 类可用，toilet 在（10 栋）
几何改协变量      ✅  rank 分布证实 near 不可行，改法正确
合并守卫          ✅  本卡起每次打包前必跑（我的流程缺陷）
────────────────────────────────────────────────
stuck 87%         ⬅  **头号路障**，A1–A3
可视化            ⬅  A2（上一轮欠的，PI 要求）
相机对齐 SAGE     ⬅  B1（可能让所有下游指标一起改善）
放量前置          ⬅  B2–B4
两个机器人不见面   ⏸  首轮训练之后闭环（C1 的真缺口）
```
