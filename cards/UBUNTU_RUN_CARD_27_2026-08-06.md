# Ubuntu 执行卡 · 第二十七张 · 2026-08-06

> **卡 26 的 A/B 两步做得干净利落，而且给出了一个决定性的读数：holo_1 两边都是"否"。**
> **你们的现象描述完全正确——"隔着一堵墙"。但归因错了一半：这不是 Holodeck 的问题，
> 是我们自己选终点的判据错了。而且错得很讽刺——错在本项目研究了 20 张卡的那个结构上。**
>
> 🚩 **PI 指示仍然有效：不放量。** 本卡不需要任何梯度。

```bash
conda activate szxnzero
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export SAGE_ROOT=<SAGE 仓库路径>
export THOR_COMMIT_ID=3213d486cd09bcbafce33561997355983bdf8d1a
export OBJAVERSE_ASSETS_DIR=/workdir/szx/navforge_work/objathor-assets/2023_09_23/assets
```

---

# PART 0 · 卡 26 的账

## ① 你们排除了两个假设，而且 B 步的对照设计正确

```
假设① 名字对不上 —— 排除（相似名 0 个）
假设③ 分割不上报 —— 排除（标签并集 4–15，不空）
holo_1 new=否、old=否 ⇒ 朝向不是原因
```

按卡上写死的表，"两边都是否 ⇒ 停下回传"，**你们停了，没有继续重渲**。这是对的。

## ② 你们的现象描述对了，归因错了一半

> 回执："这是 Holodeck 目标放置策略的问题，不是 thor_render_poses 的 bug"

**不是。** 看这一行代码（`plan_trajectory`，我写的）：

```python
dst = min(keys, key=lambda k: math.hypot(k[0]-goal_xz[0], k[1]-goal_xz[1]))
d_goal = math.hypot(dst[0]-goal_xz[0], dst[1]-goal_xz[1])
if d_goal > goal_radius_m: raise ...
```

**终点 = 离目标"欧氏"最近的可达点。**

而"**欧氏近、测地远**"是什么？—— 是 `idea.md §9.3` 里 decoy 的定义，
是我们从卡 1 研究到卡 19 的那个东西：

> decoy：欧氏近但测地远（隔一堵墙，看着近在咫尺、实际要绕整圈）

**我们自己的数据管线，被我们自己的研究对象咬了。** 我用欧氏距离挑终点，
于是终点系统性地落在**目标隔壁那间屋子/走廊**里 —— 直线 1.5 m，中间一堵墙。

## ③ 标签并集这个数把机制钉死了

审计里那 14 个失败 seed，**整条轨迹 30 张图只产出 4–7 个不同标签**，而且：

```
decorative throw pillow · soft lumbar pillow  → 卧室
microwave oven · cutting board                → 厨房
rolled towel                                  → 卫生间
```

**厨房、卧室、卫生间都走过了，客厅一次没进** —— 而 TV / 沙发 / 挂画全在客厅，
目标恰恰就是它们。这不是"看不见"，是**根本没走进那间屋子**。

对照：holo_5 seed_0 标签并集 **15 个**、目标拍到 7 次 —— 那条轨迹真进了客厅。

⇒ **机制确认：终点选在了墙的另一侧，轨迹压根不进目标所在的房间。**

## ④ 顺带查出来的第二个 bug（也是我的）

`is_structural` 用的是**子串**匹配：

```python
return any(p in n for p in STRUCTURAL_PAT)   # "wall" in "wall shelf" → True
```

于是 `wall shelf`（壁架）、`floor lamp`（落地灯）这些**家具**被当成结构件滤掉了 ——
既不能当目标，也不进标签。已改成词级匹配。

## ⑤ 那 3 个"能用"的 seed 不该拿来救急

回执列了 holo_2 seed_0 / holo_5 seed_0 / holo_5 seed_1 三条可用。
**别用它们凑数据。** 它们能用是因为目标**碰巧**在轨迹经过的房间里 ——
用这 3 条去做 D 步的送分题，等于在一个被幸存者偏差筛过的样本上做诊断。
**先把选法修对，再重渲全部。**

---

# PART 1 · 本卡的修法：判据从"离得近"换成"看得见"

`thor_render_poses.py`（**42/42 自测 PASS**）新增三个函数：

```python
goal_visible_at(c, point, goal)   # 把相机放过去、朝向目标，**问模拟器看不看得见**
find_view_pose(c, goal, reachable)# 在可达点里找第一个真看得见的位姿（默认搜 8 m 内 16 个）
choose_goal_and_view(c, objs, …)  # 按 seed 轮换候选目标，返回第一个"看得见"的 (目标, 位姿)
```

三条设计要点：

1. **判据用 seg 标签，不用别的量** —— 那正是我们落盘进 `all_2d_labels` 的东西。
   **判据必须和产物是同一个量**（卡 15 的老教训：判据与产物不同源 = 必要非充分）。
2. **一个候选都看不见就抛异常**，绝不静默退回一个看不见的目标 ——
   卡 24–26 那批数据就是这么来的。
3. **终点不再受 `goal_radius_m` 限制**。看得见比离得近重要：
   5 m 外能看到电视，好过 1.5 m 外隔着墙。
   （这也顺带解决了卡 26 里 holo_1 seed 3–4 "无可达点（最近 4.6 m）"那个报错。）

关键自测：

```
[PASS] ★ 隔墙看不见的位姿会被跳过，选更远但看得见的那个        got=5.0
[PASS] ★ 一个候选都看不见 ⇒ 抛异常，不静默退回看不见的目标      got=raised
[PASS] ★ 终点由可视位姿给定，不再是欧氏最近点                got=terminal honored
[PASS] ★ 家具不再被当结构件滤掉（wall shelf / floor lamp）  got=[False, False, True, True, True]
```

（假 Controller 打桩，所以这套逻辑**不装 ai2thor 也能验**。）

---

# PART 1.5 · 我自查出的三个 bug（**都已修，其中一个会让 B 步直接卡住**）

发卡前我把改动又过了一遍，找出三处。**第 3 个尤其要紧：两条闸门互相打架。**

## BUG-1 · 可视选点必须开 seg，否则**悄悄退回卡 26 的病**

```python
seg_on = (a.label_mode == "seg") or a.compare_labels     # ← 原来
```

可视选点靠 `instance_detections2D`，那要 `renderInstanceSegmentation=True`。
seg 一关，`goal_visible_at` 就退到 `metadata.visible` —— 而 **THOR 的 `visible`
只在 `visibilityDistance`（默认 1.5 m）内为真**，5 m 外满屏的电视它也报 False。
结果就是又挑回"1.5 m 内隔着墙"的那个点，**修了等于没修，而且不报错**。

⇒ 改成 `seg_on = True`（走可视选点就一律开）。

## BUG-2 · Teleport 失败时会把上一帧的东西算到这个点头上

`goal_visible_at` 直接读 `e.metadata` / `instance_detections2D`，
**但 Teleport 失败时相机还停在上一个位姿**，读到的是别处看见的东西
⇒ 误判"看得见"。已加 `lastActionSuccess` 检查。

## BUG-3 ★ · 两条闸门互相打架，**会把刚修好的数据判死**

`check_navdataset` 的第 4 条闸门原来是：

```python
if dist > goal_radius_m:      # goal_radius_m 默认 1.5 m
    bad_target.append("终点离目标 %.2f m —— 很可能又退回扫描网格了")
```

但卡 27 把终点判据改成了"模拟器确认看得见"，**可视位姿可能在 5–8 m 外**
（5 m 外能看到电视，好过 1.5 m 外隔着墙）
⇒ **B 步一跑，刚修好的那批数据会在第 4 条闸门上全军覆没。**

这条闸门原本的目的是拦住卡 21 的扫描网格（终点飞到 x 最大的角落）。
换成两条**与尺度无关**、但仍能拦住扫描网格的判据：

| 新判据 | 拦得住什么 |
|---|---|
| (a) 终点必须是**整条轨迹上离目标最近的点** | 扫描网格的终点在远角，必挂 |
| (b) 绝对上限放宽到可视半径（读 seed json 的 `trajectory.view_dist_m`） | 只当兜底 |

自测里加了 `farview` 臂做回归：

```
[PASS] ★ 终点在 5 m 外但是「最近点」⇒ 放行（旧的 1.5 m 绝对闸门会误杀刚修好的数据）  got=(30, 0)
[PASS] ★ 而扫描网格（终点在远角、不是最近点）仍然被拦住                            got=10
```

**自测总数**：`thor_render_poses 42/42` ｜ `check_navdataset 17/17` ｜
`probe_nav_reward 24/24` ｜ `nav_label_noise 10/10` ｜
`make_probe_set 14/14` ｜ `goal_visibility_audit 12/12`。

---

# PART 2 · 任务

## A0 · ★ 请你们也查一遍（PI 要求，**在 A 之前做**）

我自查出三个，但**改了四张卡的代码，我不敢说查干净了**。请带着下面这几条线索扫一遍
`thor_render_poses.py` / `check_navdataset.py`，**发现问题先回传、别自己改**：

| 线索 | 具体看什么 |
|---|---|
| **判据与产物是否同源** | 可视选点用 seg 判定，落盘的 `all_2d_labels` 是不是同一个量？`--label-mode project` 下会不会又不一致？（投影没有遮挡判断，隔墙也会"看得见"） |
| **可视位姿与实际终点是否同一点** | `find_view_pose` 选的点 → `plan_trajectory(terminal=…)` 会 snap 到最近的图节点 → **snap 之后还看得见吗？** |
| **起点会不会已经看得见目标** | 若 point_0 就拍到了目标，这条 episode 的"探索"任务就退化了。有多少条这样？ |
| **耗时** | `choose_goal_and_view` 最多试 12 候选 × 16 位姿 = 192 次 Teleport+渲染。每栋房子多花多久？值不值得降 `--max-poses`？ |
| **其它** | 任何你们觉得别扭的地方 —— 卡 21/22/23/25/26 的 bug 有 5 个是你们先发现的 |

**回执单开一节写这个。** 查不出问题也要写"查了哪几条、没查出"。

## A · 自测 + 单场景验证（先做 holo_1，它是卡 26 的失败样本）

```bash
conda activate szxnzero
cd "$NAVFORGE_REPO/code"
python -m tools.stage_a.thor_render_poses --selftest        # 42/42

python -m tools.stage_a.thor_render_poses --render \
  --platform cloudrendering --gpu-device 0 --label-mode seg --goal-kind object \
  --house <holo_1 的 json> --scene-id fix_1 --seed 0 \
  --out-root "$NAVFORGE_WORK/CG-DATA-FIX" 2>&1 | tee "$NAVFORGE_WORK/c27_fix1.txt"
```

**期望那一行变成**：

```
★ 目标被拍到 N 次 ｜ **终点正前拍到目标 = 是**
```

**回执写**：目标名、`view_dist_m`、`view_how`、拍到次数、终点正前是否拍到，
以及 `goal_candidates_tried` 这张表（**试了几个候选才找到能看见的**——
这个数直接告诉我们 Holodeck 的房子里有多大比例的物体是"看不见的"）。

⚠ **若 holo_1 仍然是"否"**：停下回传 `tried` 表 + 一张终点的渲染图。
那说明还有第三层原因，别继续重渲。

## B · 重渲全部 + 过十条闸门

```bash
mv "$NAVFORGE_WORK/CG-DATA-Holodeck" "$NAVFORGE_WORK/CG-DATA-Holodeck.card24.bak"
```

4 栋健康房子 × 4 seed，**Controller 复用**（卡 24 已验证换房 38–69 s）。

```bash
python -m tools.stage_a.check_navdataset \
  --data-root "$NAVFORGE_WORK/CG-DATA-Holodeck" --sage-root "$SAGE_ROOT" \
  --out "$NAVFORGE_WORK/c27_audit.json" 2>&1 | tee "$NAVFORGE_WORK/c27_audit.txt"

python -m tools.stage_a.goal_visibility_audit \
  --data-root "$NAVFORGE_WORK/CG-DATA-Holodeck" \
  --out "$NAVFORGE_WORK/c27_goalvis.json"
```

**十条全 PASS 且 `目标一次都没拍到 = 0/16` 才准进 C。**
**第十条不许放宽**——放宽它就等于放行"一半样本无图可答"。

个别 seed 实在过不去 ⇒ 换 `--seed` 重挑目标，**不改闸门**，回执写清换了几个。

## C · 现在才有资格重问"模型到底有没有在看图"

```bash
python -m tools.stage_a.make_probe_set \
  --src "$NAVFORGE_WORK/CG-DATA-Holodeck" \
  --out-root "$NAVFORGE_WORK/probe27" --max-per-seed 4 \
  --out "$NAVFORGE_WORK/c27_probe_manifest.json"
```

**easy 臂 ≥ 30 条**才准判读（卡 25 只有 3 条 —— 那是判不了的根源）。
不够就停下回传诊断表。

够了各跑一次纯推理（**不算梯度、不存 checkpoint**）：

```bash
for arm in easy null; do
  python -m tools.stage_a.probe_nav_reward --sage-root "$SAGE_ROOT" \
    --responses "$NAVFORGE_WORK/c27_probe_${arm}.jsonl" \
    --out "$NAVFORGE_WORK/c27_probe_${arm}.json"
done
```

**判读，三张卡一字未改**：

| 差值 | 结论 | 卡 28 走哪条 |
|---|---|---|
| **≤ 0.10** | 模型没在看图 | 修图文对齐 / 图序——**不是加数据** |
| **> 0.25** | 模型看得见 | SFT 暖启 + 降噪 |
| 0.10 ~ 0.25 | 说不清 | 加大 probe 条数 |

## D · 大扫描复现（数据换了，卡 25 的 0.083 不作数）

96 组 × n=8 纯推理，报**有效组比例 + CI + 索引直方图 + 按 GT 索引分层 + lift**。

**这是本卡最有信息量的一个数**：卡 25 是 `0.083 [0.043, 0.156]`。
若它明显上升，说明那 92% 的死组里**相当一部分死于数据不可答，而不是死于模型** ——
那我们关于"要不要 SFT 暖启"的整个判断都要重写。

## E · 周志 + idea.md

`§33.49` 记两件：① 终点选法的欧氏 bug（**并注明它就是我们研究的 decoy 结构**，
这是个值得写进论文的自嘲式实例）；② `is_structural` 子串误滤。
`idea.md §9.1 ⑥` 按 C 的结论更新。

---

# PART 3 · 做完 A–E 就停

```
❌ 不放量生成 —— PI 会单独发话
❌ 不算梯度（本卡全部是渲染 + 纯推理）
❌ 不为了让第十条闸门过去而放宽它
❌ 不用卡 26 那 3 个"碰巧能用"的 seed 凑数据（幸存者偏差）
```

---

# PART 4 · 回执模板

```markdown
## 执行卡 27 · 回执

### A0 · 代码复查（PI 要求）
- 查了哪几条线索：
- **发现的问题**（没有就写"未发现"）：
- snap 之后还看得见吗 = __ ｜ 起点就看得见目标的 episode 数 = __
- choose_goal_and_view 每栋房子多花 __ s

### A · 单场景验证（holo_1）
- thor_render_poses --selftest = __/42
- 目标 = ____ ｜ view_dist_m = __ ｜ view_how = seg/metadata.visible
- 目标被拍到 __ 次 ｜ **终点正前拍到 = 是/否**
- goal_candidates_tried（试了几个候选才找到看得见的）：

### B · 重渲 + 闸门
- 4 栋 × 4 seed ｜ 数据闸门 __/10 ｜ train __ ｜ val __
- goal_visibility：目标一次都没拍到 = __/16（**必须 0**）
- 换过 seed 的数 = __（原因：）
- ★ 顺带一个数：平均试几个候选目标才找到能看见的 = __

### C · ★ 送分题（这次要够条数）
- easy __ 条（要 ≥30）｜ null __ 条
- **acc(easy)=__ ｜ acc(null)=__ ｜ 差值=__**
- 索引直方图：easy __ ｜ null __
- **判读 = 没在看图 / 看得见 / 说不清** = ____

### D · 大扫描复现
- 组数 __ ｜ **有效组比例 __ ｜ CI [__, __]**（卡 25：0.083 [0.043, 0.156]）
- 索引直方图 __ ｜ lift __ ｜ 判级 __
- **与卡 25 相比升了没有** = ____

### E · 周志
- §33.49 已写 ✅ ｜ idea.md §9.1 ⑥ 已更新 ✅

### 打包检查
- grep -r 'sk-' code/: __
```

---

# PART 5 · 红线

1. **key 不进任何文件**；发日志前 `grep -R 'sk-'`。
2. **不放量生成** —— PI 已明确。
3. **不算梯度** —— 一旦要训就停下问 PI。
4. **不动 `group_of` / 冻结先验表**（sha256 `48cd8df1…`）。
5. **不改 SAGE / Holodeck 源码**；overlay 只在 `verl_patch/build/`。
6. **任何进入模型上下文的文本一律英文**（G4）。
7. **只在 `szxnzero` 里装包，不动 base。**
8. **不提交、不推送。**

---

# 附 · 闭环状态

```
Holodeck 生成器  ✅  8 min/场景
THOR 渲染器      ✅  cloudrendering 156 ms/帧 ＋ Controller 换房复用
目标 / 终点选法  ⬅  **本卡修**：判据从"欧氏近"换成"模拟器确认看得见"
测量工具         ✅  96 组 CI 0.11（卡 25 那次测量仍然有效）
"模型在不在看图" ⏸  等本卡 C —— 三张卡了，这次该有答案
放量生成         ⏸  等 PI 发话
a3'' / Infinigen ⏸  挂起
```
