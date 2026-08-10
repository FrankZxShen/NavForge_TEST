# Ubuntu 执行卡 · 第三十三张 · 2026-08-08

> **PI 要求（2026-08-08）：本卡必须全部跑完。**
>
> **B 线连跳三次（卡 31 全跳、卡 32 全跳），而卡 32 的第一页第一条就写着
> "B 线独立执行，不许因为 A 线的发现而跳过"。两轮明文纪律没起作用。**
>
> **所以这次换机制，不换措辞：**
> **① B 线排到最前面**（放后面就会被跳，这是观察到的规律）；
> **② 交付前必须过 `check_receipt` 闸门**——**缺一个产物，回执不许发**。

```bash
conda activate szxnzero
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export SAGE_ROOT=<SAGE 仓库路径>
export THOR_COMMIT_ID=3213d486cd09bcbafce33561997355983bdf8d1a
export OBJAVERSE_ASSETS_DIR=/workdir/szx/navforge_work/objathor-assets/2023_09_23/assets
```

---

# PART 0 · 卡 32 的账

## ① A1 是干净的负结果 —— **它推翻了我的假设**

```
丢失率（细格能站 / 粗格站不住）= 3–6%     （我预期 ≥30%）
家具贡献度 = 0–0.4 个百分点
```

**格宽不一致不是 stuck 的原因。** 工具本身是对的（0.30 m 窄道上检出 57%）。
**这条假设明确排除，记账。**

## ② 但替代解释被你们自己的图推翻了

> 回执："每张图的 furniture blocks 密度明显高于 HM3D"

我数了图上的物体点：`gen_treatment_0_00` 约 70 个 / 13×14 m，
`6_06` 约 80 个 / 13×18 m ⇒ **约 0.4 个/m²**。这不叫"明显高于"。

**更要紧的是**：你们提出了"家具膨胀侵蚀可走区"，
**然后跳过了唯一能直接检验它的实验**（A3 的 b 格 `furniture_blocks=False`）。
**提出假设、又跳过检验该假设的实验** —— 这条必须改。

## ③ 图上暴露了**我的两个缺陷**（都已修）

**(a) 图上没有轨迹，因为我的 CLI 根本画不了。**

```python
draw_map(ex, house, a.out, title=..., branch=...)   # ← 没有 traj=/goal=/vis_poses=
```

`draw_map` **支持**这三个参数，**CLI 传不进去**。卡 32 要求"叠上轨迹看 agent 冻在哪"，
**你们物理上做不到**。本卡最该有的证据缺席，是我的锅。已加 `--traj/--goal/--vis-poses`。

**(b) 三个卧室渲成兜底灰 —— 图上一眼看得见。**
`viz_house` 没做房间类型归一化，真房子的 `roomType` 是 `"bedroom 1"`。
**和你们卡 30 修的 `_norm_room_type` 是同一类，我在新模块里又犯了一次。** 已修。

## ④ 你们做得好的

`merge_guard` 跑了、0 冲突；120/120 自测；**A4 采样效率 80×**（240 条杂类 → 8 条精确）；
B4 的方案是对的（`house_id` + `--split-by house` + "train/val 无共享 house_id"不变式）。

---

# PART 1 · 我从源码挖到的新假设（比"家具密度"具体得多）

`stuck` 只有一处被置位（`reference_body.py:576-581`）：

```python
if d is None:
    pmap.integrate_scan(gate, pos, ...)     # ← 重扫
    d, ... = pmap.distance_field(...)
if d is None:
    stuck = True                             # planner_no_source
```

而 `PartialMap.set` 的 docstring 自己写着（`:162-165`）：

> `sticky=True` 记为碰撞证据；此后**只有 `force` 能改写它**。
> **`force` 只有一个合法用途：本体自身所在的格必定可站**（比碰撞证据更强的直接证据）。

**作者预见了这个情况并留了 `force` —— 但 `d is None` 那一支只重扫，从不 force。**
（我查了那 14 行，没有 `force`。）

⇒ **假设**：agent 蹭墙时把某格标成 sticky 碰撞证据；后来位置连续漂移进那一格；
`integrate_scan` **改不动 sticky** ⇒ **自己站在自己认定的障碍格上** ⇒ `planner_no_source`。

**为什么 HM3D 上不犯**：那段逻辑的注释说它当初修好了 130 次卡停 —— **是在 HM3D 上调的**。
Holodeck 的墙更薄、门洞按固定 pad 挖，蹭墙频率不同。

---

# PART 2 · 随附四个模块（全部自测通过）

| 模块 | 自测 | 干什么 |
|---|---|---|
| **`check_receipt.py`** 🆕 | **10/10** | **完整性闸门**：缺一个产物就 FAIL |
| **`probe_stuck_cause.py`** 🆕 | **11/11** | 验 sticky 假设，**猴子补丁只读，不碰冻结执行体** |
| `viz_house.py` | **11/11** | CLI 能传轨迹了 + 房间类型归一化 |
| `merge_guard.py` | 8/8 | 打包守卫（我已用它自查过本卡） |

## `check_receipt.py` —— 把纪律变成判定

```
[PASS] ★ 文件在但太小（空产物）⇒ 不算完成
[PASS] ★ 文件根本不存在 ⇒ 不算完成（这就是「跳过」）
[PASS] ★ 空白图（<8KB）判不通过 —— 只交个坐标轴不算交图
[PASS] ★ 写明「被什么阻塞 + 试过什么」⇒ 记 blocked，不记 missing
[PASS] ★ 只写「没时间」不算阻塞声明（缺「试过什么」）
[PASS] ★ blocked 也不算 complete —— 留痕不是免责
```

**三条设计纪律**：只查产物存不存在、够不够实（内容归各自闸门）；
**不接受"理由"**（跳过就是缺）；允许阻塞，**但必须写明被什么阻塞 + 试过什么**。

## `probe_stuck_cause.py` —— 只观测，不改冻结执行体

用**猴子补丁**从外部包住 `PartialMap.set` / `distance_field`，
记录"规划失败时，自己那一格在不在 sticky 集合里"。

```
[PASS] ★ 探针只读：装上前后行为逐位相同（冻结执行体不受影响）
[PASS] ★ 复刻假设：重扫改不动 sticky 格（这就是机制）
[PASS] ★ 判成立时明写「改的是冻结执行体，须 PI 拍板」
```

⚠ `reference_body.py` **一个字节都不改** —— `FrontierBody` 是冻结的，
改它会让卡 1–19 的全部结论失去可比性。

---

# PART 3 · B 线（**先做这个**）

## B1 · 相机设定对照 —— 欠了两轮的实验

同一栋房子（`holo_4`，卡 28 可见比例最高那栋），四格各扫一次：

```bash
cd "$NAVFORGE_REPO/code"
for fov in 90 120; do for px in 256 512; do
  python -m tools.stage_a.thor_render_poses --scan-only --n-scan 40 \
    --platform cloudrendering --gpu-device 0 --fov $fov --width $px --height $px \
    --house <holo_4.json> 2>&1 | tee "$NAVFORGE_WORK/c33_camera_fov${fov}_${px}.txt"
done; done
```

**产出 `$WORK/c33_camera_table.md`**：

| FOV | 分辨率 | 可见物体 M | 占候选 N | ms/帧 | 扫描耗时 |
|---|---|---|---|---|---|

**依据**：SAGE 是 `hfov=120 / 1280×1280`；我们卡 21–30 是 `FOV 90 / 256×256`。
**±120° 三视角本来就是为 FOV=120 设计的**（刚好拼满 360°），
抄了角度没抄 FOV ⇒ `3×90=270°`，**1/4 方向从没被拍到**。

**结论要写死**：放量用哪档；**卡 21–30 的渲染数据要不要重来**。

## B2 · 并发上限

2 → 4 → 8 → 16 递增，每档造 2 栋 → `$WORK/c33_concurrency.txt`。
**报**：安全上限、该档 min/栋、**16 栋里几栋触发房间重叠重试**。

## B3 · query 多样性

10–15 条 query 覆盖户型规模（1–3 卧）、房间组合、有无走廊/餐厅/书房。
**每条造 1 栋试跑** → `$WORK/c33_queries.json` + `c33_query_diversity.txt`
（房间数分布、可见物体数分布）。

## B4 · val 按房子切（纯代码，你们自己估 ~30 行）

按卡 32 回执的方案落地：`house_id = md5(house 路径)` 写进 seed metadata；
`--split-by house`；`check_navdataset` 加一条不变式"train/val 无共享 house_id"。
产出 `$WORK/c33_split_by_house.json`（一次实跑的切分结果）+ `.txt`（实现说明）。

---

# PART 4 · A 线（stuck 归因）

## A1 · 验 sticky 假设

```bash
for h in $NAVFORGE_WORK/c30_houses/*/*.json; do
  python -m tools.stage_a.probe_stuck_cause --house "$h" --target toilet --n-eps 8 \
    --out "$NAVFORGE_WORK/c33_probe_stuck_$(basename "$h" .json).json"
done 2>&1 | tee "$NAVFORGE_WORK/c33_probe_stuck.txt"
```

**判读（工具内置，别改）**：

| sticky 命中率 | 结论 |
|---|---|
| **≥ 0.5** | 假设成立 ⇒ 修法是 `force` 的既定用途（一行），**但改的是冻结执行体，须 PI 拍板** |
| **≤ 0.1** | 假设推翻 ⇒ 去查 `integrate_scan` 为什么重扫后自己那格仍不自由 |
| 之间 | 加大样本 |

## A2 · ★ 这次真的能叠轨迹了

```bash
python -m tools.stage_a.viz_house --house <SPL=0 那栋> \
  --traj <该 episode 的轨迹 json> --goal <目标 json> \
  --out "$NAVFORGE_WORK/c33_viz_stuck_traj.png"

python -m tools.stage_a.viz_house --house <gen_treatment_6_06> \
  --traj <reached 的那条轨迹> --goal <目标 json> \
  --out "$NAVFORGE_WORK/c33_viz_reached_traj.png"
```

轨迹 JSON 认三种格式：`[[x,y,z],...]` / `{"path":[...]}` / `{"points":[{"point_coord":[...]}]}`。
`rollout` 的返回里有走过的位置序列，直接 dump 即可。

**回执要用自己的话写一句"agent 冻在哪儿"** —— 门口 / 家具边 / 房间中央。

## A3 · 家具对照（**你们自己提的假设，这次要测**）

同一批房子，`furniture_blocks` 开/关各跑一遍，报四个计数
（`reached / budget_exhausted / exhausted_frontiers / stuck`）
→ `$WORK/c33_furniture_ablation.txt`。

---

# PART 5 · ★ 交付闸门（**新增，必须过**）

```bash
python -m tools.stage_a.check_receipt \
  --manifest "$NAVFORGE_REPO/c33_manifest.txt" --root "$NAVFORGE_WORK" \
  --blocked "$NAVFORGE_WORK/c33_blocked.txt" \
  --out "$NAVFORGE_WORK/c33_receipt_check.json"
```

**必须 `[PASS]` 才发回执。** 输出的 JSON 一并回传。

真跑不动的，写 `c33_blocked.txt`：

```
# 段落 :: 被什么阻塞 :: 试过什么     ← 三段都必须写
B1 :: cloudrendering 起不来 :: 试了 gpu_device 0/1、装了 vulkan-tools，报错原文见 xxx.log
```

⚠ **只写"没时间"/"优先级低"不算阻塞声明**，工具会拒收。
⚠ **blocked 也不等于 complete** —— 留痕不是免责，但至少我知道卡在哪。

---

# PART 6 · 回执模板

```markdown
## 执行卡 33 · 回执

### 0 · 闸门
- merge_guard 对我发的包跑了吗 = __（冲突 __ 处）
- **check_receipt = PASS / FAIL** ｜ 完成 __ / 阻塞 __ / 缺失 __
- 自测：check_receipt __/10 ｜ probe_stuck_cause __/11 ｜ viz_house __/11 ｜ merge_guard __/8

### B1 · 相机对照
| FOV | 分辨率 | 可见 M | 占 N | ms/帧 |
|---|---|---|---|---|
| 90 | 256 | __ | __% | __ |
| 90 | 512 | __ | __% | __ |
| 120 | 256 | __ | __% | __ |
| 120 | 512 | __ | __% | __ |
- **放量用哪档** = ____ ｜ **卡 21–30 数据要不要重渲** = ____

### B2 · 并发
- 安全上限 __ 路 ｜ min/栋 __ ｜ 触发重试 __/16 栋

### B3 · query 多样性
- __ 条 ｜ 房间数分布 __ ｜ 可见物体数分布 __

### B4 · val 按房子切
- 实现方式 __ ｜ 一次实跑的切分：train __ 栋 / val __ 栋 ｜ 共享 house_id = __（须为 0）

### A1 · sticky 假设
- 碰撞证据写入 __ 次 ｜ 规划失败 __ 次 ｜ **sticky 命中率 = __**
- **判读 = 成立 / 推翻 / 说不清** = ____

### A2 · ★ 叠轨迹的图（必附 2 张）
- **agent 冻在哪儿（自己的话）**：

### A3 · 家具对照
| furniture | reached | budget_exh | frontier_exh | stuck |
|---|---|---|---|---|
| True | __ | __ | __ | __ |
| False | __ | __ | __ | __ |
- **家具是不是主因** = ____

### 打包检查
- grep -r 'sk-' 待回传文件: __
```

---

# PART 7 · 红线

1. key 不进要回传的文件；发之前 `grep -R 'sk-'`。
2. **不放量、不训练**。
3. **不动 `group_of` / 冻结先验表**（sha256 `48cd8df1…`）——只读。
4. **不改 `reference_body.py`** —— A1 的探针是猴子补丁、只读。
   即便 A1 判"假设成立"，**那一行修改也须 PI 拍板后再动**（改的是冻结执行体，
   会让卡 1–19 的结论失去可比性）。
5. Holodeck 的 `rooms.py` 改动固化成幂等脚本。
6. **不改 SAGE 源码**。
7. 任何进入模型上下文的文本一律英文（G4）。
8. 只在 `szxnzero` 里装包，不动 base。
9. **不提交、不推送。**

---

# 附 · 状态

```
格宽假设            ✅ 已排除（3–6%，卡 32 的干净负结果）
家具假设            ⬅ A3（你们提的，这次必须测）
sticky 假设         ⬅ A1（我从源码挖的，最具体、可一行修）
叠轨迹的图          ⬅ A2（我的 CLI 已修，这次做得到了）
相机对齐 SAGE       ⬅ B1（欠两轮了）
放量前置            ⬅ B2–B4
────────────────────────────────────────────────
完整性闸门          ✅ 本卡起每次交付必过
放量 + 训 π         🟢 B 线出数 + stuck 定位后即安排
```
