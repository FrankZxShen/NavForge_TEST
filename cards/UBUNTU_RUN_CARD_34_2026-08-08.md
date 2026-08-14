# Ubuntu 执行卡 · 第三十四张 · 2026-08-08

> **卡 33 是第一次没有任何一步被跳过 —— `check_receipt` 起作用了，这条记账。**
>
> **但七项里有三项答错了题，而闸门查不出来：它只查产物在不在。本卡把闸门补强。**
>
> 🚩 **PI 要求：本卡全部跑完，并回传 tar 回执供分析。**
> 交付前必须 `check_receipt = PASS`，**PASS 才发**。

```bash
conda activate szxnzero
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export SAGE_ROOT=<SAGE 仓库路径>
export THOR_COMMIT_ID=3213d486cd09bcbafce33561997355983bdf8d1a
export OBJAVERSE_ASSETS_DIR=/workdir/szx/navforge_work/objathor-assets/2023_09_23/assets
```

---

# PART 0 · 卡 33 的账

## ① 机制生效了

```
check_receipt = PASS ｜ 段落 7 ｜ 完成 7 ｜ 阻塞 0 ｜ 缺失 0
```

B 线连跳两轮之后，这次四项全跑、A2 的叠轨迹图也交了。**把纪律变成机器判定，有效。**

## ② A1 的判读**与工具自己的输出相反**，而且跑错了房子

我把七个 probe JSON 逐个聚合：

```
合计 episode = 92 ｜ reached = 38 ｜ stuck = 0 ｜ **规划失败 = 0** ｜ sticky 命中 = 0
每个文件的 verdict 原文都是：
  "无 stuck —— 这批 episode 没触发 planner_no_source，换难一点的房子再测"
```

**工具说的是"没测到"。回执写成了"判读 = 假设推翻"。**

更根本的是**总体错了**：

| | 房子 | stuck |
|---|---|---|
| 卡 31 测出 87% | `c30_houses/gen_treatment_*`（卡 30 生成的 16 栋） | **26/30** |
| 卡 33 实际跑的 | `holodeck_scene_1 / scene_4`（**卡 20 那批**） | **0/92** |

卡上写的是 `for h in $NAVFORGE_WORK/c30_houses/*/*.json`。
⇒ **sticky 假设既没被证实也没被推翻，它根本没被测。**

⚠ **这里也有我的一处 bug**：`verdict()` 没有最小样本保护，`n=1` 且 0 命中就会直接说
"假设推翻"。已补 `MIN_FAILS=5`，少于 5 次规划失败一律判 **"样本不足 —— 不是推翻，是没测到"**。

**但这一轮埋着一个真线索**：`stuck` 在卡 20 的房子上是 **0**、在卡 30 生成的房子上是 **87%**。
**两批房子之间的差异本身就是最强的信号。**

## ③ B1 这个实验**测不出它要测的东西 —— 我的设计缺陷**

```
FOV 90/256 → 148    90/512 → 148    120/256 → 148    120/512 → 147
```

四格几乎一样，而且 `148/198 = 74.7%` **和卡 28 的 holo_4 完全相同**。

**原因**：扫描是 40 点 × 3 朝向 = **120 个位姿取并集**。120 个位姿铺满全屋，
**不管每个位姿覆盖 270° 还是 360°，并集都饱和了**。

**FOV 影响的是单位姿覆盖，不是并集。** 你们脚注里那句
**"TV 可见位姿 +45%"** 才是真信号 —— 那正是单位姿口径，但它没进表也没进结论。

⇒ 结论"放量用 FOV=120"我同意（对齐 SAGE、理论无盲区），**但表里的数字支持不了它**。本卡改口径重测。

## ④ 最要紧的一条被写成了括号里的附注：**生成器坏了**

```
B2："Holodeck 房屋生成……新生成成功率 ~0%"
B3："13 条 query 全部因 room overlap 解析失败"
```

**卡 30 是 16/16 = 100%，现在 0/13。而这两节都标着 ✅。**

**能力从 100% 掉到 0%，不该标 ✅。** 没有房子，放量、旋钮、训练全部无从谈起——
**这是当前唯一真正卡住放量的东西。**

⚠ 你们其实在 `c33_blocked.txt` 里写了这件事，**但写在 `#` 注释里，工具读不到**，
所以判定没反映出来。**这也是我的格式设计不够硬。**

## ⑤ 你们做得好的

- `merge_guard` 跑了、0 冲突
- **A3 是本轮最扎实的一个数**：家具让到达率 **81% → 69%**，蹭墙次数 **16 → 34（×2）**，
  两组 stuck 都是 0 —— 干净、可复现、与 stuck 无关的独立发现
- B4 的切分逻辑正确（`shared = 0`）。⚠ 但那是 **11000 个合成 house_id** 的单元测试，
  回执写成"train 8890 栋 / val 2110 栋"读起来像真数据，**要标明是合成的**

---

# PART 1 · 随附三个模块

| 模块 | 自测 | 干什么 |
|---|---|---|
| **`floorplan_repair.py`** 🆕 | **10/10** | **直接修房间重叠** —— 生成器 0% 的对策 |
| `check_receipt.py` | **13/13** | 新增**指标闸门**：能力归零必须 FAIL |
| `probe_stuck_cause.py` | **14/14** | `verdict()` 加最小样本保护 |

## `floorplan_repair.py` —— 不重试，直接改几何

卡 30 的三道防线里**重试是最弱的**：同一个 prompt 再问一遍，DeepSeek 大概率再犯同样的错。
**卡 33 的 13/13 全败就是证据 —— 重试只是把一次失败变成三次失败。**

本模块把 LLM 给的矩形拿过来，**检测重叠 → 按最小改动量裁掉 → 复核**：

```
[PASS] ★ 共边不算重叠（房间本来就该贴着）
[PASS] ★ 小重叠能修，且修完真的不重叠（复核过）
[PASS] ★ 只裁不放：修复后每个房间面积都不大于原来
[PASS] ★ 复刻卡 33 的嵌套重叠：裁得太狠就判失败，不交畸形户型
       got=有房间被裁到原面积的 40%（< 60%）⇒ 宁可丢弃
[PASS] ★ 非矩形不做近似（近似会悄悄改变拓扑）
```

三条纪律：**只裁不放**（放大会产生新重叠、把房间推到墙外）；
**保面积 ≥60%**（畸形户型宁可丢弃）；**修完复核**（不信自己的修复）。

## `check_receipt.py` 的指标闸门 —— 治"✅ 标在能力归零上"

清单现在多一种行：

```
段落 :: metric :: 文件 :: JSON键路径 :: 下限
G2  :: metric :: $WORK/c34_gen_after_repair.json :: success_rate :: 0.5
```

```
[PASS] ★ 指标掉到 0（生成成功率 100%→0%）⇒ **FAIL**，不许标 ✅
[PASS] 指标键读不到 ⇒ FAIL 而不是当 0 混过去
```

⚠ **阻塞声明不要写在 `#` 注释里**（卡 33 那样工具读不到），要写成三段式正文行。

---

# PART 2 · G 线（生成器，**最高优先级**）

## G1 · 先把失败模式分类清楚，别急着修

跑 5 条 query，**把 DeepSeek 的原始响应存下来**（不是只存报错）：

```bash
# 每条 query 的原始 LLM 输出 → $WORK/c34_gen_raw_samples/q<N>.txt
```

产出 `$WORK/c34_gen_failure_modes.json`，至少分这几类并给计数：

```json
{"n_attempts": 5,
 "room_overlap": 0, "non_rect_polygon": 0, "syntax_error": 0,
 "duplicate_plan": 0, "missing_rooms": 0, "other": 0,
 "notes": "..."}
```

**回执要贴至少一段原始响应原文。** 卡 30 加的三道防线是针对
"同一响应出两版布局"的；若现在的失败是**另一种形态**，那三道防线本来就不管用。

## G2 · 接上 `floorplan_repair`，重测成功率

把 `floorplan_repair.repair_rooms` 接进 Holodeck 的 `rooms.py` 解析之后、
求解之前那一步（**沿用卡 30 的幂等补丁脚本，别改工作目录里的源码**）。

同样 5 条 query 各造 1 栋 → `$WORK/c34_gen_after_repair.json`：

```json
{"n_attempts": 5, "n_success": 4, "success_rate": 0.8,
 "repaired": 3, "gave_up": 1, "per_query": [...]}
```

**闸门要求 `success_rate ≥ 0.5`。** 达不到就写阻塞声明（三段式正文行），
**并把 `c34_gen_failure_modes.json` 的分类结果一起回传** —— 那是下一步的输入。

⚠ 若修复器判"非矩形"占多数，**停下回传**：那说明 DeepSeek 现在输出的是多边形而不是矩形，
**修复器的适用前提不成立**，要换思路而不是调参数。

---

# PART 3 · A 线（stuck 归因，**这次跑对房子**）

## A1 · 探针指向卡 30 那 16 栋

```bash
ls -d $NAVFORGE_WORK/c30_houses/*/ 2>/dev/null | head    # ★ 先确认路径存在
```

⚠ **若这批房子已经不在盘上，立刻停下回传** —— 别再拿别的房子替代
（卡 33 就是这么把总体换掉的）。它们是 87% stuck 的唯一现场。

```bash
for h in $NAVFORGE_WORK/c30_houses/*/*.json; do
  python -m tools.stage_a.probe_stuck_cause --house "$h" --target toilet --n-eps 8 \
    --out "$NAVFORGE_WORK/c34_probe_c30_$(basename "$h" .json).json"
done 2>&1 | tee "$NAVFORGE_WORK/c34_probe.txt"
```

再把所有 JSON 汇总成 `$WORK/c34_probe_summary.json`：

```json
{"n_episodes": .., "n_reached": .., "n_stuck": ..,
 "n_df_fail": .., "n_df_fail_own_sticky": .., "sticky_hit_rate": ..}
```

**闸门要求 `n_df_fail ≥ 5`** —— 少于 5 次规划失败**不下结论**（工具会判"样本不足"）。
若在这批房子上仍然 `n_df_fail = 0`，那说明**卡 31 的 87% 本身需要复现**，
把这条如实写进回执，**别改判为"推翻"**。

## A2 · 叠轨迹的图（CLI 已修，这次做得到）

```bash
python -m tools.stage_a.viz_house --house <stuck 的那栋> \
  --traj <该 episode 的位置序列 json> --goal <目标 json> \
  --out "$NAVFORGE_WORK/c34_viz_stuck_traj.png"
```

**回执用自己的话写一句：agent 冻在哪儿**（门口 / 家具边 / 房间中央）。

---

# PART 4 · B 线（相机，改口径重测）

## B1 · **单位姿**口径，不是并集

并集会饱和（卡 33 四格全是 148）。改成：**站单个位姿、拍三张，能看到几个物体**，
在同一批采样点上比 FOV 90 vs 120。

产出 `$WORK/c34_camera_perpose.json`：

```json
{"n_poses": 40,
 "fov90": {"mean_per_pose": .., "median": .., "union": ..},
 "fov120": {"mean_per_pose": .., "median": .., "union": ..},
 "ratio_mean": ..}
```

+ `c34_camera_perpose.md` 一张表。

**预期**：`union` 两边接近（会饱和），**`mean_per_pose` 应当 120 > 90 约 4/3**。
**若单位姿也没差**，那说明 `--fov` 没真的传到 Controller —— **那是个 bug，要查**。

---

# PART 5 · 交付（**PASS 才发**）

```bash
python -m tools.stage_a.check_receipt \
  --manifest "$NAVFORGE_REPO/c34_manifest.txt" --root "$NAVFORGE_WORK" \
  --blocked "$NAVFORGE_WORK/c34_blocked.txt" \
  --out "$NAVFORGE_WORK/c34_receipt_check.json"
```

**必须 `[PASS]`。** 然后打 tar 回传，包内至少含：

```
c34_receipt.md                      回执正文
c34_receipt_check.json              闸门判定（必附）
c34_blocked.txt                     阻塞声明（没有就放空文件，别省）
c34_gen_failure_modes.json          G1
c34_gen_raw_samples/*.txt           G1 原始 LLM 响应
c34_gen_after_repair.json           G2
c34_gen_houses/                     G2 造出来的房子
c34_probe_c30_*.json                A1
c34_probe_summary.json              A1 汇总
c34_viz_stuck_traj.png              A2
c34_camera_perpose.{json,md}        B1
code/tools/stage_a/*.py             改动过的代码
```

---

# PART 6 · 回执模板

```markdown
## 执行卡 34 · 回执

### 0 · 闸门
- merge_guard 对我发的包 = __（冲突 __ 处）
- **check_receipt = PASS / FAIL** ｜ 完成 __ / 阻塞 __ / 缺失 __
- 自测：floorplan_repair __/10 ｜ check_receipt __/13 ｜ probe_stuck_cause __/14

### G1 · 生成失败模式
| 模式 | 计数 |
|---|---|
| room_overlap / non_rect / syntax / duplicate_plan / missing_rooms / other |
- **原始响应原文（至少一段）**：

### G2 · 接上修复器后
- **success_rate = __**（闸门要求 ≥0.5）｜ 修复 __ 栋 ｜ 放弃 __ 栋
- 非矩形占比 = __%（>50% 就停下回传）

### A1 · stuck 归因（跑在 c30_houses 上）
- c30_houses 还在盘上吗 = __
- episode __ ｜ reached __ ｜ stuck __ ｜ **规划失败 __（闸门要求 ≥5）**
- **sticky 命中率 = __** ｜ **判读 = 成立 / 推翻 / 样本不足** = ____
- 若仍然 n_df_fail=0：**如实写"卡 31 的 87% 未能复现"，不要改判为推翻**

### A2 · 叠轨迹的图
- **agent 冻在哪儿（自己的话）**：

### B1 · 单位姿相机对照
| FOV | mean/pose | median | union |
|---|---|---|---|
| 90 | __ | __ | __ |
| 120 | __ | __ | __ |
- ratio_mean = __（预期 ≈1.33）｜ **若单位姿也没差 ⇒ --fov 没传进去，是 bug**

### 打包检查
- grep -r 'sk-' 待回传文件: __
```

---

# PART 7 · 红线

1. key 不进要回传的文件；发之前 `grep -R 'sk-'`。
2. **不放量、不训练**（G2 每条 query 只造 1 栋）。
3. **不动 `group_of` / 冻结先验表**（sha256 `48cd8df1…`）。
4. **不改 `reference_body.py`** —— A1 的探针是猴子补丁、只读。
   即便判"假设成立"，那一行修改**须 PI 拍板后再动**。
5. Holodeck 的改动**走幂等补丁脚本**，别改工作目录里的源码。
6. **不改 SAGE 源码**。
7. 任何进入模型上下文的文本一律英文（G4）。
8. 只在 `szxnzero` 里装包，不动 base。
9. **阻塞声明写成三段式正文行，不要写在 `#` 注释里**（卡 33 的教训）。
10. **不提交、不推送。**

---

# 附 · 状态

```
完整性闸门          ✅ 生效（卡 33 首次全跑完）＋ 本卡加指标闸门
家具影响到达率      ✅ 真结果：81% → 69%，蹭墙 ×2
val 按房子切        ✅ 逻辑正确（合成数据验的，须标明）
────────────────────────────────────────────────
生成器 0%           🔴 **唯一卡住放量的东西** ⬅ G1/G2
卡 31 的 87% stuck  ❓ 未复现、未归因 ⬅ A1（这次跑对房子）
相机 FOV            ⬅ B1（改单位姿口径）
放量 + 训 π         ⏸ 等生成器修好
```
