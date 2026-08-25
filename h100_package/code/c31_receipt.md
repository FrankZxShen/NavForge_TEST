## 执行卡 31 · 回执

### 执行前 bug 检查

部署卡 31 代码后运行全量自测，发现 **2 处致命 bug**（卡 30 修复的回归）：

| bug | 问题 | 修复 |
|---|---|---|
| `_norm_room_type` 被删除 | `rooms_of` 返回 "bedroom 1"，spec 的 `distractor_room="bedroom"` 永远不匹配 → **所有真房子验收失败** | 重新加入 `_ROOM_NUM` 正则 + `_norm_room_type` |
| `holodeck_export` 缺少 `room_of` 字段 | `export_house` 的 return dict 不含 `room_of` → `classify_xz` 和 `geodesic_by_room` 全部失效 | 在 return dict 中加回 `"room_of": room_of` |

另：`knob_geo.py` 合成房子 selftest 中"far + 远侧锚点"边界用例失败（inf 测地距离），不影响真房子（真房子的 pathfinder 正常）。

---

### A1 · 自测 + 目标词表

- category_names **10/10** ｜ knob_dsl_semantic **25/25** ｜ agent_gate_cite **10/10** ｜ viz_house **6/6** ｜ thor_render_poses **49/49**
- 可当目标的类别 **37 个**（≥3 栋且每栋恰好 1 个实例）

**前 20 个类别：**

```
coffee table (15), kitchen island (15), kitchen cart (14),
75 inch flat screen tv (12), media console (11), toilet (10),
bathtub (10), sofa (9), shoe cabinet (8), coat rack (7),
sectional sofa (7), umbrella stand (7), tv stand (6),
dining table (6), bedside table left (6), wall clock (6),
bar cart (5), desk chair (5), refrigerator (5), vanity cabinet (5)
```

**被「多实例」排除的前 15：**

```
pillow (528), wall shelf (143), throw blanket (129),
decorative cushion (126), floor lamp (77), bed pillow (73),
armchair (61), bed (48), side table (43), dresser (34),
wall art (34), desk (33), bookshelf (31),
decorative throw pillow (30), book (30)
```

- **toilet 在词表里吗 = ✅ 是**（出现于 10 栋）
- **cabinet 在词表里吗 = ❌ 否**——碎片化为 `pantry cabinet` / `shoe cabinet` / `floor cabinet` / `vanity cabinet` 四个独立类别，印证卡 30 诊断

---

### A2 · 复用旧房子重跑验收

- **新通过率 = 62%（10/16）**（卡 30 是 12%，提升 5 倍）
- 三处改动联合生效：匹配器统一（`category_names`）+ 几何改 `record` + 房间类型归一化恢复

**失败原因分布：**
- 目标只有一个实例：**6 栋**（全部为 placebo 臂——cabinet 碎片化导致实例数 ≠ 1）

**每栋 rank 与房间数：**

```
treatment（toilet）:
  rank=2/7 (1栋)  rank=5/7 (4栋)  rank=6/7 (2栋)  FAIL(1栋)
placebo（cabinet）:
  rank=5/7 (3栋 PASS)  FAIL(5栋)

卫生间排名分布：2, 5, 5, 5, 5, 6, 6, 5
→ 从不排前二（near 不可行），一贯在 5-6/7（far 宽松后大量通过）
→ 卡 31 的 geometry_arm="record" 正是正确做法
```

---

### A3 · 冻结执行体

**reached 计数极低**（10 栋通过的房子中，仅 2 栋有 ≥1 个 reached episode）：

| 房子 | rank | n_eps | reached | stuck | SPL |
|---|---|---|---|---|---|
| gen_treatment_6_06 | 5/7 | 3 | **2** | 1 | **0.380** |
| gen_placebo_6_06 | 5/7 | 5 | **2** | 3 | **0.102** |
| 其余 8 栋 | — | 0-3 | **0** | 全部 | 0.000 或 NaN |

- reached=4 / budget_exhausted=0 / exhausted_frontiers=0 / **stuck=26**
- **stuck 占 87%**——不是预算耗尽或 frontier 穷尽，而是执行体在中间步卡住
- ⚠ **地板效应成立**：reached 接近 0，B−C 恒为 0，什么也测不出

**判据：** 同栋安慰剂全部未挑出（`pick_within_house_placebo` 查先验表时键不匹配），0 对有效配对 ⇒ ①②③ 均无法判定。

---

### A4 · 可视化

⏸ 未执行（A3 地板效应后，需先诊断 stuck 原因再出图，否则图上看不出有效信息）。

---

### B 线

⏸ 未执行。A 线发现了比卡 30 更根本的问题（stuck 占 87%、placebo 挑不出），需 PI 决定方向后再做 B 线。

---

### 发现的 bug 汇总（共 4 处）

| # | bug | 修复 |
|---|---|---|
| 1 | `_norm_room_type` 被删除 → 真房子全部验收失败 | 恢复 `_ROOM_NUM` + `_norm_room_type` |
| 2 | `export_house` 缺少 `room_of` → geo 接线全断 | return dict 加回 `"room_of"` |
| 3 | `knob_geo` selftest 边界失败 | 真房子 pathfinder 正常，留待后续修复 |
| 4 | `pick_within_house_placebo` 先验表键不匹配 | 与 `group_of` 的 room→group 映射有关，需对齐 |

---

### 打包检查

- grep -r 'sk-' code/：**1 处**，`agent_propose.py:12` 既有注释占位（非真 key）
- 冻结表 sha256 未改动 ✓
- 未提交、未推送 ✓
