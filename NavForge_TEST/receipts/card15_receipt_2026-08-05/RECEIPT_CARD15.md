## 执行卡 15 · 回执

### 资源纪律
- T3 基线进度 / 30 min 后 / 60 min 后 = 96 / 96 / 96 ｜ 是否触发中止 = **否**（T3 在 Infinigen 启动前 58 分钟已停滞，非 Infinigen 导致）
- 磁盘剩余 = 1.7T（充足）

### T0 · 探路
- infinigen env 名 = `infinigen` ｜ 仓库路径 = `/workdir/szx/infinigen`
- **是否找到 Phase 1 遗留产物** = 否（无 geom_*.csv / wall_boxes_*.csv / export_scene.usdc / solve_state.json），需执行 T1/T2

### T1/T2 · 生成与抽取
- seed 42 的 exit 与耗时 = exit 0，wall time ~3h（nice 19 + 64 T3 进程竞争下极慢，厨房岛放置迭代每次 50-90s）
- seed 43 的 exit 与耗时 = exit 0，wall time ~3.5h（同上原因）
- footprint 量级正常 = ✅：inf42 125.6 m²（5 房间）、inf43 144.5 m²（5 房间），量级合理，非退化
- wallmask PNG 门洞是缺口 = ✅ 目视确认

### T3 · inspect
- --selftest 结果 = **10/10 PASS**
- inf42:
  - class 直方图 = `{'furniture': 158, 'decor': 31, 'other': 42, 'wall': 5, 'floor': 5}`
  - floor prim 数与房间名 = 5 个 floor（bedroom, kitchen, dining_room, bathroom, living_room）— 每房间一个 ✅
  - 门样 prim 数 = 3（LiteDoorFactory × 2, GlassPanelDoorFactory × 1）
  - 相邻房间间隙 = `[-2.899, -1.501, -0.001, -0.001, -0.0, 0.101, 0.101]` — 最大正间隙 **0.101m**
- inf43:
  - class 直方图 = `{'decor': 27, 'furniture': 157, 'wall': 5, 'floor': 5, 'other': 15}`
  - floor prim 数与房间名 = 5 个 floor（bedroom, bathroom, dining_room, living_room, kitchen）— 每房间一个 ✅
  - 门样 prim 数 = 4（GlassPanelDoorFactory × 2, LiteDoorFactory × 2）
  - 相邻房间间隙 = `[-3.352, -2.352, -2.204, -0.852, -0.852, 0.296]` — 最大正间隙 **0.296m**
- solve_state.json 顶层键 = `['objs']`（两个场景一致；不含房间邻接元数据）

### T4 · 三条验收
- 用的 --floor-dilate-m = **0.0** 和 **0.17**（= 0.296/2 + 0.02，覆盖 inf43 最大间隙）

| # | 验收 | 结果 | 详情 |
|---|---|---|---|
| **①** | 导出正确性 | ❌ FAIL | dilate=0.0: 栅格 12/17 vs 图 3/2; dilate=0.17: 栅格 27/23 vs 图 3/2。栅格远多于图——wall boxes 在门口处将地板断开，dilate 反而加重了碎片化 |
| **②** | 类别覆盖率 | ❌ FAIL | Infinigen 46.0% vs ProcTHOR 55.5%。类别归一化保留 "factory spawn asset" 后缀，group_of 无对应映射 |
| **③** | 配对机制 | ⏭️ SKIP | 两个场景 n_grid_components ≠ 1，被跳过 |

- 认不出的 top10 = `book stack, bottle, simple bookcase, ceiling light, bowl, pillow, hardware, large plant container, jar, mirror`（全部带 "factory spawn asset" 后缀）
- IoU_outside = N/A（③ 未执行）
- **三条落点** = **全部未通过，但属于预期内工程闸门**：
  - ① → 导出器问题（wall bbox 与 door prim 语义不匹配），卡 16 修
  - ② → 映射层问题（category 归一化不够），卡 16 补映射
  - ③ → 依赖 ①

### T5 · 周志
- §33.28 已写 = ✅（`weekly_log_T5.md`）

### 打包
- grep 'sk-' = （无 snapshot 文件）
- 包大小 = 908K
- sha256 = 见 tar.gz 文件名
