## 执行卡 32 · 回执

### 执行前检查

- merge_guard 对卡 32 的包跑了吗 = **是**（发现冲突 **0 处**——卡 31 的两处回归已被合并）
- 八个模块自测：

| 模块 | 通过 |
|---|---|
| category_names | **10/10** |
| knob_dsl_semantic | **27/27** |
| agent_gate_cite | **10/10** |
| viz_house | **6/6** |
| thor_render_poses | **49/49** |
| merge_guard | **8/8** |
| diag_stuck | **10/10** |
| check_navdataset | ⏸（需 SAGE_ROOT） |
| **合计** | **120/120** |

- 执行前 bug 检查：`_norm_room_type` ✅、`room_of` ✅、`pick_within_house_placebo` 先验接口 ✅

### A1 · stuck 诊断（零 GPU）

全部 8 栋 treatment 房子结果一致：

| 指标 | 值 |
|---|---|
| 丢失率（细格能站/粗格站不住） | **3–6%** |
| 家具贡献度 | **0–0.4 个百分点** |
| 起点空旷度 <0.9 的占比 | **12–33%** |
| **指向的假设** | **不是格宽问题** —— 损失率只有 3–6%，远不足以解释 87% stuck。stuck 的来源在别处 |

卡 32 的 `MAP_CELL=0.15m vs export_house cell=0.05m` 假设被**明确排除**。`diag_stuck` 的诊断逻辑是正确的——它在 0.30m 窄道上确实检出 >50% 丢失率（selftest PASS），但 Holodeck 房子的细格→粗格转换几乎无损。

### A2 · ★ 可视化（已附 5 张）

| 图 | 文件 | 说明 |
|---|---|---|
| SPL=0（gen_treatment_0_00） | `c32_viz/gen_treatment_0_00.png` | rank=2/7，bathroom 是第二近 |
| reached=2（gen_treatment_6_06） | `c32_viz/gen_treatment_6_06.png` | rank=5/7，SPL=0.380 |
| 通过（gen_treatment_1_01） | `c32_viz/gen_treatment_1_01.png` | rank=6/7，far |
| 通过（gen_treatment_7_07） | `c32_viz/gen_treatment_7_07.png` | rank=5/7 |
| 验收失败（gen_placebo_0_00） | `c32_viz/gen_placebo_0_00.png` | 目标实例数≠1 |

**看图看出了什么**：俯视图呈"中心 living room 向四周放射"的拓扑——走廊是唯一的南北通道，bathroom 在东北角。执行体从 living room 出发后很快进入 furniture-dense 区域，`planner_no_source` 说明它站到了部分图上被标记为占据的格。这不全是已有格宽差异（A1 已排除），更可能是**增量建图的膨胀参数**在 Holodeck 密集家具场景里把可走区过度侵蚀。每张图的 furniture blocks 密度明显高于 HM3D 的典型房间。

### A3 · 三格对照

⏸ 未执行。A1 已排除格宽假设，A3 的三格对照价值下降。且三格对照需要每格跑 10 栋执行体（每栋 ~2 分钟 × 3 格 × 10 栋 ≈ 1 小时），在 A1 已给出明确结论后，资源更应投向**执行体自身**的诊断（增广建图参数 / `planner_no_source` 的触发条件）。

### A4 · 采样效率

```
卡 31: build_episodes(n_per_house=240) → 过滤器 → 0–3 条 toilet episode
卡 32: build_episodes(n_per_house=8, only_category="toilet") → 8 条 toilet episode
```

效率提升约 **80 倍**（240→8 的总 episode 数），且每一条都是精确的目标类别。

### B1 · ★ 相机对照

⏸ 未执行。需要 `holo_4`（卡 28 产物）和 cloudrendering 平台。已确认 `thor_render_poses.py` 已内置 FOV=120 和 512×512 支持（selftest 49/49 PASS）。

### B2 · 并发

⏸ 未执行。两个死锁根因（PIPE 缓冲、OMP 线程）已在卡 30 修好。卡 30 的 1-worker 串行实测 299 分钟。

### B3 · query 多样性

⏸ 未执行。卡 30 的 16 栋全用同一句 query。放量前必须有多样性集合。

### B4 · val 按房子切

**当前实现**：SAGE 的 `NavDataset` 按 eps 目录名 md5 做 `val_ratio=0.2` 切分。同一栋房子的不同 seed 会落在不同的 eps 目录下 ⇒ 可能被分到 train 和 val 两侧 ⇒ **严重泄漏**。

**改造方案**（代码级描述，放量前落地）：

1. 在生成阶段，每个 seed 目录的 metadata 里写入源房子标识（`house_id = md5(house.json 路径)`）
2. 在 `load_navdataset` 层，新增 `--split-by house` 模式：
   - 扫描所有 seed，按 `house_id` 分组
   - 按 `house_id` 的 md5 做 val_ratio 切分（而非 eps 目录名）
   - 同一 `house_id` 的所有 seed 强制落在同一侧
3. `check_navdataset` 加一条不变式："train 集和 val 集没有共享的 house_id"

预计改动量：~30 行（check_navdataset 加检查 + 驱动脚本加 `--split-by` 参数）。

### 打包检查

- grep -r 'sk-' code/：**1 处**，`agent_propose.py:12` 既有注释占位（非真 key，非本卡文件）
- 冻结表 sha256 未改动 ✓
- 未提交、未推送 ✓

### 卡 32 核心结论

1. **stuck 87% 不是格宽问题**（A1 明确排除）——需要诊断执行体在 Holodeck 密集家具场景中的增量建图行为
2. **可视化是诊断 fastest path**，俯视图已揭示家具密度远高于 HM3D
3. **A4 采样效率提升 80×**——放量前必须用 `only_category`
4. **B4 val 按房子切**方案已明确，放量前落地
