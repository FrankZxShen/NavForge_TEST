# Ubuntu 执行卡 · 第十五张 · 2026-08-04

> **可与卡 14B 的 T3a/T3b 并行做。** 本卡回答一个问题：
> **Infinigen 场景能不能当我们的第二语料？**
>
> 这不是换平台，也不产生任何科学结论。三条验收全过 ⇒ Infinigen 与 ProcTHOR
> 在我们这套 A/C/B 机制下等价可用；任一条不过 ⇒ 停下报告。
>
> **禁止**：不改任何统计口径、不动 `group_of` / 冻结先验表、不训练、不放量生成
> （本卡最多生成 **2** 个场景）。

```bash
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export PROCTHOR_HOUSES="$NAVFORGE_WORK/procthor_houses"
export NAVFORGE_OUT="$NAVFORGE_WORK/infinigen_probe"; mkdir -p "$NAVFORGE_OUT"
```

---

# PART 0 · 为什么是现在

## ProcTHOR 的池子跑完这一轮就见底

用卡 14B 算出的无偏通过率（`≥100 m² + 全连通` = **9.9%**）：

```
ProcTHOR-10K train 全量 10000 张图纸  ⇒  可用约 990 栋
已烧掉（首次 G3）                        433
本轮 G3-v2 + 语义旋钮（共用 offset 4000）  ~500
──────────────────────────────────────────────
剩余                                    ~57 栋
```

**下一个需要"换一批房子"的确证实验，无房可换。** 补给只有三条路：
ProcTHOR val/test（各 1000 张 ⇒ 约 200 栋，够一轮）、Holodeck 放量生成（**G3 之后**、需 PI 拍板）、
**Infinigen（场景数无上限，且顺带补外部效度）**。

## Infinigen 的正确用法：当**语料**，不当**生成器**

历史上我们离开 Infinigen 的理由里，有一条被我在上一轮讲重了（门宽）。按现在的旋钮集
{decoy, hub, shortcut, occlusion} + 语义提示，门宽**不是**操作性理由。真正的分界是：

> **求解器 vs 静态产物。** 改一条约束，Infinigen 会**重新求解**，家具重摆、房间微调
> ⇒ B 臂和 C 臂成了两个不同场景 ⇒ `IoU_outside = 1.000000` 无从谈起 ⇒ 配对设计破产。
> 而卡 12 量过：那堵墙 **85% 的效应是副作用**。没有 C 臂，效应会被报大 6 倍。

**但把 Infinigen 生成的场景先栅格化成静态产物，之后的编辑全在栅格上做，配对机制就原样适用。**
这就是本卡要验的事。Phase 1 的抽取管线（`code/pipeline/extract_*.py`）还在，schema 也没变。

---

# 资源纪律（**先读这一段，否则会把 T3 拖慢**）

T3a/T3b 一共 64 个进程在跑。本卡的规矩：

1. **一切都挂 `nice -n 19`**，包括 Infinigen 生成。
2. **一次只生成一个场景**，串行，不许并行两个。
3. **先记基线**：启动前抓一次 T3a 的进度，30 分钟后再抓一次。

```bash
# 基线（启动 Infinigen 之前跑一次，之后每 30 分钟跑一次）
date; grep -h '^  \[' "$NAVFORGE_WORK/g3v2_2x3"/log_s*.txt | wc -l
```

4. **中止条件**：若 30 分钟内的进度增量比基线**掉 20% 以上**，立刻
   `pkill -f generate_indoors`，把本卡推迟到 T3 跑完再做。
5. 磁盘：`df -h "$NAVFORGE_WORK"` —— 单场景 `scene.blend` 约 **850 MB**，USD 另计，
   两个场景预留 **≥ 10 GB**。

> 若卡 14B 的 T3 还没启动，**只做 T0**，别开生成。

---

# T0 · 探路（0 算力，5 分钟）

**最大的可能性是：根本不用生成。** Phase 1 跑过 `P1deadend` 等场景，产物可能还在盘上。

```bash
# ① Infinigen 仓库与 env 在不在
conda env list | grep -E '^infinigen|^holodeck'
ls -d /mnt/data/joey_tr/zhixuan/infinigen 2>/dev/null || \
  find / -maxdepth 5 -name 'infinigen_examples' -type d 2>/dev/null | head

# ② Phase 1 的遗留产物在不在（有的话直接跳到 T3）
find "$NAVFORGE_WORK" /mnt/data/joey_tr/zhixuan -maxdepth 6 \
     \( -name 'geom_*.csv' -o -name 'wall_boxes_*.csv' -o -name 'export_scene.usdc' \
        -o -name 'solve_state.json' \) 2>/dev/null | head -40
```

- [ ] `infinigen` env 存在 → 记下名字
- [ ] Infinigen 仓库路径 → 记下，`export INFINIGEN=<路径>`
- [ ] **有没有现成的 `geom_*.csv` 三件套** → 有就 `cp` 到 `$NAVFORGE_OUT`，**跳过 T1/T2**

⚠ 若 `infinigen` env 或仓库不存在，**停下报告** —— 重装 Infinigen 不在本卡范围内。

---

# T1 · 生成 2 个场景（**仅当 T0 没找到遗留产物**）

**不加 `Solver.floor_plan`** —— 我们要的是 Infinigen **自己的默认户型**（语料），
不是 Phase 1 那些旋钮控制的场景。

```bash
conda activate infinigen
export PYTHONPATH="$NAVFORGE_REPO/code/tools:$PYTHONPATH"
cd "$INFINIGEN"

for S in 42 43; do
  nice -n 19 python -m infinigen_examples.generate_indoors \
    --seed $S --task coarse \
    --output_folder "$NAVFORGE_OUT/gen_$S" \
    -g fast_solve.gin overhead.gin \
    -p compose_indoors.terrain_enabled=False \
       compose_indoors.invisible_room_ceilings_enabled=True \
    > "$NAVFORGE_OUT/gen_$S.log" 2>&1
  echo "seed=$S exit=$?"
  # ★ 每跑完一个就查一次 T3 有没有被拖慢，再决定要不要跑下一个
done
```

- [ ] `terrain_enabled=False` **必须有** —— terrain 与建筑相交是 Thread #1 的主因
- [ ] 两个 seed 的 `exit=0`；`solve_state.json` 里房间名合理
- [ ] 单场景 15–30 min（Phase 1 实测 13:48 / 26:13），`nice 19` 下会更慢，正常

> `fast_solve.gin` 只为快（文档明说它以质量换速度）。**语料正式化时要不要去掉，是卡 16 的事**，
> 本卡只判可行性。

---

# T2 · 抽取三份 CSV（infinigen env，需 `pxr`）

```bash
for S in 42 43; do
  TAG="inf$S"
  nice -n 19 python -m infinigen.tools.export \
    --input_folder "$NAVFORGE_OUT/gen_$S" \
    --output_folder "$NAVFORGE_OUT/usd_$S" -f usdc -r 1024
  USD="$NAVFORGE_OUT/usd_$S/export_scene.blend/export_scene.usdc"

  cd "$NAVFORGE_REPO"
  nice -n 19 python code/pipeline/extract_scene_geometry.py "$USD" "$NAVFORGE_OUT/geom_$TAG.csv" "$TAG"
  nice -n 19 python code/pipeline/extract_walls.py "$USD" "$TAG"
  nice -n 19 python code/pipeline/extract_furniture.py "$TAG"
done
ls -l "$NAVFORGE_OUT"/geom_*.csv "$NAVFORGE_OUT"/wall_boxes_*.csv "$NAVFORGE_OUT"/furniture_obst_*.csv
```

- [ ] `extract_scene_geometry` 打印的 footprint 是**房屋量级**（不是 `1e23` 退化）
- [ ] `wallmask_<TAG>.png` 目视：**门洞是白色缺口**，不是被填死
- [ ] 三份 CSV 都在 `$NAVFORGE_OUT`

---

# T3 · `--inspect` 家底闸门（几秒，**这是最关键的一步**）

随卡附带 `infinigen_export.py`。它把三份 CSV 变成与 `holodeck_export.export_house`
**同一份契约**的 `ex` 字典。但我是照 `code/pipeline/` 里固定的 schema 写的，
**没见过真实数据**——所以先看家底，别硬跑。

```bash
cd "$NAVFORGE_REPO/code"
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.infinigen_export --selftest        # 合成自测，应 10/10 PASS

for TAG in inf42 inf43; do
  conda run --no-capture-output -n sagenav \
    python -m tools.stage_a.infinigen_export --inspect \
    --geom "$NAVFORGE_OUT/geom_$TAG.csv" \
    --walls "$NAVFORGE_OUT/wall_boxes_$TAG.csv" \
    --furn "$NAVFORGE_OUT/furniture_obst_$TAG.csv" \
    --solve-state "$NAVFORGE_OUT/gen_${TAG#inf}/solve_state.json" \
    2>&1 | tee "$NAVFORGE_OUT/inspect_$TAG.txt"
done
```

**照下面三条看输出，任一条不符就停下、把 `inspect_*.txt` 回传：**

| 我的假设 | 若不符意味着 |
|---|---|
| `class` 直方图里有 **`floor`**，且**每个房间一个 floor prim**（不是整栋一个） | 房间图那条独立路径失效，验收 ① 要换写法 |
| 有名字含 `door` 的 prim | 同上 |
| 「相邻房间间隙」那行**接近 0** | 房间之间留了墙厚的缝 ⇒ 地板并集会在**每个门口断开** ⇒ 必须开 `--floor-dilate-m ≈ 最大间隙/2 + 0.02`，否则验收 ① 必然假阴性 |

⚠ 还请把 **`solve_state.json` 一并回传**。若它带房间邻接，验收 ① 就能换成**真·独立路径**
（现在这条两边共享 geom 一个源，是**必要非充分**条件，我在脚本 docstring 里写明了）。

---

# T4 · 三条验收

```bash
cd "$NAVFORGE_REPO/code"
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.check_infinigen_corpus \
  --scan-dir "$NAVFORGE_OUT" --houses-dir "$PROCTHOR_HOUSES" \
  --baseline-houses 20 --n-per-scene 10 --min-area-m2 100 \
  --floor-dilate-m 0.0 \
  --out "$NAVFORGE_WORK/infinigen_corpus_check.json" \
  2>&1 | tee "$NAVFORGE_WORK/infinigen_corpus_check.txt"
```

> `--floor-dilate-m` 按 T3 的「相邻房间间隙」填。**填了多少要写进回执**——
> 这是导出器的一个自由度，不写清楚以后没法复现。

| # | 验收 | 判据 |
|---|---|---|
| **①** | 导出正确性 | 每个场景 **栅格连通块数 == 房间图连通块数** |
| **②** | 类别可用性 | `group_of` 对 Infinigen 的覆盖率 **≥ 同一次运行算出的 ProcTHOR 覆盖率** |
| **③** | 配对机制 | **`IoU_outside == 1.000000`** 且 **`ratio_placebo_max ≤ 1.001`** |

**② 为什么必须查**：ISSUE-A 的教训是**类别切错不报错，语义 π 会静默退化成 FBE**。
脚本会打印"认不出的类别 top10"——这份名单就是卡 16 要补的映射表。

**判读（三条，别加第四条）：**

| 结果 | 含义 |
|---|---|
| 三条全过 | Infinigen 是**合格的第二语料**。放量生成仍需 PI 拍板 |
| ① 或 ③ 不过 | **导出器**的问题（栅格化 / dilate / bbox 近似），回传数据，卡 16 修 |
| ② 不过 | **映射层**的问题，回传 top10 名单，卡 16 补映射；`group_of` 一个字不动 |

⚠ 三条都是**工程闸门**，只回答"这条路通不通"。不许因为想让它过而调判据、调 `--min-area-m2`、
或改 `group_of`。

---

# T5 · 周志一条

```markdown
### 33.28 · 为什么重新考虑 Infinigen —— 理由不是门宽，是语料要见底了

上一轮我把"离开 Infinigen"的主论据放在 EXP-021 的门宽（Route B 用全局常量
`constants.door_width`，42 cm 的设计门生成出来 140 cm）。**在当前旋钮集
{decoy, hub, shortcut, occlusion} + 语义提示下，门宽不是操作性理由**——我们不控门宽。

真正的分界是**求解器 vs 静态产物**：改一条约束 Infinigen 会重新求解，B/C 两臂
成了两个不同场景，`IoU_outside=1.000000` 无从谈起。而卡 12 量过那堵墙 85% 的效应
是副作用——没有 C 臂，效应会被报大 6 倍。

**但这条约束只针对"把 Infinigen 当生成器"。当语料用（生成一次 → 栅格化 → 之后
在栅格上编辑）时，配对机制原样适用。**

触发重新评估的是一个算术：ProcTHOR-10K 的 ≥100 m² 池子按 9.9% 通过率只有约 990 栋，
已烧 433，G3-v2 再用 ~500 ⇒ 剩 ~57 栋。**下一个确证实验无房可换。**

教训：**平台选择的理由会随旋钮集变化而失效，但文档不会自动更新。**
"当年为什么放弃 X"必须连同"当时的旋钮集是什么"一起记，否则会拿过期的理由做新决定。
```

---

# 回执格式

```markdown
## 执行卡 15 · 回执

### 资源纪律
- T3 基线进度 / 30 min 后 / 60 min 后 = ／ 是否触发中止 =
- 磁盘剩余 =

### T0 · 探路
- infinigen env 名 = ／ 仓库路径 =
- **是否找到 Phase 1 遗留产物** = （找到就贴路径，并说明跳过了 T1/T2）

### T1/T2 · 生成与抽取（若做了）
- seed 42 / 43 的 exit 与耗时 =
- footprint 量级正常 = ／ wallmask PNG 门洞是缺口 =

### T3 · inspect（**原样贴回两个 inspect_*.txt**）
- class 直方图 = ／ floor prim 数与房间名 =
- 门样 prim 数 = ／ **相邻房间间隙** =
- solve_state.json 顶层键 = （**文件请一并打包回传**）
- --selftest 结果 = （应 10/10 PASS）

### T4 · 三条验收
- 用的 --floor-dilate-m =
- ① 栅格块 vs 图块，逐场景 =
- ② Infinigen 覆盖率 __% vs ProcTHOR __%，认不出的 top10 =
- ③ IoU_outside_min = ／ ratio_placebo_max = ／ 命中率 =
- **三条落点** =

### T5 · 周志
- §33.28 已写 =

### 打包
- grep 'sk-' = ／ 包大小 = ／ sha256 =
- 请把 `geom_*.csv` / `wall_boxes_*.csv` / `furniture_obst_*.csv` / `solve_state.json`
  / `inspect_*.txt` / `infinigen_corpus_check.json` **一并打进来**（都是小文件）
```

---

# 本卡不做的事

- ❌ 不放量生成（最多 2 个场景）
- ❌ 不改 `group_of` / 冻结先验表 / 任何统计口径
- ❌ 不训练、不碰卡 14B 的 T3a/T3b 产物
- ❌ 不在 T3 的 `--inspect` 家底与假设不符时硬跑 T4
- ❌ 不为了让验收通过而调判据或阈值
- ⚠ T3 进度掉 20% 以上、`infinigen` env 不存在、`--selftest` 不是 10/10
  —— 任一出现就**停下报告**

---

*关联：`UBUNTU_RUN_CARD_14B_2026-08-04.md`（T3a/T3b 正在跑）、
`logs/PHASE1_REPORT.md §1`（Route B 能力边界）、`logs/DESIGN_v8_DSL_AND_TOPDOWN.md §1`（为什么不需要 3D）、
`logs/research_log_2026-W31.md §27/§30`（D7 拍板与导出器验收）、`logs/Discussion.md` Thread #1（terrain 坑）。*
