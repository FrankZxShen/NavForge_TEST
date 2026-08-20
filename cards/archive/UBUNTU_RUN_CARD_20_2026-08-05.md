# Ubuntu 执行卡 · 第二十张 · 2026-08-05

> **这张卡换方向。前十九张卡建的全是"出考题的机器"；从这张开始建"改卷子和教学生"。**
>
> 两条线，**互不占用**：
> - **主线（闭环）**：Holodeck 造场景 → AI2-THOR 渲图 → SAGE 格式 → **真跑一次训练脚本**
> - **副线（Infinigen A–E）**：前两步**零算力**（只读日志），后三步一个场景
>
> **暂停**：a3''（Agent 自扩展）整条线挂起。它是 C1 的贡献，但**不是闭环的前置**，
> 而我已经为它连写了三张卡。等闭环通了再回头。
>
> **禁止**：把 key 写进任何文件/日志；放量生成；训练超出冒烟规模；动 `group_of` / 冻结先验表。

```bash
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export NAVFORGE_OUT="$NAVFORGE_WORK/infinigen_probe"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

---

# PART 0 · 为什么换方向（一句话说清）

我把 SAGE 的源码读完了，**"D3 桥是最大工程"这句话（idea §9.1 ⑥，7 月 27 日写下）是错的定位**，
而我照抄了 19 张卡没核实过。

**SAGE 有两条流水线，我只看了第一条：**

| | `process_HM3D_data.py` | **`pipeline_trajectory_and_render.py`** |
|---|---|---|
| 仿真器 | habitat-sim | **一行 habitat 都没有** |
| 怎么规划 | habitat pathfinder | **在二维占据栅格上规划**（`occ_W` / `free_mask` / `pixel_to_world`） |
| 怎么出图 | habitat 传感器 | 3DGS 渲染 |
| 训练怎么喂 | — | `data.train_files=/path/to/HM3D` ← **纯离线读目录** |

**⇒ "占据栅格 + 一串位姿"就是 SAGE 的输入契约，而那正是我们十九张卡一直在产的东西。**
缺的不是仿真桥，**是一个渲染器**——而 Holodeck/ProcTHOR 的房子本来就是 AI2-THOR 原生场景，
"传送 + 抓帧"白送。

---

# T0 · 换 key（**第一件事**）

```bash
# 1) DeepSeek 控制台撤销旧 key，生成新的
# 2) 不回显、不进 history、不落盘
read -rsp "DEEPSEEK_API_KEY: " DEEPSEEK_API_KEY && export DEEPSEEK_API_KEY && echo
export HOLODECK_LLM_MODEL="deepseek-chat"      # 补丁读这个环境变量
# 3) 冒烟
cd "$NAVFORGE_REPO/code" && conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.deepseek_api_smoke
```

- [ ] 旧 key 已撤销（回执只写"已撤销"，**不写 key 本身**）／冒烟 PASS

---

# ══════════ 主线 · 闭环 ══════════

# T1 · Holodeck 打通（补丁早就写好了，只差一把 key）

研究日志 §28.6 记着：仓库已克隆、包名 `ai2holodeck`、独立 py3.10 环境、
`--use_milp False` 走 DFS **不需要 gurobi**；当时唯一的阻塞是"没有 gpt-4o key"。
而 `code/tools/stage_a/holodeck_deepseek.patch` 已经把 LLM 换成可配置的
（`HOLODECK_LLM_MODEL` 环境变量 + 一个 84 行的 `DeepSeekLLM` 适配器，只实现
`text = llm(prompt)` 这一个接口，不动它锁死的依赖栈）。

```bash
export HOLODECK_ROOT=<Holodeck 仓库路径>     # 日志里记的是 .../repro/Holodeck
cd "$HOLODECK_ROOT"
git apply --check "$NAVFORGE_REPO/code/tools/stage_a/holodeck_deepseek.patch" && \
git apply "$NAVFORGE_REPO/code/tools/stage_a/holodeck_deepseek.patch"

OUT="$NAVFORGE_WORK/holodeck_5"; mkdir -p "$OUT"
for i in 1 2 3 4 5; do
  /usr/bin/time -v xvfb-run -a conda run --no-capture-output -n holodeck \
    python -m ai2holodeck.main \
    --query "a two-bedroom apartment with a kitchen, a bathroom and a connecting hallway" \
    --generate_image False --generate_video False --use_milp False --add_time False \
    --save_dir "$OUT/scene_$i" \
    > "$OUT/gen_$i.log" 2>&1
  echo "scene_$i exit=$?"
done
```

> 关了图片，Holodeck 仍会为小物体启动 AI2-THOR ⇒ 仍需 3D assets 与 `xvfb`。
> **这反而是好事**：说明 AI2-THOR 在这个环境里本来就跑得起来，T2 不用另装。

**接进我们已有的解析器**（`holodeck_export.py` 在 300 栋 ProcTHOR 上验过，
Holodeck 出的是同一套 schema）：

```bash
cd "$NAVFORGE_REPO/code"
conda run --no-capture-output -n sagenav python - <<'PY'
import glob, json, os
from tools.stage_a.holodeck_export import export_house, is_fully_connected, to_pathfinder
from tools.stage_a.holodeck_rollout import build_episodes
for p in sorted(glob.glob(os.environ["NAVFORGE_WORK"]+"/holodeck_5/scene_*/**/*.json", recursive=True)):
    h = json.load(open(p))
    if not (isinstance(h, dict) and "rooms" in h): continue
    ex = export_house(h, cell=0.05, furniture_blocks=True)
    pf = to_pathfinder(ex, seed=0)
    eps = build_episodes(ex, pf, n_per_house=10, seed=0)
    print("%-52s 可走 %6.1f m² ｜ 全连通 %s ｜ episode %d ｜ 物体 %d"
          % (os.path.basename(os.path.dirname(p)), ex["free"].sum()*0.0025,
             is_fully_connected(h), len(eps), len(ex["objects"])))
PY
```

## **必须量出来的三个数**（不许猜）

| # | 数 | 为什么 |
|---|---|---|
| ① | **单场景生成多少分钟** | 决定"造 1000 个场景要多久"。Infinigen 实测 ~3 h/场景，Holodeck 未知 |
| ② | **5 个场景长得像不像** | 同一条 query 出的房子若高度雷同，训练语料的**有效样本量**远低于场景数 |
| ③ | **DeepSeek 调用几次/场景、多少 token** | 放量的钱要算得出来 |

② 怎么量（客观，不靠目视）：对 5 个场景各算
`房间数 / 可走面积 / 房间图连通块数 / 物体类别集合`，报**离散度**（不同类别数、面积变异系数）。

- [ ] 5 个场景 exit=0，都能出栅格、都能出 episode
- [ ] 三个数都有；② 若"5 个几乎一样"，**停下报告**——那是放量前必须解决的问题

---

# T2 · AI2-THOR 按位姿渲图（**唯一要新写的那一格**）

目标只有一个：**证明"给一个位姿，能拿到一张图"，并量出单帧耗时。**

```bash
cd "$NAVFORGE_REPO"
xvfb-run -a conda run --no-capture-output -n holodeck python - <<'PY' 2>&1 | tee "$NAVFORGE_WORK/thor_render_smoke.txt"
import json, os, time, glob
from ai2thor.controller import Controller
scene = json.load(open(sorted(glob.glob(os.environ["NAVFORGE_WORK"]+"/holodeck_5/scene_1/**/*.json", recursive=True))[0]))
c = Controller(scene=scene, width=256, height=256, gridSize=0.25, renderDepthImage=True)
ev = c.step(action="GetReachablePositions"); pts = ev.metadata["actionReturn"]
print("可达点 %d 个" % len(pts))
t0 = time.time(); n = 0
for p in pts[:20]:
    for yaw in (0, -60, 60):                      # front / left / right，对齐 SAGE 的三视角
        e = c.step(action="Teleport", position=p, rotation=dict(x=0, y=yaw, z=0), horizon=0)
        assert e.frame is not None; n += 1
dt = time.time() - t0
print("渲了 %d 帧，耗时 %.1f s ⇒ **%.1f ms/帧**" % (n, dt, 1000*dt/n))
print("frame shape:", e.frame.shape, "depth:", None if e.depth_frame is None else e.depth_frame.shape)
c.stop()
PY
```

- [ ] 拿到 `frame`，形状正确；**单帧毫秒数记下来**
- [ ] 若 `Controller(scene=house_json)` 不接受 Holodeck 的 JSON，把报错原样回传
      （Holodeck 自己就是这么起 AI2-THOR 的，可从它源码里抄正确的起法）

> **产出一个数**：`ms/帧`。配上 T1 的 ①，"造 N 个场景 + 每场景 M 条轨迹 × K 帧"的总预算就是算出来的。

---

# T3 · 把 SAGE 的数据契约写成文档（**不写代码，先看清**）

读 `SAGE/pipeline_trajectory_and_render.py`，把**输出目录结构与字段**抄成一页
`SAGE_DATA_CONTRACT.md`。已知的锚点：

```
export_poses_jsonl_from_sampled()  →  poses.jsonl，每行
   {"t": int, "pixel_uv": [u,v],
    "views": {"front": {"position":[x,y,z], "yaw":f},
              "left": {...}, "right": {...}}}

Evolution 侧（examples/config_low_mem_mixed.yaml）：
   prompt_key: problem ｜ image_key: images ｜ answer_key: answer
   data.train_files=/path/to/HM3D   ← 纯离线读目录
```

要查清并写下来的四件事：

1. `batch_process_interiorgs.py` 最终产出的**目录树**长什么样（`data/CG-DATA-InteriorGS`）；
2. 从 `poses.jsonl` + 渲染图到 `{problem, images, answer}` 是**哪一段代码**做的；
3. `answer` 是什么（导航动作？EQA 答案？objectgoal？）；
4. 一条训练样本对应**几张图**。

- [ ] `SAGE_DATA_CONTRACT.md` 已写，四问都有出处（文件名 + 行号）
- [ ] **不要**开始写导出器——导出器是卡 21，等契约确认了再写

---

# T4 · 训练脚本冒烟（**证明"训练"这个箭头真的接得上**）

不追求训出好策略，**只追求脚本能起来、能吃下数据、能走几十步**。

```bash
cd "$NAVFORGE_REPO/SAGE/Evolution"
conda create -n sage python=3.10 -y && conda activate sage && pip install -e .

# 先只验依赖与入口，不真训
python -c "import verl, torch; print('verl ok, torch', torch.__version__, torch.cuda.device_count(), 'GPU')"
python -m verl.trainer.main --help 2>&1 | head -30
```

然后用**最小规模**跑几十步（模型路径与数据路径按实际填）：

```bash
CUDA_VISIBLE_DEVICES=0,1 python3 -m verl.trainer.main \
  config=examples/config_low_mem_mixed.yaml \
  data.train_files=<一份现成的小数据> \
  data.usage_ratio=0.01 \
  trainer.n_gpus_per_node=2 \
  trainer.total_epochs=1 \
  2>&1 | tee "$NAVFORGE_WORK/sage_train_smoke.log"
```

- [ ] `verl` 能 import、看得到 2 张 H100
- [ ] 训练进程能起来并走过若干 step（**贴回前 50 行日志**）
- [ ] 记下：**显存占用 / 每 step 耗时 / 需要的 Qwen3-VL-2B 权重从哪来**
- [ ] 起不来就把报错原样回传，**别自己改 SAGE 的代码**

> ⚠ 这是本卡唯一动 GPU 的地方，**只跑几十步**。放量训练仍须 PI 明确拍板（红线）。

---

# ══════════ 副线 · Infinigen A–E ══════════

> 前两步**零算力**，可以立刻做，和主线完全不冲突。

## A · 把阶段耗时拉回来（**答案早就在盘上，我们从没看过**）

`infinigen/core/util/pipeline.py:88` 每个阶段都包在 `with Timer(name)` 里，
`logging.py:52` 打印 `[<stage>] finished in H:MM:SS`。
`generate_indoors.py:507` 另写 `pipeline_coarse.csv`（有 ran/内存/物体数，**没有时间**）。

```bash
cd "$NAVFORGE_REPO/code"
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.parse_infinigen_timing --selftest      # 应 7/7 PASS

conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.parse_infinigen_timing \
  --log "$NAVFORGE_OUT"/gen_42.log "$NAVFORGE_OUT"/gen_43.log \
  --out "$NAVFORGE_WORK/infinigen_timing.json" \
  2>&1 | tee "$NAVFORGE_WORK/infinigen_timing.txt"
```

脚本会按"我们用不用得上"给 25 个阶段分类（必须留 / 可关 ✂ / 有风险 ⚠），
并算出"直接可省多少分钟"。

- [ ] 阶段耗时表原样贴回
- [ ] **出现"未分类阶段"就回传给我，不要自己关**

## B · 定位（读表，零算力）

对着表回答一句话：**3 小时里，最贵的三个阶段是哪些，我们用不用得上。**

## C · 用降本配置生成 **1 个**场景

随卡附带两个 gin：

- `navforge_cheap.gin`（**安全档**）：关相机/光照/装饰/小物件，`solve_steps_large` 100→40，
  并且**开 `abort_unsatisfied_large=True`**（反"假装做到了"，见 E）
- `navforge_cheap_aggressive.gin`（**激进档**）：再关 `populate_assets`
  —— 赌"我们只吃包围盒，占位符就够"，**这是推理不是实测，必须单独验**

```bash
cp "$NAVFORGE_REPO/code/tools/stage_a/navforge_cheap"*.gin "$INFINIGEN/infinigen_examples/configs_indoor/"
cd "$INFINIGEN"
nice -n 19 python -m infinigen_examples.generate_indoors --seed 50 --task coarse \
  --output_folder "$NAVFORGE_OUT/gen_50" \
  -g fast_solve.gin overhead.gin navforge_cheap.gin \
  -p compose_indoors.terrain_enabled=False compose_indoors.invisible_room_ceilings_enabled=True \
  > "$NAVFORGE_OUT/gen_50.log" 2>&1
```

- [ ] exit=0；**新的单场景耗时**；用 A 的脚本重新解析 `gen_50.log` 做前后对比
- [ ] 安全档过了再单独试一次激进档（`seed 51`，多叠一个 gin），**分开记**

## D · 三条验收（用现成的脚本，判据不变）

```bash
cd "$NAVFORGE_REPO/code" && for T in inf50 inf51; do
  # 先按卡 15 的方式抽 CSV（USD 导出 + 三个 extract 脚本），再：
  conda run --no-capture-output -n sagenav python -m tools.stage_a.check_infinigen_corpus \
    --scan-dir "$NAVFORGE_OUT" --houses-dir "$NAVFORGE_WORK/procthor_houses" \
    --baseline-houses 20 --n-per-scene 10 --min-area-m2 100 \
    --door-carve-pad-m 0.4 --min-main-frac 0.80 \
    --out "$NAVFORGE_WORK/infinigen_check_$T.json"
done
```

- [ ] 主块占比 / 地标密度 / `IoU_outside=1.000000` 三条与降本前对比
- [ ] **任一条掉下来就退回上一档配置**

> ⚠ 顺带记一条我要更正的结论：卡 17 说"Infinigen 语义密度是 ProcTHOR 的 2.5 倍"——
> **那个数是虚的**。我按物体大小重算：145 件"可映射地标"里有 58 件是
> `nature shelf trinkets`、19 件是 `desk lamp`，它们只是名字里带 "shelf" 命中了 storage。
> **去掉小物件后是 5.0 件/25 m²，与 ProcTHOR 的 5.13 持平。**
> 这也正是 `solve_small_enabled=False` 几乎不心疼的原因。

## E · 可控性冒烟（**本副线最重要的一步**）

要回答的问题：**Agent 能不能指挥 Infinigen？** 从源码看，能——
`infinigen_examples/constraints/` 有完整的声明式约束 DSL：

```
房间拓扑：Traverse / RoomNeighbour / SharedEdge / shared_length / graph_coherent
房间几何：area / aspect_ratio / convexity / narrowness / access_angle
集合推理：count / in_range / tagged / related_to / excludes
物体关系：StableAgainst（靠墙）/ SupportedBy / Touching / CoPlanar
几何目标：accessibility_cost / freespace_2d / min_dist_2d / distance
```

`home.py:67` 那段房间图语法就是现成的范例：
"客厅通 0–2 条走廊、0–2 间卧室"——**Agent 要指挥拓扑，改的就是这些 `in_range`。**

**冒烟内容**：写一条**最小自定义约束** = decoy（两房贴着但不连通），注入后生成 1 个场景，
然后**独立复核它有没有真的照做**。

```bash
# 用附带的验收脚本（它只看产物，与求解器零共享代码）
conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.verify_infinigen_spec --selftest        # 应 6/6 PASS

conda run --no-capture-output -n sagenav \
  python -m tools.stage_a.verify_infinigen_spec --spec decoy \
  --geom "$NAVFORGE_OUT/geom_inf52.csv" --walls "$NAVFORGE_OUT/wall_boxes_inf52.csv" \
  --furn "$NAVFORGE_OUT/furniture_obst_inf52.csv" --min-ratio 1.5 \
  --out "$NAVFORGE_WORK/infinigen_spec_inf52.json"
```

**⚠ 为什么这一步比降本更重要**：`home.py:479` 的 docstring 自己写着——

> **By default, failing to solve the program correctly is just printed as a warning,
> and we still return the scene.**

**默认行为是"解不出来也照样给你一个场景"。** 这和我们踩过三次的坑（提示物饱和、
门被两个抽取器同时漏掉、判据本身写错）是**同一类**。所以：
`abort_unsatisfied_large=True` 是第一道，**产物上的独立复核是第二道，两道都要**。

- [ ] `--selftest` 6/6
- [ ] 注入的约束求解器**接不接受**（有没有 warning / 有没有因 abort 而失败）
- [ ] **生成的场景真的满足吗**（`n_decoy_pairs ≥ 1`）
- [ ] 加了硬约束后**多花了多少时间**
- [ ] ⇒ 一句话结论：**Infinigen 可不可控**

---

# T5 · 周志 + idea 回写

```markdown
### 33.42 · "D3 桥是最大工程"是错的定位，我照抄了 19 张卡
SAGE 有两条流水线：HM3D 那条走 habitat；**InteriorGS 那条根本没有 habitat**，
它在**二维占据栅格**上规划轨迹（occ_W / free_mask / pixel_to_world），再按位姿渲图，
最后 Evolution 用 `data.train_files=<目录>` **纯离线**读。
⇒ 我们与 SAGE 之间缺的不是仿真桥，**是一个渲染器**；而 Holodeck/ProcTHOR 是
AI2-THOR 原生场景，"传送+抓帧"白送。
教训：**计划文档里的工程量估计也要像判据一样被审。** 那句话 7/27 写下，从没人核实过。

### 33.43 · Infinigen 可被 Agent 指导（更正卡 15–19 的判断）
Phase 1 的"Route B 不控家具"说的是**预定义户型**那条路；Infinigen 另有一套
**声明式约束 DSL**（`infinigen_examples/constraints/`），是 Holodeck 的同款范式、词表更大：
Traverse / shared_length / count / in_range / tagged / StableAgainst /
accessibility_cost / freespace_2d …
我们五把旋钮（decoy / hub / shortcut / occlusion / 语义诱饵）**在这套 DSL 里全都写得出来**，
而且是**生成期约束**而非事后改栅格。
⚠ 但求解器默认"解不出来也返回场景"，所以必须 `abort_unsatisfied=True` +
产物上的独立复核（`verify_infinigen_spec.py`）。

### 33.44 · Infinigen 的"语义密度 2.5×"是虚的（更正卡 17）
按物体大小重算：145 件可映射地标里 58 件是 `nature shelf trinkets`、19 件 `desk lamp`，
靠名字含 "shelf" 命中 storage。去掉小物件后 **5.0 件/25 m²，与 ProcTHOR 的 5.13 持平**。
⇒ 判据 ② 我改对了方向（比密度不比比率），但**没检查密度里混了多少词表误命中**。
同一条判据上的第二个错。Infinigen 的价值不在语义，在**几何与拓扑的可参数化**。
```

**idea.md 回写**：`§9.1 ⑥` 那句"D3 桥是最大工程"改写为实测结论；
`§9.3` 加一行 Infinigen 的 DSL 可控性；`§7` 给 D2 补"最小闭环路线已确定"。

---

# 回执格式

```markdown
## 执行卡 20 · 回执

### T0 key = 已撤销 / 冒烟 =

### 主线
- **T1**：5 场景 exit / **单场景分钟** / 可走面积·episode·物体数 /
  **多样性三指标** / DeepSeek 调用次数与 token
- **T2**：`ms/帧` = / frame shape = / Controller 起法有没有改
- **T3**：SAGE_DATA_CONTRACT.md 四问的出处（文件:行号）
- **T4**：verl import = / GPU 数 = / 能否起训 = / 每 step 耗时 = / 显存 =

### 副线（Infinigen）
- **A**：parse --selftest = ／ **阶段耗时表**（原样贴回）／有无未分类阶段
- **B**：最贵的三个阶段 + 用不用得上
- **C**：安全档单场景耗时（对比 gen_42/43）／激进档单独记
- **D**：三条验收前后对比
- **E**：verify --selftest = ／ 求解器是否接受自定义约束 ／
  **n_decoy_pairs =** ／ 加约束后多花多少时间 ／ **一句话：可不可控**

### T5 周志 §33.42–33.44 / idea diff

### 打包：grep 'sk-' / 大小 / sha256
```

---

# 本卡不做的事

- ❌ 不写 SAGE 导出器（T3 只确认契约；导出器是卡 21）
- ❌ 不放量生成（Holodeck 5 个、Infinigen 3 个封顶）
- ❌ 训练只冒烟几十步，**不放量训**
- ❌ 不碰 a3''（Agent 那条线整条挂起）
- ❌ 不动 `group_of` / 冻结先验表 / 任何统计口径
- ❌ Infinigen 未分类阶段一律**不许关**
- ⚠ Holodeck 5 个场景"长得几乎一样" ／ AI2-THOR 起不来 ／
  `verify_infinigen_spec` 报 `n_decoy_pairs = 0` ／ 任一 `--selftest` 不全 PASS
  —— 任一出现就**停下报告**

---

*关联：`SAGE/README.md`、`SAGE/pipeline_trajectory_and_render.py`（数据契约）、
`SAGE/Evolution/examples/qwen3_vl_2b_nav_v3_grpo_mixed.sh`（训练入口）、
`infinigen_examples/constraints/home.py`（约束 DSL）、
`UBUNTU_HOLODECK_PREBATCH_CHECKLIST.md`（Holodeck 命令）、
`logs/research_log_2026-W31.md` §28.6 / §30.1、`logs/idea.md` §9.1⑥ / §9.3。*
