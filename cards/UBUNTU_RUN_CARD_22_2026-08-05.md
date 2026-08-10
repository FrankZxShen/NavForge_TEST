# Ubuntu 执行卡 · 第二十二张 · 2026-08-05

> **卡 21 把最后一个路障撬开了：AI2-THOR 起来了（Holodeck-native 起法，473 可达点）。**
> **但同一份产物里，送进渲染器的"轨迹"其实是一张扫描网格 —— 标签是噪声。**
>
> **这张卡只做一件事：让 `NavDataset` 真的吐出「有监督信号」的样本，然后跑一步 GRPO 冒烟。**
> 做完这张，闭环就合上了：`Holodeck 生成 → THOR 渲染 → NavDataset → GRPO`。
>
> **禁止**：key 进任何文件；放量生成；放量训练（**冒烟 ≠ 训练**，见 E 步的硬上限）；
> 动 `group_of` / 冻结先验表（`48cd8df1…`）；改 SAGE 或 Holodeck 的源码。

```bash
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export SAGE_ROOT=<SAGE 仓库路径>
export HOLODECK_ROOT=<Holodeck 仓库路径>
export THOR_COMMIT_ID=<Holodeck constants.py 里那个>
export OBJAVERSE_ASSETS_DIR=<Holodeck 用的 objaverse 目录>
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

---

# PART 0 · 卡 21 的账

## ① T1 成功 —— 这一行值得单独记进周志

```
起法 = Holodeck-native (scene dict + ProceduralAssetHookRunner + commit_id)
可达点 473 ｜ 起动 115.6 s ｜ 渲图 846.8 ms/帧 ｜ 24 张落盘
```

**为什么只有它能成**：Holodeck 的房子引用的是 **Objaverse 资产 ID**，标准 THOR Controller
不认识这些 ID；`ProceduralAssetHookRunner` 在运行时把 glb 现场编译成 Unity 资产
（日志里那 76 行 `CreateRuntimeAsset` 就是它在干活）。卡 20 用
`Controller(scene=house_json)` 走的是另一条路径，缺了 hook runner，必挂。

**这条已经写进 `thor_render_poses.py:strategies()` 的第一位**，并注明出处
（`ai2holodeck/generation/utils.py` 的 `get_top_down_frame()`）。

## ② 致命缺陷：`sample_points` 采的不是轨迹，是扫描网格 —— **是我的 bug**

卡 21 版 `thor_render_poses.py:115-123`：

```python
pts = sorted(reachable, key=lambda p: (round(p["x"],3), round(p["z"],3)))
step = len(pts) / float(n)
return [pts[int(i*step)] for i in range(n)]     # ← 按 x 排序后等间隔取
```

对照 SAGE 的真实做法（`process_HM3D_data.py:705-707`）：

```python
tangent = path_points[ix + 1] - point      # 相机朝向 = 最短路上的下一步
```

而 `NavDataset` 的四选一（`nav_dataset.py:160-243`）是：

> 在 {**Y 点正前**、Y 点左 120°、Y 点右 120°、更早的 Z 点} 里选一张能回答问题的图，
> **正确答案恒是 `point_Y.png`（正前）**。

⇒ **这个任务的监督信号 = "专家在第 Y 步朝哪走"。它就是 frontier 选择本身**，
不只是上一轮说的"与难例结构同构"。

按 x 排序取点，三处同时崩：

| 后果 | 源码位置 |
|---|---|
| `point_0 → point_1` 是跨房间瞬移，朝向指向"排序上的邻居" | 卡 21 版 `render_to_sage:145-146` |
| `target_idx = sorted_indices[-1]` 落在 x 最大的角落，不是目标 | `nav_dataset.py:194` |
| `classify()` 因此把 Memory / Frontier 全标错 | `nav_dataset.py:360-372` |

**⚠ 最阴的地方：`NavDataset` 自己查不出来。** 本卡自测实测——
扫描网格式数据照样吐出 30 条样本，一条不少，`Loaded 30 samples` 打得干干净净。
**它只检查文件存在，不检查语义。** 所以 C 步的交叉核对不是走形式。

## ③ T4 的结论我不接受

> 回执："现有默认配置场景（inf42, inf43）天然含 decoy 对"

**这几乎是恒真的。** 任何多房间房子里，两个贴着但没直连门的房间，测地/欧氏比必然 >1.5。
回执给了 `n_decoy_pairs=2`，**但没给 `n_touching_pairs`** —— 分母缺失，连比率都算不出来。

更要紧的是：**decoy 的定义是相对任务的**。我们旋钮里的 decoy 是"看着像目标方向、实则绕远"；
两间浴室互不连通，只有在 agent 正朝那儿走的时候才是 decoy。这条只证明了
**验收脚本能在真实产物上跑通**（有价值，记下），**完全没有回答可控性**。

真正的可控性判据只有一条：**加显式约束后 `n_decoy_pairs` 相对默认配置动没动**。
⇒ 本卡把它降级成 **F 步（后台、最低优先级、不占关键路径）**。

## ④ T0 / T2 / T3 现状

| 项 | 状态 | 本卡怎么处理 |
|---|---|---|
| `evidence_pack_stale` 全英文 10/10、G4 红线进 `a3_protocol.md` | ✅ | 收下 |
| `agent_propose.py` 还有 58 个中文字符 | ⚠ | **a3'' 整条线挂起中，排在闭环之后**，别插队 |
| verl import OK / 4×A100-40G / Qwen3-VL-2B 权重齐 | ✅ | 唯一阻塞是数据 ⇒ 本卡解决 |
| `pip install -e .` 挂在 `torch==2.8.0+cu128` | ⚠ | **别动 `pip install -e .`**；用 `--index-url https://download.pytorch.org/whl/cu128` 单独装 torch + PYTHONPATH |
| 15.25 次 LLM 调用/场景（与卡 20 估计一致） | ✅ | token 计数那 3 行补丁顺手加（G 步） |

---

# PART 1 · 本卡随附的两个新东西

## `thor_render_poses.py`（重写，17/17 自测 PASS）

```
[PASS] ★ 相邻点确实相邻（最大间距 ≤ 1.5×步长）              got=1.414
[PASS] ★ 回归：旧扫描网格的最大间距 > 3×步长（这就是卡 21 的 bug）  got=10.05
[PASS] ★ 终点落在目标 1.5 m 内                        got=0.0
[PASS] ★ 绕了 U 形而不是穿墙直连（测地 ≈ 3×欧氏）             got=(28.83, 10.0)
[PASS] ★ 正前朝向 = 走廊前进方向（0°），不是任意值               got=0.0
[PASS] ★ scene_graph 文本格式与 SAGE 一致（左右已按它的写法调换）
```

改了什么：

* `sample_points` → **`plan_trajectory`**：在 `GetReachablePositions` 上建 8 邻接图 →
  BFS 最短路 → 按 `--step-m` 抽稀。终点 = 离目标物体最近的可达点，
  **超出 `--goal-radius-m` 直接抛异常**（不静默凑合）。
  起点在"离目标最远的那 25%"里按 seed 取 —— 轨迹够长才有 `Z<Y` 的干扰项可选。
* 旧函数留作 `sample_points_SCANGRID_DEPRECATED`，**只**给自测做回归对照。
  自测那一行 `got=10.05` 就是卡 21 的 bug 被钉在墙上。
* **B 步的标注全部来自 THOR metadata，不用检测器**：
  `all_2d_labels` 直接读 `event.instance_detections2D`；`scene_graph_text` 用
  SAGE 原样的 2D 方位算法（`process_HM3D_data.py:541-596`，含它把左右调换的那个写法）。
  **这是 Holodeck 相对 HM3D 的真实红利** —— SAGE 在 HM3D 上要跑检测器 + 每点调一次 LLM。
* `objectgoal_experience` / `eqa_experience` 填 `"None"`（`nav_dataset.py:236-241` 有分支）。

## `check_navdataset.py`（新增，8/8 自测 PASS）

**用 SAGE 自己的 `NavDataset` 加载我们的目录，判据不是我写的。**
（卡 15 的教训：我写的"独立复核"与被查对象共享 geom，只是必要非充分。）

按文件路径 `importlib` 加载 `nav_dataset.py`，**绕开 `verl/__init__.py`**
（那玩意要 yaml/ray/transformers 一整套）。**代码一字不改，只换加载方式。**

六条判据：

1. `len(ds.samples) > 0` —— 挡住"`objectgoal` 为空 ⇒ goals 空 ⇒ `continue` ⇒ **静默零样本**"
2. val split 非空（`val_ratio=0.2` 按 eps 名 md5 分，episode 太少会整个空掉）
3. 正确答案 = `point_Y/point_Y.png`
4. ★ 轨迹终点在 `goal_object.position` 的 `--goal-radius-m` 内（**扫描网格栽在这**）
5. ★ 相邻点间距 ≤ `--step-tol-m`
6. ★ 正前视角 yaw 逐点重算 `atan2` 比对（监督信号 = 专家朝向）

自测里三个 fixture：`good` / `no_goal` / `scangrid`，
**`scangrid` 被判出 5 处终点异常 + 5 处间距异常，而 NavDataset 自己照样报 `Loaded 30 samples`。**

---

# PART 2 · 任务

## A · 装上新的轨迹规划器

```bash
cd "$NAVFORGE_REPO/code"
python -m tools.stage_a.thor_render_poses --selftest      # 期望 17/17 PASS
python -m tools.stage_a.check_navdataset  --selftest --sage-root "$SAGE_ROOT"
                                                          # 期望 8/8 PASS
```

**回执写**：两个自测的完整输出（尤其那两行 `★ 回归` 和 `★ 扫描网格式数据被判出…`）。

## B · 渲一条真轨迹（单场景）

```bash
xvfb-run -a python -m tools.stage_a.thor_render_poses --render \
  --house "$NAVFORGE_WORK/holodeck_5/gen_1/gen_1.json" \
  --scene-id holo_1 --seed 0 --step-m 1.0 \
  --out-root "$NAVFORGE_WORK/CG-DATA-Holodeck" 2>&1 | tee "$NAVFORGE_WORK/c22_render.txt"
```

⚠ 先把卡 21 那批扫描网格产物挪走，**别混进来**：

```bash
mv "$NAVFORGE_WORK/CG-DATA-Holodeck" "$NAVFORGE_WORK/CG-DATA-Holodeck.card21-scangrid.bak"
```

**回执写**：目标物体类别、轨迹点数、路径长/欧氏长、ms/帧；
再贴一段 `seed_0.json` 里 `points[0]` 的完整内容（**要能看到 `all_2d_labels` 非空**）。

**若 `plan_trajectory` 抛"目标物体周围 1.5 m 内没有可达点"**：正常，换 `--seed 1/2/3`
（挑目标是按 seed 取模的）。连试 5 个 seed 都不行才是问题，那时把 `objects` 列表回传。

## C · 用 SAGE 自己的读取器验收（**这是本卡的闸门**）

```bash
python -m tools.stage_a.check_navdataset \
  --data-root "$NAVFORGE_WORK/CG-DATA-Holodeck" --sage-root "$SAGE_ROOT" \
  --out "$NAVFORGE_WORK/c22_navdataset_audit.json" 2>&1 | tee "$NAVFORGE_WORK/c22_audit.txt"
```

**六条全 PASS 才准进 D。** 任何一条 FAIL：**停下、回传、别自己改判据**。
（单场景时 val 那条可能 FAIL —— 那是预期的，D 步渲够 episode 后再复查。）

## D · 性能实测：瓶颈是启动，不是渲染

现状 `115.6 s 启动 + 846.8 ms/帧`，**69% 花在启动**。1000 场景单进程 ≈ 46 h。
两条明确的省法，**实测，别估**：

**D1 · Controller 复用**：一个 Controller 连续处理多个场景。Objaverse 资产按 ID 缓存，
Holodeck 场景抽自同一个资产池 ⇒ 第 2 个场景之后 `CreateRuntimeAsset` 应大幅减少。
用 `holodeck_5/gen_1..gen_5` 连着跑，**报每个场景各自的启动秒数**。
（若 hook runner 不支持换房子，就退回每场景新起 Controller，如实写。）

**D2 · 渲染参数**：846.8 ms/帧不正常，AI2-THOR 常规 30–100 FPS。逐项试并报耗时：

| 试什么 | 怎么改 |
|---|---|
| 关实例分割 | `renderInstanceSegmentation=False`（**但 B 步的标签靠它** ⇒ 若省得多，改成"每点只在正前视角开一次"） |
| 降画质 | `quality="Very Low"` |
| 图幅 | 现在 256×256，试 224（Qwen3-VL 输入尺寸） |
| 平台 | `platform=CloudRendering`（若装了） |

**回执写一张表**：配置 → ms/帧 → 标签还在不在。

**D3 · 渲 6 个 episode**（gen_1..gen_5 + 任一重复 seed），跑完 C 步复查，
**这次 val split 必须非空**。

## E · 一步 GRPO 冒烟（**冒烟 ≠ 训练**）

**硬上限，不许超**：`max_steps=1`、`train_batch_size ≤ 4`、`rollout.n ≤ 2`、
不存 checkpoint、不开 wandb。**目的只有一个：确认端到端不报错。**

```bash
# torch 单独装，别碰 pip install -e .
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
export PYTHONPATH="$SAGE_ROOT/Evolution:$PYTHONPATH"
```

`data.train_files` 指向 `$NAVFORGE_WORK/CG-DATA-Holodeck`（**目录名必须含 `CG-DATA`**，
否则 `data_loader.py:64` 会分流到 `RLHFDataset`）。

⚠ **一个必须当场解决的未决问题**：objectgoal 分支的 ground truth 是
`f"Frontier Image {i}\nReason: {answer}"`（`nav_dataset.py:453`），而 `answer`
在 SAGE 里只在 EQA 分支写过（`process_HM3D_data.py:1058`）。我们的 `answer=""`。
**别猜 —— 在 reward 计算前打印一条 GT 字符串和一条模型输出，看 scorer 认不认。**
认不认都如实回执；不认的话把 scorer 那段源码位置一并回传，**别自己改 SAGE**。

**回执写**：GT 字符串样本一条、模型输出一条、reward 数值、一步是否跑完、显存峰值。

## F · Infinigen 可控性（**后台、最低优先级、不占关键路径**）

只回答一个问题：**加显式约束后 `n_decoy_pairs` 相对默认配置动没动？**

1. 先补上默认配置的**分母**：对 inf42/inf43 重跑 `verify_infinigen_spec`，
   把 `n_touching_pairs` 也报出来（回执只给了分子）。
2. 用 `home.py` 的 DSL 写一条显式约束（`shared_length > 0` 且 `Traverse().count() == 0`），
   `abort_unsatisfied_large=True`，生成 1 个场景（~193 min），跑同一个验收。
3. **判据**：`n_decoy_pairs / n_touching_pairs` 相对默认配置显著上移才叫"可控"。

跑不完就跑不完，**不要为它推迟 A–E 的回执**。

## G · 顺手的两件小事

* DeepSeek 适配器加 token 计数（3 行，在 `deepseek_llm.__call__` 的 `urlopen` 返回后
  取 `body["usage"]` 落盘）。不加就永远只有估算。
* 卡 21 的扫描网格产物已在 B 步改名 `.card21-scangrid.bak`，**留着别删** ——
  它是 `check_navdataset` 的真实负样本，比我造的 fixture 更有说服力。

---

# PART 3 · 回执模板

```markdown
## 执行卡 22 · 回执

### A · 自测
- thor_render_poses --selftest = __/17
- check_navdataset --selftest  = __/8

### B · 单场景轨迹
- 目标物体 = ____ ｜ 轨迹 __ 点 ｜ 路径 __ m / 欧氏 __ m ｜ __ ms/帧
- points[0] 片段（要能看到 all_2d_labels 非空）：
- 换了几个 seed 才挑到可达的目标 = __

### C · SAGE 读取器验收（闸门）
- train 样本 __ ｜ val 样本 __
- 六条：吐出样本 __ / val 非空 __ / 答案图 __ / 终点 __ / 间距 __ / 朝向 __

### D · 性能
- D1 Controller 复用：场景 1..5 的启动秒数 = __, __, __, __, __
- D2 渲染参数表：配置 → ms/帧 → 标签在否
- D3 6 episode 后复查 C：train __ / val __（val 必须非空）

### E · GRPO 冒烟
- GT 字符串样本：
- 模型输出样本：
- scorer 认不认 = ____ ｜ reward = __ ｜ 一步跑完 = __ ｜ 显存峰值 = __

### F · Infinigen（后台，没跑完就写没跑完）
- inf42/inf43 的 n_touching_pairs = __ / __ ⇒ 默认 decoy 率 = __%
- 加约束后 = __

### 打包检查
- grep -r 'sk-' code/: __
```

---

# PART 4 · 红线（一条没变）

1. **key 不进任何文件**（仓库 / Markdown / `.env` / 截图 / 聊天）；用 `read -rsp` 输入；
   发日志前 `grep -R 'sk-'`，命中就**先撤销再说**。
2. **不放量生成**（`generate_multi_scenes` / `generate_variants` 一律不跑）。
3. **不放量训练** —— E 步的上限是硬的：`max_steps=1`、`batch ≤ 4`、`rollout.n ≤ 2`。
   **放量训 π 须 PI 明确拍板。**
4. **不动 `group_of` / 冻结先验表**（sha256 `48cd8df1…` 必须不变）。
5. **不改 SAGE、不改 Holodeck 的源码** —— 对不上就回传，别就地"修好"。
6. **任何进入模型上下文的文本一律英文**（G4，`a3_protocol.md`）。
7. **不提交、不推送。**

---

# 附 · 闭环状态

```
Holodeck 生成器  ✅  8 min/场景，CV 0.15，153 类
THOR 渲染器      ✅  Holodeck-native 起法（卡 21）
轨迹 / 标注      ⬅  本卡 A–C
性能             ⬅  本卡 D（启动占 69%）
SAGE 训练器      ✅  就绪待数据（4×A100-40G，Qwen3-VL-2B 权重齐）
────────────────────────────────────────────────
a3''（Agent 自扩展）  ⏸  挂起，等闭环合上再回头
Infinigen             ⏸  降本已结案（21× Holodeck）；只留 F 步后台对照
```
