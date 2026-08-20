# Ubuntu 执行卡 · 第二十三张 · 2026-08-05

> **卡 22 把闸门推开了：C 步 6/6 全过，SAGE 自己的读取器认我们的数据。**
> **本卡只修那三处工程缺陷 + 跑通冒烟，`1–5` 做完就停。**
>
> 🚩 **PI 明确指示（2026-08-05）**：**本卡只做 1–5。放量生成另等 PI 单独发话。**
> 做完 1–5 的回执发出来就停手，**不要顺手多渲几个场景**，也不要跑
> `generate_multi_scenes` / `generate_variants`。
>
> 🚩 **PI 提醒**：**SAGE 训练环境已经装在 conda 环境 `szxnzero` 里。**
> 卡 22 那个 `pip install ray` 权限问题不用再折腾了 —— `conda activate szxnzero` 即可。
> **不要再往 base 环境里装东西。**

```bash
conda activate szxnzero                    # ← SAGE 训练环境已就位
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export SAGE_ROOT=<SAGE 仓库路径>
export HOLODECK_ROOT=<Holodeck 仓库路径>
export THOR_COMMIT_ID=<Holodeck constants.py 里那个>
export OBJAVERSE_ASSETS_DIR=<Holodeck 用的 objaverse 目录>
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

---

# PART 0 · 卡 22 的账

## ① 闸门开了 —— 这是本项目第一次拿到"可训练"的数据

```
5 场景 → train 38 ｜ val 56 ｜ 六条全 PASS
[PASS] ★ 正确答案 = 在途正前视角 point_Y.png              got=0
[PASS] ★ 轨迹终点在目标物体旁（target_idx 是真目标）         got=0
[PASS] ★ 相邻点确实相邻（不是跨房间瞬移）                   got=0
[PASS] ★ 正前朝向指向下一点（监督信号 = 专家朝向）            got=0
```

`val 56 > train 38` 是 md5 分组在 5 个 episode 上的抖动（3 个进了 val），
场景一多自然平衡，**不用管**。

## ② E 步那个"未实测"，我在 mac 上跑完了 —— **不需要 ray**

`nav_v1.py` 是**纯正则 + difflib，零依赖**，两秒钟能回答。实测五组：

| 模型输出 | 我们的 GT（`answer=""`） | overall | |
|---|---|---|---|
| `Frontier Image 2\nReason: the sofa is visible` | `Frontier Image 2\nReason: ` | **+1.00** | ✅ 认 |
| `Frontier Image 3\nReason: x` | 同上 | −0.35 | 选错索引，罚 |
| `Memory Image 0\nAnswer: a mug` | 同上 | −0.80 | 该选 Frontier 却选 Memory |
| `Memory Image 1\nAnswer: a red mug` | `Memory Image 1\nAnswer: ` | **+1.00** | ✅ 认 |
| `I think image 2 is best` | `Frontier Image 2\nReason: ` | **−9.00** | 格式不合 |

**结论：`answer=""` 不挡 scorer。** `format_reward` 只作用于模型输出，
从不作用于 GT（`nav_v1.py:44` 只把 response 传进去）。代价仅 Memory 样本拿不到
那个 ≤ +1.0 的相似度加成（`nav_v1.py:78-84` 要求两边都非空），
**对 frontier 选择零影响**。

**⚠ 但最后一行才是真风险**：格式不合 = **−10.0**。GRPO 靠**组内 advantage** 学习，
**若 base Qwen3-VL-2B 多数 rollout 都是 −10，组内没有方差，梯度就是 0，什么都学不到。**
⇒ **冒烟的头号指标是 `format` 通过率，不是 loss。** 本卡随附工具专门测它。

## ③ 三处缺陷 —— 修 1 和修 3 都是我的锅

| # | 缺陷 | 根因 |
|---|---|---|
| 修 1 | `objectgoal = "Undefined"` ⇒ 问题变成 `Where can I find Undefined?` | Holodeck 是运行时编译的 Objaverse 资产，不在 THOR objectType 枚举里；**真名在 `objectId`**。我在同一个文件里用了两套约定：`scene_graph_text` 读 objectId（对），`pick_goal_object` 读 objectType（错） |
| 修 2 | 关了分割仍 1071 ms/帧 | `xvfb-run` 是虚拟 X server，走 llvmpipe **软件 GL**，4×A100 一张没用上。THOR 常规 10–33 ms/帧，**差 30–100 倍，分割解释不了** |
| 修 3 | 标签在"慢 5×"和"没有"之间二选一 | 只想到 `instance_detections2D` 一条路 |
| 修 4 | `scene_3` 只有 1 个可达点，渲到一半才炸（1/6 报废） | 渲图前没有健康闸门 |

## ④ F 步：分母补上了，**我上一轮说"几乎恒真"过头了**

```
inf42: 2/5 = 40%      inf43: 2/6 = 33.3%
```

33–40% 不是 100%。补上分母之后这变成一条**有用的基线** ——
可控性判据现在是可证伪的"加约束后显著高于 33–40%"。Infinigen 仍在后台，不占关键路径。

---

# PART 1 · 本卡随附的东西

## `thor_render_poses.py`（改，26/26 自测 PASS）

```
[PASS] ★ 目标名不再是 Undefined（卡 22 的 bug）           got=microwave oven
[PASS] ★ 目标名从 objectId 取且去掉实例编号                got=microwave oven
[PASS] ★ 小写结构件被挡住（wall / Ceiling_hallway / door）  got=all blocked
[PASS] ★ 正前方的物体投影到画面中心                        got=0.5
[PASS] ★ 右前 45° 的物体投影到画面右边缘（fov=90）           got=1.0
[PASS] ★ 只有 1 个可达点 ⇒ 不健康（卡 22 的 scene_3）       got=可达点 1 < 60
[PASS] ★ 回归：旧扫描网格的最大间距 > 3×步长（卡 21 的 bug）   got=10.05
```

* **修 1**：统一到 `display_name()` —— **house JSON 语义描述 > objectId 前缀 > objectType**；
  结构件黑名单改成**小写子串匹配**（原来挡不住 `wall` / `door` / `Ceiling_hallway`）；
  **不再依赖 `pickupable` / `receptacle`**（运行时资产上这两个标志不可靠）；
  全是结构件时**抛异常**，不返回 Undefined。
* **修 2**：`--platform cloudrendering [--gpu-device N]` ⇒ headless GPU，**不用 xvfb**。
* **修 3**：`--label-mode project` 把 3D 位置自己投影到相机平面算 (cx, cy)，零渲染开销；
  `--compare-labels` 同时开 seg 拿真值算 **IoU / 召回 / 精确**。
  ⚠ 投影法**没有遮挡判断**（墙后的物体也会算进来）—— 所以一致率必须实测，不许拍脑袋。
* **修 4**：`--health-only` / 渲图前自动查（`--min-reachable 60`、`--min-main-frac 0.80`）。

## `check_navdataset.py`（改，11/11 自测 PASS）

新增两条判据，都是"**NavDataset 照样放行**"的静默失败：

```
undefined → 样本 30 ｜ 目标异常 30     ← objectgoal="Undefined" 它一条不少地吐出来
nolabel   → 样本 30 ｜ 标签异常 5      ← all_2d_labels 全空它也照收
[PASS] ★ objectgoal='Undefined' 被判出（卡 22 的 bug 会被拦住）  got=(30, 30)
[PASS] ★ 标签全空被判出（关了 seg 又没开投影法）                  got=(30, 5)
```

## `probe_nav_reward.py`（新增，10/10 自测 PASS）

按文件路径加载 `nav_v1.py`，**不用 ray、不用 GPU、不用起训练器**。两个模式：

* `--cases`：跑 PART 0 ② 那五组，证明 scorer 接受我们的 GT
* `--responses <jsonl>`：算 **format 通过率**，并按内置判据判级

```
format 通过率 ≥ 0.5   ⇒ OK     可以谈训练
        0.1 ~ 0.5     ⇒ WEAK   先加 few-shot 或格式约束解码
        < 0.1         ⇒ BLOCK  别训——全是 −10，组内无方差，梯度为 0
```

自测里还钉了一条：**全 −10 时 overall 标准差 = 0**，那就是梯度消失本身。

---

# PART 2 · 任务（只做 1–5）

## 1 · 修 `objectgoal`，重渲验收

```bash
conda activate szxnzero
cd "$NAVFORGE_REPO/code"
python -m tools.stage_a.thor_render_poses --selftest      # 期望 26/26
python -m tools.stage_a.check_navdataset  --selftest --sage-root "$SAGE_ROOT"   # 11/11
python -m tools.stage_a.probe_nav_reward  --selftest --sage-root "$SAGE_ROOT"   # 10/10
```

卡 22 的产物先隔离（**留着别删**，它是真实负样本）：

```bash
mv "$NAVFORGE_WORK/CG-DATA-Holodeck" "$NAVFORGE_WORK/CG-DATA-Holodeck.card22-undefined.bak"
```

重渲 1 个场景，**先看目标名**：

```bash
python -m tools.stage_a.thor_render_poses --render \
  --house "$NAVFORGE_WORK/holodeck_5/gen_1/gen_1.json" \
  --scene-id holo_1 --seed 0 --step-m 1.0 --label-mode project \
  --out-root "$NAVFORGE_WORK/CG-DATA-Holodeck" 2>&1 | tee "$NAVFORGE_WORK/c23_render.txt"
```

**回执写**：`目标 = **____**` 那一行。**还是 `Undefined` 就停下回传，别继续往下做。**

## 2 · `platform=cloudrendering` 实测（**本卡最大的性能杠杆**）

**注意：用 cloudrendering 就不要再套 `xvfb-run`**（那正是要绕开的东西）。

```bash
python -m tools.stage_a.thor_render_poses --render --platform cloudrendering --gpu-device 0 \
  --house "$NAVFORGE_WORK/holodeck_5/gen_1/gen_1.json" \
  --scene-id holo_1 --seed 0 --step-m 1.0 --label-mode project \
  --out-root "$NAVFORGE_WORK/CG-DATA-Holodeck" 2>&1 | tee "$NAVFORGE_WORK/c23_cloud.txt"
```

起不来就如实回传报错（可能要 `pip install ai2thor[cloudrendering]` 或装 Vulkan 驱动，
**在 `szxnzero` 里装，别动 base**）。起得来就补齐这张表：

| 后端 | 图幅 | seg | ms/帧 | 起动 s |
|---|---|---|---|---|
| xvfb（卡 22 基线） | 256 | True | 5286 | 143 |
| xvfb（卡 22 基线） | 256 | False | 1071 | — |
| **cloudrendering** | 256 | False | ? | ? |
| **cloudrendering** | 224 | False | ? | ? |
| xvfb（补卡 22 缺格） | 224 | False | ? | — |

**回执写这张表。** 这一条如果成立，比关分割值钱得多。

## 3 · 投影法标注 vs seg 真值的一致率

```bash
python -m tools.stage_a.thor_render_poses --render --compare-labels \
  --house "$NAVFORGE_WORK/holodeck_5/gen_1/gen_1.json" \
  --scene-id holo_cmp --seed 0 --step-m 1.0 --label-mode project \
  --out-root "$NAVFORGE_WORK/CG-DATA-labelcmp" 2>&1 | tee "$NAVFORGE_WORK/c23_labelcmp.txt"
```

**判据（写死，别临时放宽）**：

* **召回 ≥ 0.70 且精确 ≥ 0.50** ⇒ 采用投影法（`--label-mode project`），省下那 5×
* **达不到** ⇒ 退回 `--label-mode seg`，把慢 5× 认了，**并在回执里明说退回了**

**回执写**：IoU / 召回 / 精确三个数 + `只在投影里` / `只在 seg 里` 各一串例子。
（"只在投影里"多半就是**墙后的物体** —— 那正是投影法的已知盲点，看看有多严重。）

## 4 · 房子健康闸门 + 渲 6 个 episode

```bash
for g in 1 2 3 4 5; do
  python -m tools.stage_a.thor_render_poses --health-only \
    --house "$NAVFORGE_WORK/holodeck_5/gen_$g/gen_$g.json" \
    --platform cloudrendering --gpu-device 0
  echo "gen_$g 退出码 $?"
done
```

**`gen_3` 应当被判 FAIL**（卡 22 它只有 1 个可达点）。过闸门的才渲，
渲够 **6 个 seed**（可以同一个房子换 `--seed` 拿不同目标物体，起动只付一次）。

然后复查数据闸门：

```bash
python -m tools.stage_a.check_navdataset \
  --data-root "$NAVFORGE_WORK/CG-DATA-Holodeck" --sage-root "$SAGE_ROOT" \
  --out "$NAVFORGE_WORK/c23_navdataset_audit.json" 2>&1 | tee "$NAVFORGE_WORK/c23_audit.txt"
```

**八条全 PASS 才准进 5。** 任何一条 FAIL：停下、回传、别自己改判据。

## 5 · GRPO 冒烟（**冒烟 ≠ 训练**）

**硬上限，不许超**：`max_steps=1`、`train_batch_size ≤ 4`、`rollout.n ≤ 2`、
不存 checkpoint、不开 wandb。

先在 `szxnzero` 里确认环境（**不用再装 ray**）：

```bash
conda activate szxnzero
python -c "import ray, torch, verl; print(ray.__version__, torch.__version__)"
```

`data.train_files` 指向 `$NAVFORGE_WORK/CG-DATA-Holodeck`
（**目录名必须含 `CG-DATA`**，否则 `data_loader.py:64` 会分流到 `RLHFDataset`）。

**头号任务：把 rollout 的响应和 GT 落成 JSONL，然后测 format 通过率。**

```bash
# 训练脚本里把每条 rollout 存成 {"response":..., "ground_truth":...}
python -m tools.stage_a.probe_nav_reward --sage-root "$SAGE_ROOT" \
  --responses "$NAVFORGE_WORK/c23_rollouts.jsonl" \
  --out "$NAVFORGE_WORK/c23_format_rate.json"
```

**回执写**：format 通过率、选对率、−10 的条数、overall 标准差、判级
（OK / WEAK / BLOCK）、一步是否跑完、显存峰值。

**判级是 BLOCK 或 WEAK 也照实写 —— 那是本卡最有价值的发现，不是失败。**

---

# PART 3 · 做完 1–5 就停

```
❌ 不要放量生成 Holodeck 场景 —— PI 会单独发话
❌ 不要跑 generate_multi_scenes / generate_variants
❌ 不要顺手多渲几个场景"凑数据"
❌ 不要真的开训（max_steps=1 是硬上限）
```

回执发出来即可。**下一张卡由 PI 决定是不是放量。**

---

# PART 4 · 回执模板

```markdown
## 执行卡 23 · 回执

### 0 · 环境
- conda env = szxnzero ｜ ray __ ｜ torch __

### 1 · objectgoal
- 三个自测 = __/26, __/11, __/10
- **目标 = ____**（还是 Undefined 就停下）

### 2 · 后端性能表
| 后端 | 图幅 | seg | ms/帧 | 起动 s |
|---|---|---|---|---|
| cloudrendering | 256 | False | __ | __ |
| cloudrendering | 224 | False | __ | __ |
| xvfb | 224 | False | __ | — |
- cloudrendering 起不来的话，报错原文：

### 3 · 标签一致率
- IoU __ ｜ 召回 __ ｜ 精确 __
- 只在投影里：____（是不是墙后的物体？）
- 只在 seg 里：____
- **结论：采用 project / 退回 seg** = ____

### 4 · 健康闸门 + 6 episode
- gen_1..gen_5 闸门结果 = __, __, __, __, __（gen_3 应当 FAIL）
- 数据闸门八条 = __/8 ｜ train __ ｜ val __

### 5 · GRPO 冒烟
- **format 通过率 = __** ｜ 选对率 __ ｜ −10 条数 __ ｜ overall 标准差 __
- **判级 = OK / WEAK / BLOCK**
- 一步跑完 = __ ｜ 显存峰值 = __

### 打包检查
- grep -r 'sk-' code/: __
```

---

# PART 5 · 红线

1. **key 不进任何文件**；用 `read -rsp` 输入；发日志前 `grep -R 'sk-'`，命中就先撤销。
2. **不放量生成** —— 本卡 PI 已明确：**放量另等单独发话**。
3. **不放量训练** —— `max_steps=1`、`batch ≤ 4`、`rollout.n ≤ 2` 是硬上限。
4. **不动 `group_of` / 冻结先验表**（sha256 `48cd8df1…` 必须不变）。
5. **不改 SAGE、不改 Holodeck 的源码** —— 对不上就回传，别就地"修好"。
6. **任何进入模型上下文的文本一律英文**（G4，`a3_protocol.md`）。
7. **只在 `szxnzero` 里装包，不动 base 环境。**
8. **不提交、不推送。**

---

# 附 · 闭环状态

```
Holodeck 生成器  ✅  8 min/场景
THOR 渲染器      ✅  Holodeck-native 起法（卡 21）
轨迹 / 标注      ✅  真轨迹（卡 22 闸门 6/6）⬅ 本卡修目标名与标签来源
性能             ⬅  本卡 2（xvfb 软件渲染 vs cloudrendering）
reward 侧        ✅  scorer 已证接受空 answer；⬅ 本卡 5 测 format 通过率
放量生成         ⏸  **等 PI 发话**
────────────────────────────────────────────────
a3''（Agent 自扩展）  ⏸  挂起
Infinigen             ⏸  基线 33–40%，后台跑对照
```
