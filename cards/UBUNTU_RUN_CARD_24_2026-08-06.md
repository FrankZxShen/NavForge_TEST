# Ubuntu 执行卡 · 第二十四张 · 2026-08-06

> **卡 23 把闭环跑完了一整圈：数据八条全过、一步 GRPO 跑完、cloudrendering 快 5×。**
> **但我从 rollout 数据里挖出两件回执没看出来的事，而且其中一条的判据是我写错的。**
>
> **这张卡是"科学有效性体检"，不是新功能。四项测量全部用手上的 4 栋健康房子就能做完。**
>
> 🚩 **PI 明确指示（2026-08-06）**：**先不放量。** 做完 A–E 的回执发出来就停手。
> 不跑 `generate_multi_scenes` / `generate_variants`，不生成新房子。
>
> 🚩 SAGE 训练环境在 conda `szxnzero`（卡 23 已验证：ray 2.53.0 / torch 2.8.0+cu126）。
> **只在 `szxnzero` 里装包，不动 base。**

```bash
conda activate szxnzero
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export SAGE_ROOT=<SAGE 仓库路径>
export THOR_COMMIT_ID=3213d486cd09bcbafce33561997355983bdf8d1a
export OBJAVERSE_ASSETS_DIR=/workdir/szx/navforge_work/objathor-assets/2023_09_23/assets
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

（上面两个 ⚠ 路径按卡 23 回执订正过了；房子实际在
`holodeck_5/scene_N/a_two-bedroom_apartment_with_a/*.json`，不是 `gen_N/gen_N.json`。）

---

# PART 0 · 卡 23 的账

## ① 工程部分全过，四件都实打实

| | 结果 |
|---|---|
| 修 1 | 目标 = `75 inch flat screen tv` ✅ 不是 Undefined 也不是哈希 |
| 修 2 | cloudrendering **156 vs xvfb 767.5 ms/帧 = 5×**；cloud 下开 seg 只贵 1.3×（xvfb 是 5×）⇒ **seg 白拿** |
| 修 3 | 判据没过就退回 seg，**没有临时放宽门槛** —— 这是对的 |
| 修 4 | 健康闸门 `PASS PASS FAIL PASS PASS`，`gen_3` 被准确挡住 |
| 闸门 | 数据八条 8/8，一步 GRPO 跑完，显存峰值 32.6 GB |

`verl_overlay` 我逐文件比对过：`nav_dataset.py` / `data_loader.py` / `main.py` /
`ray_trainer.py` / `core_algos.py` **与 SAGE 逐字节一致**，只有 `config.py` 多了
`save_step_freq` 和 `disable_save_limit` 两个字段。**没有偷改，红线守住了。**

**你们还抓到了我一个 bug**：`build_house_index` 的优先级把 `assetId`（32 位 hex，非空）
排在 `id` 前面，于是目标名变成 `20de33c317ce49a687b9fe8075d60e8a`。
**你们的修法（hash 正则过滤 + 语义字段优先）我采纳了，已进主干并加了回归自测。**

## ② 头号发现：模型没有判别力，「选对率 0.41」是恒答基线

我把 108 条 rollout 的 GT 和输出都统计了一遍：

```
GT 的取值   ：Frontier 0:42  1:14  2:2 ｜ Memory 0:16  1:20  2:10  3:4   （7 种）
模型的输出  ：Frontier 0:96  Memory 0:12                                （2 种）
```

**108 次里 96 次说 `Frontier Image 0`，索引从来没说过 1/2/3。**

| | 模型 acc | 恒答 `Frontier Image 0` 的基线 | 差 |
|---|---|---|---|
| train 那次 | 0.407 | 0.389 | **+0.019（2 条）** |
| official 那次 | 0.417 | 0.426 | **−0.009（比基线还差 1 条）** |

**base Qwen3-VL-2B 在这个任务上的判别力 ≈ 0。** 0.41 完全由「答案恰好是 0 号」的基率解释。

## ③ 第二个发现：一半的 GRPO 组无梯度 —— **判据是我写错的**

卡 23 我用**全体样本的标准差**判「有没有 advantage」，得 `std 0.803 ⇒ OK`。**错了。**
GRPO 的 advantage 是**同一个 prompt 的 n 条 rollout 之间**算的，组间差异一点用没有。

把那 8 条 train rollout 按 `n=2` 连续配对：

```
组0  rewards=[+1.00, -0.80]  组内极差 1.800  OK
组1  rewards=[+1.00, +1.00]  组内极差 0.000  ← ADVANTAGE=0，无梯度
组2  rewards=[-0.35, -0.35]  组内极差 0.000  ← ADVANTAGE=0，无梯度
组3  rewards=[+1.00, -0.80]  组内极差 1.800  OK
```

**4 组里 2 组白跑。** 而且活着那 2 组的方差来自模型在 `Frontier` / `Memory` 之间摇摆
—— **是类别的方差，不是索引的方差**。也就是说：
**现在 GRPO 唯一能学的是「该探索还是该回答」，而「该往哪个方向探索」
（我们真正要训的 frontier 选择）连梯度都没有。**

**这不是坏消息。** base policy 退化是 RL 的正常起点。但 GRPO 有个硬性质：
**组内全同 ⇒ 梯度恒零**，训多少步都不动。打破它只有三条标准路子：
提 `rollout.n`（2 是下限）、提温度、或先 SFT 暖启。**本卡 D 就是去测该走哪条。**

---

# PART 1 · 随附的四个工具（全部自测通过）

## `probe_nav_reward.py`（重写，18/18）—— 判据换成组内

```
[PASS] ★ 复刻卡 23：4 组里 2 组无梯度（有效组比例 0.5）        got=0.5
[PASS] ★ 而全体标准差看着很健康（这就是卡 23 判错的原因）        got=0.8034
[PASS] ★ 退化模型（只输出 1 种）⇒ lift ≤ 0             got=(0.5, 0.5, 0.0)
[PASS] ★ 有效组够多但判别力为 0 时，判级里必须点出来          got=恒答基线，模型还没在看图
```

新判级（**头号是有效组比例**）：

```
有效组比例 ≥ 0.6  ⇒ OK     多数组有 advantage，可以谈放量
           0.3~0.6 ⇒ WEAK   近半组无梯度 ⇒ 先提 rollout.n / 调温
           < 0.3   ⇒ BLOCK  别放量，先 SFT 暖启或加大采样多样性
```

并且**一律同时报 `恒答基线` 和 `lift_over_constant`**，不许只报 accuracy。
拿卡 23 的真数据重判，结果是 **WEAK**（有效组 0.500，lift **−0.250**）。

## `nav_label_noise.py`（新增，10/10）—— 量任务自带的标签噪声

`nav_dataset.py:310-316` 抽干扰项是**从整条轨迹随机抽 3 张**，
所以**可以抽到比 Y 更靠后的点** —— 而轨迹朝目标走，**更靠后 = 离目标更近**。
那张图被标成「错」，正确答案却是更远的 `point_Y.png`；
`classify()` 还会把它标成 **Memory Image**（前三分支都不匹配，落到兜底）。

**这不是 bug，是 SAGE 的设计。** 但它决定了选对率的天花板 ——
**`lift_over_constant` 的及格线得按它定，别拿 1.0 当目标。**

闭式算（超几何补，不跑模型不读图）：10 点轨迹下自测得 `mean_p_late ≈ 0.68`。

## `thor_render_poses.py`（改，34/34）

* **修 A**：采纳你们的 `^[0-9a-f]{32}$` 过滤 + 语义字段优先，加了回归自测。
* **修 B**：`is_room()` / `goal_kind()` —— 房间占位节点认出来。
  `--goal-kind {object,room,any}`（默认 `object`），`goal_kind` 写进 seed JSON。
  房间节点**不再进投影标签**（卡 23 一致率被它拖垮的那批就是它）。
  ⚠ `is_room` 只认「整名相等」和「以房间词结尾」，**不认前缀** ——
  `office chair` / `living room lamp` 是家具不是房间，自测里钉住了。

## `check_navdataset.py`（改，13/13）

新增第九条闸门：**每个 seed 都得标 `goal_kind`**。
自测新增 `nokind` fixture —— NavDataset 照样吐 30 条，我们判出 5 个 seed 没标。

---

# PART 2 · 任务

## A · 装工具、跑四个自测

```bash
conda activate szxnzero
cd "$NAVFORGE_REPO/code"
python -m tools.stage_a.thor_render_poses --selftest                          # 34/34
python -m tools.stage_a.check_navdataset  --selftest --sage-root "$SAGE_ROOT"  # 13/13
python -m tools.stage_a.probe_nav_reward  --selftest --sage-root "$SAGE_ROOT"  # 18/18
python -m tools.stage_a.nav_label_noise   --selftest --sage-root "$SAGE_ROOT"  # 10/10
```

顺手拿卡 23 的旧 rollout 用新判据重判一遍（应当从 OK 变成 **WEAK**）：

```bash
python -m tools.stage_a.probe_nav_reward --sage-root "$SAGE_ROOT" --group-size 2 \
  --responses "$NAVFORGE_WORK/c23_rollouts_train.jsonl"
```

## B · 重渲：`goal_kind` + 每栋房子一个 eps 目录

卡 23 的数据先隔离（**留着**，是真实负样本）：

```bash
mv "$NAVFORGE_WORK/CG-DATA-Holodeck" "$NAVFORGE_WORK/CG-DATA-Holodeck.card23.bak"
```

**⚠ 卡 23 的 train/val 是同一栋房子。** 9 个 seed 全来自 `holo_1`，
重组成 `eps_holo_1/1b/1d` 只是让 md5 分得开 —— **val 没有独立性**。
本卡改成：**4 栋健康房子（scene_1/2/4/5），一栋一个 eps 目录，每栋 4 个 seed**。

```bash
# 每栋房子：--scene-id 用房子名，--seed 0..3 拿不同目标物体
python -m tools.stage_a.thor_render_poses --render \
  --platform cloudrendering --gpu-device 0 --label-mode seg \
  --goal-kind object --step-m 1.0 \
  --house <scene_N 的 json> --scene-id holo_N --seed <0..3> \
  --out-root "$NAVFORGE_WORK/CG-DATA-Holodeck"
```

**同时测一件卡 23 没测的事：一个 Controller 连续换多栋房子。**
卡 23 只验了「一栋房子多个 seed」。cloudrendering 之后
**起动 108 s 占每场景成本的 85%**（渲图只剩 30 帧 × 0.21 s ≈ 6 s），
所以「换房子能不能复用 Controller」是下一个最大的杠杆。
起不来就退回每栋新起 Controller，**如实写**。

然后过闸门：

```bash
python -m tools.stage_a.check_navdataset \
  --data-root "$NAVFORGE_WORK/CG-DATA-Holodeck" --sage-root "$SAGE_ROOT" \
  --out "$NAVFORGE_WORK/c24_audit.json" 2>&1 | tee "$NAVFORGE_WORK/c24_audit.txt"
```

**九条全 PASS 才准进 D。**

⚠ **只有 4 栋房子，md5 分组很可能把 val 分空或只分到 1 栋。**
**这是预期的，不要为了让它好看去改 eps 目录名** —— 那是在 p-hack 划分。
如实报「train 是哪几栋、val 是哪几栋」，**这正是将来需要放量的理由**。
本卡的四项测量都不依赖干净的 val。

## C · 标签噪声体检

```bash
python -m tools.stage_a.nav_label_noise --sage-root "$SAGE_ROOT" \
  --data-root "$NAVFORGE_WORK/CG-DATA-Holodeck" \
  --out "$NAVFORGE_WORK/c24_label_noise.json" 2>&1 | tee "$NAVFORGE_WORK/c24_noise.txt"
```

**回执写**：`mean_p_late` 和 `mean_p_late_center` 两个数。
顺便报一下 `--step-m 1.5` 时轨迹会短多少（点数少 ⇒ 噪声低，但样本也少）——
**只算不渲**，`--health-only` 那个房子的可达点数已经够估。

## D · 头号任务：在真实 `rollout.n` 下重测有效组比例

卡 23 是 `rollout.n=2`（GRPO 的下限）。本卡按矩阵扫，**每格仍是 `max_steps=1` 冒烟**：

| 配置 | `rollout.n` | `temperature` |
|---|---|---|
| D1 | 8 | 1.0 |
| D2 | 16 | 1.0 |
| D3 | 8 | 0.7 |

**rollout 落盘时必须带 `group_id`**（同一个 prompt 的 n 条共用一个 id）。
没有 group_id 工具会退到「按连续 N 条配对」并**明确警告那是假设**——能避就避。

```bash
python -m tools.stage_a.probe_nav_reward --sage-root "$SAGE_ROOT" \
  --responses "$NAVFORGE_WORK/c24_rollouts_D1.jsonl" \
  --out "$NAVFORGE_WORK/c24_reward_D1.json"
```

**回执写一张表**：配置 → 有效组比例 / lift / format 通过率 / 判级。

**这张表就是放量的前置判据**：

* 某一格 **有效组比例 ≥ 0.6** ⇒ 用那组超参，可以向 PI 提放量
* 三格全 **< 0.3** ⇒ **别放量**，改走 SFT 暖启（下一张卡再设计）

## E · verl 分叉定案

卡 23 那三个环境缺口都是真的：`config.py` 缺 NavDataset 字段、SAGE 的
`ray_trainer.py:694` 引用了它自己 config 里没有的 `save_step_freq`、
omegaconf 不剥 `--`。你们用 scratch overlay 绕过去、没动源码，**做法对**。

**但 scratch 目录会漂。** 请把它固化成仓库里的东西：

```
$NAVFORGE_REPO/verl_patch/
    README.md          ← 三个缺口各是什么、为什么要补
    config_fields.diff ← 只含那 2 个字段的最小 diff
    setup_overlay.sh   ← 幂等：重复跑结果一样；打印它改了哪些文件
```

**要求**：`setup_overlay.sh` **不得原地修改** `$SAGE_ROOT` 或已装 verl，
只在一个独立目录里组装（跟你们现在的做法一样，只是位置固定 + 可复现）。

---

# PART 3 · 做完 A–E 就停

```
❌ 不放量生成 Holodeck 场景 —— PI 会单独发话
❌ 不跑 generate_multi_scenes / generate_variants
❌ 不真的开训（每格仍是 max_steps=1）
❌ 不为了让 val 好看去改 eps 目录名
```

---

# PART 4 · 回执模板

```markdown
## 执行卡 24 · 回执

### A · 自测
- thor_render_poses __/34 ｜ check_navdataset __/13 ｜ probe_nav_reward __/18 ｜ nav_label_noise __/10
- 卡 23 旧 rollout 用新判据重判 = 有效组比例 __ ｜ lift __ ｜ 判级 __

### B · 重渲
- 4 栋房子 × 4 seed，目标名与 goal_kind：
  | eps | seed | 目标 | goal_kind |
- **Controller 能否换房子复用** = ____（能：第 2..4 栋起动 __ s；不能：报错原文）
- 数据闸门 __/9 ｜ train __ ｜ val __
- **train 是哪几栋 / val 是哪几栋** = ____（分空了就写分空了）

### C · 标签噪声
- mean_p_late = __ ｜ mean_p_late_center = __
- step-m 1.5 的估计点数 = __

### D · 有效组比例矩阵（★ 放量前置判据）
| 配置 | n | T | 有效组比例 | lift | format | 判级 |
|---|---|---|---|---|---|---|
| D1 | 8 | 1.0 | __ | __ | __ | __ |
| D2 | 16 | 1.0 | __ | __ | __ | __ |
| D3 | 8 | 0.7 | __ | __ | __ | __ |
- rollout 是否带了真 group_id = __
- 模型输出的取值种数 = __（卡 23 是 2 种，GT 有 7 种）

### E · verl_patch
- setup_overlay.sh 幂等 = __ ｜ 改了哪些文件 = __

### 打包检查
- grep -r 'sk-' code/: __
```

---

# PART 5 · 红线

1. **key 不进任何文件**；用 `read -rsp`；发日志前 `grep -R 'sk-'`，命中先撤销。
2. **不放量生成** —— PI 已明确：**先不放量**。
3. **不放量训练** —— 每格 `max_steps=1` 是硬上限。
4. **不动 `group_of` / 冻结先验表**（sha256 `48cd8df1…` 必须不变）。
5. **不改 SAGE、不改 Holodeck 的源码** —— overlay 只在独立目录组装。
6. **任何进入模型上下文的文本一律英文**（G4，`a3_protocol.md`）。
7. **只在 `szxnzero` 里装包，不动 base。**
8. **不提交、不推送。**

---

# 附 · 闭环状态

```
Holodeck 生成器  ✅  8 min/场景
THOR 渲染器      ✅  Holodeck-native + cloudrendering（快 5×）
轨迹 / 标注      ✅  真轨迹 + 真名 + seg 标签 ⬅ 本卡加 goal_kind
一步 GRPO        ✅  跑完，format 100%，显存 32.6 GB
────────────────────────────────────────────────
科学有效性       ⬅  本卡 C（标签噪声）+ D（有效组比例）
val 独立性       ⚠  只有 4 栋房子 ⇒ 放量的理由
放量生成         ⏸  **等 PI 发话**
a3'' / Infinigen ⏸  挂起
```
