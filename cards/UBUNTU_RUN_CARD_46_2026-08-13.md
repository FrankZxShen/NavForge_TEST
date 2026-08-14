# Ubuntu 执行卡 · 第四十六张 · 2026-08-13

> **一句话：卡 37 那四轮训练是在坏数据上跑的，全部作废。这一卡用 mac 新造的 77 栋
> Holodeck 房子重来一遍，但开训前必须先把三个数据缺陷堵死。**
>
> 编号说明：45 号给了 mac 侧的农场补档回执（`navforge_card45_farm_receipt.tar.gz`），
> 不是执行卡。Ubuntu 侧从 37 直接接到 46。

## 你掉线的这三天，mac 做完了什么

```
卡 39   RoboTHOR A1/A2 采数流水线跑通
卡 40   配对干预：干预效应 0.54 < 观察 0.71  ⇒ 观察式分析大部分是混杂
卡 41   ★ ProcTHOR-10k 在 mac 上通了 —— 你那边的 verdict D 是错的
卡 42   修 path_ratio（口径反了）+ 放量
卡 43   ★ Holodeck 在 mac 上跑通，造 22 栋，跑 57 条 episode，VLM 归因出 3 类失败
卡 44   ★ 归因证据从坐标改成图像 —— 三类里第一次长出语义（"走错功能区"）
农场    按 6 条 recipe 跑批，再造 55 栋
```

**所以你现在有 77 栋带语义房型的房子，每栋都带着"它是为哪条失败原因造的"这个标签。**
这是和现成 ProcTHOR 的唯一区别，也是这一卡存在的理由。

---

# PART 0 · 卡 37 记账（**不用做任何事**，只是让账对上）

## 先说真实通过的

```
训练确实跑完了      steps_completed 20 · COMPLETED · rollout_n 4 · n_gpus 2
                    910 train / 442 val 样本 · checkpoint 存到 global_step_20
格式学会了          format = 1.0（每一步）
房子切分是干净的    74 栋 → 60 train / 14 val · n_shared 0 · disjoint 1
机制闸门过了        c37_gate_thor / c37_gate_grid 都是 2/2 pass_rate 1.0
乙臂（栅格）出数    480 个决策 · regret_positive 390 · contradictions []
```

**这些不用重做。** 流水线是通的，`agent_gate_cite` → `derive_facts` → `pack_receipt` 那套纪律也是对的。

## 作废的是"训练学到了什么"这个结论

三个缺陷叠在一起，**任何一个单独出现都足以让结论不成立**：

### 缺陷① 答案位置恒定 —— 模型不用看图也能答对

`NavDataset` 先 `random.shuffle(candidates)`，**随后按 Frontier/Memory 分组并各自
`enumerate` 重新从 0 编号**。答案若是该组唯一成员，`choice_index` **恒为 0**，
前面的 shuffle 被完全抹掉。

回执实据：`ground_truth` 只有两种取值，两个 `lift_given_category` 都是 **0.0**。
⇒ **"选哪个 frontier"这件事等于没在训。**

### 缺陷② 目标近乎恒定 —— 模型不用读问题

`c37_split_facts.json`：

```
top_goal_share  0.8589        AlarmClock 974 / 1134
goal_balance_ok 0
contradictions  ["目标严重偏斜：AlarmClock 占 86%（上限 35%）"]
```

**闸门当时就报了，训练照跑了。** 这一卡起，闸门不过不许开训。

### 缺陷③ ★ 训后探针显示 GRPO 几乎没有梯度

`c37_probe_after.json`（442 条 val rollout，248 个组）：

```
effective_group_rate   0.0403      ← 只有 4% 的组有非零优势
n_dead_solved  141   n_dead_stuck  97      ← 238/248 组内奖励全同 ⇒ 优势恒 0
mean_group_spread      0.0617
median_group_size      1
```

**GRPO 的优势是组内算的。组内奖励全同 ⇒ 优势全 0 ⇒ 那一组不产生任何梯度。**
`rollout_n=4` 配对了，但样本太容易或太难，组内没有区分度。

> ⚠ 这是**训后探针**上的数，不等于训练时组的分布。但 4% 这个量级太低了，
> **这一卡必须把它当一等诊断量报上来**，见 PART 5。

## 最终那三个数（作废，但记着，用来对比）

```
step_20_final   overall 0.371   format 1.000   accuracy 0.301
probe_after     n 442   format_rate 1.0   overall_mean 0.6029
```

---

# PART 1 · 落地（30 分钟）

## 1.1 环境变量

```bash
export NAVFORGE=/path/to/navforge          # 仓库
export WORK=/path/to/navforge_work
export CORPUS=$WORK/corpus
export SAGE_ROOT=$NAVFORGE/SAGE
mkdir -p $WORK
```

## 1.2 冒烟：不装任何依赖就该有 ≥30 PASS

```bash
cd $NAVFORGE/code
for f in tools/stage_a/*.py; do
  grep -q -- "--selftest" $f || continue
  m=$(basename $f .py); [ "$m" = "__init__" ] && continue
  printf "%-26s " $m; python3 -m tools.stage_a.$m --selftest 2>&1 | tail -1 | cut -c1-56
done
```

**2026-08-13 在 mac 裸 python3 上实测 31/44。低于 30 说明仓库不完整，停下来报告。**
失败的 13 个是依赖门槛（scipy / ai2thor / prior），装完环境应当变绿。

## 1.3 场景包

```bash
tar xzf navforge_upload_2026-08-13.tar.gz -C $WORK
sha256sum navforge_upload_2026-08-13.tar.gz
#   期望 271cafb9cd8a7784924daeb73c807a4d6235578ffe37773c1a5f3c606fd17555
cd $WORK/navforge_upload && python -m tools.scene_pack check --pack .
#   期望 PASS · 77 scenes · 1073 assets · 0 missing · 0 tampered
```

**不过就停，不要自己补资产。**

## 1.4 环境（两个，别混）

**装法、版本、四个外部依赖的全部细节看 `SETUP_EXTERNAL.md`，本卡不重复。**

```bash
# 渲染环境
conda create -n thor-render python=3.10 -y && conda activate thor-render
pip install -r $NAVFORGE/requirements-thor-env.txt
pip uninstall -y ai2thor
pip install --extra-index-url https://ai2thor-pypi.allenai.org \
    ai2thor==0+8524eadda94df0ab2dbb2ef5a577e4d37c712897

# 训练环境
conda create -n szxnzero python=3.9 -y && conda activate szxnzero
pip install -r $NAVFORGE/SAGE/Evolution/requirements.txt     # ★ 是 Evolution/ 下面
```

## 1.5 ★ 先打 SAGE 补丁，堵缺陷①

```bash
cd $NAVFORGE
git apply patches/0001-sage-navdataset-global-choice-index.patch
grep -n "choice_index" SAGE/Evolution/verl/utils/nav_dataset.py | head
```

**这一步不做，后面全白干。** PI 2026-08-11 已批准该补丁。

## 1.6 房子入库

```bash
python -m tools.stage_a.corpus --root $CORPUS add \
    $WORK/navforge_upload/scenes/*.json --tag hd77
python -m tools.stage_a.corpus --root $CORPUS verify
python -m tools.stage_a.corpus --root $CORPUS list --tag hd77 | wc -l   # 期望 77
```

**★ 房子只从 `corpus list` 取，不许直接 glob 目录**（红线 5）。
`house_id` 必须是语料库真哈希 —— 卡 37 有 360 条 rollout 的 `house_id` 是
`MD5("")` = `d41d8cd98f00`，**语料库反查整个断掉**。取不到就报错，不许 hash 空串或路径。

---

# PART 2 · 渲 CG-DATA（主要工作量，估 3–5 h）

## 2.1 五条渲染约定，一条都不能改

| 约定 | 值 | 代价 |
|---|---|---|
| FOV | **120** | 三视角要平铺 360°；90 会留 90° 盲区（卡 21） |
| 分辨率 | **512×512** | 对齐 SAGE |
| 三视角命名 | `[(0, ""), (-120, "_120"), (120, "_-120")]` **逐字照抄** | `process_HM3D_data.py:729-731`，反直觉但必须 |
| sensor 高度 | **1.5 m** | SAGE 口径 |
| 目录名 | 必须含 **`CG-DATA`** | `data_loader.py:64` 靠这个字符串分流到 `NavDataset`；不含就走错读取器，**照样吐样本一条不少，但全是错的** |

## 2.2 ★ 堵缺陷② —— 目标必须打散

**每个 episode 从该场景实际存在的物体里随机取目标**，不要固定用某一类。

Holodeck 的物体身份**读场景 JSON**，不读 THOR metadata
（metadata 里 `objectType` 全是 `Undefined`，实测 14/14）：

```python
# 类别 = object_name 去掉尾部序号
{"object_name": "king_size_bed-0", "roomId": "master bedroom"}   →  king_size_bed
```

大件在 `objects[]`，台面小件在 `small_objects[]` / `receptacle2small_objects`
（例如梳妆台上的香水瓶）—— **两者都可以当目标**，小件更能逼出"进屋后还要找"。

**硬要求：`top_goal_share ≤ 0.35`。**

## 2.3 切分：62 train / 15 val

```
CG-DATA-HD-train/    62 栋   →  NavDataset(..., split='train', val_ratio=0.0)
CG-DATA-HD-val/      15 栋   →  NavDataset(..., split='val',   val_ratio=1.0)
```

**SAGE 会忽略你的切分自己按 md5 重切**（`nav_dataset.py:58-66`，默认 `val_ratio=0.2`）——
卡 39 实测我们标 Val 的 15 栋里有 10 栋被它拿去 train。
**解法就是拆两个目录分别实例化，不用改 SAGE。**

⚠ **别按场景族整族划。** `initial_*`（22 栋）房间中位 4，`farm_*`（55 栋）房间中位 6
（物体数接近，73 vs 78）。整族划到一边，val 就变成分布外测试而不是泛化测试。
**两族各按比例抽：`initial_` 18/4，`farm_` 44/11。**

## 2.4 渲染

```bash
conda activate thor-render
python -m tools.stage_a.thor_render_poses \
  --corpus "$CORPUS" --house <house_id> \
  --commit-id 8524eadda94df0ab2dbb2ef5a577e4d37c712897 \
  --objaverse-dir "$WORK/navforge_upload/assets" \
  --fov 120 --width 512 --height 512 \
  --out-root "$WORK/CG-DATA-HD-train" \
  --render --seed <seed>
```

**★ 一栋房子一个进程，跑完就退出，外面 shell 循环调度、失败重试。**
别用长驻 Controller 反复 `reset` —— 有已知内存泄漏，卡 36/37 实测每 1–2 栋就挂。
无头机器加 `--platform CloudRendering`，比 xvfb 稳。
**渲染时别同时训练**（vLLM 默认预占 0.6 显存，很可能是崩的主因）。

**产量预期：77 栋 × 2 seed ≈ 1000–1500 条样本**（卡 37 是 60 栋 910 条）。
**不足 800 条就停下来报告**，别硬凑。

---

# PART 3 · 闸门（★ 不过不许开训）

```bash
python -m tools.stage_a.derive_facts split \
  --index "$WORK/c46_split_index.jsonl" --out "$WORK/c46_split_facts.json"
```

| 键 | 要求 | 卡 37 实际 | 为什么 |
|---|---|---|---|
| `disjoint` | **1** | 1 ✅ | train/val 共用房子 ⇒ val 只测记忆 |
| `n_val_houses` | **> 0** | 14 ✅ | 空真不算过（卡 37 出现过 `n_val_houses:0` 却判 `disjoint:1`） |
| **`goal_balance_ok`** | **1** | **0 ❌** | 目标恒定 ⇒ 模型不必读问题 |
| **`top_goal_share`** | **≤ 0.35** | **0.859 ❌** | 同上 |
| `contradictions` | **`[]`** | 非空 ❌ | — |

**闸门数必须是 `derive_facts` 算出来的，不许读手写汇总。**
（读手写汇总被绕过两次，卡 34/35/36 连中三次"闸门读旧产物"。）

### 再验一次答案位置（堵缺陷①的验收）

```bash
python -m tools.stage_a.probe_nav_reward --sage-root $SAGE_ROOT \
  --responses <一批训练前样本> --out "$WORK/c46_probe_before.json"
```

**要求 `gt_index_hist` 四个索引接近均匀。** 若仍集中在 0，补丁没生效，回 §1.5。

**任何一条不过：停，回执写清哪条、实际值多少，不要开训。**

---

# PART 4 · 训练

```
模型      Qwen3-VL-2B-Instruct
算法      GRPO（verl）
reward    SAGE/Evolution/examples/reward_function/nav_v1.py:compute_score
rollout.n **≥ 4**（红线）      temperature 1.0      n_gpus 2
```

**`rollout.n ≥ 4` 不许为省显存降。** 组内只有两条轨迹时优势非 +1 即 −1，梯度基本是噪声。
真跑不动就减 batch、减步数，**别减 n**。

## 显存不够按这个顺序（卡 37 验证过）

**VL 模型的显存大头是图像 token，不是 rollout 条数。**

1. **压 `max_pixels` 到 `256*28*28`**（大头在这，通常一步到位）
2. `actor_rollout_ref.rollout.gpu_memory_utilization=0.3`（vLLM 默认预占 0.6）
3. `actor.fsdp_config.param_offload=True optimizer_offload=True`
4. `dtype=bfloat16`
5. LoRA（最后一招）

**优先照 SAGE 自己的 `run_*.sh` 抄参数。**

## 日志纪律

`train_log.json` 的 **`steps_completed` 必须从 verl 真实输出取，顶层给出，不许手写**。

> 卡 36 手写了 `steps_completed: 0`，实际 checkpoint 是 `global_step_68`
> —— 两边对着一个假数字讨论了整整一轮。

---

# PART 5 · 训后诊断 + 闭环（★ 这一卡真正要的东西）

## 5.1 导出 rollouts

每行带：`response / ground_truth / group_id / house_id / objectgoal /
all_2d_labels / scene_graph_text`。

## 5.2 探针 —— ★ 必报死组率

```bash
python -m tools.stage_a.probe_nav_reward --sage-root $SAGE_ROOT \
  --responses "$WORK/c46_rollouts_after.jsonl" --out "$WORK/c46_probe_after.json"
```

**必须在回执里顶层给出这四个数，和卡 37 并排：**

| 键 | 卡 37 | 这一卡 |
|---|---|---|
| `effective_group_rate` | **0.0403** | ? |
| `n_dead_solved` / `n_dead_stuck` | 141 / 97 | ? |
| `mean_group_spread` | 0.0617 | ? |
| `gt_index_hist` | 塌在 0 | ? |

> **绊线：若 `effective_group_rate` 仍 < 0.10，停下来报告，不要继续加训。**
> 那说明组内没有区分度，再训多少步都是在 0 梯度上空转。
> 这不是判据，是"别再烧 GPU 了"的信号。

## 5.3 继续提炼失败原因（和 mac 同一套）

VLM 看**失败轨迹的图**（不是坐标 —— 卡 44 证明坐标只能出几何症状，图才出语义）
→ `failure_reason` + `scene_recipe`。

**★ 不要沿用 mac 那三类。** 那是**冻结执行体 `semantic_v3`** 的失败：

```
1. Agent enters incorrect adjacent rooms (dead-ends, side rooms, or wrong functional
   areas) and fails to return to the correct path or target location.
2. Agent misorients by facing blank walls, windows, or interior furniture instead of
   navigating through visible doorways or toward the target object.
3. Agent remains trapped within a single room or suite, failing to exit or orient
   correctly despite the target being visible or nearby.
```

**你这边训完的是 π，失败模式不一样，必须重新提炼。**
给你看是为了对比"训练前后失败机制变没变"，**不是预设类别**。

调用配置（mac 实测，照抄）：`qwen3.7-flash` + **`enable_thinking: false`**
（token 5846 → 800，耗时 36 s → 8 s，归因质量无可见损失）。

## 5.4 ★ 回传新的 scene_recipe —— 闭环合上

新的 `failure_reason` + `scene_recipe` 回传 mac，mac 用 Holodeck 生成下一批场景。

**这是整个 idea 的闭环。前面所有步骤都是为了走到这一步。**

---

# PART 6 · 回执与交付

```bash
python -m tools.stage_a.merge_guard --mine code/tools/stage_a --theirs <对方副本>
python -m tools.stage_a.agent_gate_cite ...
python -m tools.stage_a.derive_facts split --index ... --out ...
python -m tools.stage_a.pack_receipt --manifest <清单> --root "$WORK" \
  --blocked "$WORK/c46_blocked.txt" --extra "$WORK/c46_receipt.md" \
  --extra "$CORPUS/manifest.jsonl" --code-dir code/tools/stage_a \
  --out "$WORK/navforge_card46_receipt.tar.gz"
```

**顺序 `agent_gate_cite` → `derive_facts` → `pack_receipt` 不能变。**
`pack_receipt` 会在打包那一刻跑闸门并核对文件指纹 —— 这是为了根治"闸门读旧产物"。

## ★ 回传纪律（2026-08-10 掉线的直接教训）

**Ubuntu 上只放可再生的中间物（图、优化器状态）。任何结论性产物当天回传 mac 并 git commit。**
上次掉线时 corpus / CG-DATA / checkpoint **一份都没回传过**。

checkpoint 回传**只传权重不传优化器状态**（4 GB vs 50 GB）。

## 回执必须回答的五个问题

1. 闸门四个键各是多少？`top_goal_share` 压到多少？
2. 渲了多少条样本？77 栋里几栋渲失败、为什么？
3. `steps_completed` 多少（从 verl 真实输出取）？三个 reward 数？
4. **`effective_group_rate` 多少？比卡 37 的 0.0403 好了没有？**
5. **训后提炼出几类失败原因？原文是什么？和 mac 那三类比，变了什么？**

---

# 红线（不变）

1. 失败标签永远来自仿真器执行，**Agent 诊断绝不充当真值标签**
2. `regret_m` 只能由模拟器 + oracle 算，**不许从答对答错反推**（卡 37 犯过）
3. **不改 `reference_body.py`**（冻结执行体，sha256 `e514efaf7990ccec…`）
4. **SAGE 的改动必须走 `patches/`、具名、可撤、经 PI 批准**
5. 房子只从 `corpus list` 取，不许直接 glob 目录
6. 进模型上下文的文本一律英文
7. **key 不进任何回传文件**
8. **不自主放量、不自主追加训练轮次** —— 绊线触发就报告，等 PI 决定

---

# 附 · 你手上没有的 21 栋

上传包 77 栋 = 22 `initial_` + 55 `farm_`。**另有 21 栋没打包**：

```
target_*   7 栋   卡 43 长 recipe 定向
c44_*     14 栋   ★ 卡 44 视觉归因短 recipe 定向
```

JSON 在 `receipts/_tarballs/` 的卡 43 / 卡 45 回执里，**但资产没打包**。
`c44_*` 那 14 栋是唯一一批由"看图归因"驱动生成的场景。**要不要补传由 PI 定，
现有 77 栋足够这一卡开训 —— 不要为此阻塞。**
