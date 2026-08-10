# Ubuntu 执行卡 · 第三十六张 · 2026-08-08

> **换语料源：Holodeck → ProcTHOR。生成器彻底退出关键路径。**
>
> **本卡目标只有一个：十六张卡以来第一次真正的训练。**
>
> 🚩 保持卡 35 的换档模式：**能跑就往前推，缺陷记进回执不阻塞主线**；
> 只守两条 —— **语料不许丢**、**打包前跑 merge_guard**。
> **不在红线里的岔路自己选，写一句进回执即可，不用等我。**

```bash
conda activate szxnzero
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export CORPUS="$NAVFORGE_WORK/corpus"
export SAGE_ROOT=<SAGE 仓库路径>
export PYTHONPATH="$NAVFORGE_REPO/code:$PYTHONPATH"     # ★ 见 PART 0 的 bug①
```

---

# PART 0 · 卡 35 的账（三条，都不用回头做）

## ① ★ 真 bug：修复器很可能一次都没运行过

补丁位置对，但收尾是 `except ImportError: pass`。
而 **Holodeck 跑在另一个 conda 环境**（`/anaconda3/envs/holodeck/bin/python`），
除非设了 `PYTHONPATH`，`tools.stage_a` 在那儿 **import 不到** ——
于是修复器被静默跳过。**这与 `floorplan_repair_fired: 0` 完全吻合。**

⇒ "接线修复生效了"这个结论**不成立**。（本卡不用管它了，Holodeck 已退出主线。）

## ② 报告与产物三处对不上

| | |
|---|---|
| 闸门文件是旧的 | `gen_stats` 说 12 栋、manifest 12 条，**闸门读到 5** —— 最后一轮跑完没重跑闸门 |
| 功劳记错 | 86% 全部来自**换模型**（DeepSeek 60% → Qwen 86%），`floorplan_repair_fired: 0` |
| `n_success=2` 口径错 | 那 2 栋是 **0 objects**，下游全废。**真实可用产出 = 0** |

## ③ 但有两条实打实的收获

- **Qwen3-VL-2B 在 floor plan 上 86% vs DeepSeek 60%**，且 DeepSeek 在 window 阶段 **0/5 空响应**
  ⇒ **本地 Qwen 当生成后端已定案**（留给卡 38 用）
- **语料库 verify PASS**，5 栋 Holodeck + 5 栋 ProcTHOR 安全入库 —— **现场保住了**

---

# PART 1 · 为什么切 ProcTHOR（一句话决策依据）

| | Holodeck | **ProcTHOR-10k** |
|---|---|---|
| 数量 | 3–18 min/栋，成功率 29%，**本轮可用 0** | **10,000 栋现成** |
| 家具 | LLM 选，**现在崩了** | **已布置好** |
| THOR 启动 | 107 s（Objaverse 运行时编译） | **原生资产，快得多** |
| `objectType` | 恒为 `Undefined`（卡 22 查了一整张卡） | **真枚举** `Bed`/`Toilet` |

**代价**：布局不能被 LLM 指挥。但**卡 36/37 根本不需要**，
卡 38 的旋钮用**在 10k 栋里拒绝采样**（比指挥 LLM 稳得多，我在卡 29 论证过）。

⇒ **Holodeck 的本轮成果（Qwen 后端、floorplan_repair、LOCAL adapter）全部保留，
但它不再挡路。**

---

# PART 2 · 工作流（照这个顺序做，每步都有明确的"过/不过"）

## 步骤 1 · 确认 ProcTHOR 数据集在不在（5 分钟）

```bash
find / -maxdepth 6 -name "train_0*.json" -path "*procthor*" 2>/dev/null | head
ls $NAVFORGE_WORK/c30_houses/default/train_0000*.json      # 卡 35 入库的那 5 栋
```

- **找到完整数据集** ⇒ 走步骤 2
- **只有那 5 栋** ⇒ `pip install prior` 后 `prior.load_dataset("procthor-10k")`，
  或从 HuggingFace 拉。**别在这上面卡超过 30 分钟** —— 拉不到就用现有 5 栋 + 卡 20 的 5 栋
  先把步骤 3–6 跑通，数量后补。

## 步骤 2 · 筛查 + 入库（10 分钟，纯读 JSON）

```bash
python -m tools.stage_a.procthor_ingest --src <procthor_dir> --limit 250 \
  --corpus "$CORPUS" --tag c36_procthor --out "$NAVFORGE_WORK/c36_ingest.json"
python -m tools.stage_a.corpus --root "$CORPUS" verify
```

`procthor_ingest`（9/9）在**入库那一刻**就挡掉卡 35 那类问题：
0 objects、类别太少、没有 walls、房间类型认不出。

**过关线**：可用 ≥ 150 栋。不够就放宽 `--min-categories`，**记一句进回执**。

⚠ **从此实验只从 `corpus list --tag c36_procthor` 取房子，不许 glob 目录。**

## 步骤 3 · 先渲 5 栋，验证 + 量成本（30 分钟）

```bash
python -m tools.stage_a.thor_render_poses --render \
  --platform cloudrendering --gpu-device 0 --fov 120 --width 512 --height 512 \
  --label-mode seg --goal-kind object --n-scan 40 \
  --house <一栋 ProcTHOR> --scene-id pt_0 --seed 0 \
  --out-root "$NAVFORGE_WORK/CG-DATA-PT"
```

**这一步要确认三件事，各一行输出**：

| 要看 | 期望 | 不对怎么办 |
|---|---|---|
| 起法用了哪条 | `procedural+CreateHouse`（**不该再需要 Objaverse hook**） | 起不来就试不带 `--commit-id`（用 ai2thor 默认版本） |
| `metadata["fov"]` | **120** | 不是 120 ⇒ 记一行，说明卡 34 那个 1.056 的疑问坐实是 bug |
| 起动耗时 | 应当**远低于 107 s** | —— |

然后 `check_navdataset` 过一遍闸门，**十一条全过**再往下。

**量成本**：记 ms/帧、每栋总耗时，**按它推算 200 栋要多久**，决定并发。

## 步骤 4 · 批量渲染（挂后台，**边渲边入库**）

**200 栋 × 8 seed**。目标 ~1600 episode ≈ 1.7 万训练样本
（卡 24 的比例：12 episode → 136 样本）。

```bash
# 建议 4 路并发；Controller 复用（卡 24 验证换房 38–69 s）
# ★ 每渲完一批就记一次进度文件，中途挂了不用从头来
```

⚠ **`--goal-kind object`**，别混进房间目标。

## 步骤 5 · ★ val 按房子切（**这步不能省**）

一栋房子出 8 个 seed，**按 episode 切会严重泄漏**。
你们卡 33 已经实现了 `house_split_check`，本卡把它接上：

```bash
python -m tools.stage_a.check_navdataset --data-root "$NAVFORGE_WORK/CG-DATA-PT" \
  --sage-root "$SAGE_ROOT" --split-by house \
  --out "$NAVFORGE_WORK/c36_audit.json"
```

**硬要求：`shared_house_id = 0`。** 不为 0 就是泄漏，训出来的数不能看。

## 步骤 6 · ★★ 训第一轮 π（本卡的正事）

`Qwen3-VL-2B-Instruct` + GRPO，用 `verl_patch/build/verl` 那套 overlay。

**建议起手参数**（卡 29 的实测依据：`rollout.n=8` 时有效组 0.28、卡住组 ~36%，
**这是 RL 正常的起点**）：

```
rollout.n              = 8
rollout.temperature    = 1.0
train_batch_size       = 32 prompts
max_steps              = 跑满 1–2 个 epoch（~1.7 万样本）
save_freq              = 每 50 步存一次（**这次要存 checkpoint**）
logger                 = console（不开 wandb）
reward                 = examples/reward_function/nav_v1.py
data.train_files       = $NAVFORGE_WORK/CG-DATA-PT   ← 目录名必须含 CG-DATA
```

**训练期间每隔若干步记四个数**（这四个是卡 29 定下的口径，别换）：

```
format 通过率        （卡 29 base = 1.000，掉下去就是格式崩了）
有效组比例 + 卡住组比例   （卡 29 base = 0.28 / 0.36）
按类别拆的 acc_given_category   （卡 29 base：Frontier 0.811 / Memory 0.914）
category_rate for GT=Memory     （卡 29 base = 0.46 ← **这就是要训的那个短板**）
```

**成功判据只有一条，别加别的**：

> **`category_rate(GT=Memory)` 从 0.46 往上走。**
> 那是"该回答时不敢回答"这个短板，也是卡 29 唯一定位到的可训方向。

其余（SPL、SR）本卡不看 —— **π 还不会在环境里走路，看那个没意义**。

## 步骤 7 · 导出失败轨迹（**卡 37 的输入，别忘**）

训完之后，用**训后的 π** 在 **val 那批房子**上跑一遍推理，把每条 rollout 存成：

```json
{"response":..., "ground_truth":..., "group_id":...,
 "house_id":..., "seed_path":..., "y_idx":..., "objectgoal":...,
 "images":[...], "all_2d_labels":[...], "scene_graph_text":...}
```

**后四个字段是新加的** —— 卡 37 的 Agent 要靠它们把失败归因到**房间类型/物体类别**。
卡 19 的教训就是证据包只有标量，Agent 只能编。

---

# PART 3 · 顺带四件小事（都是一两行，别单独花时间）

1. `except ImportError: pass` → 打警告；Holodeck 环境设 `PYTHONPATH`
2. **交付前重跑闸门**，别交上一轮的判定文件
3. `n_success` 口径改成"**有物体**的房子"
4. 丙线那 3 条机制，用**真的** `agent_gate_cite`（默认阈值 min_cites=3 / min_houses=2）重判一次
   —— 大概率全不过，**那正是卡 37 的起点**，现在知道比卡 37 才知道好

---

# PART 4 · 交付

```bash
python -m tools.stage_a.corpus --root "$CORPUS" verify
python -m tools.stage_a.check_receipt --manifest "$NAVFORGE_REPO/c36_manifest.txt" \
  --root "$NAVFORGE_WORK" --blocked "$NAVFORGE_WORK/c36_blocked.txt" \
  --out "$NAVFORGE_WORK/c36_receipt_check.json"
```

`PASS` / `PARTIAL` 都可发（`PARTIAL` 要三段式声明，**别写在 `#` 注释里**）。

**tar 至少含**：`c36_receipt.md`、`c36_receipt_check.json`、`c36_blocked.txt`、
`corpus/manifest.jsonl`、`c36_ingest.json`、`c36_audit.json`、
**`c36_train_log.json`（训练四个数的时间序列）**、
**`c36_rollouts_after_train.jsonl`（卡 37 的输入）**、改动过的代码。

---

# PART 5 · 回执模板（简版）

```markdown
## 执行卡 36 · 回执

### 语料
- ProcTHOR 数据集：完整 / 只有样本 __ 栋
- 筛查：扫 __ ｜ 可用 __（__%）｜ 剔除原因 __
- 房间类型分布 __ ｜ 常见类别 __
- **语料库入库 __ 栋 ｜ verify = PASS/FAIL**

### 渲染
- 起法 = ____ ｜ **metadata["fov"] = __**（要 120）｜ 起动 __ s ｜ __ ms/帧
- 渲了 __ 栋 × __ seed = __ episode ｜ 耗时 __ h ｜ 并发 __
- 数据闸门 __/11 ｜ **shared_house_id = __（必须 0）**｜ train __ / val __ 样本

### ★ 训练
- 参数：rollout.n __ ｜ T __ ｜ batch __ ｜ steps __
- | step | format | 有效组 | 卡住组 | Frontier acc_given | Memory acc_given | **Memory category_rate** |
- **category_rate(GT=Memory) 从 0.46 → __**  ← 唯一判据
- 显存峰值 __ ｜ 训练耗时 __ h ｜ checkpoint 存在哪

### 卡 37 的输入
- c36_rollouts_after_train.jsonl __ 条 ｜ 带 house_id/objectgoal/labels = 是/否

### 顺带四件
- ImportError 告警 __ ｜ 闸门重跑 __ ｜ n_success 口径 __ ｜ 丙线真闸门重判：__/3 过

### 挡住下一步的问题（只写这类）
-
```

---

# PART 6 · 红线（精简）

1. **语料不许丢**：只从 `corpus list` 取房子。
2. **val 按房子切**，`shared_house_id` 必须为 0。
3. 不动 `group_of` / 冻结先验表（`48cd8df1…`）；不改 `reference_body.py`；不改 SAGE 源码。
4. key 不进回传文件；进入模型上下文的文本一律英文。
5. 不提交、不推送。

> **本卡允许训练**（这是 PI 批的正事）。**放量生成仍然不做** —— 我们现在用现成语料。

---

# 附 · 路线图位置

```
卡 35  ✅ 语料库制度 + 丙线骨架跑通（Holodeck 判定退出主线）
卡 36  ⬅ **ProcTHOR 入库 → 渲 CG-DATA → 训第一轮 π**   ← 你在这
卡 37  → 训后失败 → Agent 诊断 → 真闸门 → 旋钮 spec
卡 38  → spec → 在 ProcTHOR-10k 上拒绝采样 → 课程语料
卡 39  → 课程重训 + 对照（随机 vs 诊断）→ 回①，C1 闭环
```
