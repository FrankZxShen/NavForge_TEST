# Ubuntu 执行卡 · 第二十六张 · 2026-08-06

> **卡 25 的 B 步是本项目做过最干净的一次测量：96 组、CI 宽 0.11，
> 有效组比例从"0.25–0.50"暴降到 0.083 —— 卡 24 那条 WEAK 判断被自己的量程推翻。**
>
> **但 C 步只造出 3 条题、"acc(easy)−acc(null)" 是 4 个样本算出来的，判不了任何事。
> 而 C 步造不出题的那个原因，才是这一轮真正的发现 —— 而且它是我的 bug。**
>
> 🚩 **PI 指示仍然有效**：**不放量。** 本卡 A–E 做完就停。本卡不需要任何梯度。

```bash
conda activate szxnzero
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export SAGE_ROOT=<SAGE 仓库路径>
export THOR_COMMIT_ID=3213d486cd09bcbafce33561997355983bdf8d1a
export OBJAVERSE_ASSETS_DIR=/workdir/szx/navforge_work/objathor-assets/2023_09_23/assets
```

---

# PART 0 · 卡 25 的账

## ① B 步：量程放开之后，结论完全变了

```
组数 96 ｜ 有效组比例 0.083（8/96）｜ CI [0.043, 0.156] 宽 0.11
索引直方图 {0: 701, 1: 32, 2: 30} ｜ 熵 0.488 bits ｜ 索引 0 占 91.9%
按 GT 索引分层：GT=0 → 0.635 ｜ GT=1 → 0.029 ｜ GT=2 → 0.188 ｜ GT=3 → 0.000
lift +0.039   判级 BLOCK
```

**92% 的 GRPO 算力产出零梯度。** 卡 24 的 4 组 CI 宽 0.65，那条 WEAK 一文不值 ——
**你们用自己的数据推翻了自己上一轮的结论，这是对的做法。**

一处比回执更细的读数：模型**并非完全不会说别的索引**（8.1% 的输出是 1 或 2），
但 `lift = +0.039` ≈ 0，说明那些偏离**与 GT 无关**，是噪声不是信号。

## ② C 步：只有 3 条题，判读"说不清"是对的——**但真正的发现在别处**

```
easy 臂 3 条 ｜ null 臂 3 条 ｜ 可用源 seed 2/16
acc(easy)=0.250 ｜ acc(null)=0.000 ｜ 4 个样本
```

**4 个样本算出来的差值不能用。** 回执自己标了"说不清"，正确。

**但请看造不出题的原因 —— 16 个 seed 的诊断表里，14 个是 `hit=0`：**

```
eps_holo_1  goal=75 inch flat screen tv   hit=0  miss=10  pts=10
eps_holo_2  goal=65 inch flat screen tv   hit=0  miss=9   pts=9
eps_holo_4  goal=abstract_painting-0 (…)  hit=0  miss=9   pts=9
...
```

`miss` 的定义是**三个视角全都没拍到**。所以 `hit=0, miss=10, pts=10` 意味着：

> **目标物体在这条轨迹的全部 30 张图里，一次都没出现过 ——
> 而轨迹按构造就结束在离它 1.5 m 以内。**

## ③ 为什么这是本轮最重要的发现

`NavDataset` 对终点样本上采样 `len−3` 份（`nav_dataset.py:250-257`），
卡 24 实测 `frac_target_samples = 0.5`，卡 25 的 GT 直方图里 `M*` 占 **384/768**。

⇒ **整整一半的训练样本是终点的 Memory 题** ——
问的是"哪张图能回答『微波炉在哪』"，**而没有一张图里有微波炉**。

**这不是模型的问题，是数据的问题。**
在修好它之前，**"模型有没有在看图"这个问题根本问不了** ——
我们从来没给过它一道有答案的题。

⇒ **卡 25 的结论"模型没在看图"我判定为：证据不足，暂缓采信。**
索引塌缩和位置偏置这两条是**真的**（96 组，很稳）；但"没在看图"这条推论
建立在 4 个样本的送分题上，而送分题稀少本身就是数据缺陷造成的。

## ④ 根因几乎肯定是我的一行代码

`thor_render_poses.py` 里，末点的朝向是：

```python
else:
    base_yaw = yaw_towards(pts[ix - 1], p)     # ← 沿用"走过来的方向"
```

**终点朝着走过来的方向，目标在身后。** 而终点那张正前图恰恰是 Memory 题的答案。

⚠ 但还有另外两种可能，**必须先分清再动手**：

| 假设 | 签名 |
|---|---|
| ① **名字对不上**：`objectgoal` 与 seg 标签由不同路径生成 | 标签里有**很像**的名字（`abstract_painting` vs `abstract_painting-1 (living room)`——诊断表里这两种写法**同时出现过**） |
| ② **镜头没对着它**（我上面那行） | 标签里没有相似名 |
| ③ **分割不上报运行时资产** | 该房子所有 Objaverse 资产都不在标签里 |

**A 步用现有数据、零 GPU 就能分开 ① 和 ②。**

---

# PART 1 · 随附工具（六个，全部自测通过）

| 工具 | 自测 | 本卡改了什么 |
|---|---|---|
| `goal_visibility_audit.py` 🆕 | **12/12** | 纯数据审计，分辨假设 ①/②/③ |
| `thor_render_poses.py` | **35/35** | ★ 终点改为**朝向目标**；落盘 `goal_seen_at` / `goal_visible_in_last_front`；留 `--no-face-goal-at-end` 做对照 |
| `check_navdataset.py` | **15/15** | ★ 第十条闸门：**终点正前必须真的拍到目标** |
| `probe_nav_reward.py` | 24/24 | 不变（卡 25 已用） |
| `make_probe_set.py` | 14/14 | 不变 |
| `nav_label_noise.py` | 10/10 | 不变 |

新增的两条关键自测：

```
[PASS] ★ 终点朝向目标 ≠ 沿用行进方向（差 90°）              got=(90.0, 180.0)
[PASS] ★ 终点没拍到目标被判出（卡 25 的 14/16 ⇒ 一半样本无图可答）  got=(30, 5)
```

`check_navdataset` 的 `novis` fixture 复刻了卡 25 的病：
**NavDataset 照样吐 30 条样本**，我们判出 5 个 seed 的终点没拍到目标。

---

# PART 2 · 任务

## A · 先分清是哪个假设（**零 GPU，先做这个**）

```bash
conda activate szxnzero
cd "$NAVFORGE_REPO/code"
python -m tools.stage_a.goal_visibility_audit --selftest                 # 12/12
python -m tools.stage_a.goal_visibility_audit \
  --data-root "$NAVFORGE_WORK/CG-DATA-Holodeck" \
  --out "$NAVFORGE_WORK/c26_goalvis.json" 2>&1 | tee "$NAVFORGE_WORK/c26_goalvis.txt"
```

**回执写**：指向哪个假设、"没拍到"的 seed 数、有相似名的 seed 数，
以及**至少 3 个 seed 的相似名清单原文**（我要自己看那些字符串）。

**若指向假设 ①（名字对不上）**：先别急着改渲染，**把相似名清单回传**，
我来定统一命名的规则 —— 改名比改几何风险大得多，一改全套数据都要重来。

## B · 对照渲染：把假设 ② 钉死或排除

**同一栋房子、同一个 seed，只改朝向，渲两次：**

```bash
# 新行为（终点朝向目标）
python -m tools.stage_a.thor_render_poses --render \
  --platform cloudrendering --gpu-device 0 --label-mode seg --goal-kind object \
  --house <holo_1 的 json> --scene-id ab_new --seed 0 \
  --out-root "$NAVFORGE_WORK/CG-DATA-AB"

# 老行为（沿用行进方向）—— 纯对照
python -m tools.stage_a.thor_render_poses --render --no-face-goal-at-end \
  --platform cloudrendering --gpu-device 0 --label-mode seg --goal-kind object \
  --house <holo_1 的 json> --scene-id ab_old --seed 0 \
  --out-root "$NAVFORGE_WORK/CG-DATA-AB"
```

两次跑完各会打印一行：

```
★ 目标被拍到 N 次 ｜ **终点正前拍到目标 = 是/否**
```

**判读（写死）**：

| 结果 | 结论 |
|---|---|
| new=是、old=否 | **假设 ② 坐实**，我的 bug，改朝向就好 ⇒ 进 C |
| **两边都是"否"** | 朝向不是原因 ⇒ **停下回传**，八成是 ① 或 ③，别继续重渲 |
| 两边都是"是" | 那 holo_1 本来就没问题，换 holo_2/4 再试 |

## C · 重渲全部 + 过新闸门（**只在 B 判为"假设 ② 坐实"时做**）

```bash
mv "$NAVFORGE_WORK/CG-DATA-Holodeck" "$NAVFORGE_WORK/CG-DATA-Holodeck.card24.bak"
```

4 栋健康房子 × 4 seed，**用 Controller 复用**（卡 24 已验证换房 38–69 s）。

```bash
python -m tools.stage_a.check_navdataset \
  --data-root "$NAVFORGE_WORK/CG-DATA-Holodeck" --sage-root "$SAGE_ROOT" \
  --out "$NAVFORGE_WORK/c26_audit.json" 2>&1 | tee "$NAVFORGE_WORK/c26_audit.txt"
```

**十条全 PASS 才准进 D。** 第十条（终点拍到目标）**不许放宽** ——
它不过就说明一半样本还是无图可答。

若个别 seed 过不了（目标被家具挡住等），**把那个 seed 换个 `--seed` 重挑目标**，
**不要改闸门**。回执写清换了几个。

## D · 现在才有资格重问"模型到底有没有在看图"

```bash
python -m tools.stage_a.make_probe_set \
  --src "$NAVFORGE_WORK/CG-DATA-Holodeck" \
  --out-root "$NAVFORGE_WORK/probe26" --max-per-seed 4 \
  --out "$NAVFORGE_WORK/c26_probe_manifest.json"
```

**要求：easy 臂 ≥ 30 条**（卡 25 只有 3 条，那是判不了的根源）。
不够 30 条就**停下回传诊断表**。

够了再各跑一次纯推理（**不算梯度、不存 checkpoint**），然后：

```bash
for arm in easy null; do
  python -m tools.stage_a.probe_nav_reward --sage-root "$SAGE_ROOT" \
    --responses "$NAVFORGE_WORK/c26_probe_${arm}.jsonl" \
    --out "$NAVFORGE_WORK/c26_probe_${arm}.json"
done
```

**判读同卡 25，一字不改**：

| 差值 | 结论 | 卡 27 走哪条 |
|---|---|---|
| **≤ 0.10** | 模型没在看图 | 修图文对齐 / 图序 —— **不是加数据** |
| **> 0.25** | 模型看得见 | SFT 暖启 + 降噪 |
| 0.10 ~ 0.25 | 说不清 | 加大 probe 条数 |

## E · 顺带把 B 步的大扫描重跑一遍（数据换了，旧数不作数）

96 组 × n=8 纯推理，报**有效组比例 + CI + 索引直方图 + 按 GT 索引分层**。

**这是卡 25 最有价值的那个数在新数据上的复现** —— 若 `0.083` 明显上升，
说明之前那 92% 的死组里有相当一部分**死于数据不可答**，而不是死于模型。

---

# PART 3 · 做完 A–E 就停

```
❌ 不放量生成 —— PI 会单独发话
❌ 不算梯度（本卡全部是渲染 + 纯推理）
❌ 不为了让第十条闸门过去而放宽它
❌ A 步指向"名字对不上"时，不要自己动手改命名 —— 先回传清单
```

---

# PART 4 · 回执模板

```markdown
## 执行卡 26 · 回执

### A · 目标可见性审计（零 GPU）
- goal_visibility_audit __/12
- **指向假设 = ①/②/③** ｜ 没拍到 __/16 ｜ 有相似名 __
- 相似名清单原文（≥3 个 seed）：

### B · 对照渲染（只改朝向）
| 版本 | 目标被拍到次数 | 终点正前拍到 |
|---|---|---|
| new（朝向目标） | __ | __ |
| old（沿用行进方向） | __ | __ |
- **判读 = 假设②坐实 / 不是朝向 / holo_1 本就没问题** = ____

### C · 重渲 + 新闸门
- 4 栋 × 4 seed ｜ 数据闸门 __/10 ｜ train __ ｜ val __
- 换过 seed 的目标数 = __（原因：）

### D · ★ 送分题（这次要够条数）
- easy __ 条（要 ≥30）｜ null __ 条 ｜ 可用源 seed __/16
- **acc(easy)=__ ｜ acc(null)=__ ｜ 差值=__**
- 索引直方图：easy __ ｜ null __
- **判读 = 没在看图 / 看得见 / 说不清** = ____

### E · 大扫描复现
- 组数 __ ｜ **有效组比例 __ ｜ CI [__, __]**（卡 25 是 0.083 [0.043, 0.156]）
- 索引直方图 __ ｜ lift __ ｜ 判级 __
- **与卡 25 相比升了还是没升** = ____

### 打包检查
- grep -r 'sk-' code/: __
```

---

# PART 5 · 红线

1. **key 不进任何文件**；发日志前 `grep -R 'sk-'`。
2. **不放量生成** —— PI 已明确。
3. **不算梯度** —— 一旦要训就停下问 PI。
4. **不动 `group_of` / 冻结先验表**（sha256 `48cd8df1…`）。
5. **不改 SAGE / Holodeck 源码**；overlay 只在 `verl_patch/build/`。
6. **任何进入模型上下文的文本一律英文**（G4）。
7. **只在 `szxnzero` 里装包，不动 base。**
8. **不提交、不推送。**

---

# 附 · 闭环状态

```
Holodeck 生成器  ✅  8 min/场景
THOR 渲染器      ✅  cloudrendering 156 ms/帧 ＋ Controller 换房复用
轨迹 / 标注      ⚠  **一半样本的答案图里没有目标** ⬅ 本卡 A/B/C 修
测量工具         ✅  96 组 CI 0.11（卡 25 最干净的一次测量）
"模型在不在看图" ⏸  **暂缓采信**——得先有一道有答案的题（本卡 D）
放量生成         ⏸  等 PI 发话
a3'' / Infinigen ⏸  挂起
```
