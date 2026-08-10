# Ubuntu 执行卡 · 第二十五张 · 2026-08-06

> **卡 24 的 A/B/C/E 全过，Controller 复用是实打实的大杠杆。**
> **但 D 步那张矩阵不能用来做任何判断 —— 我把量表的量程做小了（只测了 4 个 prompt），
> 而且一个更硬的事实被它掩盖了：128 条 rollout 里，模型说出的索引 127 次是 `0`。**
>
> **这张卡只干一件事：判定模型到底有没有在看图。** 一天之内出结论，后续路线完全取决于它。
>
> 🚩 **PI 指示（2026-08-06）**：**仍然不放量。** 本卡 A–E 做完就停。
> 本卡的 B/C/D 都是**纯推理**（不算梯度、不存 checkpoint），不触碰"不放量训练"红线。

```bash
conda activate szxnzero
export NAVFORGE_REPO="/workdir/szx/NavForge_TEST"
export NAVFORGE_WORK="/workdir/szx/navforge_work"
export SAGE_ROOT=<SAGE 仓库路径>
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

---

# PART 0 · 卡 24 的账

## ① 四件实打实的成果

**Controller 换房子能复用 —— 本卡最大的工程收获**

```
holo_1（首）107.3 s → holo_2 37.8 s → holo_4 68.8 s → holo_5 47.6 s
```

`scene='Procedural'` + 每栋 `CreateHouse`，Objaverse 资产按 id 缓存。
**每场景省 85% 起动成本**，1000 场景从 ~30 h 压到 ~14 h。

**数据闸门 9/9，而且 val 这次是真独立的**：`train = holo_1 + holo_4；val = holo_2 + holo_5`
—— md5 自然两栋对两栋，**没改任何 eps 名**。这是卡 23 那个"同一栋房子假装 train/val"的真修复。

**`verl_patch` 固化得干净**：diff 就 2 行、幂等、只碰 `config.py`。收下。

**标签噪声 0.386** —— 一句订正：这是「至少有一个干扰项来自更靠后的点」的概率，
**是噪声的上界，不是天花板本身**（更靠后的图不必然比 GT 更好）。
所以"选对率上限约 0.6"读作**"大约 0.6 附近，别拿 1.0 当目标"**是对的，别当精确数用。

## ② D 步问题一：我让你们只测了 4 个 prompt

`rollout_batch_size=4` 是我在卡 23 定的冒烟上限，你们守住了 —— **但我在卡 24 忘了放开**。
于是"有效组比例"是在 **4 个组**上算的：

| | 有效组比例 | Wilson 95% CI | 宽度 |
|---|---|---|---|
| D1 (n=8) | 0.25 | **[0.05, 0.70]** | 0.65 |
| D2 (n=16) | 0.50 | **[0.15, 0.85]** | 0.70 |

**两个区间几乎完全重叠。** "n=16 比 n=8 好"、"降温不是出路" —— 一条都撑不住，差别就是**一个组**。
而且三格的 GT 分布不同（D1 `{M0,F1,F0,M0}`、D2 `{M1,F0,F0,M1}`、D3 四种全不同），
**三格抽的是不同 prompt**，配置和数据同时变了，本来也不是受控比较。

**手上 106 条 train 样本，我们只用了 4 条。**

## ③ D 步问题二（真正要命）：所谓"有效组"是一次意外，不是判别力

三格 128 条 rollout 的索引统计：

```
输出分布 : {'F0': 119, 'M0': 8}    格式违规 1
★ 索引   : {0: 127}                ← 1/2/3 一次都没出现过
```

每组的细节，模式极其一致：

```
D1 组1  GT=Frontier Image 1   极差 0.00   模型 8 次全说 F0
D2 组1  GT=Frontier Image 0   极差 1.80   模型 15 次 F0 + 1 次 M0   ← "活组"
```

**组之所以"活"，只是 8 或 16 次里偶然有一次把 `Frontier` 说成了 `Memory`。**
按这个偏离率（p≈0.031）拟合二项 `1−(1−p)^n`：

| n | 二项预测 | 实测 |
|---|---|---|
| 8 | 0.223 | **0.250** |
| 16 | 0.396 | **0.500** |
| **32** | **0.635** | — |

**吻合得几乎一模一样。** 所以"提高 rollout.n 能改善有效组比例"纯粹是
"多掷几次骰子更容易掷出那个罕见面"，**而且推到 n=32 就能机械地越过我那 0.6 的闸门**
—— 那是在钻我自己写的空子。因为即使在"活"的组里，方差也只来自 `Frontier↔Memory`
的类别摇摆，**索引永远是 0**。

**而索引恰恰就是 frontier 选择本身。** GRPO 只能对策略已经会采样的动作重新加权 ——
`P(index≥1) ≈ 0` 的东西，它永远发现不了。**这不是"梯度不够"，是"根本没在选"。**

## ④ 位置偏置的签名已经很清楚了

我用新工具把 D2 重判了一遍（**不需要任何新数据**）：

```
按 GT 索引分层的准确率：
  GT 索引 0 ｜ n=32   acc=0.969  ###################
  GT 索引 1 ｜ n=32   acc=0.000
判级：**BLOCK** —— 索引塌缩
```

**答案在 0 号位就几乎全对，在 1 号位就全错。** 但这有两种完全不同的解释：

| 解释 | 后续动作完全不同 |
|---|---|
| **A. 模型看得见，只是这题难/标签吵** | 加数据、降噪、SFT 都有用 |
| **B. 模型根本没在用图**（图文对齐坏了 / 纯位置偏置） | **加数据毫无意义**，先修 prompt 或图序 |

**本卡 C 步就是去分辨这两个。**

---

# PART 1 · 随附的两个工具

## `probe_nav_reward.py`（改，24/24）—— 堵住我自己闸门的漏洞

```
[PASS] ★ 索引只有 1 种 ⇒ 就算有效组 0.9 也 BLOCK（堵住「提 n 过闸」的空子）   got=BLOCK
[PASS] ★ 复刻卡 24：128 条 rollout 全是索引 0 ⇒ 塌缩被判出              got={0: 10}
[PASS] ★ 位置偏置签名：GT=0 那层 acc=1，其余层 acc=0                   got={0: 1.0, 1: 0.0}
[PASS] ★ 4 个组的 CI 宽 0.65 ⇒ 判不了事（卡 24 的量程问题）              got=(0.05, 0.70)
[PASS] 100 个组的 CI 宽 ≈ 0.19                                 got=(0.31, 0.50)
```

三处新增：
1. **索引多样性一票否决** —— 只说得出 1 种索引，无论有效组比例多高一律 `BLOCK`；
2. **有效组比例带 Wilson 95% CI**，宽度 > 0.25 时**直接在输出里警告"这个数判不了任何事"**；
3. **按 GT 索引分层的准确率**（位置偏置签名），零成本。

## `make_probe_set.py`（新增，14/14）—— 送分题，两臂带安慰剂

用**已有的 seg 标签**造诊断集，**不新渲一张图**：

* **easy 臂**：正确答案那张图**确实拍到了目标物体**，三个干扰项**确实没有**；
* **null 臂（安慰剂）**：**四张图都没有**目标 —— 谁也答不出。

**两臂唯一的差别就是 point_1 的那张正前图**，其余文件名一一对应（自测里钉住了）。
读法和插墙旋钮的 A/C/B 一个道理，**差值才是信号**：

```
acc(easy) − acc(null) ≈ 0   ⇒ 解释 B：模型压根没在看图
acc(easy) ≫ acc(null)       ⇒ 解释 A：看得见，问题在难度与噪声
```

做法：拼 **2 点** 的 probe seed，`sorted_indices=[0,1]` ⇒ Y 只能是 1 ⇒
**每个 probe seed 恰好一条样本**，候选池 5 张抽 3 张全是干净干扰项。
prompt 仍由 **SAGE 自己的 `NavDataset` 生成**，我们不写判据也不写 prompt。

⚠ **这是诊断集，永远不要混进训练数据**（seed json 里有 `probe_arm` 标记，manifest 可追溯）。

---

# PART 2 · 任务

## A · 自测 + 用新闸门重判卡 24

```bash
conda activate szxnzero
cd "$NAVFORGE_REPO/code"
python -m tools.stage_a.probe_nav_reward --selftest --sage-root "$SAGE_ROOT"   # 24/24
python -m tools.stage_a.make_probe_set   --selftest                            # 14/14

for c in D1 D2 D3; do
  python -m tools.stage_a.probe_nav_reward --sage-root "$SAGE_ROOT" \
    --responses "$NAVFORGE_WORK/c24_rollouts_${c}_train.jsonl" \
    --out "$NAVFORGE_WORK/c25_rejudge_${c}.json"
done
```

**回执写**：三格的**索引直方图**、**按 GT 索引分层的准确率**、新判级。

## B · 把量程放开：106 个 prompt × n=8，**纯推理**

**不训练** —— 只要 rollout。用 vLLM（或训练脚本里 `max_steps=0` / 只跑 generation
那一段）对 **train 全部 106 条**各采 8 条：**848 条 rollout、106 个组**，
CI 宽度从 0.65 压到 ≈0.19。

**硬要求**：
- **不算梯度、不更新参数、不存 checkpoint**（这是"不放量训练"红线的边界，别越）
- rollout 落盘带 **真 `group_id`**（同 prompt 的 8 条同一个 id）

```bash
python -m tools.stage_a.probe_nav_reward --sage-root "$SAGE_ROOT" \
  --responses "$NAVFORGE_WORK/c25_sweep_train.jsonl" \
  --out "$NAVFORGE_WORK/c25_sweep.json"
```

**回执写**：组数、有效组比例 **及其 CI**、索引直方图、按 GT 索引分层准确率、判级。

## C · ★ 关键分叉：送分题两臂

```bash
python -m tools.stage_a.make_probe_set \
  --src "$NAVFORGE_WORK/CG-DATA-Holodeck" \
  --out-root "$NAVFORGE_WORK/probe" --max-per-seed 4 \
  --out "$NAVFORGE_WORK/c25_probe_manifest.json" 2>&1 | tee "$NAVFORGE_WORK/c25_probe.txt"
```

若 `easy 臂` 条数为 0：**停下回传诊断表**（多半是 seg 标签里根本没有 objectgoal ——
目标太小或太远。那本身就是个重要发现：**训练数据里正确答案根本没拍到目标**）。

造出来之后，对两个目录**各跑一次纯推理**（同一套超参，`n=1` 即可，
每条题只需一个答案），然后：

```bash
for arm in easy null; do
  python -m tools.stage_a.probe_nav_reward --sage-root "$SAGE_ROOT" \
    --responses "$NAVFORGE_WORK/c25_probe_${arm}.jsonl" \
    --out "$NAVFORGE_WORK/c25_probe_${arm}.json"
done
```

**回执写**：`acc(easy)`、`acc(null)`、**差值**、两臂各自的索引直方图。

**判读（写死，别临时改）**：

| 差值 | 结论 | 卡 26 走哪条 |
|---|---|---|
| **≤ 0.10** | 模型没在看图 | 修图文对齐 / 图序 / prompt —— **不是加数据** |
| **> 0.25** | 模型看得见 | SFT 暖启 + 降噪 |
| 0.10 ~ 0.25 | 说不清 | 扩大 probe 条数再测一次 |

## D · 图序对照（只在 C 判为"没在看图"时做）

同一批 easy 题，**把候选图的顺序打乱重跑一次**（文本不动，只换图的排列）。

* 模型答案跟着**图**走 ⇒ 它在看图，只是有强位置先验 ⇒ prompt 可救
* 答案跟着**位置**走（还是恒答 0）⇒ 图根本没进到决策里 ⇒ 查 processor 的图文交错

**回执写**：打乱前后答案一致率，以及"答案跟位置"vs"答案跟图"的条数。

## E · 回写周志

`§33.48` 记三件：Controller 换房复用（38–69 s/栋）、卡 24 的量程问题与我的判据漏洞、
本卡 C 的判读结果。**idea.md `§9.1 ⑥` 那一行按 C 的结论更新。**

---

# PART 3 · 做完 A–E 就停

```
❌ 不放量生成场景 —— PI 会单独发话
❌ 不真的开训（B/C/D 全是纯推理：不算梯度、不存 checkpoint）
❌ 不把 probe 目录混进训练数据
❌ 不为了让数字好看去改闸门阈值
```

---

# PART 4 · 回执模板

```markdown
## 执行卡 25 · 回执

### A · 自测 + 重判卡 24
- probe_nav_reward __/24 ｜ make_probe_set __/14
| 格 | 索引直方图 | GT 索引 0 的 acc | GT 索引 1 的 acc | 新判级 |
|---|---|---|---|---|

### B · 106 prompt × n=8 纯推理
- 组数 __ ｜ 有效组比例 __ ｜ **CI [__, __] 宽 __**
- 索引直方图 __ ｜ 索引熵 __ bits
- 按 GT 索引分层 acc：__
- 判级 __ ｜ 用了多少 GPU 时间 __

### C · ★ 送分题两臂
- easy __ 条 ｜ null __ 条 ｜ 可用源 seed __/__
- **acc(easy) = __ ｜ acc(null) = __ ｜ 差值 = __**
- 两臂索引直方图：easy __ ｜ null __
- **判读 = 没在看图 / 看得见 / 说不清** = ____

### D · 图序对照（C 判"没在看图"才做）
- 打乱前后答案一致率 __ ｜ 跟位置 __ 条 ｜ 跟图 __ 条

### E · 周志
- §33.48 已写 ✅ ｜ idea.md §9.1 ⑥ 已更新 ✅

### 打包检查
- grep -r 'sk-' code/: __
```

---

# PART 5 · 红线

1. **key 不进任何文件**；发日志前 `grep -R 'sk-'`，命中先撤销。
2. **不放量生成** —— PI 已明确。
3. **不放量训练** —— 本卡全部是纯推理；**一旦要算梯度就停下问 PI**。
4. **不动 `group_of` / 冻结先验表**（sha256 `48cd8df1…`）。
5. **不改 SAGE、不改 Holodeck 源码** —— overlay 只在 `verl_patch/build/` 组装。
6. **任何进入模型上下文的文本一律英文**（G4）。
7. **只在 `szxnzero` 里装包，不动 base。**
8. **不提交、不推送。**
