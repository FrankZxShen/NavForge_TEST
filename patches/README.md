# SAGE 补丁集

> `GOALS.md` 红线第 5 条：**对 SAGE 的改动必须具名、可见、可撤、带理由。**
> 直接埋在 47 MB 的 `SAGE/` 目录里、只有 git diff 才看得见的改动，是被禁止的那一种。

---

## 两台机器，两条独立补丁线

```
patches/mac/     mac 侧（生成端：造场景、渲 CG-DATA、归因）
patches/a100/    A100 侧（训练端 + 评测端）★ 当前实验实际部署的那套
```

**两边各自独立编号，同一个号指不同东西**，不要混用：

| 号 | `mac/` | `a100/` |
|---|---|---|
| 0006 | skip-throwaway-step-frames | pre-split-val-ratio |
| 0007 | vlm-endpoint-from-env | eval-greedy-decoding |
| 0008 | eval-deterministic-sampling | log-effective-group-rate |

`0001` / `0002` / `0004` / `0005` 两边同名同物（`0004`、`0005` 已验证逐字节相同）。

> 说「打了 0008」必须带上目录名，否则有歧义。

`SAGE/` 目录本身保持上游原样，**不预先应用任何补丁**——
每台机器按自己那套 `git apply`，可用 `git apply -R` 逐条回退。

---

## `patches/a100/` —— 当前部署状态

2026-08-20 由 A100 实际文件 diff 核实，非手写。

| 补丁 | 作用 | 状态 |
|---|---|---|
| `0002-sage-decision-recorder` | 5 个钩子，落 `decisions.jsonl` / `episodes.jsonl` | ✅ 已应用 |
| `0004-sage-navdataset-prompt-parity-with-eval` | 训练 prompt 对齐评测（取代 mac 0001） | 训练侧 |
| `0005-sage-nav-reward-require-object-index` | reward 认 `Memory Image i, Object j` 格式 | 训练侧，须与 0004 同打 |
| `0006-sage-pre-split-val-ratio` | `-train` 全当 train、`-val` 全当 val | ✅ 已生效 |
| **`0007-sage-eval-greedy-decoding`** | `temperature 1.0 → 0` | ❌ **未应用** |
| `0008-sage-log-effective-group-rate` | 有效步数统计 | ✅ 已生效 |
| `0009-sage-difficulty-keep-list` | 难度筛 keep-list | ✅ 已生效（⚠ 见下） |
| `0010-sage-eval-all-episodes` | `--split 0` 跑满 10 ep | ❌ 未应用 |
| `0011-sage-navdataset-drop-pixel-values-from-return` | 省显存 | ✅ 已生效 |
| `0012-sage-online-filter-span-criterion` | 在线过滤按 reward span 判 | ✅ 已生效 |
| `0013-sage-frame-saving` | 候选帧存 256×256（改 `sage_recorder.py`，**不在 SAGE 内**） | ✅ 已应用 |
| `0014-sage-viz-tolerate-missing-frame` | 调试图缺帧不再崩进程 | ✅ 已应用（2 处） |
| `0015-sage-choice-parser-first-line-only` | 防小模型复述示例被误判 | ❌ 未应用 |
| `0016-sage-memory-delay-one-step` | **PI 红线**：本步新建 Memory 本步不可见 **+ 索引修正** | ✅ 已应用 |
| `0017-sage-viz-tolerate-pruned-objects` | 物体被去噪删除后画图不再 KeyError | ✅ 已应用（2 处） |
| **`0018-verl-match-effective-steps`** | `trainer.target_effective_steps`：累计有效步数达标即停 | ❌ **未应用** |

### `0018` 的两条前置（2026-08-21 实测）

改的是 `SAGE/Evolution/verl/trainer/{config,ray_trainer}.py`。**对原版 `SAGE/` 打不上**，
`git apply --check` 报 `patch does not apply`，原因有二：

1. **依赖 `0008`** —— 第一处 hunk 的上下文 `metrics["train/effective_group_rate"] = …`
   由 `0008` 引入。本地先打 `0008` 后，这一处就过了。
2. **依赖 A100 上一处没有补丁的改动** —— 第三处 hunk 的上下文含 `print(f"[early-stop] {e}")`
   和 `release_rollout_engine()`。`early-stop` 在原版 SAGE 里**零命中**，
   `patches/a100/` 里也**没有任何补丁产生它**。它是 A100 上的一处未记录改动。

⇒ **`0018` 只能在 A100 上应用**，且必须先 `git apply --check` 确认。
⚠ 那处 `[early-stop]` 违反红线第 5 条（改动必须具名可见），应当补一个补丁把它固化下来。

**验收**：`grep -n target_effective_steps SAGE/Evolution/verl/trainer/config.py` 有命中；
训练日志出现 `train/cum_effective_steps`；达标时打印 `[r1c] 累计有效步数 … 停止训练`。

`0016` / `0017` 由实际文件 diff 固化，已验证可对原版 `SAGE/` 干净应用（`git apply --check` 通过）。

### ⚠ 两条已知缺陷

**`0007` 未应用** ⇒ 评测仍是 `temperature=1.0, top_p=0.95` 的随机采样。
实测同一个 π_0 两次评测差 **2.2pp**（43.17% → 41.01%）——
**任何小于 ~2.2pp 的策略间差异都读不出来**，`EVAL_PROTOCOL.md §1` 的确定性验收从未生效。

**`0009` 传不过去** ⇒ `NavDataset.__getitem__` 每次重抽干扰项，
被筛中「有梯度」的组在训练时**约 72% 没有梯度**。`0012` 的在线过滤是第二道防线。

---

## `patches/mac/`

| 补丁 | 作用 | 备注 |
|---|---|---|
| `0001-sage-navdataset-global-choice-index` | 修「答案恒为 index 0」 | 被 `0004` 取代（改索引口径引入新错配） |
| `0002-sage-decision-recorder` | 决策记录器 | 与 a100 同物 |
| `0004` / `0005` | prompt parity + reward | 与 a100 同物，须一起打 |
| `0006-sage-skip-throwaway-step-frames` | 不写每步 1280×1280 帧 | ⚠ **已废弃** —— 与「`save_visualization` 必须保持 true」冲突 |
| `0007-sage-vlm-endpoint-from-env` | 端点读环境变量 | 同一意图在 A100 的 `src/const.py` 中已生效 |
| `0008-sage-eval-deterministic-sampling` | 确定性采样 | 与 a100 的 `0007-eval-greedy-decoding` 同一意图 |

---

## 加新补丁的规矩

1. 放进对应机器的目录，**不要跨目录复用编号**
2. 在本文对应表格加一行：**病症 / 改法 / 影响面 / 验收方式**
3. 验收必须可执行（一条命令，或 `--selftest`）
4. `git apply --check` 对原版 `SAGE/` 通过才算数
