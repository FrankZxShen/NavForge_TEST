# SAGE 补丁集

> `GOALS.md` 红线第 7 条原文是「**不改 SAGE 源码**」。
> 该红线的目的是**防止我们悄悄改动训练器导致结果不可复现、不可与 SAGE 原版对比**。
> 因此这里的规矩不是"不许改"，而是：**改动必须具名、可见、可撤、带理由，并经 PI 批准。**
> 直接埋在 47 MB 的 `SAGE/` 目录里、只有 git diff 才看得见的改动，是被禁止的那一种。

| 补丁 | 状态 | 批准 |
|---|---|---|
| `0001-sage-navdataset-global-choice-index.patch` | **已应用** | **PI 2026-08-11 批准** |
| `0002-sage-ray-trainer-save-step-freq.patch` | **已应用** | **PI 2026-08-13 批准** |

---

## 0001 · NavDataset 全局候选编号

### 病症

`NavDataset.__getitem__` 先 `random.shuffle(candidates)`，**随后**按 Frontier / Memory
分组并**各自 `enumerate` 重新从 0 编号**：

```python
random.shuffle(candidates)                    # 洗牌
...
for i, img in enumerate(frontier_imgs):       # ← 组内重新从 0 编号，洗牌被抹掉
    ... f"Frontier Image {i}" ...
```

⇒ **答案若是所在组的唯一成员，展示编号恒为 0。** 前面的 shuffle 完全失效。

### 后果（卡 36–37 的全部异常都由它解释）

| 现象 | 出处 |
|---|---|
| `ground_truth` 只有 `Frontier Image 0` / `Memory Image 0` 两种取值，442/442 | 卡 37 |
| `Memory.gt_index_hist = {0: 221}` 全部落在 0 | 卡 37 |
| **两个 `lift_given_category` 都是 0.0** —— 类别选对后索引选择与瞎猜一致 | 卡 37 |
| 最后一轮仍偏斜 `{0:231, 1:151, 2:51, 3:9}`（均匀应各 ~110） | 卡 37 续办⑦ |

**"选哪个 frontier"是本项目唯一要训的东西，而这个 bug 让它恒为第一个选项。**
在此之前四轮的训练结论因此全部作废。

### 修法

保留 shuffle 的结果作为**全局 0–3 候选 ID**（`choice_index`）；
分组只改变**展示区块**，不再重新编号。展示与 `ground_truth` 使用**同一个** `choice_index`，
所以标签与展示不会错位。prompt 的说明文字同步改为
"the global candidate index printed next to that image"。

### 修后实测（1322 个样本，直接抽样 SAGE 最终 prompt 生成路径）

| GT 索引 | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| 数量 | 342 | 315 | 356 | 309 |
| 占比 | .259 | .238 | .269 | .234 |

均匀期望 330.5；`n_distinct_gt = 4`；`top_index_share = 0.2693`。

### 影响面（论文里必须声明）

- **改动范围**：只改展示编号与 prompt 说明文字。**不碰**训练逻辑、reward、样本量、切分。
- **可比性**：我们的结果**不再与 stock SAGE 逐位可比**，论文需声明使用了带此补丁的 SAGE。
- **建议**：这是 SAGE 上游的真 bug，值得提 issue / PR。

### 撤销

```bash
git apply -R patches/0001-sage-navdataset-global-choice-index.patch
```

---

## 0002 · RayPPOTrainer 引用了两个不存在的字段（存档步频 + 存档上限开关）

同一批"改名没改全"的死代码，一次调试里连续踩中两次，合并进一个补丁。

### 病症 ①：存档步频

`ray_trainer.py` 两处都这样算存档步频：

```python
save_step_freq = (
    self.config.trainer.save_step_freq   # ← TrainerConfig 里从没定义过这个字段
    if self.config.trainer.save_step_freq > 0
    else self.config.trainer.save_freq   # schema 里真实存在的字段
)
```

`config.py` 的 `TrainerConfig` 只有 `save_freq`，`save_step_freq` 不存在。
三元表达式**求值顺序是先算条件**，`self.config.trainer.save_step_freq`
在判断“是否 > 0”之前就先被访问，直接 `AttributeError`。**不是没配置，是这个字段压根没有。**

**后果**：Ubuntu 2026-08-13 首次实测：GRPO 训练 step 0 的 rollout / 算 log-prob / policy update
全部正常跑完，**卡在这一步的存档判断上整个进程崩溃**——`self.config.trainer.save_freq`
不管传成多少都救不了，因为程序永远到不了那个分支。在这条修之前，**这套 SAGE Evolution 栈
上的任何训练跑不过 1 步**。

**修法**：两处三元表达式直接简化成 `save_step_freq = self.config.trainer.save_freq`。
`save_step_freq` 这个名字在代码库其余任何地方都不出现，是不完整改名留下的死代码，
删掉没有别的副作用。

### 病症 ②：存档上限开关

`_save_checkpoint()` 里：

```python
if not self.config.trainer.disable_save_limit:   # ← 同样没在 TrainerConfig 里定义过
    remove_obsolete_ckpt(..., self.config.trainer.save_limit)
```

`config.py` 只有 `save_limit: int = -1`（-1 表示不限），没有 `disable_save_limit`。
补上 0002①之后训练真的能跑到第一次存档（`save_freq=5` 触发的第 5 步），
**接着在这一行炸第二次**。

**修法**：改成 `if self.config.trainer.save_limit > 0:`，语义与 `save_limit=-1` 表示
"不限"的既有约定完全一致。

### 影响面

- **改动范围**：只改两处取值/判断逻辑，不碰存档本身的触发/写盘/清理逻辑，不碰训练算法。
- **可比性**：不影响任何已发表结果的可比性——之前没人能跑过 step 0，这两条以前都不可能被触发过。

### 撤销

```bash
git apply -R patches/0002-sage-ray-trainer-save-step-freq.patch
```
