# 第 1 轮 · 传给 A100 · 训练 + 评测

> **两臂各训一次，然后三个 π 在 held-out 18 场景上各评一次。**
> 两臂**绝不合并** —— 合了就分不清哪条样本属于哪臂，整个对照作废。

---

## 0 · 包里有什么

```
arm_D/CG-DATA-HD-D-train   30 栋 / 2259 帧      → 训 π_D
arm_D/CG-DATA-HD-D-val      7 栋 /  492 帧
arm_R/CG-DATA-HD-R-train   30 栋 / 2241 帧      → 训 π_R
arm_R/CG-DATA-HD-R-val      7 栋 /  447 帧
arm_D/clusters_D.json      D 臂 5 条 recipe（诊断驱动）
arm_R/clusters_R.json      R 臂 5 条 recipe（不看失败）

eval_split.json            ★ discovery 18 / held-out 18 场景名单
arm_check.json             双臂可比性核对（PASS）
arm_filter.json            排除记账（生成 50/50 → 最终 37/37 exactly matched）
render_verify.json         渲染验收数
EXCLUSION_RULES.md         排除规则冻结清单
0001-sage-navdataset-global-choice-index.patch
```

---

## 1 · ★ 先打补丁，不打后面全白干

```bash
cd $NAVFORGE
git apply patches/0001-sage-navdataset-global-choice-index.patch
grep -n "choice_index" SAGE/Evolution/verl/utils/nav_dataset.py | head
```

`NavDataset` 原代码先 `random.shuffle`，**随后按 Frontier/Memory 分组并各自
`enumerate` 重新从 0 编号** —— 答案若是该组唯一成员就**恒为 Image 0**。

卡 37 实据：`lift_given_category` 两个都是 **0.0** ⇒ "选哪个 frontier"等于没在训，
四轮训练结论因此全部作废。

**验收**：`probe_nav_reward` 的 `gt_index_hist` 四个索引接近均匀。

---

## 2 · 数据落位

```bash
tar xzf navforge_r1_upload.tar.gz -C $WORK
# 目录名必须含 CG-DATA —— data_loader.py:64 靠这个字符串分流到 NavDataset，
# 不含就走错读取器，★ 照样吐样本一条不少，但全是错的
ls $WORK/upload_r1/arm_D/CG-DATA-HD-D-train | head -3
```

SAGE 会**忽略你的切分自己按 md5 重切**（`nav_dataset.py:58-66`，默认 `val_ratio=0.2`）。
**拆两个目录分别实例化，不用改 SAGE**：

```
CG-DATA-HD-D-train  →  NavDataset(..., split='train', val_ratio=0.0)
CG-DATA-HD-D-val    →  NavDataset(..., split='val',   val_ratio=1.0)
```

---

## 3 · ★★ 两臂训练必须完全对称

```
模型        Qwen3-VL-2B-Instruct   ★ 两臂都从裸模型起，不接任何 checkpoint
算法        GRPO（verl）
reward      SAGE/Evolution/examples/reward_function/nav_v1.py:compute_score
rollout.n   ≥ 4（红线，不许为省显存降）
temperature 1.0
```

**除了训练数据目录，两臂的一切参数必须逐字相同** ——
步数、batch、seed、早停、学习率。**任何不对称都会让 D vs R 无法归因。**

> `rollout.n ≥ 4` 是红线：GRPO 优势是组内算的，n=2 时一组只有两条轨迹，
> 优势非 +1 即 −1，梯度基本是噪声。真跑不动就减 batch、减步数，**别减 n**。

显存不够按此顺序（大头是图像 token 不是 rollout 条数）：
`max_pixels → 256*28*28` ｜ `gpu_memory_utilization=0.3` ｜ `param_offload` ｜ `bfloat16` ｜ LoRA。

`train_log.json` 的 `steps_completed` **必须从 verl 真实输出取、顶层给出、不许手写**
（卡 36 手写 0 而实际是 `global_step_68`，两边对着假数字讨论了一轮）。

---

## 4 · ★ 评测：只在 held-out 18 场景上报数

`eval_split.json` 里的 `heldout` 是论文主表的唯一来源。

```
discovery 18   π_0 在这里失败 → 归因 → 造场景 → 训练
               ⇒ 课程是针对这些房子的失败造的，涨分可能只是押题
held-out  18   全程只评测，课程从没见过这里的失败
               ⇒ ★ 涨分才说明机制泛化
```

**三个 π 各评一次**，两组都报（对比本身是结果）：

```
π_0（裸 Qwen3-VL-2B）   已有基线：全 36 场景 SR 0.295 / success_by_distance 33.45 / SPL 19.16
π_D（D 臂训后）
π_R（R 臂训后）
```

★ **分任务类型报**：`object / description / image` 三类各一行。
本轮训练数据 **100% 是 object 类**（GOAT 评测是 99/91/88 三类均分），
所以总 SR 的变化很可能被另两类稀释 —— 不分类型就说不清。

> 诚实边界：第 1 轮的 recipe 已基于全部 36 个场景生成，故本轮 held-out
> 仅排除"课程直接针对这些房子"这一层，**不能声称完全干净**。
> 第 2 轮起归因只用 discovery 组，held-out 彻底干净。

---

## 5 · 回传

```
train_log_D.json / train_log_R.json     ★ steps_completed 从 verl 真实输出取
rollouts_D.jsonl / rollouts_R.jsonl     每行带 response / ground_truth / group_id /
                                        house_id / objectgoal / all_2d_labels
probe_D.json / probe_R.json             probe_nav_reward 的诊断量
eval_pi0/D/R_heldout.json               ★ held-out 18 场景的 SR/SPL，分任务类型
eval_pi0/D/R_discovery.json             discovery 18 场景（对照用）
checkpoint                              ★ 只传权重不传优化器状态（4 GB vs 50 GB）
```

**★ 必报 `effective_group_rate`**（`probe_nav_reward` 出）：
卡 37 是 **0.0403** —— 248 组里 238 组奖励全同 ⇒ 优势恒 0 ⇒ 无梯度。
**若仍 < 0.10，停下报告，不要继续加训** —— 那说明在 0 梯度上空转。

---

## 6 · 已知数据缺陷（如实记录，不影响开训）

| # | 问题 | 影响 |
|---|---|---|
| 1 | **训练数据 100% 是 object 类**，评测有 object/description/image 三类 | 总 SR 会被稀释 ⇒ **必须分类型报** |
| 2 | 两臂目标词表几乎不重叠（Jaccard 0.17，D 42 类 / R 39 类，交集 12） | 差异可能部分来自"练了哪些物体"而非"练了哪种场景" |
| 3 | 跨 seed 帧冗余不对称：D 13.7% / R 6.2% ⇒ 有效帧 D 2375 vs R 2522 | 名义 D 帧更多，**有效帧反而更少** |
| 4 | `scene_graph_text` 覆盖率 ~45% | 空视角本该没有，但偏低，待查 |

前三条都在"如实报告"范围内，不阻塞训练。

---

## 红线

1. 失败标签只来自仿真器执行，**Agent 诊断绝不充当真值标签**
2. `regret_m` 只能由模拟器 + oracle 算，不许从答对答错反推
3. SAGE 的改动必须走 `patches/`、具名、可撤、经 PI 批准
4. 进模型上下文的文本一律英文
5. key 不进任何回传文件
6. **不自主放量、不自主追加训练轮次、不自主改两臂参数**
7. **★ 两臂不许合并，不许只训 D**
