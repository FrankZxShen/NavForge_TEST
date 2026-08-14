# NavForge 渲染+训练 · 执行规则（2026-08-14）

给要在控制台里手动敲命令跑这条流水线的人看，不假设你看过对话记录。配套文件：
`navforge_pipeline.sh`（可执行脚本）、`NAVFORGE_RENDER_TRAIN_SUMMARY.md`（方法+代码清单+踩坑，更偏"为什么这么设计"）。这份文档偏"敲什么命令、按什么顺序、出了什么情况怎么办"。

---

## 0. 前提：仓库/数据在哪

```
NavForge_TEST/       git 仓库，渲染+训练相关代码在 code/tools/stage_a/，补丁在 patches/
SAGE_Pro/             git 仓库，独立于 NavForge_TEST，训练用的 verl/GRPO 栈在 SAGE/Evolution/
navforge_work/        所有中间产物+输出的工作目录（$WORK）
navforge_pipeline.sh  一键/分阶段执行脚本
```

数据包（77 栋 Holodeck 场景+资产，484MB）和底模（Qwen3-VL-2B-Instruct，~4.4GB）是单独的大文件，
不在代码仓库里，见 §6。

---

## 1. 第一步：导出路径变量

`navforge_pipeline.sh` 顶部的默认值是 `$HOME/xxx`，**在本机（H100）这台机器上 `$HOME`
（`/home/joey_tr`）和数据实际所在的 `/mnt/data/joey_tr/zhixuan` 不是一回事**，默认值对不上，
必须先手动覆盖：

```bash
export NAVFORGE=/mnt/data/joey_tr/zhixuan/NavForge_TEST
export SAGE_ROOT_PARENT=/mnt/data/joey_tr/zhixuan/SAGE_Pro
export WORK=/mnt/data/joey_tr/zhixuan/navforge_work
export PACK_TAR=/mnt/data/joey_tr/zhixuan/data/Train_DATA/navforge_upload_2026-08-13.tar.gz
export MODEL_PATH=/mnt/data/joey_tr/zhixuan/models/Qwen3-VL-2B-Instruct
export EXPERIMENT_NAME=换一个还没用过的名字   # ★ 见 §4，同名会被保险丝拦下

cd /mnt/data/joey_tr/zhixuan   # navforge_pipeline.sh 放这里
```

**搬到别的机器上**：把上面五个路径换成新机器上的真实路径就行，脚本其余部分不用改。

**不导出直接跑 `bash navforge_pipeline.sh`（不带参数）会怎样**：等价于跑 `all`
（`envs→unpack→patch→corpus→render→postprocess→gate→train`），但因为 `$NAVFORGE` 默认解析到
一个不存在的路径，会在 `stage_envs` 的 `pip install -r "$NAVFORGE/requirements-thor-env.txt"`
这一步就因为文件不存在而报错退出（脚本开头 `set -euo pipefail`，一步出错整体终止）。
副作用很小——只会在 `$HOME` 下建一个空的 `navforge_work/` 目录，不会碰任何真实数据。**结论：
不导出变量直接跑是安全的，但没用，会在几十秒内失败退出。**

---

## 2. 完整流程：分阶段命令（按顺序）

```bash
# 1. 两个 conda env（thor-render py3.10 渲染 / szxnzero py3.9 训练）——本机已经装过，可跳过
bash navforge_pipeline.sh envs

# 2. 解包+校验数据包（sha256 对不上会直接停，见 §5）
bash navforge_pipeline.sh unpack

# 3. 打两个必打的 SAGE 补丁（不打：要么训练结论作废，要么 step0 就崩，见汇总文档 §2）
bash navforge_pipeline.sh patch

# 4. 房子入库（内容寻址，重复跑不会重复入库，安全）
bash navforge_pipeline.sh corpus

# 5. 渲 CG-DATA（主要耗时，3-5h；会覆盖 $WORK/CG-DATA-HD-{train,val}，渲完记得备份再进下一轮）
bash navforge_pipeline.sh render

# 6. 后处理：挪走起点可见目标的样本 + 建闸门用的索引 + 改名绕开 SAGE 自己的 train/val 重切
bash navforge_pipeline.sh postprocess

# 7. 闸门：五项（disjoint/n_val_houses/goal_balance_ok/top_goal_share/contradictions）
#    不全过就停，不要往下走
bash navforge_pipeline.sh gate

# 8a. 冒烟：前台跑固定步数，先确认能跑通再放量
TRAIN_MAX_STEPS=20 bash navforge_pipeline.sh train

# 8b. 正式规模训练：后台看门狗，wall-clock 硬上限（默认 20h）+ 崩溃自动重启
bash navforge_pipeline.sh train_watchdog
```

也可以 `bash navforge_pipeline.sh all` 整跑（1-7 步 + 前台 `train`，不含 `train_watchdog`，
因为看门狗是后台长跑的，接进顺序链没有意义）。

---

## 3. 训练进行中/结束后怎么看、怎么停

```bash
cat  $WORK/watchdog_status.txt      # 覆盖式快照：当前 step、最佳 val_reward、进程存活状态
tail -f $WORK/watchdog_report.log   # 追加式时间线：启动/重启/停止的完整记录
touch $WORK/STOP_TRAINING           # 人工叫停，watchdog 下一次检查循环（≤5min）会优雅退出
```

`steps_completed` 只认 `$WORK/checkpoints/$EXPERIMENT_NAME/checkpoint_tracker.json` 里的
`last_global_step`/`best_val_reward_score`，不要手写、不要信训练日志里滚动的进度条数字
（那个只是当前 batch 的实时百分比，不是全局 step）。

**输出模型**在 `$WORK/checkpoints/$EXPERIMENT_NAME/global_step_<N>/actor`。

---

## 4. 保险丝：每轮必须从裸模型重头训

`stage_train`/`stage_train_watchdog` 起跑前会自动跑 `_assert_fresh_round`，拦两件事：

1. `$MODEL_PATH` 必须是个真的 HF 模型目录（有 `config.json`）——防止手滑把它指向了某个
   checkpoint 目录，导致"重头训"变成"接着训"。
2. `$WORK/checkpoints/$EXPERIMENT_NAME` 必须是空的/不存在——**同一个 `EXPERIMENT_NAME`
   只能用一次**，已经非空会直接报错退出，不会静默续训。想跑新一轮，换一个新的
   `EXPERIMENT_NAME` 就行。

（例外：`train_watchdog` 自己的崩溃自动重启，是在*同一轮*训练内部靠 verl 的
`find_last_checkpoint=true` 恢复，跟"跨轮不许接 checkpoint"不冲突——那是同一个 run 被打断
后接着跑完，不是另起一轮。）

---

## 5. 数据包相关的两个开关

- `PACK_SHA256`：默认是这批 77 栋数据包的哈希，硬编码在脚本里。**换了新数据包**，`unpack`
  阶段会因为校验和对不上直接报错停下。要么：
  ```bash
  export PACK_SHA256=$(sha256sum 新包.tar.gz | awk '{print $1}')
  ```
  要么临时应急 `export SKIP_PACK_SHA_CHECK=1` 跳过校验。
- `CORPUS_TAG` / `CORPUS_TAGS_INCLUDE`：`corpus` 阶段入库时打的标签 / `render` 阶段生成
  train-val 切分时只取哪些标签的房子（冒号分隔）。多轮/多臂实验靠这两个变量区分场景来源，
  见 §7。

---

## 6. 需要额外准备、不在代码仓库里的东西

| 内容 | 本机路径 | 大小 | 来源 |
|---|---|---|---|
| 场景+资产包 | `data/Train_DATA/navforge_upload_2026-08-13.tar.gz` | 484MB | mac 侧 Holodeck 生成，`scene_pack check` 校验用 |
| 底模 | `models/Qwen3-VL-2B-Instruct/` | ~4.4GB | 也可从 ModelScope/HF 重新下载同名模型替代 |

新机器上要么把这两样拷过去，要么自己重新生成/下载。

---

## 7. 多轮/多臂实验（π_D / π_R / π_1→π_2→π_3）

设计要求：π_N 是"场景集合"的纯函数——每一轮永远从裸模型重头训，涨分是场景的功劳不是训练
时长的功劳。三个变量 + 一个 `merge` 阶段，不用改代码：

```bash
# π_D：D 臂
export CORPUS_TAG=D_arm CORPUS_TAGS_INCLUDE=D_arm EXPERIMENT_NAME=pi_D
bash navforge_pipeline.sh unpack corpus render postprocess gate
bash navforge_pipeline.sh train_watchdog

# π_R：R 臂，换标签换实验名，其余一样
export CORPUS_TAG=R_arm CORPUS_TAGS_INCLUDE=R_arm EXPERIMENT_NAME=pi_R
bash navforge_pipeline.sh unpack corpus render postprocess gate
bash navforge_pipeline.sh train_watchdog

# π_1→π_2：累计轮次，每轮换新 PACK_TAR/CORPUS_TAG，渲完用 merge 合并历史轮次
export CORPUS_TAG=D_round1 CORPUS_TAGS_INCLUDE=D_round1 EXPERIMENT_NAME=pi_1
bash navforge_pipeline.sh unpack corpus render postprocess gate
bash navforge_pipeline.sh train_watchdog   # π_1 = 裸2B ← D轮1

export PACK_TAR=/path/round2.tar.gz CORPUS_TAG=D_round2 CORPUS_TAGS_INCLUDE=D_round1:D_round2
bash navforge_pipeline.sh unpack corpus render   # 只渲轮2新增的房子
MERGE_SRC="$WORK/CG-DATA-HD-train:轮1的CG-DATA-train备份" \
  MERGE_OUT="$WORK/rounds/D/cumulative_r2/CG-DATA-train" bash navforge_pipeline.sh merge
# val 同理 merge 一份
export TRAIN_DATA_DIR="$WORK/rounds/D/cumulative_r2/CG-DATA-train" \
       VAL_DATA_DIR="$WORK/rounds/D/cumulative_r2/CG-DATA-val" EXPERIMENT_NAME=pi_2
bash navforge_pipeline.sh postprocess gate
bash navforge_pipeline.sh train_watchdog   # π_2 = 裸2B ← D轮1+D轮2，重头训，不接 π_1
```

详细版（含每个变量的完整解释）见 `NAVFORGE_RENDER_TRAIN_SUMMARY.md` §10。

---

## 8. 训练结束后的清理：GPU 孤儿进程（2026-08-14 实测踩过）

**渲染阶段用的 `thor-CloudRendering`（ai2thor Unity 进程）有已知内存泄漏**：偶尔渲完一栋房子
后进程没有正常退出，变成 `PPID=1` 的孤儿，一直占着 GPU 显存不放，`nvidia-smi` 里可能显示
一个 `[Not Found]` 的僵尸 PID 占着几百到几千 MiB。排查/清理步骤：

```bash
nvidia-smi                          # 看 Memory-Usage 是不是比预期高
fuser -v /dev/nvidia0 /dev/nvidia1  # 找真正占着设备句柄的 PID
ps -p <那个PID> -o pid,ppid,etime,cmd   # 确认是 thor-CloudRendering、PPID=1（孤儿）
kill -TERM <PID>; sleep 5; kill -0 <PID> 2>/dev/null && kill -KILL <PID>
```

**每次渲染阶段结束后、开训前都建议看一眼 `nvidia-smi`**，别让上一轮渲染的孤儿进程偷偷吃着显存。

---

## 9. 红线（不要碰）

- 房子只从 `corpus list --tag` 取，不许直接 glob 目录（内容寻址+只追加设计，glob 会拿到被污染的现场）。
- 不手改 `SAGE/Evolution` 源码，改动只能走 `patches/`，具名、可撤、经批准。
- `reference_body.py`（冻结执行体）不能改，sha256 校验。
- `regret_m`/失败标签必须来自仿真器真实执行，不能从"答对答错"反推。
- 渲染时别同时训练（vLLM 默认预占 60% 显存，是崩溃的常见主因）。
