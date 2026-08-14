# NavForge 渲染+训练 代码打包说明

本机（H100，网络无法直连 GitHub）打包，供你下载后在本地机器上 `git push` 到 GitHub。

## 包里有什么

解压后三个顶层目录：

```
NavForge_TEST/                  ← 完整 git 仓库（含 .git，已配好 origin）
SAGE_Pro/                       ← 完整 git 仓库（含 .git，已配好 origin）
navforge_render_train_extras/   ← 本次新增、还没进 git 的东西
```

### 1. `NavForge_TEST/`

已有 GitHub 远程 `https://github.com/FrankZxShen/NavForge_TEST.git`，当前分支
`navforge/full-snapshot-2026-08-13`（HEAD `15e1427`）。渲染+训练相关代码在
`code/tools/stage_a/`（`corpus.py`/`thor_render_poses.py`/`derive_facts.py`/
`probe_nav_reward.py`/`scene_pack.py`）+ `patches/`（两个必打的 SAGE 补丁）。

**⚠ 有未提交改动**（我没有替你提交，原样打包）：

```
 M code/tools/stage_a/thor_render_poses.py
 M patches/README.md
?? patches/0002-sage-ray-trainer-save-step-freq.patch
```

到本地后自己 `git status` 看一眼、决定要不要 commit。**本地上传步骤**：

```bash
cd NavForge_TEST
git status                     # 先看一眼上面这三处改动
git add -A && git commit -m "..."   # 如果要带走这次改动
git push origin navforge/full-snapshot-2026-08-13
```

### 2. `SAGE_Pro/`

已有 GitHub 远程 `https://github.com/FrankZxShen/SAGE_Pro.git`。训练用的 verl/GRPO
栈在 `SAGE/Evolution/`（`patches/` 里那两个补丁就是打在这里的 `SAGE/Evolution/verl/`
下面）。**训练时实际用的 `SAGE_ROOT` 是这一份，不是 `NavForge_TEST/SAGE/` 那份内嵌
拷贝**（内嵌那份是旧快照，别搞混）。

```bash
cd SAGE_Pro
git status
git push origin <当前分支>
```

**⚠ `SAGE_Pro` 本机现状是 580 个文件显示为 modified**（我打包前就是这样，不是我改的）。
抽查过 `Progress.md` 等文件，diff 是**逐行全改**（典型的换行符 CRLF/LF 或编码转换特征），
不像是真实内容改动，但我没有逐个核实完。**提交前自己 `git diff` 抽查几个文件再决定要不要
一并提交**，别不看直接 `git add -A`。

### 3. `navforge_render_train_extras/`

本机 2026-08-13/14 跑渲染+训练时手写的编排脚本，**从来没有进过 git**（`navforge_work/`
整个目录被 `.gitignore` 排除）。建议你落地后挑几个有长期价值的搬进
`NavForge_TEST/code/tools/stage_a/` 再提交（哪些搬、放哪，你自己定，我没有替你改仓库结构）：

| 文件 | 作用 |
|---|---|
| `ubuntu_extra_scripts/build_split_index.py` | 从已渲染的 CG-DATA 目录汇总出闸门要的 `split_index.jsonl` |
| `ubuntu_extra_scripts/force_split_by_hash.py` | 给 episode 目录改名，绕开 SAGE `NavDataset` 自己按 md5 重切 train/val 的行为 |
| `ubuntu_extra_scripts/trim_visible_at_start.py` | 挪走起点即可见目标、不用探索就能蒙对的 episode |
| `ubuntu_extra_scripts/probe_choice_index.py` | 核对补丁 0001 生效后 GT 候选索引分布是否均匀 |
| `ubuntu_extra_scripts/launch_train.sh` | 单次前台启动 GRPO 训练的最小命令（`trainer.max_steps=20` 冒烟版） |
| `ubuntu_extra_scripts/render_worker.sh` | 单栋房子渲染 worker，失败重试一次 |
| `ubuntu_extra_scripts/train_watchdog.sh` | 生产用：wall-clock 20h 硬停+自动重启+`checkpoint_tracker.json` 进度追踪的训练看门狗 |
| `ubuntu_extra_scripts/requirements_szxnzero_adjusted.txt` / `constraints_szxnzero.txt` | 训练 env 实际装的版本快照（比仓库里 `Evolution/requirements.txt` 多几个本机踩坑 pin） |
| `ubuntu_extra_scripts/navforge_env_2026-08-13.sh` | 本机路径版环境变量（`NAVFORGE`/`WORK`/`SAGE_ROOT`），迁移到新机器要改成新路径 |
| `docs/UBUNTU_START_HERE_2026-08-13.md` | 给"接手 Ubuntu 侧工作的 Agent"写的完整分步指令（0-11 步，最权威、最详细的一份） |
| `NAVFORGE_RENDER_TRAIN_SUMMARY.md` | 方法+代码清单+踩坑速查+多轮/多臂实验设计（§10），面向人类快速通读 |
| `EXECUTION_RULES.md` | **执行规则/运维手册**——照抄粘贴就能跑的分阶段命令、保险丝说明、GPU 孤儿进程清理步骤，面向"直接在控制台敲命令"的场景 |
| `navforge_pipeline.sh` | 单文件一键/分阶段复现脚本。已支持 `envs/unpack/patch/corpus/render/postprocess/gate/train/train_watchdog/merge` 全部阶段；`train_watchdog` 已在本机真实跑通一整轮（20h，`global_step_875`，`best_val_reward=0.7567`）；`merge`+多轮保险丝逻辑在隔离沙箱验证过，未在真实数据上跑过完整多轮实验 |

## 不在包里的东西（太大，且是数据不是代码，需要你另外传）

| 内容 | 本机路径 | 大小 |
|---|---|---|
| 场景+资产包 | `data/Train_DATA/navforge_upload_2026-08-13.tar.gz` | 484MB |
| 底模 | `models/Qwen3-VL-2B-Instruct/` | ~4.4GB |
| 已渲染的 CG-DATA | `navforge_work/CG-DATA-HD-{train,val}/` | 数十GB |
| 训练 checkpoint（已跑完一轮，`global_step_875`，`best_val_reward=0.7567`） | `navforge_work/checkpoints/` | 数十GB（`global_step_875` 单目录 25GB，含优化器状态；只传权重的话小得多） |

这些不建议进 GitHub（普通仓库/LFS 额度扛不住），如果要转移建议用网盘/对象存储，或者
直接在新机器上按 `navforge_pipeline.sh` 重新渲染/训练。
