# NavForge 渲染+训练 代码打包（H100 机器，2026-08-14）

本分支归档 H100 环境下已跑通的 NavForge 渲染与 GRPO 训练流水线，包含复现所需的
精简代码、补丁、编排脚本与操作说明（约 2.3 MB，不含数据、模型和 `.git` 历史）。
它**不是**两个仓库的完整拷贝——
`NavForge_TEST` 和 `SAGE_Pro` 的绝大部分代码已经在 GitHub 上（`FrankZxShen/NavForge_TEST`
分支 `navforge/full-snapshot-2026-08-13`、`FrankZxShen/SAGE_Pro`），这个包只带**执行渲染+
训练这条流水线要用到的文件**，外加本机这两天新写、**还没进任何 git 仓库**的东西。

## 目录结构

```
NavForge_TEST_delta/     ← 对应 NavForge_TEST 仓库里的文件，原样按仓库内相对路径摆放
  code/tools/stage_a/    corpus.py / thor_render_poses.py / derive_facts.py /
                         probe_nav_reward.py / scene_pack.py / merge_guard.py /
                         agent_gate_cite.py / pack_receipt.py / __init__.py
  patches/               0001(必打)+0002(必打) 两个 SAGE 补丁 + README.md
  docs/                  SETUP_EXTERNAL.md / HANDOFF_UBUNTU_2026-08-12.md / WORKFLOW_UBUNTU.md
  requirements-thor-env.txt

SAGE_Evolution/           ← 对应 SAGE_Pro/SAGE/Evolution/ 整个目录（训练用的 verl/GRPO 栈，
                            含 reward_function/nav_v1.py、config_low_mem.yaml），只有这一份
                            补丁改动会打在这里的 verl/utils/nav_dataset.py 和 verl/trainer/ray_trainer.py

navforge_render_train_extras/
  ubuntu_extra_scripts/   本机手写、从没进过 git 的编排脚本（build_split_index.py /
                          force_split_by_hash.py / trim_visible_at_start.py /
                          probe_choice_index.py / launch_train.sh / render_worker.sh /
                          train_watchdog.sh / requirements_szxnzero_adjusted.txt /
                          constraints_szxnzero.txt / navforge_env_2026-08-13.sh）
  docs/UBUNTU_START_HERE_2026-08-13.md   给接手 Agent 的完整分步指令(0-11步)，最权威
  NAVFORGE_RENDER_TRAIN_SUMMARY.md       我这次做的方法+代码清单+踩坑速查
  navforge_pipeline.sh                   我把上面脚本整合成的单文件一键复现脚本
```

## 怎么合并回 GitHub

你本地机器上应该已经（或可以重新）`git clone` 这两个仓库：
- `https://github.com/FrankZxShen/NavForge_TEST.git`（分支 `navforge/full-snapshot-2026-08-13`）
- `https://github.com/FrankZxShen/SAGE_Pro.git`

```bash
# 1) NavForge_TEST：把 NavForge_TEST_delta/ 的内容拷回对应位置
cp -r NavForge_TEST_delta/code NavForge_TEST_delta/patches \
      NavForge_TEST_delta/requirements-thor-env.txt \
      /path/to/local/NavForge_TEST/
cd /path/to/local/NavForge_TEST
git status   # thor_render_poses.py / patches/README.md 会显示 modified，patches/0002-*.patch 会显示新文件——这是本机这两天的真实改动
git add -A && git commit -m "..."
git push origin navforge/full-snapshot-2026-08-13

# 2) SAGE_Pro：训练补丁实际打在 SAGE/Evolution/ 下，SAGE_Evolution/ 整个目录内容应与
#    你本地 SAGE_Pro/SAGE/Evolution/ 一致（本机没有对它做未提交改动，belt-and-suspenders
#    带过来是为了让你能离线核对 verl/utils/nav_dataset.py、verl/trainer/ray_trainer.py
#    补丁前后的样子）。正常情况下这部分不需要额外 commit。
```

`navforge_render_train_extras/` 里的东西**从未进过任何 git 仓库**（`navforge_work/` 整个被
`.gitignore` 排除）。建议你挑几个有长期价值的脚本（尤其 `build_split_index.py` /
`force_split_by_hash.py` / `trim_visible_at_start.py` / `train_watchdog.sh`）搬进
`NavForge_TEST/code/tools/stage_a/` 再提交——放哪、要不要重命名，你自己定，我没有替你改
仓库结构。

## 不在包里的东西（数据，太大，另外传）

| 内容 | 本机路径 | 大小 |
|---|---|---|
| 场景+资产包 | `data/Train_DATA/navforge_upload_2026-08-13.tar.gz` | 484MB |
| 底模 | `models/Qwen3-VL-2B-Instruct/` | ~4.4GB |
| 已渲染 CG-DATA / checkpoint | `navforge_work/{CG-DATA-HD-*,checkpoints}/` | 数十GB |

不建议进 GitHub（普通仓库/LFS 额度扛不住）；转移建议用网盘/对象存储，或直接在新机器上按
`navforge_pipeline.sh` 重新渲染/训练。

## 详细方法说明

见 `navforge_render_train_extras/NAVFORGE_RENDER_TRAIN_SUMMARY.md`（方法+代码清单+踩坑）
和 `navforge_render_train_extras/docs/UBUNTU_START_HERE_2026-08-13.md`（最详细的分步指令）。
