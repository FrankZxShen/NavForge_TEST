# navforge-pipeline 文件树结构

> 已排除 macOS 元数据文件 `._*` 和 `.DS_Store`，data 下的 episode 图片目录只列出一级。

```
navforge-pipeline/
├── README.md
├── setup.env
├── setup.env.example
├── eval_split.json
│
├── bin/                          # 可执行脚本
│   ├── train.sh
│   ├── eval.sh
│   ├── report.sh
│   ├── attrib.sh
│   └── doctor.sh
│
├── lib/
│   └── common.sh                 # 共享 shell 函数
│
├── configs/
│   └── README.md
│
├── docs/                         # 文档
│   ├── EVAL_PROTOCOL.md
│   ├── EXCLUSION_RULES.md
│   ├── R1_ANALYSIS.md
│   └── SAGE_BASELINE.md
│
├── env/                          # 环境定义
│   ├── conda-sagenav.yml
│   ├── conda-szxnzero.yml
│   ├── NOTES.md
│   ├── pip-freeze-sagenav.txt
│   └── pip-freeze-szxnzero.txt
│
├── patches/                      # sage/verl 补丁 (0002–0018)
│   ├── README.md
│   ├── 0002-sage-decision-recorder.patch
│   ├── 0004-sage-navdataset-prompt-parity-with-eval.patch
│   ├── 0005-sage-nav-reward-require-object-index.patch
│   ├── 0006-sage-pre-split-val-ratio.patch
│   ├── 0007-sage-eval-greedy-decoding.patch
│   ├── 0008-sage-log-effective-group-rate.patch
│   ├── 0009-sage-difficulty-keep-list.patch
│   ├── 0010-sage-eval-all-episodes.patch
│   ├── 0011-sage-navdataset-drop-pixel-values-from-return.patch
│   ├── 0012-sage-online-filter-span-criterion.patch
│   ├── 0013-sage-frame-saving.patch
│   ├── 0014-sage-viz-tolerate-missing-frame.patch
│   ├── 0015-sage-choice-parser-first-line-only.patch
│   ├── 0016-sage-memory-delay-one-step.patch
│   ├── 0017-sage-viz-tolerate-pruned-objects.patch
│   └── 0018-verl-match-effective-steps.patch
│
├── tools/stage_a/                # Python 工具脚本
│   ├── __init__.py
│   ├── balance_arms.py
│   ├── check_navdataset.py
│   ├── eval_compare.py
│   ├── export_pi0.py
│   ├── goal_specs.py
│   ├── prefilter_difficulty.py
│   ├── probe_nav_reward.py
│   ├── prompt_parity.py
│   ├── reconstruct_subtasks.py
│   ├── sage_decisions.py
│   └── sage_recorder.py
│
├── data/                         # 数据
│   ├── README.md
│   ├── scenes/
│   │   ├── navforge_r2_D.tar.gz
│   │   └── navforge_r2_R.tar.gz
│   ├── arm_D1/
│   │   ├── CG-DATA-HD-D-train/   # 含多个 eps_D_* 子目录，每下有 seed_0/1 + point_* PNG
│   │   └── CG-DATA-HD-D-val/
│   └── arm_R1/
│       ├── CG-DATA-HD-R-train/   # 含多个 eps_R_* 子目录
│       └── CG-DATA-HD-R-val/
│
└── runs/                         # 运行结果
    ├── r1b/
    │   ├── attrib/
    │   ├── ckpt/
    │   │   ├── piD -> .../global_step_30/actor/huggingface  (符号链接)
    │   │   └── piR -> .../global_step_30/actor/huggingface
    │   ├── eval/
    │   │   ├── pi0_discovery/     (eval.yaml, provenance.json, records/, results/)
    │   │   ├── piD_discovery/
    │   │   ├── piR_discovery/
    │   │   ├── pi0_r1c_noframes/
    │   │   ├── pi0_discovery.jsonl
    │   │   ├── piD_discovery.jsonl
    │   │   └── piR_discovery.jsonl
    │   └── logs/
    │       ├── eval_pi0_discovery.log
    │       ├── eval_pi0_r1c.log
    │       ├── eval_pi0_r1c2.log
    │       ├── eval_piD_discovery.log
    │       ├── eval_piR_discovery.log
    │       ├── vllm_pi0.log
    │       ├── vllm_piD.log
    │       └── vllm_piR.log
    └── r2/
        ├── README_r2.md
        ├── arm_check.json
        ├── clusters_D.json
        ├── clusters_R.json
        ├── scale_check.json
        ├── verify_D_train.txt
        ├── verify_D_val.txt
        ├── verify_R_train.txt
        └── verify_R_val.txt
```

## 概要

| 目录 | 说明 |
|------|------|
| `bin/` | 训练/评测/报告的 shell 入口脚本 |
| `lib/` | 共享 shell 函数 (`common.sh`) |
| `configs/` | 配置（目前仅有 README） |
| `docs/` | 评测协议、排除规则、R1 分析、SAGE baseline 文档 |
| `env/` | conda 环境定义 + pip freeze 记录 |
| `patches/` | 16 个对 sage/verl 的定制补丁 (0002–0018) |
| `tools/stage_a/` | 数据预处理、难度筛选、决策录制等 Python 工具 |
| `data/` | D/R 两臂的 episode 数据（含渲染 PNG）和场景压缩包 |
| `runs/` | r1b 轮次的 checkpoint（符号链接）+ 评测结果；r2 轮次的验证日志 |
