# NavForge 卡 31 产物包

执行日期：2026-08-07/08
执行环境：szxnzero conda env, DeepSeek API (deepseek-chat)

## 目录结构

├── c31_receipt.md              # 完整执行回执（含 4 个 bug 修复记录 + 分析）
├── c31_spec.json               # 卡 31 spec（geometry_arm=record）
├── code/
│   ├── run_card31_a23.py       # A2+A3 驱动
│   └── tools/stage_a/
│       ├── category_names.py   # 🆕 命名规范化（10/10）
│       ├── knob_dsl_semantic.py# 更新版（25/25，已修 2 处 bug）
│       ├── holodeck_export.py  # 更新版（加回 room_of）
│       ├── viz_house.py        # 🆕 可视化（6/6）
│       └── thor_render_poses.py# 更新版（49/49，FOV=120, 512×512）
├── diffs/
│   └── README.md               # 卡随附代码 vs 实际运行的 2 处修复说明
└── logs/
    ├── a2_a3_output.log        # A2+A3 完整输出
    ├── a2_a3_first_run.log     # A2+A3 首次运行（修复前）
    └── c31_vocab.json          # 目标词表（37 个类别）

## 关键数字

| 指标 | 值 |
|---|---|
| 自测 | cat 10/10, dsl 25/25, gate 10/10, viz 6/6, thor 49/49 |
| A2 新通过率 | **62%**（10/16），卡 30 为 12% |
| 词表大小 | 37 个可当目标的类别 |
| stuck 占比 | 87%（A3 地板效应） |
| 发现 bug | 4 处（2 处致命，2 处非致命），全部已修 |
