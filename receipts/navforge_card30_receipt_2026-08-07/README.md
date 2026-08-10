# NavForge 卡 30 产物包

执行日期：2026-08-07
执行环境：szxnzero conda env, DeepSeek API (deepseek-chat), Holodeck 生成器

## 目录结构

```
├── c30_receipt.md          # 完整执行回执（含 12 个 bug 记录 + 分析）
├── c30_spec.json           # 语义旋钮 spec
├── code/                   # 卡 30 新增/修改的代码
│   ├── run_c30_task2.sh    # 启动器脚本
│   ├── run_task2.py        # Python 启动包装器
│   └── tools/stage_a/
│       ├── knob_geo.py         # ★ 本卡唯一新写：geo.json 接线（8/8 自测）
│       ├── run_card30_task2.py # Task 2 驱动（并行生成+验收+策略+统计）
│       ├── knob_dsl_semantic.py# 语义 DSL（20/20 自测，已修 3 处 bug）
│       ├── agent_gate_cite.py  # 引用自洽闸门（10/10 自测）
│       ├── credential_store.py # API 凭据读写工具
│       ├── a3_protocol.md      # 协议（已加 G5+G6）
│       └── holodeck_export.py  # 导出器（加 room_of 字段）
├── holodeck_diff/          # Holodeck 源码修改（PI 已解除红线 4）
│   ├── rooms.py.diff       # 三道防线：去重+重试+行级容错
│   ├── deepseek_llm.py     # DeepSeek API 适配器
│   └── README.md           # 修改文件清单
├── logs/
│   └── driver_output.log   # Task 2 驱动完整输出
└── houses_sample/
    ├── README.md           # 16 栋生成摘要
    ├── treatment_sample.json  # treatment 臂样本（toilet, far）
    └── placebo_sample.json    # placebo 臂样本（cabinet）
```

## 关键数字

| 指标 | 值 |
|---|---|
| 自测 | DSL 20/20, gate 10/10, geo 8/8 |
| 生成 | 16/16 (100%) |
| 验收 | 2/16 (12.5%) |
| SPL | 0.000 / NaN |
| 耗时 | 299 分钟 |
| 发现 bug | 12 处（全部已修） |
