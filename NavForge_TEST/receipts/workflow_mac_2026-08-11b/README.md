# NavForge mac 卡 40 执行回执 · 2026-08-11b

| 回执 | 卡片步骤 | 状态 |
|---|---|---|
| `step_00_startup.md` | 同步、红线读取、11 项基线 | PASS |
| `step_01_train_val_split.md` | 甲-1 显式 Train/Val 切分 | PASS |
| `step_02_grid_bakeoff.md` | 乙线四臂同预算栅格 bake-off | PASS（诊断未赢随机） |
| `step_03_efficiency.md` | 甲-4 ProcTHOR semantic_v3 效率指标 | PASS |
| `step_04_procthor_ingest.md` | 甲-2 ProcTHOR 多卧多卫筛选入库 | PASS |
| `step_05_paired_interventions.md` | 甲-3 S1/S2 同屋三臂配对干预 | PASS（S2 office shortfall 已记账） |
| `step_06_holodeck.md` | 丙线 Holodeck mac 复查 | BLOCKED（第 3 步缺 API credential） |
| `step_07_delivery.md` | 最终闸门、打包与交付 | PASS |

三条线独立记账；Holodeck blocked 未覆盖或拖累甲、乙线结果。
