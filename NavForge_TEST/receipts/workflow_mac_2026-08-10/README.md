# NavForge mac 工作流执行回执 · 2026-08-10

本目录记录本次从 `WORKFLOW_MAC.md` 启动的逐步验收。每一步只按实际证据标记
`PASS`、`PARTIAL`、`FAIL` 或 `BLOCKED`；后续回执不会覆盖前一步发现。

| 回执 | 工作流步骤 | 状态 |
|---|---|---|
| `step_00_repository_intake.md` | 阅读仓库与执行边界确认 | PASS |
| `step_01_environment_inventory.md` | 0.1 已有环境盘点 | PASS |
| `step_02_selftests.md` | 0.2 全量自测 | PASS（含 1 个仓库已声明的已知错误） |
| `step_03_stub_conformance.md` | 0.3 stub 上层链路 | PASS（10/10） |
| `step_04_thor_conformance.md` | 0.3a THOR 冒烟与真实契约 | PASS（10/10） |
| `step_05_spear_infinigen_probe.md` | 0.3b SPEAR + Infinigen 本机探测 | PARTIAL / BLOCKED |
| `step_06_backend_selection.md` | 0.4 主后端选择 | PASS（THOR 主力） |

下一步：按主线进入 A1 地图/场景池准备；SPEAR 的 M1 cooked map 与导航点资产作为并行修复项保留。
