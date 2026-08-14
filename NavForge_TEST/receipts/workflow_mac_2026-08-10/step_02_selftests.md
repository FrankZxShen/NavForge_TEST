# Step 02 · 0.2 全量自测回执

- 时间：2026-08-10
- 状态：**PASS（带仓库已声明的已知错误）**
- 源码修改：无

## 硬闸门

| 检查 | 期望 | 实得 | 判定 |
|---|---:|---:|---|
| `python -m tools.stage_a.selftest_body` | 43 PASS / 0 FAIL | **43 PASS / 0 FAIL** | PASS |
| `python -m tools.stage_a.selftest_dsl` | 20 项 / 0 失败 | **20 项 / 0 失败** | PASS |

两个命令均使用 `sagenav-mac` 的 Python，从仓库 `code/` 目录执行。

## 逐工具自测

从 `code/` 扫描 32 个带 `--selftest` 的模块：

- `sagenav-mac` + `SAGE_ROOT` 下，29 个模块正常退出或通过自测。
- `knob_semantic_decoy` 仍失败：
  `ImportError: cannot import name 'make_generated_world_sensor' from tools.stage_a.holodeck_rollout`。
  这与 `README.md` 和 `WORKFLOW_MAC.md` 明列的“唯一真错误”逐字一致，本回执不把它伪装为通过。
- `holodeck_export --selftest` 在未传 `--sample-dir` 时报告“没有找到 house json：.”；
  其文件头明确要求样本目录，因此记为**缺少测试夹具**，不是算法自测失败。
- `run_stage_a` 以聚合扫描路径 `tools.stage_a.run_stage_a` 调用时在 C2 使用
  `from stage_a.reference_body`，触发包路径不一致；按模块自身文档从 `code/tools/`
  使用 `python -m stage_a.run_stage_a --selftest` 时 C0、C1、C2 均通过。

## base 环境观察

工作流提供的裸 `python3` 扫描在当前 `base` 环境得到 15 个直接 PASS；其余模块主要因
`numpy`、`PIL` 或 `SAGE_ROOT` 缺失而不能运行。由于仓库明确指定栅格全套使用
`sagenav-mac`，且两个硬闸门满分，本步骤按 mac 基线判 PASS，不在 `base` 重装依赖。

## 下一步

执行 0.3 的纯 stub 链路：

1. `intervene_api --selftest`，要求 10/10；
2. `intervene_api --backend stub --conformance`，要求 10/10。

