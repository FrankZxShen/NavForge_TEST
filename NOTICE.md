# 第三方组件与署名

本仓库 vendored 了上游代码。**本项目自身的贡献在 `code/tools/stage_a/` 与 `patches/`；
`SAGE/` 目录是上游代码，我们对它的改动一律以 `patches/` 中具名补丁的形式存在。**

| 组件 | 位置 | 许可证 | 说明 |
|---|---|---|---|
| SAGE | `SAGE/` | MIT (Meta Platforms, Inc.) | 导航评测器 + Genesis 数据合成 |
| EasyR1 / verl | `SAGE/Evolution/` | Apache License 2.0 | GRPO 训练器 |
| ConceptGraphs | `SAGE/src/conceptgraph/` | 随上游 | 场景图构建 |
| GOAT-Bench | `SAGE/data/goat_bench/` | 见 benchmark 原始条款 | 评测题面（HM3D val_unseen） |

外部依赖（**不在仓库内**，见 `SETUP_EXTERNAL.md`）：

- **HM3D** —— 真实扫描场景，需自行申请下载
- **Qwen3-VL-2B-Instruct** —— 基座模型权重
- **Holodeck / objathor** —— 场景生成资产（约 23 GB）

## 对 SAGE 的改动

全部在 `patches/`，每条记录病症、改法、影响面与验收方式。
未打补丁的原始 `SAGE/` 与上游保持一致，可用 `git apply -R` 逐条回退。

`patches/superseded/` 存放已被取代的早期补丁，保留仅为溯源，**不要应用**。
