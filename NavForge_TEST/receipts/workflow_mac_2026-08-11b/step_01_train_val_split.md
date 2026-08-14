# 卡 40 · Step 01 · 甲-1 显式 Train/Val 切分

- 时间：2026-08-11（Asia/Singapore）
- 状态：**PASS**
- 原数据：`$WORK/CG-DATA-RT`（75 episode，80 seed）。
- Train：`$WORK/CG-DATA-RT-train`，60 episode / 65 seed / 60 house。
- Val：`$WORK/CG-DATA-RT-val`，15 episode / 15 seed / 15 house。
- 实现：episode 级符号链接，不复制或改写 844 MB 原始图像。

## SAGE 实算

| 目录 | NavDataset 参数 | 索引样本 | NavDataset 样本 |
|---|---|---:|---:|
| Train | `split='train', val_ratio=0.0` | 1100 | 1100 |
| Val | `split='val', val_ratio=1.0` | 222 | 222 |

- 与索引一致：**是**。
- Train/Val 共享 house：**0**。
- 结构化回执：`$WORK/c40_split_check.json`。
- 未修改 SAGE 源码。
