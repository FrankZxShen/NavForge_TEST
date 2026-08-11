# Step 04 · 40 train / 100 holdout 正式 bake-off

- 状态：PASS；原始产物 `$WORK/c42_bakeoff.json`，四项 sanity 全过，允许解释。
- 固定规模：4 臂；每臂 40 个 active train house、80 条 baseline、40 条 paired intervention、100 个共同 holdout episode；每臂 experience=20。
- sanity：`arms_all_distinct=1`、`random_arm_sr_below_095=1`、`holdout_house_disjoint=1`、`serial_parallel_identical=1`。六个臂对分别有 80、82、83、78、80、74 条 episode 指标不同。
- 预算：所有臂的 40 条干预均 requested/realized=`1 add + 1 move`；`same_intervention_budget=true`，没有换 house。train/holdout house 级不相交，所有 ID 均为 corpus manifest 真哈希。

| 臂 | SR | path_ratio（仅成功） | n | SPL（全部） | backtrack |
|---|---:|---:|---:|---:|---:|
| random | 0.28 | 1.430792 | 28 | 0.205896 | 0.110686 |
| diversity | 0.31 | 1.352064 | 31 | 0.242033 | 0.118001 |
| regret | 0.28 | 1.465443 | 28 | 0.211825 | 0.132071 |
| diagnosed | 0.24 | 1.368631 | 24 | 0.187873 | 0.144530 |

- diagnosed − random：SPL 配对差 -0.018023，bootstrap 95% CI [-0.059067, 0.024486]，Wilcoxon p=0.375980；SR 配对差 -0.04，95% CI [-0.10, 0.01]，p=0.157299。
- `diagnosed_beats_random=0`：按本卡修正后的预注册判据，diagnosed 的 SPL 更低且 SR 也更低。真实负结果，未改 gate、seed 或参数网格。
- 并发：max_workers=24，仅 episode 间；880 个主任务，聚合 0.20243 episode/s，0 episode retry。串并检查 serial 29.41 秒、parallel 8.72 秒，逐 episode 深度一致。
- 成本：qwen3.7-flash 7,781 calls，6,719,122 token，0 失败 request attempt；公共代理价估算 2.4881 元；正式墙钟 5,001.46 秒（1.389 h）。
- 冻结边界：`reference_body.py` 与 SAGE 未改；上层未 import ai2thor；策略输入未渲图；经验来源为各臂自己的 train rollout，holdout 未用于经验。
