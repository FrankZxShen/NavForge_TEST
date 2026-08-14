# Step 03 · 4 train / 8 holdout 烟测

- 状态：PASS；原始产物 `$WORK/c42_smoke.json`。
- 参数：train=4、holdout=8、experience_limit=20、max_workers=24；四臂各 8 baseline + 4 intervened，holdout 各 8。
- sanity：`arms_all_distinct=1`、`random_arm_sr_below_095=1`、`holdout_house_disjoint=1`、`serial_parallel_identical=1`。
- 串并行检查：2 条相同 seed 完整 episode；串行 live 记录 Qwen 选择、并发逐步精确 replay 后深度一致。serial 186.19 秒，parallel 8.58 秒；0 episode retry。这样隔离线程池/THOR 粒度，不把在线模型自身非确定性误判为并发错误。
- 成功限定口径：random 1/8 成功，`path_ratio_n=1`、失败 7；失败 raw ratio 虽可低至约 0.41，均未进入 path_ratio/SoftSPL 均值。
- 四臂 holdout SR：random .125、diversity .25、regret .125、diagnosed .125。烟测 n=8 不作主结果解释。
- Qwen：917 calls、684,956 token、0 失败 request attempt；墙钟 1,899.46 秒。
- 同预算：`same_intervention_budget=true`；四臂各 4 条干预均 realized=`1 add + 1 move`，经验各 20，全部来自本臂 rollout。
