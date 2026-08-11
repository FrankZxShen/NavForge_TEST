# Step 03 · ProcTHOR 四臂上下文课程 bake-off

- 状态：完成；`$WORK/c41_bakeoff.json`（1,935,871 bytes）。
- 底座：verified corpus `pt_scenes` 恰好 200 栋；train 180 / holdout 20；house_id 全部是 corpus 真哈希且两集合不相交。
- 活跃训练预算：每臂同 2 栋、每栋 2 条 base 候选 rollout + 1 条干预 rollout；每条干预均真实实现 1 spawn + 1 move。
- 干预选择：随机（seeded 目标/落点）、多样性（冻结描述符 maximin）、regret（当前 π 几何 total regret 最大）、诊断（Agent 诊断后过原引用闸门再编译）。
- 经验：4 条/臂，全部由该臂自己的 train rollout 自动编译；无人工特例、无跨臂共享、未看 holdout。prompt 使用 SAGE 现有 `<EXP> Guidance from Memory` 槽，SAGE 源码零修改。
- 诊断引用闸门：1/1 机制通过；4 条真实 decision_id，覆盖 2 栋训练房；原 `min-cites/min-houses` 未改。
- Qwen：`qwen3.7-flash`，frontier 纯英文文本，render 0 次；全量 862 次调用、432,777 token、公开代理价估算 0.161871 CNY；墙钟 2,371.34 秒。

## 前置 sanity（先于解释）

- `arms_all_distinct=1`：六个臂对各有 9–15/20 条 episode 指标不同。
- `random_arm_sr_below_095=1`：随机 SR=0.35。
- `holdout_house_disjoint=1`。
- 随机 path_ratio 方差=0.181047。
- 结论：仪器有分辨力，允许读取主指标。

## 主指标（20 episode/臂）

| 臂 | SPL | path_ratio | backtrack | SR |
|---|---:|---:|---:|---:|
| random | 0.271612 | 1.019717 | 0.096765 | 0.35 |
| diversity | 0.220357 | 1.010943 | 0.142399 | 0.30 |
| regret | 0.242102 | 0.992742 | 0.108765 | 0.30 |
| diagnosed | 0.224654 | 0.950126 | 0.136995 | 0.30 |

- 诊断相对随机：path_ratio 配对差 -0.069592，bootstrap 95% CI [-0.153058, 0.006013]，Wilcoxon p=0.140146；SR 配对差 -0.05，95% CI [-0.25, 0.10]，p=0.563703。
- `diagnosed_beats_random=0`：按预注册定义，须 path_ratio 更低且 SR 不低；诊断虽 path_ratio 更低，但 SR 0.30 < 0.35，故如实判 0，未调参。
- 诚实边界：这是 mac 上的 surrogate contextual learner；Ubuntu 回来后仍需用同一对照做 GRPO 重跑。
