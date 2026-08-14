# Step 02 · 乙线栅格四臂 bake-off

状态：**实验执行 PASS；“诊断课程优于随机课程”未成立。** 诊断臂没有赢随机臂，原值照报，未调参数或闸门。

## 实验约束

- 工具：`code/tools/stage_a/c40_grid_bakeoff.py`（本卡新增的独立驱动器）。
- 冻结执行体：`reference_body.py` 只读，SHA-256 `e514efaf7990ccecd50de9c937c8a01925ddb344a17ff43a8b065a24a89c15b7`；E1/E2/E3 自测 43/43 PASS。
- 诊断来源：卡 37 的 `dead-end-frontier-preference`，来源文件 SHA-256 `fc8f958d2289b57a57d45e39640d923768037bf5843b47fd15b4aa0851193f02`。
- 引用闸门沿用默认阈值：1/1 机制 PASS，4 条引用来自 4 个不同底座，签名 4/4 成立。
- 训练底座 50 个，四臂使用完全相同、顺序一致的 50 个 `house_id`；留出底座另有 50 个，四臂共享，train/holdout 哈希不相交。
- 每栋、每臂都实际修改世界一次：从 6 个闭合候选干预中选 1 个，固定删除 18 个可通行格（`1.0368 m²`），不存在“从池中只挑房不改房”。
- 四臂选择规则冻结为：随机均匀抽取；干预描述符 maximin 多样性；当前策略几何总 regret 最大；引用闸门通过的死胡同诊断编译为 `R_dist|R_mid` barrier。
- 候选评分通过实际导航 rollout；`regret_m` 由冻结执行结束后调用全图 oracle，逐决策计算 **`cost(chosen frontier→nearest target) − min_i cost(frontier_i→nearest target)`**。明确不含 `agent→frontier` 项，Agent 不提供失败真值。

## corpus / house_id 审计

- 100 个底座各自落成稳定 JSON（包含 spec、seed、起终点和压缩 occupancy grid），通过 `corpus.add --tag c40_grid_bases` 入库。
- `house_id` 直接使用 corpus 内容寻址的 SHA-256 前 12 位；manifest 命中 **100/100**。
- `corpus verify`：清单 375 条，missing 0，corrupt 0，PASS。
- 四臂训练行：各 50 个唯一 house_id，全部在 manifest；四臂的 house_id 序列相同。留出 50 个 house_id 也全部在 manifest，四臂序列相同。

## 冻结策略扫描

只扫描预先写死的四个选择单元参数；未在看到留出结果后扩表。训练目标按 `(SR 最大, path_ratio+10×failure 最小, backtrack_rate 最小)` 词典序冻结参数。

| 臂 | 选中的 `exploration_alpha` | `cost_gate_m` |
|---|---:|---:|
| random | 0.70 | 无 |
| diversity | 1.00 | 1.50 m |
| regret | 0.70 | 无 |
| diagnosed | 0.70 | 无 |

## 共享留出集结果（n=50/臂）

区间均为对 50 个共享留出底座做 4,000 次 bootstrap 的 95% CI。

| 臂 | path_ratio（越低越好） | backtrack_rate（越低越好） | SR |
|---|---:|---:|---:|
| random | **2.1604** `[1.9644, 2.3562]` | 0.05179 `[0.03768, 0.06718]` | 1.000 `[1.000, 1.000]` |
| diversity | **2.8782** `[2.5012, 3.2402]` | 0.03475 `[0.02364, 0.04681]` | 1.000 `[1.000, 1.000]` |
| regret | **2.1604** `[1.9554, 2.3618]` | 0.05179 `[0.03746, 0.06717]` | 1.000 `[1.000, 1.000]` |
| diagnosed | **2.1604** `[1.9616, 2.3586]` | 0.05179 `[0.03709, 0.06700]` | 1.000 `[1.000, 1.000]` |

配对显著性相对 random：

- diagnosed：path_ratio 差 `0.0000`，95% CI `[0,0]`，Wilcoxon 双侧 `p=1.0`，0 胜 / 50 平 / 0 负；backtrack 与 SR 也全部 50 平。
- regret：三项均与 random 完全相同，Wilcoxon `p=1.0`。
- diversity：path_ratio 差 `+0.7178`，95% CI `[+0.3608,+1.0694]`，双侧 `p=0.000589`（显著更差）；backtrack 差 `-0.01704`，95% CI `[-0.03436,-0.00059]`，双侧 `p=0.0831`；SR 相同。

因此：

- `diagnosed_beats_random = 0`
- `diagnosed_significantly_beats_random = 0`
- 诊断、regret 与随机课程在本次冻结策略族上选到了同一个参数，留出表现逐底座完全相同。
- 多样性课程选到不同参数；其 backtrack 点估计较低，但 path_ratio 显著更差。

这是真实阴性结果，未扩参数网格、未改训练目标、未改显著性判据来凑“赢”。栅格世界没有物体类别/房间语义，本结果只否定当前几何诊断 + 当前冻结策略扫描能优于随机，不能替代 ProcTHOR 的语义机制实验。

## 几何 regret 与产物

- 候选评分中的逐决策 regret：共审计 7,712 条恒等式，最大绝对误差 `0.0`；正值 7,347 个；不同值 956 个；范围 `0–14.245282 m`。
- 专用 scorer 自测还固定候选与目标、只改变 agent 位置，确认 regret 不变，从执行上排除了 `agent→frontier` 项。
- 主产物：`$WORK/c40_bakeoff.json`，190,714 bytes，SHA-256 `1f457931259a2aca2c9496d1ea9ed8573adc005ad67030b640964a3d4b2a3fbf`。
- corpus 底座：`$WORK/c40_grid_stubs/`，tag `c40_grid_bases`。
- 自测：`c40_grid_bakeoff --selftest` 7/7 PASS；`agent_gate_cite --selftest` PASS；`git diff --check` PASS。
