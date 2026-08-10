# A3 留出检验方案

> 2026-08-05 · 卡 18 T2d · 基于 Agent 首次诊断输出（DeepSeek, temperature=0.2, max_tokens=4000）
> **闸门状态**: 未通过（1 problem: M1 observable_signature 用了事后 oracle 量 `true_cost_to_goal_m`）
> 本方案仅作草案，待闸门修复后执行。

---

## 一、Agent 输出概要

| 项目 | 数量 |
|---|---|
| 机制 | 8 条（M1–M8） |
| 生成规格 | 8 条（G1–G8） |
| spec_type: structural | 4 条 |
| spec_type: semantic_prior | 4 条 |

## 二、留出检验子集

留出 37 栋房子（`a3_holdout_houses.json`），全部为 ProcTHOR 生成、Agent 从未见过。

按预测所需对照类型切分：

| 子集 | 房子数 | 对应规格 | 用途 |
|---|---|---|---|
| `holdout_all` | 37 | 全部 | 对所有预测做建筑级 cluster bootstrap |
| `holdout_wall_insertion` | 37 的子集（需脚本筛选可插墙房型） | G1, G6 | 插墙 vs 对照（同房型、不插墙） |
| `holdout_object_relocate` | 37 的子集 | G2, G4, G7, G8 | 移动物体 vs 对照 |

## 三、逐规格检验方案

### G1 · wall between cluster and goal（structural）
- **预测**: 语义 π 在插墙后 regret > FBE；效应集中在穿过墙的决策
- **留出子集**: 从 holdout 中筛出可插墙的房型（≥2 room, 连通路径可被墙阻断）
- **对照**: 同一房子不插墙
- **指标**: `regret_m` 的 B−C（semantic − FBE），按决策是否穿过墙分层
- **统计**: 建筑级 cluster bootstrap, 95% CI
- **判据**: 穿墙决策的 CI > 0（不跨 0），非穿墙决策的 CI 跨 0

### G2 · decoy room（structural）
- **预测**: 语义 π 进入 decoy 房更多、regret 更高
- **对照**: 同一布局、decoy 房内物体换为非目标类
- **指标**: `semantic_n_near` 与 `regret_m` 的相关（建筑级）
- **统计**: Spearman ρ，建筑级 bootstrap
- **判据**: ρ > 0 且 CI 不跨 0

### G3 · dead-end with high lift objects（structural）
- **预测**: 语义 π 进入死胡同更多、regret 更高
- **对照**: 同一布局、死胡同封堵（无物体）
- **指标**: 首个决策进入死胡同的 episode 的 regret_m（语义 vs FBE）
- **统计**: 建筑级 CI
- **判据**: 效应 > 0，CI 不跨 0

### G4 · objects moved away from goal（semantic_prior）
- **预测**: 语义 π 被物体簇误导，regret 更高
- **对照**: 物体放在目标附近（原始语义先验）
- **指标**: regret_m 差值，按 cluster-goal 距离分层
- **统计**: 距离 > 10 m 的子集上做建筑级 CI
- **判据**: CI > 0 且不跨 0

### G5 · sparse objects（semantic_prior）
- **预测**: 证据稀疏时语义 ≈ FBE
- **对照**: rich signal（10+ 物体 near goal）
- **指标**: `n_seen_semantic_objects < 3` 时的 regret_m 差值
- **统计**: 建筑级 CI
- **判据**: CI 跨 0（不能拒绝"无差异"）—— 这是唯一一条 **期望不显著** 的预测

### G6 · wall blocks semantic shortcut（structural）
- **同 G1 的检验框架**，仅墙的放置策略不同（截断欧氏捷径 vs 围住物体簇）

### G7 · target in unusual room（semantic_prior）
- **预测**: 目标在非典型房间时语义 π 更差
- **对照**: 目标在典型房间
- **指标**: 非典型 vs 典型房间的 regret_m 差值
- **统计**: 建筑级 CI（配对：同房型、换目标房间）

### G8 · high object density in wrong area（semantic_prior）
- **同 G2 框架**，变体：高密度小区域 vs 均匀分布

## 四、整体判决（按卡 18 预注册框架）

| 条件 | 判据 |
|---|---|
| 多数预测方向一致 | 至少 5/8 条 CI 不跨 0 且方向符合 `expected_direction` |
| 阴性对照 | 每条预测的 control_condition 下效应 ≈ 0 |
| 留出泄漏检查 | `a3_holdout_houses.json` 与 calib 房子交集为空（已 assert） |

## 五、执行注意事项

1. **必须先修闸门问题**：M1 和 M7 的 `observable_signature` 含 `true_cost_to_goal_m`。需让 Agent 把 oracle 量移出 signature、或在下轮调用 system prompt 中更强调 G2。
2. **不跑确证**：本卡 T2d 只写方案，不执行检验。检验需在闸门修复后、且有专门的执行卡。
3. **G2 红线**：Agent 判断不充当失败标签——本方案所有指标的真值均来自仿真器执行的 regret_m（oracle 事后计算），Agent 只提供了**在哪看、看什么**。
