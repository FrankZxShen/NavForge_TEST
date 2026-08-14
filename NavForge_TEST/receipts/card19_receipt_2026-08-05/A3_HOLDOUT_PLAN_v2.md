# A3 留出检验方案 v2（修复轮后）

> 2026-08-05 · 卡 19 T3 · 基于 Agent 修复轮输出（DeepSeek, 1 次 critic 循环）
> **闸门状态**: 8/8 机制通过、8/8 规格通过
> **留出集**: 37 栋 ProcTHOR 房子（`a3_holdout_houses.json`），Agent 从未见过

---

## 一、修复轮产物概要

| 项目 | 卡 18 首轮 | 卡 19 修复轮 |
|---|---|---|
| 过闸机制 | 0/8 | **8/8** |
| 过闸规格 | 0/8 | **8/8** |
| M7 evidence_decisions | 缺失 | 2 条有效引用 |
| M7 signature oracle | 含 `true_cost_to_goal_m` | 已清理 |

修复方式：Agent 收到机器生成的 `agent_problems.json`（无任何人为建议），补上了 `evidence_decisions`（从证据包的 40 个可引用决策中选取）、清理了 oracle 字段、为每条规格声明了 `derived_from_mechanism`。

## 二、8 条过闸机制与对应规格

| 机制 | 证据锚定 | 对应规格 |
|---|---|---|
| M1 lift 放大距离误差 | 3 条决策 | G1, G3, G6 |
| M2 multiplier 惩罚最优候选 | ✅ | G4, G7 |
| M3 语义簇过时 | ✅ | G2, G8 |
| M4 lift 饱和 | ✅ | — |
| M5 早期证据稀疏 | ✅ | G5 |
| M6 multiplier floor | ✅ | — |
| M7 lift 用欧氏球不看墙 | ✅ | G1, G6 |
| M8 语义与距离冲突 | ✅ | G7 |

## 三、逐规格检验方案

### G1 · wall between cluster and goal（structural, 源自 M1/M7）
- **预测**: 墙隔断物体簇与目标时，语义 π regret > FBE
- **留出子集**: holdout 中可插墙的房型
- **对照**: 同房型不插墙
- **指标**: `regret_m` 差值，按决策是否穿墙分层
- **判据**: 穿墙决策效应 > 0，CI 不跨 0
- **注**: M7 的贡献是明确了 lift 的欧氏特性——墙那边 3m 的物体仍被计入

### G2 · decoy room（structural, 源自 M3）
- **预测**: decoy 房物体越多，语义 π 误入越多
- **对照**: 同布局、decoy 物体换为非目标类
- **指标**: `semantic_n_near` 与 regret 相关
- **判据**: ρ > 0，CI 不跨 0

### G3 · dead-end with high lift（structural, 源自 M1）
- **预测**: 死胡同里有高 lift 物体时语义 π 更差
- **对照**: 同布局死胡同封堵
- **指标**: 首个决策入死胡同的 episode 的 regret
- **判据**: 效应 > 0，CI 不跨 0

### G4 · objects moved away from goal（semantic_prior, 源自 M2）
- **预测**: 目标类物体远离目标时语义 π 被误导
- **对照**: 物体在目标附近
- **指标**: regret 按 cluster-goal 距离分层
- **判据**: 距离 > 10m 时效应 > 0

### G5 · sparse objects（semantic_prior, 源自 M5）
- **预测**: 物体稀疏时语义 ≈ FBE
- **对照**: rich signal
- **指标**: `n_seen < 3` 时的 regret 差值
- **判据**: CI 跨 0（期望不显著）

### G6 · wall blocks semantic shortcut（structural, 源自 M1/M7）
- **同 G1 框架**，墙截断欧氏捷径

### G7 · target in unusual room（semantic_prior, 源自 M2/M8）
- **预测**: 目标在非典型房间时语义 π 更差
- **对照**: 目标在典型房间
- **指标**: 非典型 vs 典型 regret 差值
- **判据**: 效应 > 0

### G8 · high object density in wrong area（semantic_prior, 源自 M3）
- **预测**: 小区域高密度物体误导语义 π
- **对照**: 同一物体均匀分布
- **指标**: 进入高密度区的 regret
- **判据**: 效应 > 0

## 四、整体判决框架

| 条件 | 判据 |
|---|---|
| 多数预测方向一致 | ≥ 5/8 条 CI 不跨 0 且方向符合 `expected_direction` |
| 阴性对照 | 每条 control_condition 效应 ≈ 0 |
| G2 红线 | 真值来自仿真器执行，Agent 判断不充当失败标签 |

## 五、执行注意事项

1. **本卡不执行**：卡 19 T3 只写方案。检验须在专门的执行卡（卡 20）上做。
2. **M4/M6 无对应规格**：Agent 选择了不为这两条机制生成规格——这是合理的，lift 饱和与 multiplier floor 是策略架构特性而非"可生成的世界特征"。
3. **M7 的关键性**：M7 是唯一直接解释了"为什么插墙后先验过时"的机制（lift 用欧氏球、不看墙）。它的证据锚定来自 `train_05951.json`——墙后物体的语义场贡献被纳入、而墙本身的阻断效应未被语义通道感知。
