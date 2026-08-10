## 执行卡 18 · 回执

**日期**: 2026-08-05
**状态**: 完成

---

### T0 · key
- 旧 key 已撤销 = **是**（DeepSeek 控制台已操作）
- 冒烟 = **PASS**（`deepseek_api_smoke` 返回 `NAVFORGE_API_OK`）
- grep 'sk-' 无命中 = **✅**（仅文档中 grep 命令本身的引用和 `desk-0` 误匹配，无实际 key 泄漏）

---

### T1 · 语义 decoy 确证

**precheck100**：val **100.0** / test **100.0** 中位数（100% 满 100 条）✅ → 使用 `--n-per-house 100`

**val split**（114 栋 / 3,240 配对）：
| 量 | 值 |
|---|---|
| fbe_arms | **0** ✅ |
| 净剂量 | **0.459** ✅ |
| dir_contrast p10/p50 | 0.639 / 1.697 |
| detour p10/p50 | 1.87 / 2.79 |
| 接受率 | 28.4% |

**test split**（121 栋 / 3,516 配对）：
| 量 | 值 |
|---|---|
| fbe_arms | **0** ✅ |
| 净剂量 | **0.535** ✅ |
| dir_contrast p10/p50 | 0.637 / 1.620 |
| detour p10/p50 | 1.86 / 2.78 |
| 接受率 | 29.1% |

**两个主指标 97.5% CI（Bonferroni α/2=0.025）**：

| Split | reached B−C | spl B−C |
|---|---|---|
| val | -0.0075 [-0.0185, +0.0033] | **-0.0309 [-0.0373, -0.0245]** ✅ |
| test | **-0.0124 [-0.0248, -0.0003]** ✅ | **-0.0323 [-0.0388, -0.0260]** ✅ |

**方向一致性**：两个 split 上 reached 和 spl 方向均为「更差」（B < C）✅

**次要指标**（combined ≈ val+test 合并，235 栋 / 6,756 配对）：
- n_frontier_decisions B−C: val +1.50 / test +1.86 — 决策变多 ✅
- path_len B−C: val +2.48 m / test +2.87 m — 路变长 ✅
- (C−A): reached ≈ 0 ✅ | spl 有微弱负效应（−0.005~−0.006，物体数效应）

**判决**：按预注册判据——**SPL 在两个 split 上 97.5% CI 均不跨 0 且方向为「更差」，reached 方向一致且 test split CI 也不跨 0**。✅ **确证实验通过。**

**wall time**：val ~35 min / test ~40 min（64 分片并行）

---

### T2 · Agent 诊断-编译

- evidence_pack_stale --selftest = **9/9 PASS** ✅
- pack sha256 = **`eb20e329165a5261`**（与卡中一致）✅
- calib/holdout 房子数 = **37 / 37**
- 留出泄漏检查 = **PASS**（G3 断言 0 泄漏）✅
- Agent 调用次数 = **1**（DeepSeek `deepseek-chat`, temperature=0.2, max_tokens=4000）
- 机制 **8** 条 / 规格 **8** 条（spec_type: structural × 4, semantic_prior × 4）

**闸门结果**：
- **passed_gate = False**
- **problems**（1 条）：
  - `observable_signature 里用了事后 oracle 量 true_cost_to_goal_m（拿答案定义问题）`
- 具体：M1（`semantic_lift_amplifies_distance_error`）的 `observable_signature` 中引用了 `true_cost_to_goal_m`。M7 的 signature 中也出现同名 key，但注明 "(oracle, but signature uses only observable)"。

**M1–M8 机制摘要**：
1. **M1** lift > 2.5 时放大距离误差 → 选欧氏近但实际远的候选
2. **M2** 高 multiplier 惩罚了实际最优候选
3. **M3** 语义簇过时：已探索过目标区域、但先验仍指向它
4. **M4** lift 饱和抹平候选间成本差异
5. **M5** 早期决策证据过少 → 过信任单个物体
6. **M6** multiplier floor 制造虚假等价
7. **M7** lift 基于欧氏距离不看墙 → 插墙后过时
8. **M8** 语义与距离信号冲突时过权重语义

**G1–G8 规格摘要**：
- structural: G1(墙隔断簇与目标), G2(decoy 房), G3(死胡同+高 lift), G6(墙截断语义捷径)
- semantic_prior: G4(物体移离目标), G5(稀疏物体), G7(目标在非典型房间), G8(高密度错区)

- agent_raw.json 与 agent_checked.json 已打包 ✅
- **A3_HOLDOUT_PLAN.md 已写** ✅（每条预测 → 留出子集 / 对照 / 指标 / 统计 / 判据）

---

### T3 · idea.md
- diff 落点：§9.1②(❌→🟡) / §9.2 a3''(状态块) / §7 D9((a)(b)双线进展) / §9.3 语义提示(v1→v3)
- "AI"→"Agent"：全文已无 "AI"，均为 "Agent" ✅

---

### T4 · Infinigen
- 生成 6 个场景（seed 44–49），后台低优先
- 状态：后台运行中
- 单场景耗时：约 30 min/场景（无 T1 竞争）
- 是否拖慢 T1：否（T1 完成后才启动）

---

### 打包
- grep 'sk-' = **clean** ✅（仅文档引用，无实际 key）
- 交付内容：card17 证据产物 + card18 所有输出
