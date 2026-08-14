## 执行卡 19 · 回执

**日期**: 2026-08-05
**状态**: 完成

---

### T0 · 停 Infinigen
- 已停 = **是** ✅（gen_44→gen_45→gen_46，全杀）
- 生成到第几个 = gen_46（脚本从 gen_44 开始跑，到 gen_46 时被杀）
- 半成品目录是否保留 = **是**（`gen_44/`、`gen_45/`、`gen_46/` 空目录保留）✅

---

### T1 · 闸门
- `--selftest` = **12/12 PASS** ✅
- 重判卡 18：机制 **0/8** 过闸、规格 **0/8** 过闸 ✅
- 全因 `evidence_decisions` 缺失（洞一）+ `derived_from_mechanism` 缺失
- M7 额外被检出 oracle 量 `true_cost_to_goal_m` 在 signature 中

---

### T2 · 修复轮
- Agent 调用次数 = **1**（累计 2 次，卡 18 + 卡 19）✅
- 过闸机制数 = **8 / 8** ｜ 过闸规格数 = **8 / 8**
- **M7 修复后**：
  - evidence_decisions = 2 条有效引用（`train_05951.json#47/A_sem/24`, `#23`）✅
  - signature 是否只用可观测量 = **是**（`semantic_lift`, `path_distance_to_frontier_m`, `n_seen_semantic_objects`）✅
  - oracle `true_cost_to_goal_m` / `regret_m` 均已移除 ✅
- agent_problems.json / agent_raw_repair.json / agent_checked_repair.json 已打包 ✅
- **未触发 0 条停机条件** ✅

---

### T3 · 留出方案
- `A3_HOLDOUT_PLAN_v2.md` 覆盖了 **8 条规格**（G1–G8），对应 6 条机制（M4/M6 无对应规格——Agent 合理选择）
- 每条含：留出子集 / 对照条件 / 指标 / 统计方法 / 判据
- **本卡未执行检验**，留待卡 20

---

### T4 · 安慰剂 ε 扫描

**三行表**（旧房子 128 栋 × 10 条，仅操纵检验量）：

| ε | 配对 | C−A (SPL) | placebo_max_delta p50 | 接受率 | placebo_not_inert |
|---|---:|---:|---:|---:|---:|
| −1（不限） | 400 | −0.0027 [−0.0109,+0.0059] CI跨0 ✅ | 0.000 | 31.2% | 0 |
| **0.30** | 288 | **−0.0000** [−0.0063,+0.0070] CI跨0 ✅ | 0.000 | 22.5% | 137 |
| 0.10 | 281 | +0.0006 [−0.0054,+0.0075] CI跨0 ✅ | 0.000 | 22.0% | 144 |

**bathroom / kitchen 是否被整组删掉**：**否** ✅。三档均保留全部 6 个目标组（appliance, bathroom, kitchen, seating, sleeping, worksurface）。

**建议的 ε** = **0.30**。理由：C−A(SPL) 精确为 −0.0000（完全惰性），接受率 22.5% 仅比 0.10 少 3.1%，保留更多配对用于确证实验。

**本卡未冻结** ✅（冻结须：① ε 选定；② 在新房子上验证 C−A 真被压到跨 0）

---

### T5 · 周志与 idea
- §33.38–33.41 已写 ✅
- idea.md diff 落点：
  - §9.3 语义旋钮行 → 🟢 **v3 已确证**（235 栋、两 split 复现）
  - §9.1 ② 维持 🟡 并注明"首轮 0/8、修复轮 8/8、待留出检验"
  - §7 D9 补 (b) 线结案

---

### 打包
- grep 'sk-' = clean ✅
