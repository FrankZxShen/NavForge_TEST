# Stage A 实验记录 · 2026-W31（2026-07-27，Ubuntu）

> 锚点：`idea.md` v6 §9.2 · `REPRODUCE_STAGE_A.md`
> 机器：A100 40GB, CUDA 12.8, Kernel 6.8
> conda env: sagenav (habitat-sim 0.2.5, numpy 1.26.3, scipy 1.13.1, networkx 3.2.1)
> HM3D: val split, 101 场景可用
> git HEAD: 67b776e "Sync NavForge_TEST_0727 delivery workspace"

---

## STAGE-A0 · 离线自测

- 命令: `python -m stage_a.run_stage_a --selftest`
- 结果: **ALL PASS**
  - C0: 4 个合成户型 deadend count 全中 (6/4/1/0)
  - C1: funnel pass=1.000 >= 0.80
  - C2: 无全局规划器调用
  - C3: deadend AUC=0.685, 阴性对照 AUC=0.565
  - C4: AUC 自检 perfect=1.00 inverted=0.00 random=0.50
  - C5: held-out split 确定性 PASS
- 判定: PASS

## STAGE-A1 · HM3D 前置检查

- 参数: `--n-scenes 12 --cell 0.08 --r-core 0.55 --min-region 1.0`
- 结果: 12 场景, 退化 0, 总 deg-1=37
  - regions 范围: 2–24, nav_area 范围: 57–257 m²
- r_core 扫描 (4 场景 × 4 值):

| r_core | regions 范围 | deg-1 | 退化 | 判定 |
|--------|-------------|-------|------|------|
| 0.45 | 2–8 | 6 | 0 | 偏细 |
| **0.55** | **2–8** | **9** | **0** | ✅ |
| 0.65 | 1–5 | 5 | 1 (00803) | 退化 |
| 0.75 | 1–5 | 7 | 1 (00803) | 缩并过度 |

- 选定: `r_core=0.55`（无退化 + deg-1 最高）。理由：0.55 下 12 场景全部正常，region 2–24 分布合理。
- 判定: PASS

## STAGE-A2 · deadend_topo 的 A+B 反标定

- split: calib=12, held-out=8 (n=20 场景，按名字排序后前 60%=calib 后 40%=held-out)
- 参数: `--r-core 0.55 --n-scenes 20 --n-goals 15`

### A 段 · 结构一致性

| 指标 | 值 | 门限 | 结果 |
|------|-----|------|------|
| funnel (多源独立确认) | 1.000 | ≥0.80 | ✅ |
| stability (20 组鲁棒带) | 0.634 | ≥0.60 | ✅ |

注：个别场景 stability 偏低（00802=0.30, 00809=0.40, 00814=0.45），
但总体均值 0.634 过门限。低 stability 场景的共同特征是 deg-1 区域面积小、
门洞净宽接近 r_core 临界值，分割对参数敏感。

### B 段 · 行为接地 (held-out)

| 指标 | 值 | 门限 | 结果 |
|------|-----|------|------|
| held-out AUC | 0.637 | ≥0.65 | ❌ **FAIL** |
| Mann-Whitney p (单侧) | 1.5e-06 | ≤0.05 | ✅ |
| 阴性对照 AUC | 0.509 | ∈[0.35, 0.65] | ✅ |
| Δ(stall\|fires vs quiet) | +0.22 | — | 信号明确 |

### B 段趋势（不同 n_scenes / n_goals）

| 配置 | A stability | B held-out AUC | p | 阴性对照 |
|------|:---------:|:------------:|:-----:|:------:|
| n=12, goals=6 | 0.577 | 0.585 | 0.033 | 0.495 |
| n=20, goals=6 | 0.634 | 0.619 | 0.0005 | 0.479 |
| n=20, goals=10 | 0.634 | 0.637 | 5e-06 | 0.509 |
| n=20, goals=15 | 0.634 | 0.637 | 1.5e-06 | 0.509 |

### 综合判定与解读

- **OVERALL: FAIL**（B held-out AUC 收敛于 0.637，差门限 0.013）
- 信号明确：dead-end 区域 stall=79% vs 非 dead-end=57%（Δ=0.22），p≈10^-6
- 阴性对照正常（AUC≈0.50），管线无系统性偏差
- **解读**：「拓扑 dead-end 预测观测受限执行体卡停」在 HM3D 上成立但比 Infinigen 上弱（Infinigen 自测 AUC=0.685 vs HM3D held-out AUC=0.637）。可能原因：HM3D 真实场景中 dead-end 区域形状更不规则，BlindGreedyBody 在部分大口袋房中仍能找到出口方向。**这是真结果，非管线缺陷。**
- 按 `agent_protocol.md` §2「a2 不过不许进 a3」，a3 校准被阻塞。a3 候选判据 `narrow_gate_stall` 已按证据分析写入 `agent_criteria.py`，但未经 A+B 标定。

## STAGE-A3 · 证据收集与候选判据（部分完成）

### a3-evidence

- 产出: 676 rollouts, 465 stalled (69%), 其中 315 条 (68%) 未被 deadend_topo 解释
- 统计摸底（未解释卡停 vs 非卡停，median）：

| 特征 | 未解释卡停 | 非卡停 | diff |
|------|:--------:|:-----:|:----:|
| degree | 2.00 | 2.00 | 0.00 |
| area_m2 | 5.24 | 4.19 | +1.05 |
| gate_width_min_m | **0.64** | **0.72** | **−0.08** |
| deep_to_gate_m | 1.05 | 0.94 | +0.12 |
| deep_clearance_m | 0.72 | 0.68 | +0.04 |
| elongation | 1.36 | 1.42 | −0.06 |

- 结论：**gate_width_min_m 是唯一有明显分离的特征**。窄门洞（<0.70m）是 deadend_topo 之外的主要失败机制。

### 候选判据 `narrow_gate_stall`

- **机制**：区域最窄门洞 <0.70m 时，BlindGreedyBody 从深点直线趋向域外目标，贴墙滑动方向与门洞法向偏差 → 滑过门洞 → 卡在门框墙角
- **特征**：gate_width_min_m + deep_to_gate_m
- **score**：`(1/gate_width) * (1 + deep_to_gate)`
- **状态**：已写入 `agent_criteria.py`，**未经 A+B 标定**（被 a2 门禁阻塞）

---

## 下一步建议（须 PI 决定）

1. **a2 AUC 门限是否可调整**：0.637 vs 0.65，差 0.013（2%）。Δ=0.22 且 p≈10^-6，信号明确。若 PI 认为 0.65 对 HM3D 过于严格（Infinigen 自测也只有 0.685），可考虑调为 0.60 或对 HM3D 场景降低门限。
2. **若 a2 门禁维持**：`narrow_gate_stall` 需等待 a2 通过后再做 A+B 标定。
3. **若跳过 a2 门禁做 a3**：`narrow_gate_stall` 可直接 `--stage a3 --criterion narrow_gate_stall` 跑 A+B。
4. **特征集扩展**：当前 FEATURE_KEYS 中 gate_width_min_m 的分离度尚可（0.64 vs 0.72），但可能需要更精细的「门洞朝向 vs 区域深点方向夹角」来更精确刻画机制——这是有价值的产出，需 PI 决定是否扩展特征集。
