#!/usr/bin/env python3
# stage_a/agent_criteria.py — **LLM Agent 自生成判据的落点**（Stage A 第 ③ 步）
#
# 这个文件出厂时是空的。这不是遗漏——Stage A 要验证的科学主张就是
# 「Agent 能从真实失败里**自己**长出新判据」，所以判据必须由 Ubuntu 上的
# Claude Code 读 grounded 证据后写进来，**不能由人预置**（预置就等于没验）。
#
# 工作流（详见 stage_a/agent_protocol.md）：
#   1. python -m stage_a.run_stage_a --stage a3-evidence --n-scenes 12
#        → 产出 $NAVFORGE_OUT/stage_a/a3_failure_evidence.json
#   2. Agent 读证据 → 找出「deadend_topo 解释不了的卡停」共有的**几何**结构
#   3. Agent 在本文件里写一个新判据（照下面模板），只能用 criteria.FEATURE_KEYS
#   4. python -m stage_a.run_stage_a --stage a3 --criterion <名字> --n-scenes 12
#        → 同一套 A+B、同一条 held-out；过了才冻结，没过就如实记负结果
#
# 硬约束（违反即结论作废）：
#   * 判据只能读 features 字典里的**几何**字段；**禁止**读 stalled / progress_ratio /
#     n_steps 等任何 rollout 结果字段——那是用被解释项解释自己（EXP-013 同义反复）。
#   * 判据必须是确定性纯函数：不得随机、不得联网、不得调用 LLM、不得读全局状态。
#   * 判据不得直接或间接使用 region_id（那是分割顺序的产物，不是几何）。
#   * 判据阈值必须在 ROBUST_BAND 里稳定；只在单一阈值上成立的判据不予冻结。

from .criteria import register  # noqa: F401


# ===========================================================================
# a3 候选判据 #1: narrow_gate_stall
# 归纳自 a3_failure_evidence.json（20 HM3D 场景, 676 rollouts）
# ===========================================================================
# 证据摘要：
#   未解释卡停(n=315) gate_width_min_m median=0.64m
#   非卡停(n=211)     gate_width_min_m median=0.72m
#   degree/elongation/deep_clearance 两组间几乎无分离（median diff <= 0.06）
#   → 窄门洞是 BlindGreedyBody 的主要未解释失败机制
#
# 机制陈述：
#   当区域的最窄门洞净宽显著小于 HM3D 典型门宽（~0.8-1.1m）时，
#   观测受限执行体从区域深点出发直线趋向域外目标，在接近窄门时
#   因贴墙滑动方向与门洞法向偏差，执行体滑过门洞边缘卡在门框墙角处。
#   此机制同时预言：gate_width_min_m 低 + deep_to_gate_m 高 → stall 概率高。
#
# 阈值理由：gate_width_min_m 的未解释卡停组 median=0.64m，取 0.70m 为门限
#   （留 ~9% 裕度，略高于 median 以避免在典型门宽 0.8m+ 区域误报）。
#   此阈值在后续 A+B 鲁棒带扫描中会受检验。


@register("narrow_gate_stall", origin="agent", version=1,
          doc="窄门洞卡停：BlindGreedyBody 从区域深处直线趋向域外目标，"
              "区域最窄门洞 <0.70m 时执行体贴墙滑动容易错过开口卡在门框。"
              "归纳自 a3_failure_evidence.json 中 gate_width_min_m 在两组间分离明显"
              "（未解释卡停 median=0.64m vs 非卡停 median=0.72m），"
              "而 elongation/deep_clearance/degree 无分离。")
def narrow_gate_stall(f):
    """窄门洞卡停机制：
    门洞净宽越窄、起始点离门越深 → blind greedy 越容易贴墙滑过门洞。
    score = (1/gate_width) * (1 + deep_to_gate) —— 窄门且深区时分数高。
    """
    gw = f["gate_width_min_m"]
    deep = f["deep_to_gate_m"]
    # 只对非 dead-end 区域有意义（degree > 1，dead-end 已被 deadend_topo 覆盖）
    if f["degree"] <= 1 or not np.isfinite(gw) or not np.isfinite(deep):
        return {"fires": False, "score": 0.0}

    # fires: 窄门且有一定深度
    fires = (gw < 0.70) and (deep >= 0.5)

    # score: 门越窄、区域越深 → 分数越高（连续，供 AUC 计算）
    score = (1.0 / max(gw, 0.15)) * (1.0 + deep)
    return {"fires": bool(fires), "score": float(score)}


# numpy import needed for isnan check above
import numpy as np  # noqa: E402
