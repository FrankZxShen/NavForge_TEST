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

# ---------------------------------------------------------------------------
# 模板（取消注释并改写；名字要能说清机制，不要叫 new_criterion_1）
# ---------------------------------------------------------------------------
#
# @register("<mechanism_name>", origin="agent", version=1,
#           doc="一句话说清：什么几何结构 → 导致什么失败机制。"
#               "并写明这是从哪些证据条目归纳出来的。")
# def <mechanism_name>(f):
#     """<机制描述>
#
#     可用特征（criteria.FEATURE_KEYS）：
#       degree                邻接图上的度（出口数）
#       area_m2               区域面积
#       area_frac_of_scene    区域面积占全场景比
#       gate_width_min_m      最窄的相邻门洞净宽
#       gate_width_max_m      最宽的相邻门洞净宽
#       deep_to_gate_m        区域最深点到最近门洞的距离（房间有多"深"）
#       deep_clearance_m      最深点的净空半径（房间有多"敞"）
#       elongation            区域包围盒长宽比（走廊 vs 方厅）
#       n_regions             全场景区域数
#       scene_area_m2         全场景可导航面积
#     """
#     fires = ...
#     score = ...            # 连续分数，越大越"像"该机制；AUC 用它
#     return {"fires": bool(fires), "score": float(score)}
