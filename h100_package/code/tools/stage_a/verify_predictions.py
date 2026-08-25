#!/usr/bin/env python3
# stage_a/verify_predictions.py — 在**留出建筑**上检验 Agent 提的预测（a3 第 ⑤ 步）
#
# Agent 只看过标定建筑；它提的每条机制都带一个"可观测签名"和一条方向性预测。
# 本模块把签名当**确定性判据**应用到留出建筑的决策上，比较命中组与未命中组。
#
# ⚠ 这里能做的是预测的**观测形式**：
#   Agent 的规格常写成"把生成器的 trap_frequency 拧大 → regret 变大"，
#   但我们还没有生成器（那是 Stage B）。所以在真实留出建筑上检验的是等价命题：
#   **符合该签名的决策，其 regret 是否确实更高**（方向须与 expected_direction 一致）。
#   通过 ≠ 规格成立，只意味着"机制在没见过的房子里仍然成立，值得进 Stage B 去造"。
#
# 沿用 calibrate.py 的统计骨架：AUC / Mann-Whitney / 阴性对照 / 按测地距离分层。

from __future__ import print_function

import numpy as np

from .calibrate import auc, _mwu_p, stratified_auc, B_AUC_MIN, B_P_MAX, STRATIFIED_AUC_MIN


# ---------------------------------------------------------------------------
# 把 Agent 的自然语言签名翻译成确定性判据
# ⚠ 翻译是**人做的**，必须逐条写清楚，不能让 Agent 自己执行代码。
# ---------------------------------------------------------------------------
def sig_M1(d):
    """M1 Graph-distance illusion: 路径距离严格最小 ∧ 候选≥3 ∧ 与次短之差 <2.0 m。"""
    c = d["candidates"]
    if len(c) < 3:
        return False
    pc = np.array([q.get("partial_cost_m", np.nan) for q in c], dtype=float)
    if not np.isfinite(pc).all():
        return False
    order = np.argsort(pc)
    if int(order[0]) != d["chosen_index"]:
        return False
    return bool((pc[order[1]] - pc[order[0]]) < 2.0)


def sig_M2(d, seen_count):
    """M2 Start-point adjacency drift: 已看见类别 ≤1 ∧ 路径距离最小 ∧ frontier 小于中位。"""
    if seen_count is None or seen_count > 1:
        return False
    c = d["candidates"]
    pc = np.array([q.get("partial_cost_m", np.nan) for q in c], dtype=float)
    nc = np.array([q.get("n_cells", 0) for q in c], dtype=float)
    if not np.isfinite(pc).all() or len(c) < 2:
        return False
    if int(np.argmin(pc)) != d["chosen_index"]:
        return False
    return bool(nc[d["chosen_index"]] < np.median(nc))


def sig_M3(d):
    """M3 Small-frontier preference: 选中 frontier < 候选最大 ∧ 路径距离在最小值 1.5 m 内。"""
    c = d["candidates"]
    if len(c) < 2:
        return False
    pc = np.array([q.get("partial_cost_m", np.nan) for q in c], dtype=float)
    nc = np.array([q.get("n_cells", 0) for q in c], dtype=float)
    if not np.isfinite(pc).all():
        return False
    j = d["chosen_index"]
    return bool(nc[j] < nc.max() and (pc[j] - pc.min()) <= 1.5)


def control_sig(d):
    """阴性对照：与几何无关的伪签名（按候选数奇偶）。期望 AUC≈0.5。"""
    return bool(d["n_candidates"] % 2 == 0)


def verify_decision_level(rows, sig_fn, name, expected="increase",
                          dv="regret_m", seen_by_decision=None):
    """决策级检验：命中签名的决策，其 dv 是否显著更高/更低。"""
    hits, vals, geo = [], [], []
    for r in rows:
        for d in r.get("decision_regrets", []):
            if d["spread_m"] < 1.0:
                continue
            try:
                if seen_by_decision is not None:
                    k = (r["scene"], d.get("step"))
                    ok = sig_fn(d, seen_by_decision.get(k))
                else:
                    ok = sig_fn(d)
            except Exception:
                continue
            hits.append(bool(ok))
            vals.append(float(d[dv]))
            geo.append(float(r.get("geodesic_d0", np.nan)))
    hits = np.array(hits); vals = np.array(vals); geo = np.array(geo)
    if hits.sum() < 10 or (~hits).sum() < 10:
        return {"mechanism": name, "n": len(hits), "n_hits": int(hits.sum()),
                "verdict": "样本不足"}
    a = auc(vals, hits)
    p_hi = _mwu_p(vals[hits], vals[~hits])
    p_lo = _mwu_p(vals[~hits], vals[hits])
    st = stratified_auc(vals, hits, geo)
    p = p_hi if expected == "increase" else p_lo
    a_dir = a if expected == "increase" else 1 - a
    passed = bool(a_dir >= B_AUC_MIN and np.isfinite(p) and p <= B_P_MAX
                  and np.isfinite(st["stratified_auc"])
                  and (st["stratified_auc"] if expected == "increase"
                       else 1 - st["stratified_auc"]) >= STRATIFIED_AUC_MIN)
    return {"mechanism": name, "expected": expected, "dv": dv,
            "n": int(len(hits)), "n_hits": int(hits.sum()),
            "mean_hit": float(np.mean(vals[hits])),
            "mean_miss": float(np.mean(vals[~hits])),
            "auc_directional": float(a_dir), "p": float(p),
            "stratified_auc": float(st["stratified_auc"]),
            "passed": passed,
            "verdict": "通过" if passed else "未通过"}


# ===========================================================================
# 可执行谓词：让 selectivity 与留出检验都能**自动**跑（规模化的前提）
# ===========================================================================
# 自然语言签名必须人工翻译成代码，无法规模化。故要求 Agent 额外输出
# `signature_predicate`：一组 AND 条件，字段只许取下面这些**决策时可观测**的量。
OBS_FIELDS = {
    "n_candidates", "chosen_path_distance_m", "chosen_frontier_size_cells",
    "min_path_distance_m", "max_frontier_size_cells", "gap_to_second_shortest_m",
    "n_categories_seen", "categories_seen",
    # per-candidate 语义（**已看见**的东西落在该候选附近 → 决策时可观测）
    "chosen_nearby_seen_categories", "n_chosen_nearby_seen",
    "best_nearby_seen_categories",
}
OPS = {"<", "<=", ">", ">=", "==", "!=", "contains", "not_contains"}


def decision_features(d, seen=None, sem_ch=(), sem_bt=()):
    """从一条决策记录抽出**决策时可观测**的特征向量。"""
    c = d["candidates"]
    pc = np.array([q.get("partial_cost_m", np.nan) for q in c], dtype=float)
    nc = np.array([q.get("n_cells", 0) for q in c], dtype=float)
    j = int(d["chosen_index"])
    order = np.sort(pc[np.isfinite(pc)])
    return {
        "n_candidates": int(d["n_candidates"]),
        "chosen_path_distance_m": float(pc[j]) if np.isfinite(pc[j]) else np.nan,
        "chosen_frontier_size_cells": float(nc[j]),
        "min_path_distance_m": float(np.nanmin(pc)) if np.isfinite(pc).any() else np.nan,
        "max_frontier_size_cells": float(np.nanmax(nc)) if len(nc) else np.nan,
        "gap_to_second_shortest_m": float(order[1] - order[0]) if len(order) > 1 else np.nan,
        "n_categories_seen": int(len(seen)) if seen is not None else 0,
        "categories_seen": list(seen) if seen is not None else [],
        "chosen_nearby_seen_categories": list(sem_ch),
        "n_chosen_nearby_seen": int(len(sem_ch)),
        "best_nearby_seen_categories": list(sem_bt),
    }


def eval_predicate(feat, pred):
    """AND 求值。任一条件字段/算子非法或值缺失 → False。"""
    if not pred:
        return False
    for cnd in pred:
        f, op, v = cnd.get("field"), cnd.get("op"), cnd.get("value")
        if f not in OBS_FIELDS or op not in OPS:
            return False
        x = feat.get(f)
        try:
            if op == "contains":
                if not isinstance(x, list) or str(v) not in x:
                    return False
            elif op == "not_contains":
                if isinstance(x, list) and str(v) in x:
                    return False
            else:
                if x is None or (isinstance(x, float) and not np.isfinite(x)):
                    return False
                v = float(v)
                if op == "<" and not x < v: return False
                if op == "<=" and not x <= v: return False
                if op == ">" and not x > v: return False
                if op == ">=" and not x >= v: return False
                if op == "==" and not x == v: return False
                if op == "!=" and not x != v: return False
        except (TypeError, ValueError):
            return False
    return True


SELECTIVITY_BAND = (0.05, 0.60)


def selectivity(rows, pred, seen_by_decision=None):
    """签名在给定数据上的命中率。落在带外 → 不可用于指导生成（§17.2）。"""
    hits = n = 0
    for r in rows:
        for d in r.get("decision_regrets", []):
            if d["spread_m"] < 1.0 or not d.get("candidates"):
                continue
            seen = (seen_by_decision or {}).get((r["scene"], d.get("step")))
            n += 1
            hits += int(eval_predicate(decision_features(d, seen), pred))
    rate = float(hits) / max(n, 1)
    return {"n_decisions": n, "n_hits": hits, "hit_rate": rate,
            "in_band": bool(SELECTIVITY_BAND[0] <= rate <= SELECTIVITY_BAND[1]),
            "band": list(SELECTIVITY_BAND)}


def verify_predicate(rows, pred, expected="increase", dv="regret_m",
                     seen_by_decision=None):
    """用可执行谓词在留出集上做检验（与 verify_decision_level 同一套统计）。"""
    def sig(d, seen=None):
        return eval_predicate(decision_features(d, seen), pred)
    return verify_decision_level(rows, (lambda d, s=None: sig(d, s)), "predicate",
                                 expected=expected, dv=dv,
                                 seen_by_decision=seen_by_decision or {})
