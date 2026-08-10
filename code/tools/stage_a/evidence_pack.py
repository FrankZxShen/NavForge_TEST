#!/usr/bin/env python3
# stage_a/evidence_pack.py — 给诊断 Agent 的 grounded 证据包（Stage A · a3 入口）
#
# ===========================================================================
# 三条治理约束（idea.md §2·C1/C3；违反任一条，a3 的结论都不成立）
# ===========================================================================
#   G1 Agent 只在**设计期**出现：它读证据、提机制与生成规格；
#      判据一旦冻结即确定性代码，运行期零 agent 参与。
#   G2 **Agent 的判断绝不充当失败真值**。本包里每个 `regret_m` / `found` 都来自
#      模拟器执行 + 全图 oracle 计算，Agent 只能解释它们，不能生产它们。
#      （这是 EXP-013"用 M 的置信度解释 M 的失败"那类套套逻辑的防线。）
#   G3 **held-out 建筑绝不进包**。Agent 看不到的建筑，才能用来检验它提的规格。
#
# 包的内容 = **事实**，不是我们的解读：
#   每条高 regret 决策都给出完整候选集、每个候选的可观测特征、事后算出的真实代价，
#   以及**此刻已经看见过哪些类别的物体**（语义上下文）——诊断语义机制只能靠这一项。

from __future__ import print_function

import json
import os

import numpy as np

SENSOR_RANGE = 5.0        # 与 FrontierBody 一致
TOP_DECISIONS = 40        # 每个类别放多少条高 regret 决策进包


def _seen_categories(decisions, upto_step, instances, sensor_range=SENSOR_RANGE, pf=None):
    """重建"此刻已看见过哪些类别"（语义上下文）。

    用历次决策点位置做代理（没有逐步轨迹落盘）+ **视线检查**（pf 给定时）。
    仍是近似：决策点之间走过的位置没有计入，故偏保守。
    """
    if not instances:
        return []
    P = np.array([o["center"] for o in instances], dtype=float)
    cats = [o["category"] for o in instances]
    seen = set()
    for d in decisions:
        if d.get("step") is None or d["step"] > upto_step:
            continue
        a = np.asarray(d.get("agent_xz", [0, 0]), dtype=float)
        dd = np.hypot(P[:, 0] - a[0], P[:, 2] - a[1])
        for i in np.nonzero(dd <= sensor_range)[0]:
            if pf is not None:
                # 视线检查：没有它会出现"已看见 toilet 但 episode 还在继续"的自相矛盾
                from .semantic_task import line_of_sight
                a3 = np.array([a[0], P[i][1], a[1]], dtype=float)
                if not line_of_sight(pf, a3, P[i]):
                    continue
            seen.add(cats[i])
    return sorted(seen)


def _seen_instances(decisions, upto_step, instances, sensor_range=SENSOR_RANGE, pf=None):
    """同 _seen_categories，但返回**实例**（带位置），供 per-candidate 语义特征使用。"""
    if not instances:
        return []
    P = np.array([o["center"] for o in instances], dtype=float)
    out = []
    for d in decisions:
        if d.get("step") is None or d["step"] > upto_step:
            continue
        a = np.asarray(d.get("agent_xz", [0, 0]), dtype=float)
        dd = np.hypot(P[:, 0] - a[0], P[:, 2] - a[1])
        for i in np.nonzero(dd <= sensor_range)[0]:
            if pf is not None:
                from .semantic_task import line_of_sight
                if not line_of_sight(pf, np.array([a[0], P[i][1], a[1]]), P[i]):
                    continue
            if i not in [j for j, _ in out]:
                out.append((int(i), instances[int(i)]))
    return [o for _, o in out]


CAND_SEM_RADIUS = 4.0     # m，判定"这个候选周围有什么"的半径


def candidate_semantics(cand_xz, seen_inst, all_inst, agent_xz,
                        radius=CAND_SEM_RADIUS):
    """候选 frontier 的语义描述符。

    * `already_seen_nearby` —— **决策时可观测**：机器人**已经看见过**、且位置落在该候选
      附近的物体类别。它们在机器人自己的地图里，可以合法用于签名。
    * `actually_behind` —— **事后量**：该候选背后（比它离 agent 更远）实际有什么。
      机器人当时**看不到**，仅供 Agent 理解机制，**禁止写进签名**（同 true_cost_to_goal_m）。
    """
    c = np.asarray(cand_xz, dtype=float)
    a = np.asarray(agent_xz, dtype=float)
    seen = sorted({o["category"] for o in seen_inst
                   if np.hypot(o["center"][0] - c[0], o["center"][2] - c[1]) <= radius})
    d_ac = float(np.hypot(c[0] - a[0], c[1] - a[1]))
    behind = sorted({o["category"] for o in all_inst
                     if np.hypot(o["center"][0] - c[0], o["center"][2] - c[1]) <= radius
                     and np.hypot(o["center"][0] - a[0], o["center"][2] - a[1]) > d_ac})
    return {"already_seen_nearby": seen, "actually_behind": behind}


def _rel_bearing(agent_xz, cand_xz):
    """候选相对 agent 的方位角（度，0=+x 轴）——给 Agent 一个方向感。"""
    v = np.asarray(cand_xz, float) - np.asarray(agent_xz, float)
    return float(np.degrees(np.arctan2(v[1], v[0])))


def build(census_rows, instances_by_building, calib_buildings,
          top_decisions=TOP_DECISIONS, min_regret_m=1.0, pf_by_building=None):
    """→ 按目标类别组织的证据包（只含 calib 建筑）。"""
    rows = [r for r in census_rows
            if r["scene"].split("#")[0] in set(calib_buildings)]

    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)

    pack_cats = {}
    for cat, rs in sorted(by_cat.items(), key=lambda kv: -len(kv[1])):
        if len(rs) < 8:
            continue                      # 样本太少，不足以谈机制

        found = np.array([bool(x["reached"]) for x in rs])
        tot = np.array([float(x["total_regret_m"]) for x in rs])

        # 收集该类别下所有"有分量"的决策，按 regret 排序
        cand_rows = []
        for r in rs:
            b = r["scene"].split("#")[0]
            inst = instances_by_building.get(b, [])
            drs = r.get("decision_regrets", [])
            for x in drs:
                if x["spread_m"] < 1.0 or x["regret_m"] < min_regret_m:
                    continue
                cand_rows.append((x["regret_m"], r, x, inst))
        cand_rows.sort(key=lambda t: -t[0])

        # **按建筑分层抽样**：稀有类别的证据若全来自一栋楼，提炼出的机制只是对
        # 那一层的过拟合（实测 toilet 的 top-40 决策几乎全来自 00862#f2）。
        # 轮转各建筑，每轮各取其当前最高 regret 的一条。
        per_b = {}
        for t in cand_rows:
            per_b.setdefault(t[1]["scene"].split("#")[0], []).append(t)
        picked, bi = [], 0
        keys = sorted(per_b, key=lambda k: -len(per_b[k]))
        while len(picked) < top_decisions and any(per_b[k] for k in keys):
            k = keys[bi % len(keys)]
            if per_b[k]:
                picked.append(per_b[k].pop(0))
            bi += 1
        n_buildings_cat = len({t[1]["scene"].split("#")[0] for t in cand_rows})

        samples = []
        for _, r, x, inst in picked:
            drs = r.get("decision_regrets", [])
            agent = x["candidates"][0].get("xz")   # 占位；下面用决策里的 agent 位置
            step = x.get("step")
            # 决策自身的 agent 位置在原始 decisions 里，这里用候选反推不可靠，
            # 故从 decision_regrets 携带的候选与 step 组织上下文
            seen = _seen_categories(
                [{"step": y.get("step"), "agent_xz": y.get("agent_xz")}
                 for y in drs if y.get("agent_xz") is not None],
                step if step is not None else 10 ** 9, inst,
                pf=pf_by_building.get(r["scene"].split("#")[0]) if pf_by_building else None)
            best = int(np.argmin([c["oracle_cost_m"] for c in x["candidates"]]))
            cands = []
            for i, c in enumerate(x["candidates"]):
                cands.append({
                    "id": i,
                    "path_distance_to_frontier_m": round(float(c.get("partial_cost_m", np.nan)), 2),
                    "straight_line_distance_m": round(float(c.get("euclid_to_agent_m", np.nan)), 2),
                    "frontier_size_cells": int(c.get("n_cells", 0)),
                    "true_cost_to_goal_m": round(float(c["oracle_cost_m"]), 2),
                    "was_chosen": (i == x["chosen_index"]),
                    "was_best": (i == best),
                })
            samples.append({
                "scene": r["scene"],
                "episode_found_target": bool(r["reached"]),
                "episode_total_regret_m": round(float(r["total_regret_m"]), 1),
                "decision_step": step,
                "regret_m": round(float(x["regret_m"]), 2),
                "n_candidates": x["n_candidates"],
                "n_candidates_shown": len(cands),
                "candidates": cands,
                "categories_seen_before_this_decision": seen,
            })

        pack_cats[cat] = {
            "n_episodes": len(rs),
            "n_buildings_covered": n_buildings_cat,
            "found_rate": round(float(found.mean()), 3),
            "total_regret_m_median": round(float(np.median(tot)), 1),
            "total_regret_m_median_found": (round(float(np.median(tot[found])), 1)
                                            if found.any() else None),
            "total_regret_m_median_not_found": (round(float(np.median(tot[~found])), 1)
                                                if (~found).any() else None),
            "high_regret_decisions": samples,
        }

    return {
        "what_this_is": (
            "Grounded execution evidence from NavForge Stage A. Every record comes from "
            "an actual simulator rollout plus post-hoc oracle computation on the full map. "
            "The robot uses the plain nearest-frontier rule (FBE) and carries no semantic "
            "knowledge whatsoever: it does not know that beds tend to be in bedrooms."),
        "hard_rules_for_the_reader": [
            "G2: You must NOT produce failure labels. `found` and `regret_m` are established "
            "facts from execution; your job is to EXPLAIN them, never to decide what counts "
            "as a failure.",
            "G3: Only calibration buildings appear here. Held-out buildings are invisible to "
            "you, and your proposed specs will be tested on them.",
            "Cite only fields that actually appear in this pack. Do not invent quantities we "
            "did not measure (room-type labels, door open/closed state, lighting).",
        ],
        "field_glossary": {
            "regret_m": "How many metres this choice cost versus the best candidate available "
                        "at that moment (computed post-hoc with a full-map oracle).",
            "path_distance_to_frontier_m": "Distance to this frontier along a path on the "
                                           "PARTIAL map the robot had built so far. **This is "
                                           "the quantity the nearest-frontier rule minimises.**",
            "straight_line_distance_m": "Straight-line distance from the robot to the frontier "
                                        "point (for reference only; the rule does not use it).",
            "frontier_size_cells": "Size of this frontier. Larger means more unexplored area "
                                   "lies behind it.",
            "true_cost_to_goal_m": "Post-hoc oracle: true total cost of reaching the target via "
                                   "this frontier. The robot did NOT know this at decision time.",
            "categories_seen_before_this_decision": "Object categories the robot had already "
                                                    "observed by this point (line-of-sight "
                                                    "checked). This is the only semantic context "
                                                    "available at decision time.",
            "n_candidates": "True number of candidate frontiers at this decision.",
            "n_candidates_shown": "How many of them are listed here.",
        },
        "calibration_buildings": sorted(calib_buildings),
        "by_target_category": pack_cats,
    }


def to_markdown(pack, category, max_decisions=12):
    """Render one category's evidence as compact English text for an LLM context."""
    c = pack["by_target_category"][category]
    L = []
    L.append("# Target category: %s" % category)
    L.append("")
    L.append("- Episodes: %d, spanning %d buildings" % (c["n_episodes"], c["n_buildings_covered"]))
    L.append("- **Found rate: %.0f%%**" % (100 * c["found_rate"]))
    L.append("- Median total regret: %.1f m (found: %s / not found: %s)"
             % (c["total_regret_m_median"], c["total_regret_m_median_found"],
                c["total_regret_m_median_not_found"]))
    L.append("")
    L.append("## High-regret decisions (sampled across buildings, highest cost first)")
    for i, s_ in enumerate(c["high_regret_decisions"][:max_decisions]):
        L.append("")
        L.append("### Decision %d - cost %.1f m (%s, step %s; this episode %s the target)"
                 % (i + 1, s_["regret_m"], s_["scene"], s_["decision_step"],
                    "FOUND" if s_["episode_found_target"] else "**DID NOT FIND**"))
        seen = s_["categories_seen_before_this_decision"]
        L.append("Already seen by now: %s" % (", ".join(seen) if seen else "(nothing yet)"))
        if s_.get("n_candidates_shown", 0) < s_.get("n_candidates", 0):
            L.append("(%d candidates total, %d shown)"
                     % (s_["n_candidates"], s_["n_candidates_shown"]))
        L.append("")
        L.append("| # | path dist to frontier | frontier size | true cost to goal | |")
        L.append("|---|---|---|---|---|")
        for cd in s_["candidates"]:
            tag = ("<- **CHOSEN**" if cd["was_chosen"]
                   else ("<- best available" if cd["was_best"] else ""))
            L.append("| %d | %.1f m | %d | %.1f m | %s |"
                     % (cd["id"], cd["path_distance_to_frontier_m"],
                        cd["frontier_size_cells"], cd["true_cost_to_goal_m"], tag))
    return "\n".join(L)


def save(pack, out_dir, name="a3_evidence_pack.json"):
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, name)
    with open(p, "w") as fh:
        json.dump(pack, fh, ensure_ascii=False, indent=1, default=str)
    return p


# ===========================================================================
# 轨迹单元证据包（PI 2026-07-29c）
# ===========================================================================
# 为什么从"孤立决策"改成"轨迹"：单次决策 regret 中位仅 0.85 m，而每 episode 累计
# 26.8 m —— **损害是序列性的**。按快照给证据，Agent 看不到"早期选错一侧、之后
# 再没回来"这种结构（首轮三条机制全部偏局部且未通过检验，很可能与此有关）。
#
# 为什么必须**配对**：只给失败轨迹，Agent 无法知道哪些模式在成功轨迹里同样存在
# —— 那正是本项目栽过两次的选择偏差（EXP-013 套套逻辑、7-28 条件化假象）。
#
# 为什么要先判 target_validity：L2 检测有 20–30% 误报。若"目标"本就不存在，
# 那条 episode 的失败与 frontier 选择无关，**必须剔除**，否则污染归纳。
APPROACH_RADIUS = 3.0     # m，视为"走近过目标"的半径


def episode_target_validity(r, approach_radius=APPROACH_RADIUS):
    """区分「没找到因为没走到」与「走到了却没找到（目标多半不存在/被遮挡）」。"""
    g = r.get("goal")
    drs = r.get("decision_regrets", [])
    pts = [d["agent_xz"] for d in drs if d.get("agent_xz")]
    if not g or not pts:
        return {"min_distance_to_target_m": None, "verdict": "unknown"}
    P = np.asarray(pts, dtype=float)
    dmin = float(np.min(np.hypot(P[:, 0] - g[0], P[:, 1] - g[2])))
    if r.get("reached"):
        v = "found"
    elif dmin <= approach_radius:
        # 走到了跟前还没检出 → 目标很可能压根不在那儿（检测误报）或被遮挡
        v = "approached_but_never_detected__target_likely_absent"
    else:
        v = "never_approached__genuine_exploration_failure"
    return {"min_distance_to_target_m": round(dmin, 2), "verdict": v}


def _traj_rows(r, instances, pf=None, max_steps=14):
    """把一条 episode 压成决策序列（均匀抽样，保留首尾）。"""
    drs = [d for d in r.get("decision_regrets", []) if d.get("candidates")]
    if not drs:
        return []
    idx = (list(range(len(drs))) if len(drs) <= max_steps
           else sorted(set(np.linspace(0, len(drs) - 1, max_steps).astype(int))))
    pts = [{"step": y.get("step"), "agent_xz": y.get("agent_xz")}
           for y in drs if y.get("agent_xz")]
    out = []
    for i in idx:
        d = drs[i]
        c = d["candidates"]
        pc = [q.get("partial_cost_m", np.nan) for q in c]
        nc = [q.get("n_cells", 0) for q in c]
        best = int(np.argmin([q["oracle_cost_m"] for q in c]))
        j = d["chosen_index"]
        seen_i = _seen_instances(pts, d.get("step") or 10 ** 9, instances, pf=pf)
        axz = d.get("agent_xz") or [0.0, 0.0]
        sem_ch = candidate_semantics(c[j]["xz"], seen_i, instances, axz)
        sem_bt = candidate_semantics(c[best]["xz"], seen_i, instances, axz)
        out.append({
            "decision_ordinal": i + 1,
            "step": d.get("step"),
            "n_candidates": d["n_candidates"],
            "chosen": {"path_distance_to_frontier_m": round(float(pc[j]), 1),
                       "frontier_size_cells": int(nc[j]),
                       "already_seen_categories_near_it": sem_ch["already_seen_nearby"],
                       "_actually_behind_it": sem_ch["actually_behind"]},
            "best_available": {"path_distance_to_frontier_m": round(float(pc[best]), 1),
                               "frontier_size_cells": int(nc[best]),
                               "already_seen_categories_near_it": sem_bt["already_seen_nearby"],
                               "_actually_behind_it": sem_bt["actually_behind"]},
            "regret_m": round(float(d["regret_m"]), 2),
            "categories_seen_by_now": _seen_categories(
                pts, d.get("step") or 10 ** 9, instances, pf=pf),
        })
    return out


def build_trajectory_pack(census_rows, instances_by_building, calib_buildings,
                          categories=None, n_pairs=4, pf_by_building=None,
                          max_steps=14):
    """**配对轨迹**证据包：每对 = 同建筑同类别的一条高代价轨迹 + 一条低代价轨迹。"""
    rows = [r for r in census_rows
            if r["scene"].split("#")[0] in set(calib_buildings)]
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)

    out_cats = {}
    for cat, rs in by_cat.items():
        if categories and cat not in categories:
            continue
        for r in rs:
            r["_validity"] = episode_target_validity(r)

        # 剔除"走到跟前也没检出"的 episode——那不是选择失败
        excluded = [r for r in rs
                    if r["_validity"]["verdict"].startswith("approached_but")]
        usable = [r for r in rs if r not in excluded]
        if len(usable) < 4:
            continue

        # 同建筑内按总 regret 配对：最高 vs 最低
        pairs = []
        by_b = {}
        for r in usable:
            by_b.setdefault(r["scene"].split("#")[0], []).append(r)
        for b in sorted(by_b, key=lambda k: -len(by_b[k])):
            g = sorted(by_b[b], key=lambda r: -float(r["total_regret_m"]))
            if len(g) < 2:
                continue
            hi, lo = g[0], g[-1]
            if float(hi["total_regret_m"]) <= float(lo["total_regret_m"]) * 1.5:
                continue                       # 两条差不多，配了没信息
            inst = instances_by_building.get(b, [])
            pf = (pf_by_building or {}).get(b)
            pairs.append({
                "building": b,
                "costly_trajectory": {
                    "scene": hi["scene"], "found_target": bool(hi["reached"]),
                    "total_regret_m": round(float(hi["total_regret_m"]), 1),
                    "oracle_shortest_path_m": round(float(hi.get("geodesic_d0", 0)), 1),
                    "actual_path_length_m": round(float(hi.get("path_len", 0)), 1),
                    "target_validity": hi["_validity"],
                    "decisions": _traj_rows(hi, inst, pf, max_steps)},
                "efficient_trajectory": {
                    "scene": lo["scene"], "found_target": bool(lo["reached"]),
                    "total_regret_m": round(float(lo["total_regret_m"]), 1),
                    "oracle_shortest_path_m": round(float(lo.get("geodesic_d0", 0)), 1),
                    "actual_path_length_m": round(float(lo.get("path_len", 0)), 1),
                    "target_validity": lo["_validity"],
                    "decisions": _traj_rows(lo, inst, pf, max_steps)},
            })
            if len(pairs) >= n_pairs:
                break
        if not pairs:
            continue

        found = np.array([bool(r["reached"]) for r in usable])
        vc = {}
        for r in rs:
            vc[r["_validity"]["verdict"]] = vc.get(r["_validity"]["verdict"], 0) + 1
        out_cats[cat] = {
            "n_episodes_total": len(rs),
            "n_episodes_excluded_target_likely_absent": len(excluded),
            "n_episodes_usable": len(usable),
            "found_rate_usable": round(float(found.mean()), 3),
            "episode_outcome_breakdown": vc,
            "n_buildings_covered": len(by_b),
            "matched_pairs": pairs,
        }
    return {
        "what_this_is": (
            "Matched-pair TRAJECTORY evidence from NavForge Stage A. Each pair contains one "
            "costly and one efficient search trajectory for the SAME target category in the "
            "SAME building, so that whatever differs between them is a candidate mechanism. "
            "The robot uses the plain nearest-frontier rule and has no semantic knowledge."),
        "why_pairs": (
            "Looking only at failures would be a selection trap: a pattern common to failures "
            "may be equally common in successes. The paired control is what makes a difference "
            "attributable."),
        "target_validity_note": (
            "Targets come from an automatic detector with imperfect precision. Episodes where "
            "the robot came within %.0f m of the target and still did not detect it are "
            "EXCLUDED: there the target was probably never really there, so the failure says "
            "nothing about frontier choice. `episode_outcome_breakdown` reports the counts."
            % APPROACH_RADIUS),
        "hard_rules_for_the_reader": [
            "G2: You must NOT produce failure labels. `regret_m` and `found_target` are "
            "established execution facts; explain them, never redefine them.",
            "G3: Only calibration buildings appear here; your specs will be tested on unseen "
            "held-out buildings.",
            "A mechanism must be SELECTIVE: if your observable signature would match almost "
            "every decision, it cannot guide world generation and will be rejected.",
            "Cite only fields present in this pack.",
        ],
        "calibration_buildings": sorted(calib_buildings),
        "by_target_category": out_cats,
    }


def trajectory_markdown(pack, category, max_pairs=3):
    """把配对轨迹渲染成紧凑英文文本。"""
    c = pack["by_target_category"][category]
    L = ["# Target category: %s" % category, ""]
    L.append("- Usable episodes: %d of %d (%d excluded: robot reached the target's "
             "location but never detected it, so the target was probably not really there)"
             % (int(c["n_episodes_usable"]), int(c["n_episodes_total"]),
                int(c["n_episodes_excluded_target_likely_absent"])))
    L.append("- Found rate on usable episodes: %.0f%%; buildings covered: %d"
             % (100 * float(c["found_rate_usable"]), int(c["n_buildings_covered"])))
    L.append("- Outcome breakdown: %s" % c["episode_outcome_breakdown"])
    for pi, pr in enumerate(c["matched_pairs"][:max_pairs]):
        L.append("")
        L.append("## Pair %d - building %s" % (pi + 1, pr["building"]))
        for key, title, mk in (("costly_trajectory", "COSTLY trajectory", "C"),
                               ("efficient_trajectory", "EFFICIENT trajectory", "E")):
            t = pr[key]
            L.append("")
            L.append("### %s (%s, %s target; total regret %.1f m; walked %.1f m vs "
                     "shortest possible %.1f m)"
                     % (title, t["scene"],
                        "FOUND" if str(t["found_target"]) in ("True", "true") else "DID NOT FIND",
                        float(t["total_regret_m"]), float(t["actual_path_length_m"]),
                        float(t["oracle_shortest_path_m"])))
            L.append("")
            L.append("| decision_id | cands | chosen dist/size | seen near CHOSEN | best dist/size | seen near BEST | regret |")
            L.append("|---|---|---|---|---|---|---|")
            for d in t["decisions"]:
                L.append("| **P%d%s%d** | %d | %.1fm / %d | %s | %.1fm / %d | %s | %.1fm |"
                         % (pi + 1, mk, int(d["decision_ordinal"]), int(d["n_candidates"]),
                            float(d["chosen"]["path_distance_to_frontier_m"]),
                            int(d["chosen"]["frontier_size_cells"]),
                            ",".join(d["chosen"].get("already_seen_categories_near_it", [])[:3]) or "-",
                            float(d["best_available"]["path_distance_to_frontier_m"]),
                            int(d["best_available"]["frontier_size_cells"]),
                            ",".join(d["best_available"].get("already_seen_categories_near_it", [])[:3]) or "-",
                            float(d["regret_m"])))
    return "\n".join(L)
