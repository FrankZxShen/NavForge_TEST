#!/usr/bin/env python3
# stage_a/exp_intervention.py — **最小代价验赌注**：干预式的效应量真的比观察式大吗？
#
# 背景（HANDOFF §8 第 4 条）：
#   v8 计划的核心赌注是"改成对照实验后，混杂被**构造掉**而不是被统计掉，效应量应显著变大"。
#   这条**尚未验证**。如果它不成立，后面五步全白搭。所以先用最小代价单独验它。
#
# 做法：
#   ① 手写 1–2 条 DSL 规格（**不经过 Agent**）——避免把"Agent 能不能理解"混进来；
#   ② 每条规格生成 N 对**配对**世界（treatment / control，除一处外逐格相同）；
#   ③ 同一个**冻结**的 FrontierBody（objectnav + 最近-frontier FBE）跑；
#   ④ 比 `regret_fraction`，统计口径与观察轮**完全一致**（AUC / Mann-Whitney / 分层）。
#
# 关键的一处设计（S2）：在**同一批生成数据**上同时跑两种分析——
#   * 观察式：把观察轮唯一方向正确的机制 M1 的谓词当判据，算 AUC；
#   * 干预式：把"沙发簇有没有被放进去"当标签，算 AUC。
#   同一数据、同一 DV、同一统计量，**唯一的差别就是观察 vs 干预**。
#   这才是这个赌注的干净比法。
#
# ⚠ 三条诚实边界：
#   1. 栅格世界 ≠ 真实扫描。这里只回答"效应量能否被干预放大"。
#   2. 与历史观察值（0.585）比较时，**估计量不同**（"签名能否识别高 regret 决策"
#      vs "世界属性能否抬高 regret"）。可比的是**同一 DV 同一统计量下的效应强度**。
#   3. 冻结执行体**看不见类别**（`_choose` 只用路径距离）。因此任何语义机制对它
#      只能是几何的代理——S2 的期望值本来就是 0.5，它同时充当**管线阴性对照**。

from __future__ import print_function

import argparse
import json
import os
import time

import numpy as np

from . import world_dsl as W
from .calibrate import auc, _mwu_p, stratified_auc, B_AUC_MIN
from .evidence_pack import _seen_instances, candidate_semantics
from .reference_body import FrontierBody, assert_executor_contract, decision_regrets
from .semantic_task import make_detector
from .verify_predictions import decision_features, eval_predicate

# 观察轮的参照系（logs/research_log_2026-W31.md §22.2；
# 谓词原文见 out_stage_a/stage_a/a3_diagnosis_potted_plant.json）
OBSERVATIONAL_REFERENCE = {
    "source": "a3 round 3, held-out, potted plant M1 'Living-Room Anchor Bias'",
    "dv": "regret_fraction",
    "auc_directional": 0.585,
    "stratified_auc": 0.574,
    "mean_hit": 0.355,
    "mean_miss": 0.233,
    "p": 2e-60,
    "threshold": B_AUC_MIN,
    "predicate": [
        {"field": "chosen_nearby_seen_categories", "op": "contains", "value": "couch"},
        {"field": "chosen_path_distance_m", "op": ">", "value": 0.5},
    ],
}

MIN_SPREAD = 1.0          # 与观察轮一致：候选之间差别 <1m 的决策不算"有分量"
FOCUS_ROOM = "R_dist"     # 两条 spec 的干预都落在这间房里


# ---------------------------------------------------------------------------
def _instances(world):
    """把生成世界的物体转成 evidence_pack 认识的 instance 格式。

    位置用 `access_xz`（物体正前方的可站点）而非几何中心：射向家具中心的视线
    必然穿过家具自身，`line_of_sight` 永远判遮挡 → "已看见的类别"恒为空。
    """
    return [{"category": o["category"],
             "center": [o.get("access_xz", o["center_xz"])[0], 0.0,
                        o.get("access_xz", o["center_xz"])[1]]}
            for o in world["objects"]]


def _room_of(rooms, xz):
    for rid, (x0, z0, x1, z1) in rooms.items():
        if x0 <= xz[0] <= x1 and z0 <= xz[1] <= z1:
            return rid
    return None


def _locality(world, d, focus_room):
    """这次决策，`focus_room`（干预所在的房间）是否"在场"。

    ⚠ 必须用**两臂完全相同**的量来切分，否则就是在治疗后变量上分层（选择偏差）。
    房间矩形、门位、起点在配对生成时逐格相同，所以"agent 在哪个房间 / 有没有候选
    落在该房间"是合法的**治疗前**调节变量。
    （反例：不能用"有没有看见沙发"来切——control 里根本没有沙发，会选出 0 条对照。）
    """
    rooms = world["rooms"]
    if _room_of(rooms, d["agent_xz"]) == focus_room:
        return True
    return any(_room_of(rooms, c["xz"]) == focus_room for c in d["candidates"])


def run_world(world, body_kw=None):
    """跑一条 episode，返回 episode 汇总 + 每次决策的（regret + 决策时可观测特征）。"""
    pf = world["pf"]
    kw = dict(task="objectnav", selection="nearest_to_agent")
    kw.update(body_kw or {})
    body = FrontierBody(pf, **kw)
    assert_executor_contract(body)

    T = [[p[0], 0.0, p[1]] for p in world["targets_xz"]]
    goal = np.array([world["nearest_target_xz"][0], 0.0, world["nearest_target_xz"][1]],
                    dtype=np.float32)
    start = np.array([world["start_xz"][0], 0.0, world["start_xz"][1]], dtype=np.float32)

    res = body.rollout(start, goal, detector=make_detector(pf, T))
    dr = decision_regrets(res, pf, goal)

    inst = _instances(world)
    decisions = res.get("decisions", [])
    out = []
    for d in dr:
        if d["spread_m"] < MIN_SPREAD:
            continue
        seen_inst = _seen_instances(decisions, d.get("step"), inst, pf=pf)
        seen_cats = sorted({o["category"] for o in seen_inst})
        j = int(d["chosen_index"])
        cands = d["candidates"]
        best_j = int(np.argmin([c["oracle_cost_m"] for c in cands]))
        sem_ch = candidate_semantics(cands[j]["xz"], seen_inst, inst, d["agent_xz"])
        sem_bt = candidate_semantics(cands[best_j]["xz"], seen_inst, inst, d["agent_xz"])
        feat = decision_features(d, seen_cats,
                                 sem_ch["already_seen_nearby"], sem_bt["already_seen_nearby"])
        out.append({"regret_fraction": float(d["regret_fraction"]),
                    "regret_m": float(d["regret_m"]),
                    "spread_m": float(d["spread_m"]),
                    "step": d.get("step"), "features": feat,
                    "focus_in_play": bool(_locality(world, d, FOCUS_ROOM))})
    ep = {"reached": bool(res["reached"]), "n_steps": int(res["n_steps"]),
          "path_len": float(res["path_len"]),
          "path_ratio": float(res["path_len"]) / max(world["oracle_geodesic_m"], 1e-6),
          "wasted_rate": float(res["wasted_rate"]),
          "oracle_geodesic_m": float(world["oracle_geodesic_m"]),
          "coverage": float(res["map"]["known_free_m2"]) / max(pf.navigable_area, 1e-6),
          "n_decisions": len(out)}
    return ep, out


# ---------------------------------------------------------------------------
# 统计
# ---------------------------------------------------------------------------
def _cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                / max(len(a) + len(b) - 2, 1))
    return float((a.mean() - b.mean()) / s) if s > 1e-12 else float("nan")


def contrast(vals_t, vals_c, strat_t=None, strat_c=None, label="arm"):
    """treatment vs control 的效应量（与观察轮同一套统计量）。"""
    v = np.concatenate([np.asarray(vals_t, float), np.asarray(vals_c, float)])
    y = np.concatenate([np.ones(len(vals_t), int), np.zeros(len(vals_c), int)])
    out = {"label": label, "n_treatment": int(len(vals_t)), "n_control": int(len(vals_c)),
           "mean_treatment": float(np.nanmean(vals_t)) if len(vals_t) else float("nan"),
           "mean_control": float(np.nanmean(vals_c)) if len(vals_c) else float("nan"),
           "auc_directional": float(auc(v, y)),
           "p_greater": float(_mwu_p(vals_t, vals_c)),
           "cohens_d": _cohens_d(vals_t, vals_c)}
    if strat_t is not None and strat_c is not None:
        st = np.concatenate([np.asarray(strat_t, float), np.asarray(strat_c, float)])
        out["stratified_auc"] = float(stratified_auc(v, y, st)["stratified_auc"])
    return out


def shuffle_null(pairs_t, pairs_c, n_rep=400, seed=0):
    """**阴性对照**：在配对内随机交换臂标签，重算 AUC → 零分布。

    干预设计的偏倚检查：若管线本身有偏，零分布不会以 0.5 为中心。
    """
    rng = np.random.RandomState(seed)
    aucs = []
    for _ in range(n_rep):
        a, b = [], []
        for t, c in zip(pairs_t, pairs_c):
            if rng.rand() < 0.5:
                a.extend(t); b.extend(c)
            else:
                a.extend(c); b.extend(t)
        if a and b:
            v = np.concatenate([np.asarray(a, float), np.asarray(b, float)])
            y = np.concatenate([np.ones(len(a), int), np.zeros(len(b), int)])
            aucs.append(auc(v, y))
    aucs = np.asarray([x for x in aucs if np.isfinite(x)], dtype=float)
    return {"n_rep": int(len(aucs)), "mean": float(aucs.mean()) if len(aucs) else float("nan"),
            "sd": float(aucs.std(ddof=1)) if len(aucs) > 1 else float("nan"),
            "q025": float(np.percentile(aucs, 2.5)) if len(aucs) else float("nan"),
            "q975": float(np.percentile(aucs, 97.5)) if len(aucs) else float("nan")}


def paired_episode_test(ep_t, ep_c, key="mean_regret_fraction"):
    """配对的 episode 级检验（每对一个差值）。配对把世界间差异整体消掉。"""
    dif = np.array([a[key] - b[key] for a, b in zip(ep_t, ep_c)
                    if np.isfinite(a[key]) and np.isfinite(b[key])], dtype=float)
    if len(dif) < 6:
        return {"n_pairs": int(len(dif)), "verdict": "样本不足"}
    try:
        from scipy.stats import wilcoxon
        p = float(wilcoxon(dif, alternative="greater").pvalue)
    except Exception:
        p = float("nan")
    return {"n_pairs": int(len(dif)), "mean_diff": float(dif.mean()),
            "frac_pairs_treatment_worse": float(np.mean(dif > 0)),
            "wilcoxon_p_greater": p,
            "cohens_dz": float(dif.mean() / dif.std(ddof=1)) if dif.std(ddof=1) > 1e-12 else float("nan")}


def observational_on_same_data(dec_rows, predicate, dv="regret_fraction"):
    """在**同一批生成数据**上做观察式分析：谓词命中 vs 未命中。

    这是本实验的关键对照——它与干预式分析共享数据、DV 与统计量，
    唯一的差别就是"用签名切分" vs "用干预切分"。
    """
    hit, miss, gh, gm = [], [], [], []
    for r in dec_rows:
        ok = eval_predicate(r["features"], predicate)
        (hit if ok else miss).append(float(r[dv]))
        (gh if ok else gm).append(float(r["oracle_geodesic_m"]))
    if len(hit) < 10 or len(miss) < 10:
        return {"verdict": "样本不足", "n_hits": len(hit), "n": len(hit) + len(miss)}
    out = contrast(hit, miss, gh, gm, label="predicate_hit_vs_miss")
    out["hit_rate"] = float(len(hit)) / float(len(hit) + len(miss))
    return out


# ---------------------------------------------------------------------------
def run_spec(spec_path, n_pairs=120, seed0=0, body_kw=None, verbose=True):
    spec = W.load_spec(spec_path)
    t0 = time.time()
    pairs = W.generate_pairs(spec, n_pairs, seed0=seed0, verbose=verbose)
    if verbose:
        print("  世界生成: %d 对, %.1fs" % (len(pairs), time.time() - t0))

    ep_t, ep_c, dec_t, dec_c, per_pair_t, per_pair_c = [], [], [], [], [], []
    t0 = time.time()
    for k, pr in enumerate(pairs):
        row = {}
        for tag in ("treatment", "control"):
            ep, decs = run_world(pr[tag], body_kw=body_kw)
            for d in decs:
                d["oracle_geodesic_m"] = ep["oracle_geodesic_m"]
                d["arm"] = tag
                d["pair"] = k
            rf = [d["regret_fraction"] for d in decs]
            ep["mean_regret_fraction"] = float(np.mean(rf)) if rf else float("nan")
            ep["mean_regret_m"] = float(np.mean([d["regret_m"] for d in decs])) if decs else float("nan")
            ep["pair"] = k
            ep["arm"] = tag
            row[tag] = (ep, decs)
        ep_t.append(row["treatment"][0]); ep_c.append(row["control"][0])
        dec_t.extend(row["treatment"][1]); dec_c.extend(row["control"][1])
        per_pair_t.append([d["regret_fraction"] for d in row["treatment"][1]])
        per_pair_c.append([d["regret_fraction"] for d in row["control"][1]])
        if verbose and (k + 1) % 20 == 0:
            print("    %d/%d 对已跑完 (%.0fs)" % (k + 1, len(pairs), time.time() - t0))

    rf_t = [d["regret_fraction"] for d in dec_t]
    rf_c = [d["regret_fraction"] for d in dec_c]
    g_t = [d["oracle_geodesic_m"] for d in dec_t]
    g_c = [d["oracle_geodesic_m"] for d in dec_c]

    report = {
        "spec_id": spec["spec_id"],
        "spec_path": spec_path,
        "n_pairs": len(pairs),
        "executor": FrontierBody(pairs[0]["treatment"]["pf"], task="objectnav",
                                 selection="nearest_to_agent",
                                 **(body_kw or {})).describe() if pairs else None,
        "episode_summary": {
            tag: {"reached_rate": float(np.mean([e["reached"] for e in eps])),
                  "mean_steps": float(np.mean([e["n_steps"] for e in eps])),
                  "median_path_ratio": float(np.nanmedian([e["path_ratio"] for e in eps])),
                  "mean_coverage": float(np.nanmean([e["coverage"] for e in eps])),
                  "mean_decisions": float(np.mean([e["n_decisions"] for e in eps]))}
            for tag, eps in (("treatment", ep_t), ("control", ep_c))},
        # ① 干预式：决策级（全部决策）
        "interventional_decision_level": contrast(rf_t, rf_c, g_t, g_c,
                                                  label="treatment_vs_control"),
        # ①b 干预式：只看**干预可能触及**的决策（用两臂相同的房间几何切分）
        "interventional_localized": contrast(
            [d["regret_fraction"] for d in dec_t if d["focus_in_play"]],
            [d["regret_fraction"] for d in dec_c if d["focus_in_play"]],
            [d["oracle_geodesic_m"] for d in dec_t if d["focus_in_play"]],
            [d["oracle_geodesic_m"] for d in dec_c if d["focus_in_play"]],
            label="treatment_vs_control | %s in play" % FOCUS_ROOM),
        "interventional_elsewhere": contrast(
            [d["regret_fraction"] for d in dec_t if not d["focus_in_play"]],
            [d["regret_fraction"] for d in dec_c if not d["focus_in_play"]],
            label="treatment_vs_control | %s NOT in play" % FOCUS_ROOM),
        # ② 干预式：配对 episode 级（方差被配对消掉）
        "interventional_paired_episode": paired_episode_test(ep_t, ep_c),
        # ③ 阴性对照：配对内随机换标签
        "shuffle_null": shuffle_null(per_pair_t, per_pair_c),
        # ④ 观察式：同一批数据、同一 DV、同一统计量
        "observational_same_data_M1": observational_on_same_data(
            dec_t + dec_c, OBSERVATIONAL_REFERENCE["predicate"]),
        "observational_reference": OBSERVATIONAL_REFERENCE,
        "n_decisions": {"treatment": len(dec_t), "control": len(dec_c)},
        "runtime_s": float(time.time() - t0),
    }
    return report, (ep_t, ep_c, dec_t, dec_c)


def print_report(rep):
    print("\n" + "=" * 78)
    print("规格 %s   配对世界 %d 对   决策 T=%d / C=%d"
          % (rep["spec_id"], rep["n_pairs"],
             rep["n_decisions"]["treatment"], rep["n_decisions"]["control"]))
    print("=" * 78)
    for tag in ("treatment", "control"):
        s = rep["episode_summary"][tag]
        print("  %-9s 找到率=%.0f%%  步数=%.0f  path_ratio中位=%.2f  覆盖=%.2f  决策/条=%.1f"
              % (tag, 100 * s["reached_rate"], s["mean_steps"], s["median_path_ratio"],
                 s["mean_coverage"], s["mean_decisions"]))

    d = rep["interventional_decision_level"]
    print("\n  ① 干预式（决策级）  DV=regret_fraction")
    print("     T=%.3f  C=%.3f   AUC=%.3f  分层AUC=%.3f  p=%.2e  d=%.3f"
          % (d["mean_treatment"], d["mean_control"], d["auc_directional"],
             d.get("stratified_auc", float("nan")), d["p_greater"], d["cohens_d"]))

    for key, title in (("interventional_localized", "①b 干预式（只看 %s 在场的决策）" % FOCUS_ROOM),
                       ("interventional_elsewhere", "①c 干预式（%s 不在场的决策 — 应≈0.5）" % FOCUS_ROOM)):
        z = rep.get(key) or {}
        if np.isfinite(z.get("auc_directional", float("nan"))):
            print("\n  %s   n=%d/%d" % (title, z["n_treatment"], z["n_control"]))
            print("     T=%.3f  C=%.3f   AUC=%.3f  分层AUC=%.3f  p=%.2e  d=%.3f"
                  % (z["mean_treatment"], z["mean_control"], z["auc_directional"],
                     z.get("stratified_auc", float("nan")), z["p_greater"], z["cohens_d"]))

    p = rep["interventional_paired_episode"]
    if "mean_diff" in p:
        print("\n  ② 干预式（配对 episode 级，%d 对）" % p["n_pairs"])
        print("     平均差=%+.4f  treatment 更差的比例=%.0f%%  Wilcoxon p=%.2e  dz=%.3f"
              % (p["mean_diff"], 100 * p["frac_pairs_treatment_worse"],
                 p["wilcoxon_p_greater"], p["cohens_dz"]))

    s = rep["shuffle_null"]
    print("\n  ③ 阴性对照（配对内随机换标签 ×%d）: AUC 零分布 %.3f ± %.3f  95%%区间[%.3f, %.3f]"
          % (s["n_rep"], s["mean"], s["sd"], s["q025"], s["q975"]))

    o = rep["observational_same_data_M1"]
    r = rep["observational_reference"]
    print("\n  ④ 观察式（**同一批数据**，用观察轮 M1 的谓词切分）")
    if "auc_directional" in o:
        print("     命中率=%.0f%%  命中=%.3f  未命中=%.3f  AUC=%.3f  分层AUC=%.3f  p=%.2e"
              % (100 * o["hit_rate"], o["mean_treatment"], o["mean_control"],
                 o["auc_directional"], o.get("stratified_auc", float("nan")), o["p_greater"]))
    else:
        print("     %s (n_hits=%s / n=%s)" % (o["verdict"], o.get("n_hits"), o.get("n")))
    print("     历史观察值（真实建筑留出集）: AUC=%.3f  分层=%.3f  门限=%.2f"
          % (r["auc_directional"], r["stratified_auc"], r["threshold"]))

    dd = d["auc_directional"]
    print("\n  ⟹ 干预 AUC %.3f  vs  观察参照 %.3f  vs  门限 %.2f  →  %s"
          % (dd, r["auc_directional"], r["threshold"],
             "干预效应更大" if dd > r["auc_directional"] else "干预效应**未**更大"))


def main():
    ap = argparse.ArgumentParser(
        description="最小代价验赌注：干预式效应量 > 观察式？（手写 DSL，不经 Agent）")
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--specs", nargs="+",
                    default=[os.path.join(here, "specs", "S1_deadend_distractor.json"),
                             os.path.join(here, "specs", "S2_livingroom_anchor.json")])
    ap.add_argument("--n-pairs", type=int, default=120)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(
        os.environ.get("NAVFORGE_OUT", os.path.expanduser("~/navforge_out")), "stage_a"))
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    all_reports = []
    for sp in a.specs:
        print("\n### 规格: %s" % os.path.basename(sp))
        rep, _ = run_spec(sp, n_pairs=a.n_pairs, seed0=a.seed0)
        print_report(rep)
        all_reports.append(rep)
    p = os.path.join(a.out, "v8_intervention_pilot.json")
    with open(p, "w") as fh:
        json.dump(all_reports, fh, ensure_ascii=False, indent=1, default=float)
    print("\nsaved: %s" % p)
    return all_reports


if __name__ == "__main__":
    main()
