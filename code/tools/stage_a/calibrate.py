#!/usr/bin/env python3
# stage_a/calibrate.py — C3 的 A+B grounded 反标定引擎
#
# idea.md §2·C3 定义的新反标定方法（**替代 T2 的人工标注+混淆矩阵**）：
#   A · 结构一致性：判据结论要与真实 navmesh 的**确定性计算参考量**一致，
#        且要 (a) 多源独立确认  (b) 阈值鲁棒带内稳定
#   B · 行为接地：判据命中处，要与**冻结的、观测受限的参考执行体**在真实场景里
#        跑出来的 grounded 失败显著相关；三条防线：
#          ① 参考体 ≠ 被课程训练的 π（此处根本没有 π）
#          ② 参考体观测受限（reference_body.assert_observation_limited 硬断言）
#          ③ **留出真实场景验证**（held-out scenes，本文件的 split 负责）
#
# 铁律：失败标签**永远**来自模拟器执行（rollout），判据只吃几何特征。
#      任何一侧越界都会让结论退化成 EXP-013 式同义反复。

import json
import numpy as np

from . import criteria as C
from .navgrid import NavGrid
from .reference_body import BlindGreedyBody, assert_observation_limited

# ---- A 段过关线 ----
A_FUNNEL_MIN = 0.80      # 独立源（pathfinder 漏斗测试）确认率
A_STABILITY_MIN = 0.60   # 阈值鲁棒带内保持命中的比例
FUNNEL_RADIUS = 0.75     # m，判定测地路径「穿过门洞」的容差

# ---- B 段过关线（在 held-out 上判）----
B_AUC_MIN = 0.65
B_P_MAX = 0.05
CONTROL_AUC_BAND = (0.35, 0.65)   # 阴性对照必须落在这里，否则管线本身有偏

# ---- 鲁棒带（阈值扫描）----
ROBUST_BAND = {
    "r_core": [0.45, 0.50, 0.55, 0.60, 0.70],
    "min_region_m2": [0.8, 1.0, 1.5, 2.0],
}


# ===========================================================================
# 场景分析
# ===========================================================================
def analyze_scene(pf, name, n_samples=1500, cell=0.08, r_core=0.55,
                  min_region_m2=1.0, seed=0, verbose=True, grid=None):
    """稠密栅格化 navmesh → 区域分割 → 邻接图 G → 几何特征。

    grid 可复用（鲁棒带扫描时省掉重复栅格化，栅格化是最贵的一步）。
    """
    if grid is None:
        grid = NavGrid.from_pathfinder(pf, cell=cell, n_probe=n_samples)
    grid.segment(r_core=r_core, min_region_m2=min_region_m2)
    G = grid.build_graph()
    if G.number_of_nodes() == 0:
        raise RuntimeError("%s: empty region graph" % name)

    feats = {}
    for rid in G.nodes:
        feats[rid] = C.region_features(grid, G, rid)

    if verbose:
        degs = [G.degree(n) for n in G.nodes]
        print("  [%s] free=%.1fm2 regions=%d edges=%d deg1=%d nav_area=%.1fm2"
              % (name, grid.free_area_m2, G.number_of_nodes(), G.number_of_edges(),
                 sum(1 for d in degs if d == 1), pf.navigable_area))
    return {"name": name, "pf": pf, "grid": grid, "G": G, "feats": feats}


# ===========================================================================
# A 段 · 结构一致性
# ===========================================================================
def funnel_test(scene, rid, n_probe=12, radius=FUNNEL_RADIUS):
    """独立源确认：度=1 的区域，其深点到外部任意点的**测地路径必须全部穿过它唯一的门洞**。

    这条检验完全不用我们自己的栅格分割，用的是 Recast pathfinder 的路径 —— 与源①独立。
    """
    G, grid, pf = scene["G"], scene["grid"], scene["pf"]
    inc = list(G.edges(rid, data=True))
    if len(inc) == 0:
        return {"n_probe": 0, "pass_rate": 0.0, "verdict": "isolated"}
    gates = np.array([[d["gate_xz"][0], d["gate_xz"][1]] for _, _, d in inc])

    deep = grid.to3d(G.nodes[rid]["deep_xz"], G.nodes[rid]["deep_y"])
    deep = pf.snap_point(deep)

    others = [n for n in G.nodes if n != rid]
    if not others:
        return {"n_probe": 0, "pass_rate": 0.0, "verdict": "single_region"}

    rng = np.random.RandomState(hash(str(rid)) % (2 ** 31))
    picks = rng.choice(len(others), size=min(n_probe, len(others)), replace=False)
    ok = tot = 0
    for j in picks:
        tgt_id = others[int(j)]
        tgt = grid.to3d(G.nodes[tgt_id]["deep_xz"], G.nodes[tgt_id]["deep_y"])
        tgt = pf.snap_point(tgt)
        d, poly = pf.geodesic(deep, tgt)
        if not np.isfinite(d) or len(poly) < 2:
            continue
        tot += 1
        poly = np.asarray(poly, dtype=float)
        # 沿折线细分取样，看是否有采样点落在任一门洞的 radius 内
        seg = []
        for k in range(len(poly) - 1):
            a, b = poly[k], poly[k + 1]
            m = max(2, int(np.linalg.norm(b - a) / 0.1))
            for t in np.linspace(0, 1, m):
                seg.append(a + (b - a) * t)
        seg = np.asarray(seg)[:, [0, 2]]
        dmin = np.min(np.linalg.norm(seg[:, None, :] - gates[None, :, :], axis=2))
        if dmin <= radius:
            ok += 1
    rate = float(ok) / tot if tot else 0.0
    return {"n_probe": tot, "n_pass": ok, "pass_rate": rate,
            "verdict": "confirmed" if rate >= A_FUNNEL_MIN else "not_confirmed"}


def robustness_band(pf, name, criterion, base_feats, n_samples=1500, cell=0.08, seed=0,
                    grid=None):
    """阈值鲁棒带：在 ROBUST_BAND 内重扫参数，看命中区域是否稳定存在。

    区域跨参数用「深点空间位置」对齐（±1.0m 内视为同一区域）。
    """
    base_hits = [f for f in base_feats.values() if C.evaluate(criterion, f)["fires"]]
    base_pts = np.array([f["_deep_xz"] for f in base_hits]) if base_hits else np.zeros((0, 2))
    n_settings = 0
    hit_counts = np.zeros(len(base_pts), dtype=int)

    for rc in ROBUST_BAND["r_core"]:
        for mr in ROBUST_BAND["min_region_m2"]:
            try:
                # 用同一张 free 栅格另建 NavGrid，避免污染基线 scene 的分割
                g2 = (NavGrid.from_mask(grid.free, grid.lo, grid.cell, grid.height)
                      if grid is not None else None)
                sc = analyze_scene(pf, name, n_samples=n_samples, cell=cell, r_core=rc,
                                   min_region_m2=mr, seed=seed, verbose=False, grid=g2)
            except Exception:
                continue
            n_settings += 1
            hits = np.array([f["_deep_xz"] for f in sc["feats"].values()
                             if C.evaluate(criterion, f)["fires"]])
            if len(base_pts) == 0 or len(hits) == 0:
                continue
            d = np.linalg.norm(base_pts[:, None, :] - hits[None, :, :], axis=2)
            hit_counts += (d.min(axis=1) <= 1.0).astype(int)

    stability = (hit_counts / float(n_settings)) if n_settings else np.zeros(len(base_pts))
    return {
        "n_settings": n_settings,
        "n_base_hits": len(base_pts),
        "per_hit_stability": [float(x) for x in stability],
        "mean_stability": float(np.mean(stability)) if len(stability) else 0.0,
        "band": ROBUST_BAND,
    }


def segment_A(scenes, criterion, do_robustness=True, n_samples=4000, cell=0.08):
    """A 段总驱动：多源独立确认 + 阈值鲁棒带。"""
    print("\n=== A 段 · 结构一致性（多源独立确认 + 鲁棒带）===")
    per_scene = {}
    all_rates, all_stab = [], []
    for sc in scenes:
        hits = [rid for rid, f in sc["feats"].items() if C.evaluate(criterion, f)["fires"]]
        funnels = {}
        for rid in hits:
            funnels[rid] = funnel_test(sc, rid)
            all_rates.append(funnels[rid]["pass_rate"])
        rob = None
        if do_robustness:
            rob = robustness_band(sc["pf"], sc["name"], criterion, sc["feats"],
                                  n_samples=n_samples, cell=cell, grid=sc["grid"])
            all_stab.extend(rob["per_hit_stability"])
        per_scene[sc["name"]] = {
            "n_regions": sc["G"].number_of_nodes(),
            "n_hits": len(hits),
            "hits": [{"region_id": int(r),
                      "features": {k: v for k, v in sc["feats"][r].items() if not k.startswith("_")},
                      "deep_xz": sc["feats"][r]["_deep_xz"],
                      "funnel": funnels[r]} for r in hits],
            "robustness": rob,
        }
        print("  [%s] hits=%d funnel_pass=%.2f stability=%.2f"
              % (sc["name"], len(hits),
                 np.mean([funnels[r]["pass_rate"] for r in hits]) if hits else float("nan"),
                 rob["mean_stability"] if rob else float("nan")))

    mean_funnel = float(np.mean(all_rates)) if all_rates else 0.0
    mean_stab = float(np.mean(all_stab)) if all_stab else 0.0
    passed = (mean_funnel >= A_FUNNEL_MIN) and (not do_robustness or mean_stab >= A_STABILITY_MIN)
    print("  → A 段: funnel=%.3f (>=%.2f) stability=%.3f (>=%.2f) → %s"
          % (mean_funnel, A_FUNNEL_MIN, mean_stab, A_STABILITY_MIN, "PASS" if passed else "FAIL"))
    return {"per_scene": per_scene, "mean_funnel_pass": mean_funnel,
            "mean_stability": mean_stab, "passed": bool(passed),
            "gates": {"funnel_min": A_FUNNEL_MIN, "stability_min": A_STABILITY_MIN}}


# ===========================================================================
# B 段 · 行为接地
# ===========================================================================
def rollout_scene(scene, body, n_goals=6, seed=0):
    """在场景每个区域深点放 DP，向**测地可达**的他区目标做观测受限 rollout。

    注意：测地可达性只用于**构造样本**（保证失败不是「压根不连通」造成的），
    绝不喂给执行体——执行体只有 try_step。
    """
    G, grid, pf = scene["G"], scene["grid"], scene["pf"]
    rng = np.random.RandomState(seed)
    rows = []
    others_all = list(G.nodes)
    for rid in G.nodes:
        start = pf.snap_point(grid.to3d(G.nodes[rid]["deep_xz"], G.nodes[rid]["deep_y"]))
        cands = [n for n in others_all if n != rid]
        if not cands:
            continue
        rng.shuffle(cands)
        used = 0
        for tgt_id in cands:
            if used >= n_goals:
                break
            goal = pf.snap_point(grid.to3d(G.nodes[tgt_id]["deep_xz"], G.nodes[tgt_id]["deep_y"]))
            gd, _ = pf.geodesic(start, goal)
            if not np.isfinite(gd) or gd < 1.0:
                continue
            r = body.rollout(start, goal)
            r.update({"scene": scene["name"], "region_id": int(rid),
                      "goal_region_id": int(tgt_id), "geodesic_d0": float(gd),
                      "detour_ratio": float(r["path_len"] / gd) if gd > 1e-6 else float("nan")})
            rows.append(r)
            used += 1
    return rows


def auc(scores, labels):
    """秩和 AUC（labels: 1=失败）。返回 nan 若单一类别。"""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels).astype(int)
    if len(np.unique(y)) < 2:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    # 处理并列
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    for k in np.nonzero(cnt > 1)[0]:
        m = inv == k
        ranks[m] = ranks[m].mean()
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _mwu_p(a, b):
    try:
        from scipy.stats import mannwhitneyu
        return float(mannwhitneyu(a, b, alternative="greater").pvalue)
    except Exception:
        return float("nan")


def segment_B(scenes, criterion, n_goals=6, seed=0, tag=""):
    """B 段：grounded rollout → 判据分数 vs 卡停真值 的 AUC / 率差 / 显著性。"""
    print("\n=== B 段 · 行为接地%s ===" % (" [%s]" % tag if tag else ""))
    rows = []
    for sc in scenes:
        body = BlindGreedyBody(sc["pf"])
        assert_observation_limited(body)          # 防线② 硬断言
        r = rollout_scene(sc, body, n_goals=n_goals, seed=seed)
        for x in r:
            f = sc["feats"][x["region_id"]]
            ev = C.evaluate(criterion, f)
            x["crit_fires"] = ev["fires"]
            x["crit_score"] = ev["score"]
        rows.extend(r)
        n_st = sum(1 for x in r if x["stalled"])
        print("  [%s] rollouts=%d stalled=%d (%.0f%%)"
              % (sc["name"], len(r), n_st, 100.0 * n_st / max(len(r), 1)))

    if not rows:
        return {"n_rollouts": 0, "passed": False, "reason": "no rollouts"}

    y = np.array([1 if x["stalled"] else 0 for x in rows])
    s = np.array([x["crit_score"] for x in rows], dtype=float)
    fires = np.array([x["crit_fires"] for x in rows], dtype=bool)

    a = auc(s, y)
    rate_hit = float(y[fires].mean()) if fires.any() else float("nan")
    rate_miss = float(y[~fires].mean()) if (~fires).any() else float("nan")
    p = _mwu_p(y[fires], y[~fires]) if fires.any() and (~fires).any() else float("nan")

    out = {
        "n_rollouts": len(rows),
        "n_stalled": int(y.sum()),
        "stall_rate_overall": float(y.mean()),
        "n_fires": int(fires.sum()),
        "auc": a,
        "stall_rate_criterion_fires": rate_hit,
        "stall_rate_criterion_quiet": rate_miss,
        "rate_diff": (rate_hit - rate_miss) if np.isfinite(rate_hit) and np.isfinite(rate_miss) else float("nan"),
        "mannwhitney_p_greater": p,
        "body": BlindGreedyBody(scenes[0]["pf"]).describe(),
        "rows": rows,
    }
    print("  → AUC=%.3f  stall(fires)=%.2f vs stall(quiet)=%.2f  Δ=%.2f  p=%.4g  (n=%d)"
          % (a, rate_hit, rate_miss, out["rate_diff"], p, len(rows)))
    return out


# ===========================================================================
# 总驱动：calib / held-out split + 阴性对照 + 冻结
# ===========================================================================
def split_scenes(names, holdout_frac=0.4):
    """确定性划分（按名字哈希），保证换机器复现同一 split。"""
    import hashlib
    scored = sorted(names, key=lambda n: hashlib.md5(n.encode()).hexdigest())
    k = max(1, int(round(len(scored) * holdout_frac)))
    heldout = set(scored[:k])
    return [n for n in scored if n not in heldout], sorted(heldout)


def run_calibration(scenes, criterion, n_goals=6, do_robustness=True,
                    holdout_frac=0.4, control="random_control", n_samples=4000, cell=0.08):
    """完整 A+B 标定，返回可直接落盘的报告。"""
    names = [s["name"] for s in scenes]
    calib_names, held_names = split_scenes(names, holdout_frac)
    by_name = {s["name"]: s for s in scenes}
    calib = [by_name[n] for n in calib_names]
    held = [by_name[n] for n in held_names]
    print("\nsplit: calib=%s | held-out=%s" % (calib_names, held_names))

    rep = {"criterion": criterion,
           "criterion_meta": {k: v for k, v in C.get(criterion).items() if k != "fn"},
           "split": {"calib": calib_names, "heldout": held_names}}

    rep["A"] = segment_A(calib or scenes, criterion, do_robustness=do_robustness,
                         n_samples=n_samples, cell=cell)
    rep["B_calib"] = segment_B(calib or scenes, criterion, n_goals=n_goals, tag="calib")
    rep["B_heldout"] = segment_B(held or scenes, criterion, n_goals=n_goals, tag="held-out")
    rep["B_control_heldout"] = segment_B(held or scenes, control, n_goals=n_goals,
                                         tag="held-out/阴性对照")

    bh = rep["B_heldout"]
    ctrl_auc = rep["B_control_heldout"].get("auc", float("nan"))
    ctrl_ok = (not np.isfinite(ctrl_auc)) or (CONTROL_AUC_BAND[0] <= ctrl_auc <= CONTROL_AUC_BAND[1])
    b_pass = (np.isfinite(bh.get("auc", float("nan"))) and bh["auc"] >= B_AUC_MIN
              and np.isfinite(bh.get("mannwhitney_p_greater", float("nan")))
              and bh["mannwhitney_p_greater"] <= B_P_MAX)

    rep["verdict"] = {
        "A_passed": rep["A"]["passed"],
        "B_passed": bool(b_pass),
        "control_sane": bool(ctrl_ok),
        "control_auc": ctrl_auc,
        "overall_passed": bool(rep["A"]["passed"] and b_pass and ctrl_ok),
        "gates": {"A_funnel_min": A_FUNNEL_MIN, "A_stability_min": A_STABILITY_MIN,
                  "B_auc_min": B_AUC_MIN, "B_p_max": B_P_MAX,
                  "control_auc_band": list(CONTROL_AUC_BAND)},
    }
    print("\n=== 判据 %s 的 A+B 结论 ===" % criterion)
    print("  A(结构一致性): %s | B(行为接地,held-out): %s | 阴性对照 AUC=%.3f %s"
          % ("PASS" if rep["A"]["passed"] else "FAIL",
             "PASS" if b_pass else "FAIL", ctrl_auc, "OK" if ctrl_ok else "⚠ 管线有偏"))
    print("  → OVERALL: %s" % ("PASS（可冻结）" if rep["verdict"]["overall_passed"] else "FAIL（不得冻结）"))
    return rep


def strip_rows(rep):
    """落盘用：去掉逐条 rollout（另存），保持报告可读。"""
    import copy
    out = copy.deepcopy({k: v for k, v in rep.items()})
    for k in ("B_calib", "B_heldout", "B_control_heldout"):
        if k in out and isinstance(out[k], dict):
            out[k].pop("rows", None)
    return out


def dump(rep, path):
    with open(path, "w") as fh:
        json.dump(strip_rows(rep), fh, indent=2, ensure_ascii=False, default=str)
    return path
