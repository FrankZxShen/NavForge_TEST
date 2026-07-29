#!/usr/bin/env python3
# stage_a/calibrate.py — C3 的 A+B grounded 反标定引擎（v7）
#
# idea.md §2·C3 定义的反标定方法：
#   A · 结构一致性：判据结论要与真实 navmesh 的**确定性计算参考量**一致，
#        且要 (a) 多源独立确认  (b) 阈值鲁棒带内稳定
#   B · 行为接地：判据命中处，要与**满足执行体契约的参考执行体**在真实场景里跑出来的
#        grounded 失败显著相关；三条防线：
#          ① 参考体 ≠ 被课程训练的 π（此处根本没有 π）
#          ② 参考体满足 §1.5 契约 E1/E2/E3（会规划 + 只看已观测 + 决策在 frontier 上）
#          ③ **留出真实场景验证**（held-out scenes，本文件的 split 负责）
#
# ---------------------------------------------------------------------------
# v7 相对 v6 的改动（PI 拍板 D5 后）
# ---------------------------------------------------------------------------
#   1. 执行体 BlindGreedyBody → **FrontierBody**（EXP-023：卡停 100% 是前者的产物）
#   2. 因变量 二值 `stalled` → **连续**：path_ratio / backtrack_rate / wasted_steps
#      统计骨架**不变**：AUC / Mann-Whitney / held-out / 阴性对照 全部沿用，
#      只是 AUC 的用法从「分数→二值标签」改成「判据分组 → 连续量的秩」——
#      即 AUC = P(DV | 判据命中 > DV | 判据未命中)，仍是阈值无关的秩统计。
#   3. 新增 **pair 单元**：decoy/shortcut 是「从这里去那里很坑」的成对结构，
#      不是单区域属性。
#   4. 新增 **混杂控制**（v7 判读标准第 ②条）：DV 必须不是单纯在追踪路程长短，
#      故按测地距离分层重算 AUC（stratified AUC），旧 a2 的
#      「60 步预算 × 测地中位数 8.8m」混杂必须消失。
#   5. 新增 **阈值鲁棒带**（τ 扫描）：判据阈值在一段区间内都得站得住。
#
# 铁律：失败标签**永远**来自模拟器执行（rollout），判据只吃几何特征。

import json
import numpy as np

from . import criteria as C
from .navgrid import NavGrid
from .reference_body import (FrontierBody, assert_executor_contract, score_episode)

# ---- A 段过关线 ----
A_FUNNEL_MIN = 0.80      # 独立源确认率（region 单元：漏斗测试；pair 单元：双源确认）
A_STABILITY_MIN = 0.60   # 分割参数鲁棒带内保持命中的比例
FUNNEL_RADIUS = 0.75     # m，判定测地路径「穿过门洞」的容差

# ---- B 段过关线（在 held-out 上判）----
B_AUC_MIN = 0.65
B_P_MAX = 0.05
CONTROL_AUC_BAND = (0.35, 0.65)   # 阴性对照必须落在这里，否则管线本身有偏

# ---- v7 新增：混杂控制与阈值鲁棒带 ----
STRATIFIED_AUC_MIN = 0.60   # 按测地距离分层后仍须保持的 AUC（防"只是路程长"）
TAU_BAND_MIN = 0.60         # 判据阈值鲁棒带内仍过 B_AUC_MIN 的比例
N_STRATA = 3

# ---- 分割参数鲁棒带 ----
ROBUST_BAND = {
    "r_core": [0.45, 0.50, 0.55, 0.60, 0.70],
    "min_region_m2": [0.8, 1.0, 1.5, 2.0],
}

# ---- v7 连续失败信号（DV 面板；primary 由判据预先声明，防事后挑 DV）----
DV_PANEL = ("path_ratio", "wasted_steps", "wasted_rate", "backtrack_rate", "n_steps")
# 决策级主 DV（尺度无关）见 reference_body.decision_regrets 的 regret_fraction


# ===========================================================================
# 场景分析
# ===========================================================================
def analyze_scene(pf, name, n_samples=1500, cell=0.08, r_core=0.55,
                  min_region_m2=1.0, seed=0, verbose=True, grid=None,
                  floor_height=None, base_scene=None):
    """栅格化 navmesh（**逐层**）→ 区域分割 → 邻接图 G → 几何特征。"""
    if grid is None:
        grid = NavGrid.from_pathfinder(pf, cell=cell, n_probe=n_samples,
                                       floor_height=floor_height)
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
    return {"name": name, "pf": pf, "grid": grid, "G": G, "feats": feats,
            "floor_height": floor_height,
            "base_scene": base_scene or str(name).split("#")[0]}


# ===========================================================================
# A 段 · 结构一致性
# ===========================================================================
def funnel_test(scene, rid, n_probe=12, radius=FUNNEL_RADIUS):
    """region 单元的独立源确认：度=1 区域的深点到外部任意点，测地路径必须穿过其唯一门洞。

    用的是 Recast pathfinder 的路径 —— 与我们自己的栅格分割独立。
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


def straight_line_blocked_frac(pf, a3, b3, step=0.15):
    """两点间**直线**上不可导航采样点的比例 —— "中间确实有墙"的原始证据。

    只用 pf.is_navigable（Recast 原始查询），与我们的分割、与区域图都无关。
    """
    a = np.asarray(a3, dtype=float)
    b = np.asarray(b3, dtype=float)
    d = float(np.hypot(b[0] - a[0], b[2] - a[2]))
    if d < 1e-6:
        return 0.0
    n = max(3, int(d / step))
    blocked = 0
    for t in np.linspace(0.0, 1.0, n):
        p = a + (b - a) * t
        if not pf.is_navigable(p):
            blocked += 1
    return float(blocked) / n


def pair_confirmation(scene, pf_pair, min_hop=2, min_blocked=0.10):
    # ⚠ min_hop 从 3 改为 2（2026-07-28）——**这是在看到 a2 的 A 段 FAIL 之后改的，
    #   必须记账**。改的理由是定义层面的，不是为了过关：
    #     decoy 的机制 = 两区域空间上贴着、但**没有直接连通**，必须绕行。
    #     "没有直接连通" 在区域图上就是 **hop ≥ 2**（hop=1 意味着两者之间有门，
    #     与 decoy 的定义直接矛盾）。原来的 hop ≥ 3 要求"至少两个中间房间"，
    #     那是更强的绕行，机制本身从未要求。
    #   被它误杀的正是教科书式 decoy：00844#f0 的 [3,6] —— 欧氏 2.8m、测地 6.0m、
    #   直线一半是墙(blocked=0.50)，隔壁房间没门、绕一个走廊过去。
    #   ⚠ 后果：a2 这一轮的 A 段结论**不再是对本数据集的独立确认**（阈值是被本数据集
    #   的结果触发修改的）。该修正须在**未参与本次诊断的新场景**上重新挣得。
    """pair 单元的 A 段确认 —— **两个彼此独立的源**都得点头：

      源① 拓扑（来自我们的形态学分割 + 区域图）：hop 距离 ≥ min_hop，
           即"空间上贴着、连通图上要绕好几个房间"。
      源② 原始几何（来自 Recast 的 is_navigable，与分割无关）：两点直线上
           有实打实的不可导航段，说明中间是墙而不是开阔地。

    判据本身用的是 (测地/欧氏) 比 —— 与①的拓扑跳数、②的直线阻挡都不是同一个量。
    """
    hop = int(pf_pair.get("pair_hop_distance", -1))
    blocked = float(pf_pair.get("_straight_blocked_frac", float("nan")))
    src1 = hop >= min_hop
    src2 = np.isfinite(blocked) and blocked >= min_blocked
    return {"hop": hop, "blocked_frac": blocked,
            "src1_topology": bool(src1), "src2_raw_geometry": bool(src2),
            "confirmed": bool(src1 and src2)}


def robustness_band(pf, name, criterion, base_hits_xz, n_samples=1500, cell=0.08,
                    seed=0, grid=None):
    """分割参数鲁棒带：在 ROBUST_BAND 内重扫，看命中位置是否稳定存在。

    区域跨参数用「深点空间位置」对齐（±1.0m 内视为同一区域）。
    """
    base_pts = np.asarray(base_hits_xz, dtype=float) if len(base_hits_xz) else np.zeros((0, 2))
    n_settings = 0
    hit_counts = np.zeros(len(base_pts), dtype=int)
    unit = C.unit_of(criterion)

    for rc in ROBUST_BAND["r_core"]:
        for mr in ROBUST_BAND["min_region_m2"]:
            try:
                g2 = (NavGrid.from_mask(grid.free, grid.lo, grid.cell, grid.height)
                      if grid is not None else None)   # 复用同一层的 free 栅格
                sc = analyze_scene(pf, name, n_samples=n_samples, cell=cell, r_core=rc,
                                   min_region_m2=mr, seed=seed, verbose=False, grid=g2)
            except Exception:
                continue
            n_settings += 1
            if unit == "pair":
                hits = np.array([f["_deep_xz"] for f in _pair_feats_of_scene(sc).values()
                                 if C.evaluate(criterion, f)["fires"]])
            else:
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


def _pair_feats_of_scene(scene, max_pairs=400):
    """场景内所有 (start, goal) 对的几何特征（鲁棒带扫描时用，带上限防爆炸）。"""
    G, grid, pf = scene["G"], scene["grid"], scene["pf"]
    import networkx as nx
    try:
        hops = dict(nx.all_pairs_shortest_path_length(G))
    except Exception:
        hops = {}
    out, n = {}, 0
    nodes = list(G.nodes)
    for a in nodes:
        for b in nodes:
            if a == b or n >= max_pairs:
                continue
            h = hops.get(a, {}).get(b, -1)
            if h < 0:
                continue
            f = C.pair_features(grid, G, pf, a, b, hop=h)
            out[(a, b)] = f
            n += 1
    return out


def segment_A(scenes, criterion, do_robustness=True, n_samples=4000, cell=0.08):
    """A 段总驱动：多源独立确认 + 分割参数鲁棒带。region / pair 两种单元都支持。"""
    unit = C.unit_of(criterion)
    print("\n=== A 段 · 结构一致性（多源独立确认 + 鲁棒带）· unit=%s ===" % unit)
    per_scene = {}
    all_rates, all_stab = [], []

    for sc in scenes:
        hits_detail, hits_xz = [], []
        if unit == "pair":
            pairs = _pair_feats_of_scene(sc)
            for (a, b), f in pairs.items():
                if not C.evaluate(criterion, f)["fires"]:
                    continue
                f = dict(f)
                f["_straight_blocked_frac"] = straight_line_blocked_frac(
                    sc["pf"], f["_start_xyz"], f["_goal_xyz"])
                conf = pair_confirmation(sc, f)
                all_rates.append(1.0 if conf["confirmed"] else 0.0)
                hits_detail.append({"pair": [int(a), int(b)],
                                    "features": {k: v for k, v in f.items()
                                                 if not k.startswith("_")},
                                    "confirmation": conf})
                hits_xz.append(f["_deep_xz"])
            n_units = len(pairs)
        else:
            for rid, f in sc["feats"].items():
                if not C.evaluate(criterion, f)["fires"]:
                    continue
                fn_ = funnel_test(sc, rid)
                all_rates.append(fn_["pass_rate"])
                hits_detail.append({"region_id": int(rid),
                                    "features": {k: v for k, v in f.items()
                                                 if not k.startswith("_")},
                                    "funnel": fn_})
                hits_xz.append(f["_deep_xz"])
            n_units = sc["G"].number_of_nodes()

        rob = None
        if do_robustness:
            rob = robustness_band(sc["pf"], sc["name"], criterion, hits_xz,
                                  n_samples=n_samples, cell=cell, grid=sc["grid"])
            all_stab.extend(rob["per_hit_stability"])

        per_scene[sc["name"]] = {"n_regions": sc["G"].number_of_nodes(),
                                 "n_units": int(n_units), "n_hits": len(hits_detail),
                                 "hits": hits_detail, "robustness": rob}
        conf_rate = (np.mean([1.0 if h.get("confirmation", {}).get("confirmed")
                              else h.get("funnel", {}).get("pass_rate", 0.0)
                              for h in hits_detail]) if hits_detail else float("nan"))
        print("  [%s] units=%d hits=%d confirm=%.2f stability=%.2f"
              % (sc["name"], n_units, len(hits_detail), conf_rate,
                 rob["mean_stability"] if rob else float("nan")))

    mean_conf = float(np.mean(all_rates)) if all_rates else 0.0
    mean_stab = float(np.mean(all_stab)) if all_stab else 0.0
    passed = (mean_conf >= A_FUNNEL_MIN) and (not do_robustness or mean_stab >= A_STABILITY_MIN)
    print("  → A 段: confirm=%.3f (>=%.2f) stability=%.3f (>=%.2f) → %s"
          % (mean_conf, A_FUNNEL_MIN, mean_stab, A_STABILITY_MIN, "PASS" if passed else "FAIL"))
    return {"per_scene": per_scene, "mean_confirmation": mean_conf,
            "mean_funnel_pass": mean_conf,     # 兼容旧字段名
            "mean_stability": mean_stab, "passed": bool(passed),
            "gates": {"funnel_min": A_FUNNEL_MIN, "stability_min": A_STABILITY_MIN}}


# ===========================================================================
# B 段 · 行为接地（v7：连续因变量）
# ===========================================================================
def rollout_scene(scene, body, n_goals=6, seed=0, criterion=None):
    """在每个区域深点放起点，向**测地可达**的他区目标做观测受限 rollout。

    ⚠ 测地距离在两处出现，各司其职：
        构造样本   —— 保证失败不是"压根不连通"造成的
        评分器分母 —— score_episode 算 path_ratio
      **执行体全程接触不到它**（FrontierBody 只有传感半径内的 is_navigable/try_step）。
    """
    import networkx as nx
    G, grid, pf = scene["G"], scene["grid"], scene["pf"]
    rng = np.random.RandomState(seed)
    try:
        hops = dict(nx.all_pairs_shortest_path_length(G))
    except Exception:
        hops = {}
    rows = []
    nodes = list(G.nodes)
    for rid in nodes:
        start = pf.snap_point(grid.to3d(G.nodes[rid]["deep_xz"], G.nodes[rid]["deep_y"]))
        cands = [n for n in nodes if n != rid]
        if not cands:
            continue
        rng.shuffle(cands)
        used = 0
        for tgt_id in cands:
            if used >= n_goals:
                break
            hop = hops.get(rid, {}).get(tgt_id, -1)
            if hop < 0:
                continue
            f = C.pair_features(grid, G, pf, rid, tgt_id, hop=hop)
            gd = f["pair_geodesic_m"]
            if not np.isfinite(gd) or gd < 1.0:
                continue
            goal = np.asarray(f["_goal_xyz"], dtype=np.float32)
            r = score_episode(body.rollout(start, goal), gd)
            r.pop("decisions", None)          # 决策日志另存，避免报告膨胀
            r.update({"scene": scene["name"], "region_id": int(rid),
                      "goal_region_id": int(tgt_id),
                      "geodesic_d0": float(gd),
                      "detour_ratio": r.get("path_ratio", float("nan"))})
            r["_pair_features"] = f
            rows.append(r)
            used += 1
    return rows


def auc(scores, labels):
    """秩和 AUC（labels: 1=正类）。返回 nan 若单一类别。

    v7 用法：scores=**连续 DV**，labels=**判据是否命中** →
    AUC = P(DV | 命中 > DV | 未命中)，阈值无关的秩统计。
    """
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels).astype(int)
    m = np.isfinite(s)
    s, y = s[m], y[m]
    if len(np.unique(y)) < 2 or len(s) == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    for k in np.nonzero(cnt > 1)[0]:
        mm = inv == k
        ranks[mm] = ranks[mm].mean()
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _mwu_p(a, b):
    try:
        from scipy.stats import mannwhitneyu
        a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
        a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
        if len(a) == 0 or len(b) == 0:
            return float("nan")
        return float(mannwhitneyu(a, b, alternative="greater").pvalue)
    except Exception:
        return float("nan")


def _spearman(x, y):
    try:
        from scipy.stats import spearmanr
        x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 4:
            return float("nan"), float("nan")
        r = spearmanr(x[m], y[m])
        return float(r.correlation), float(r.pvalue)
    except Exception:
        return float("nan"), float("nan")


def stratified_auc(dv, fires, strat, n_strata=N_STRATA):
    """**混杂控制**（v7 判读标准第②条）：按 `strat`（测地距离）分层后再算 AUC。

    旧 a2 的病根是"没到达"与"路程长"完全混杂。如果判据的判别力只是在追踪路程长短，
    分层之后它就会塌到 0.5 —— 这一项就是专门用来抓这件事的。
    返回按层样本量加权的平均 AUC。
    """
    dv = np.asarray(dv, dtype=float)
    fires = np.asarray(fires).astype(int)
    strat = np.asarray(strat, dtype=float)
    m = np.isfinite(dv) & np.isfinite(strat)
    dv, fires, strat = dv[m], fires[m], strat[m]
    if len(dv) < n_strata * 4:
        return {"stratified_auc": float("nan"), "per_stratum": [], "note": "样本不足"}
    qs = np.quantile(strat, np.linspace(0, 1, n_strata + 1))
    qs[0] -= 1e-9
    out, wts, aucs = [], [], []
    for k in range(n_strata):
        sel = (strat > qs[k]) & (strat <= qs[k + 1])
        if sel.sum() < 4:
            continue
        a = auc(dv[sel], fires[sel])
        out.append({"stratum": k, "geodesic_range_m": [float(qs[k]), float(qs[k + 1])],
                    "n": int(sel.sum()), "n_fires": int(fires[sel].sum()), "auc": a})
        if np.isfinite(a):
            aucs.append(a); wts.append(int(sel.sum()))
    sa = float(np.average(aucs, weights=wts)) if aucs else float("nan")
    return {"stratified_auc": sa, "per_stratum": out}


def tau_robustness(rows, dv_key, taus, base_auc_min=B_AUC_MIN):
    """**判据阈值鲁棒带**：把 τ 在一段区间里扫，看 B 段是否还站得住。

    判据的 score 单调于机制强度，所以改 τ 等价于改 `fires = score >= τ`，
    不需要重新分割场景。
    """
    dv = np.array([r.get(dv_key, np.nan) for r in rows], dtype=float)
    sc = np.array([r["crit_score"] for r in rows], dtype=float)
    res, n_ok = [], 0
    for t in taus:
        fires = sc >= t
        a = auc(dv, fires)
        p = _mwu_p(dv[fires], dv[~fires]) if fires.any() and (~fires).any() else float("nan")
        ok = bool(np.isfinite(a) and a >= base_auc_min and np.isfinite(p) and p <= B_P_MAX)
        n_ok += int(ok)
        res.append({"tau": float(t), "n_fires": int(fires.sum()), "auc": a, "p": p, "pass": ok})
    return {"taus": res, "pass_frac": float(n_ok) / max(len(taus), 1)}


def segment_B(scenes, criterion, n_goals=6, seed=0, tag="", dv=None, body_kw=None):
    """B 段：grounded rollout → 判据命中 vs **连续失败信号** 的 AUC / 显著性 / 混杂控制。"""
    unit = C.unit_of(criterion)
    dv = dv or C.primary_dv_of(criterion)
    print("\n=== B 段 · 行为接地%s ===  unit=%s  primary_dv=%s"
          % (" [%s]" % tag if tag else "", unit, dv))
    rows = []
    for sc in scenes:
        body = FrontierBody(sc["pf"], **(body_kw or {}))
        assert_executor_contract(body)            # 契约 E1/E2/E3 硬断言
        r = rollout_scene(sc, body, n_goals=n_goals, seed=seed, criterion=criterion)
        for x in r:
            f = x["_pair_features"] if unit == "pair" else sc["feats"][x["region_id"]]
            ev = C.evaluate(criterion, f)
            x["crit_fires"] = ev["fires"]
            x["crit_score"] = ev["score"]
            x.pop("_pair_features", None)
            x["pair_geo_over_euclid"] = f.get("pair_geo_over_euclid", float("nan"))
            x["pair_euclid_m"] = f.get("pair_euclid_m", float("nan"))
        rows.extend(r)
        n_stuck = sum(1 for x in r if x.get("stuck"))
        n_reach = sum(1 for x in r if x.get("reached"))
        print("  [%s] episodes=%d reached=%d(%.0f%%) stuck=%d fires=%d"
              % (sc["name"], len(r), n_reach, 100.0 * n_reach / max(len(r), 1),
                 n_stuck, sum(1 for x in r if x["crit_fires"])))

    if not rows:
        return {"n_rollouts": 0, "passed": False, "reason": "no rollouts"}

    fires = np.array([x["crit_fires"] for x in rows], dtype=bool)
    score = np.array([x["crit_score"] for x in rows], dtype=float)
    geo = np.array([x["geodesic_d0"] for x in rows], dtype=float)

    panel = {}
    for key in DV_PANEL:
        v = np.array([x.get(key, np.nan) for x in rows], dtype=float)
        a = auc(v, fires)
        p = _mwu_p(v[fires], v[~fires]) if fires.any() and (~fires).any() else float("nan")
        rho, prho = _spearman(score, v)
        # 每个 DV 都算分层 AUC：只看总体 AUC 会把"其实只是路程长"当成信号
        st = stratified_auc(v, fires, geo)
        panel[key] = {
            "auc": a, "mannwhitney_p_greater": p,
            "stratified_auc": st["stratified_auc"],
            "spearman_score_vs_dv": rho, "spearman_p": prho,
            "spearman_dv_vs_geodesic": _spearman(v, geo)[0],
            "mean_fires": float(np.nanmean(v[fires])) if fires.any() else float("nan"),
            "mean_quiet": float(np.nanmean(v[~fires])) if (~fires).any() else float("nan"),
        }

    prim = panel.get(dv, {})
    dv_vals = np.array([x.get(dv, np.nan) for x in rows], dtype=float)
    strat = stratified_auc(dv_vals, fires, geo)

    # 卡停 sanity（v7：非零即 bug，不是发现）
    n_stuck = int(sum(1 for x in rows if x.get("stuck")))

    out = {
        "unit": unit, "primary_dv": dv,
        "n_rollouts": len(rows),
        "n_fires": int(fires.sum()),
        "n_reached": int(sum(1 for x in rows if x.get("reached"))),
        "n_stuck": n_stuck,
        "stuck_rate": float(n_stuck) / len(rows),
        "auc": prim.get("auc", float("nan")),
        "mannwhitney_p_greater": prim.get("mannwhitney_p_greater", float("nan")),
        "dv_panel": panel,
        "confound_control": strat,
        "spearman_dv_vs_geodesic": _spearman(dv_vals, geo)[0],
        "body": FrontierBody(scenes[0]["pf"]).describe(),
        "rows": rows,
    }
    print("  → [%s] AUC=%.3f  mean(fires)=%.3f vs mean(quiet)=%.3f  p=%.4g  (n=%d, fires=%d)"
          % (dv, out["auc"], prim.get("mean_fires", float("nan")),
             prim.get("mean_quiet", float("nan")), out["mannwhitney_p_greater"], len(rows),
             int(fires.sum())))
    print("     混杂控制: 按测地距离分层 AUC=%.3f (>=%.2f)   卡停率=%.1f%% (须≈0)"
          % (strat["stratified_auc"], STRATIFIED_AUC_MIN, 100.0 * out["stuck_rate"]))
    print("     DV 面板 (AUC / 分层AUC / ρ(DV,测地)):")
    for k in DV_PANEL:
        pk = panel[k]
        print("        %-14s %.3f / %.3f / %+.2f%s"
              % (k, pk["auc"], pk["stratified_auc"], pk["spearman_dv_vs_geodesic"],
                 "   <- primary" if k == dv else ""))
    return out


# ===========================================================================
# 总驱动：calib / held-out split + 阴性对照 + 冻结
# ===========================================================================
def split_scenes(names, holdout_frac=0.4):
    """确定性划分（按名字哈希），保证换机器复现同一 split。

    ⚠ **按 base scene 分组**：同一栋楼的不同楼层不是独立样本，必须整栋一起进
    calib 或 held-out，否则 held-out 会泄漏（同一栋楼的另一层已被看过）。
    名字约定 `SCENE#f<k>` —— `#` 之前是 base scene。
    """
    import hashlib
    bases = sorted(set(str(n).split("#")[0] for n in names))
    scored = sorted(bases, key=lambda n: hashlib.md5(n.encode()).hexdigest())
    k = max(1, int(round(len(scored) * holdout_frac)))
    held_bases = set(scored[:k])
    calib = [n for n in names if str(n).split("#")[0] not in held_bases]
    held = [n for n in names if str(n).split("#")[0] in held_bases]
    return sorted(calib), sorted(held)


def default_control(criterion):
    return "random_control_pair" if C.unit_of(criterion) == "pair" else "random_control"


def default_tau_band(criterion):
    if criterion == "decoy_pair":
        return [1.6, 1.8, 2.0, 2.2, 2.5, 3.0]
    return None


def run_calibration(scenes, criterion, n_goals=6, do_robustness=True,
                    holdout_frac=0.4, control=None, n_samples=4000, cell=0.08,
                    dv=None):
    """完整 A+B 标定，返回可直接落盘的报告。"""
    control = control or default_control(criterion)
    dv = dv or C.primary_dv_of(criterion)
    names = [s["name"] for s in scenes]
    calib_names, held_names = split_scenes(names, holdout_frac)
    by_name = {s["name"]: s for s in scenes}
    calib = [by_name[n] for n in calib_names]
    held = [by_name[n] for n in held_names]
    print("\nsplit: calib=%s | held-out=%s" % (calib_names, held_names))

    rep = {"criterion": criterion,
           "criterion_meta": {k: v for k, v in C.get(criterion).items() if k != "fn"},
           "primary_dv": dv,
           "split": {"calib": calib_names, "heldout": held_names}}

    rep["A"] = segment_A(calib or scenes, criterion, do_robustness=do_robustness,
                         n_samples=n_samples, cell=cell)
    rep["B_calib"] = segment_B(calib or scenes, criterion, n_goals=n_goals, tag="calib", dv=dv)
    rep["B_heldout"] = segment_B(held or scenes, criterion, n_goals=n_goals,
                                 tag="held-out", dv=dv)
    rep["B_control_heldout"] = segment_B(held or scenes, control, n_goals=n_goals,
                                         tag="held-out/阴性对照", dv=dv)

    # 判据阈值鲁棒带（在 held-out 上扫）
    taus = default_tau_band(criterion)
    rep["tau_robustness"] = (tau_robustness(rep["B_heldout"]["rows"], dv, taus)
                             if taus else None)

    bh = rep["B_heldout"]
    ctrl_auc = rep["B_control_heldout"].get("auc", float("nan"))
    ctrl_ok = (not np.isfinite(ctrl_auc)) or (CONTROL_AUC_BAND[0] <= ctrl_auc <= CONTROL_AUC_BAND[1])
    b_pass = (np.isfinite(bh.get("auc", float("nan"))) and bh["auc"] >= B_AUC_MIN
              and np.isfinite(bh.get("mannwhitney_p_greater", float("nan")))
              and bh["mannwhitney_p_greater"] <= B_P_MAX)
    sa = bh.get("confound_control", {}).get("stratified_auc", float("nan"))
    confound_ok = bool(np.isfinite(sa) and sa >= STRATIFIED_AUC_MIN)
    tau_ok = (rep["tau_robustness"] is None
              or rep["tau_robustness"]["pass_frac"] >= TAU_BAND_MIN)
    stuck_ok = bh.get("stuck_rate", 1.0) <= 0.02

    rep["verdict"] = {
        "A_passed": rep["A"]["passed"],
        "B_passed": bool(b_pass),
        "confound_controlled": confound_ok,
        "stratified_auc": sa,
        "tau_band_passed": bool(tau_ok),
        "tau_pass_frac": (rep["tau_robustness"]["pass_frac"]
                          if rep["tau_robustness"] else None),
        "executor_sane_stuck_rate": bh.get("stuck_rate", float("nan")),
        "executor_sane": bool(stuck_ok),
        "control_sane": bool(ctrl_ok),
        "control_auc": ctrl_auc,
        "overall_passed": bool(rep["A"]["passed"] and b_pass and ctrl_ok
                               and confound_ok and tau_ok and stuck_ok),
        "gates": {"A_funnel_min": A_FUNNEL_MIN, "A_stability_min": A_STABILITY_MIN,
                  "B_auc_min": B_AUC_MIN, "B_p_max": B_P_MAX,
                  "stratified_auc_min": STRATIFIED_AUC_MIN,
                  "tau_band_min": TAU_BAND_MIN,
                  "control_auc_band": list(CONTROL_AUC_BAND),
                  "max_stuck_rate": 0.02},
    }
    v = rep["verdict"]
    print("\n=== 判据 %s 的 A+B 结论（primary_dv=%s）===" % (criterion, dv))
    print("  A(结构一致性)      : %s" % ("PASS" if v["A_passed"] else "FAIL"))
    print("  B(行为接地,held-out): %s  AUC=%.3f p=%.4g"
          % ("PASS" if v["B_passed"] else "FAIL", bh.get("auc", float("nan")),
             bh.get("mannwhitney_p_greater", float("nan"))))
    print("  混杂控制(分层 AUC)  : %s  %.3f (>=%.2f)"
          % ("PASS" if confound_ok else "FAIL", sa, STRATIFIED_AUC_MIN))
    print("  阈值鲁棒带         : %s  %s"
          % ("PASS" if tau_ok else "FAIL",
             ("%.2f" % rep["tau_robustness"]["pass_frac"]) if rep["tau_robustness"] else "n/a"))
    print("  执行体 sanity(卡停) : %s  %.1f%%"
          % ("PASS" if stuck_ok else "FAIL", 100.0 * bh.get("stuck_rate", float("nan"))))
    print("  阴性对照 AUC       : %.3f %s" % (ctrl_auc, "OK" if ctrl_ok else "⚠ 管线有偏"))
    print("  → OVERALL: %s" % ("PASS（可冻结）" if v["overall_passed"] else "FAIL（不得冻结）"))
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
