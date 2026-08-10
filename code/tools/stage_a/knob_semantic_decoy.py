#!/usr/bin/env python3
"""语义 **decoy** 旋钮（v3）：把提示物全部放到一个**错误方向**上，看语义 π 会不会被骗走。

# 为什么是 v3，前两版错在哪

* **v1（卡 14）**：提示物 100% 取"目标自己那一组"，而 `Affinity.score` 对已观测组
  **取 max** ⇒ 同组物体已在 5 m 球内时 max 不变，**干预空转**，通道只被推动 0.61pp。
* **v2（卡 16）**：补了处理强度闸门，净剂量升到 +0.376，但 `k_cues ≥ 6` 时**反转为负**
  （高 lift 臂的 `changed_rate` 反而低于中性臂）。机制：我把 k 件高 lift 提示物
  **撒在目标周围一圈**，k 越大越多 frontier 被同时抬到 2.7 ⇒ **frontier 之间的差异被抹平**
  ⇒ 语义排序塌回 FBE 排序。

  **⇒ max 聚合下，语义是「对比」信号，不是「水平」信号。撒得越均匀越没用。**

# v3 的做法：与插墙旋钮同构

```
try_targeted(墙)       找 start→target 最短路，把墙插在**路上**        → 逼它绕
try_semantic_decoy     找 start→target 最短路，把 k 件高 lift 提示物
                       **全部堆在一个偏离该路径的方向上**              → 骗它走偏
```

三臂仍是 **A 原始 / C 中性提示（同一批位置） / B 高 lift 提示**，
几何逐格相同（提示物用不在 bbox 表里的 assetId ⇒ 不产生占地），
**FBE 三臂必须逐位相同**（阴性对照，不为 0 直接退出码 2）。

# 强度闸门改成「方向对比」（v2 的闸门在这里不适用）

在**错误方向**的代表点 `p` 与**正确方向**的代表点 `ref`（最短路上、距起点同样测地距离）
之间比语义得分：

```
dir_contrast = [score_B(p) − score_B(ref)] − [score_C(p) − score_C(ref)]
```

要求 `dir_contrast ≥ --min-dir-contrast`。它**只看世界不看 rollout（处理前）**、
**两臂用同一对 (p, ref)（对称）**、**FBE 与语义臂看到同一批被接受的 episode（策略无关）**。

# 预注册的方向：**预期 B 比 C 更差**

这不是"语义有没有用"的正面检验，是 v7 decoy 主线的语义版：
既然卡 14B 已测出"拓扑被改动后先验会变成过时情报"，那么**直接在语义通道里造假线索**
应当产生同向、且更大的伤害。判据写在卡 17，跑前定死。

用法（sagenav 环境，从 `code/` 目录起）:

    python -m tools.stage_a.knob_semantic_decoy --selftest        # 合成自测，秒级
    python -m tools.stage_a.knob_semantic_decoy \\
      --houses-dir "$PROCTHOR_HOUSES" --n-houses 512 --n-per-house 50 \\
      --min-area-m2 100 --house-offset 0 --shard 0 --n-shards 64 \\
      --out-dir "$NAVFORGE_WORK/sem_decoy"

退出码 0 = 跑完；1 = 没有配对；2 = **FBE 三臂不一致 / 自测失败**。
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os

import numpy as np

from . import cue_field_contrast as CFC
from .holodeck_export import export_house, is_fully_connected, to_pathfinder
from .knob_semantic_cue import (FROZEN, GHOST_ASSET, KEYS, group_member,
                                pick_groups, run_policy, with_cues)
from .semantic_prior import group_of

DEFAULT_NEAR = CFC.NEIGHBORHOOD_M


# ---------------------------------------------------------------------------
# 测地距离场（对全部可走格一次算完；GridPathfinder 按源缓存，所以只有 2 次冷 Dijkstra）
# ---------------------------------------------------------------------------
def dist_field(pf, xyz):
    """从 `xyz` 出发到每个可走格的测地距离，形状与 `pf.free` 相同（不可达 = inf）。"""
    src = pf._cell(pf.snap_point(np.asarray(xyz, dtype=np.float32)))
    dist, _pred = pf._dijkstra(src)
    out = np.full(pf.free.shape, np.inf, dtype=float)
    nid = pf._node_id
    m = nid >= 0
    out[m] = dist[nid[m]]
    return out


def pick_decoy_region(pf, ex, start_xyz, target_xyz, lo_frac, hi_frac,
                      away_frac, rng, n_sample=4000):
    """挑一个「代价相当、但方向是错的」区域。

    条件（全部只用几何，与任何策略无关）：
      * `g_start(p) ∈ [lo_frac, hi_frac] × d0`  —— 早期是个**活的**竞争选项
      * `g_target(p) ≥ away_frac × d0`          —— 去了**不会**更接近目标（是绕路）
    在满足条件的格子里取 `g_target(p)` 最大的那个（最"错"的方向）。

    同时返回 `ref`：最短路上、与 p **距起点测地距离最接近**的点 —— 这样
    「方向对比」比的才是方向，不是距离。
    """
    d0, path = pf.geodesic(np.asarray(start_xyz, dtype=np.float32),
                           np.asarray(target_xyz, dtype=np.float32))
    if not np.isfinite(d0) or d0 <= 0 or len(path) < 4:
        return None
    gs = dist_field(pf, start_xyz)
    gt = dist_field(pf, target_xyz)
    ok = (np.isfinite(gs) & np.isfinite(gt)
          & (gs >= lo_frac * d0) & (gs <= hi_frac * d0)
          & (gt >= away_frac * d0))
    idx = np.argwhere(ok)
    if len(idx) == 0:
        return None
    if len(idx) > n_sample:                       # 大房子里限一下，确定性地取样
        idx = idx[rng.choice(len(idx), n_sample, replace=False)]
    j = int(np.argmax(gt[idx[:, 0], idx[:, 1]]))
    pi, pj = int(idx[j][0]), int(idx[j][1])
    o, c = ex["origin"], ex["cell"]
    p_xz = (o[0] + pi * c, o[1] + pj * c)
    g_p = float(gs[pi, pj])

    # ref：最短路上与 p 距起点测地距离最接近的点
    best, ref = None, None
    for q in path:
        qi = pf._cell(np.asarray(q, dtype=np.float32))
        if not pf._ok(*qi):
            continue
        gq = float(gs[qi[0], qi[1]])
        if not np.isfinite(gq):
            continue
        if best is None or abs(gq - g_p) < best:
            best, ref = abs(gq - g_p), (o[0] + qi[0] * c, o[1] + qi[1] * c)
    if ref is None:
        return None
    return {"p_xz": p_xz, "ref_xz": ref, "d0": float(d0),
            "g_start_p": g_p, "g_target_p": float(gt[pi, pj]),
            "detour_ratio": float((g_p + gt[pi, pj]) / d0)}


def cluster_positions(ex, center_xz, k, radius_m, group, rng,
                      near_m=DEFAULT_NEAR, exclude_category=None, tries=600):
    """在 `center` 半径内挑 k 个可走格；**避开该组已经在场的地方**（防 max 饱和）。"""
    free, o, c = ex["free"], ex["origin"], ex["cell"]
    idx = np.argwhere(free)
    if len(idx) == 0:
        return []
    w = np.stack([o[0] + idx[:, 0] * c, o[1] + idx[:, 1] * c], axis=1)
    d = np.hypot(w[:, 0] - center_xz[0], w[:, 1] - center_xz[1])
    cand = w[d <= radius_m]
    if len(cand) == 0:
        return []
    order = rng.permutation(len(cand))[:tries]
    fresh = [tuple(map(float, cand[i])) for i in order
             if not CFC.group_present(ex["objects"], cand[i], group, near_m,
                                      exclude_category)]
    return fresh[:k]


def placebo_field_delta(aff, target_group, objs_a, objs_c, positions, near_m,
                        exclude_category=None):
    """安慰剂臂相对原始臂，把语义场**改动了多少**（取绝对值的最大与均值）。

    卡 19 的发现：把中性组按 `|lift−1|` 收紧**并不能**消掉安慰剂副作用 ——
    分层实测里 `|lift−1| ≤ 0.02` 那层的 `C−A(spl)` 仍然显著（−0.0036）。
    根因是 `Affinity.score` 取 **max**：若 frontier 邻域原本的最高 lift **低于 1**
    （例如 bathroom 目标只看见 sleeping，lift 0.25），那么加一个 lift=1.00 的"中性"物
    会把 max 从 0.25 抬到 1.00 —— **`|lift−1|=0` 却是一次大扰动**。
    ⇒ 该约束的不是 lift 这个**代理量**，而是**语义场本身的改动幅度**。
    """
    da = []
    for q in positions:
        sa = CFC.field_score(aff, target_group, objs_a, q, near_m, exclude_category)
        sc = CFC.field_score(aff, target_group, objs_c, q, near_m, exclude_category)
        da.append(abs(sc - sa))
    if not da:
        return {"placebo_max_delta": 0.0, "placebo_mean_delta": 0.0}
    return {"placebo_max_delta": float(np.max(da)),
            "placebo_mean_delta": float(np.mean(da))}


def dir_contrast(aff, target_group, objs_c, objs_b, p_xz, ref_xz, near_m,
                 exclude_category=None):
    """方向对比：错误方向相对正确方向被抬高了多少（B 相对 C）。"""
    def s(objs, q):
        return CFC.field_score(aff, target_group, objs, q, near_m, exclude_category)
    cb = s(objs_b, p_xz) - s(objs_b, ref_xz)
    cc = s(objs_c, p_xz) - s(objs_c, ref_xz)
    return {"contrast_B": float(cb), "contrast_C": float(cc),
            "dir_contrast": float(cb - cc),
            "score_B_decoy": float(s(objs_b, p_xz)),
            "score_B_ref": float(s(objs_b, ref_xz))}


# ---------------------------------------------------------------------------
def study_house(house, name, a, affinity):
    from .holodeck_rollout import build_episodes
    ex = export_house(house, cell=a.cell, furniture_blocks=True)
    pf = to_pathfinder(ex, seed=a.seed)
    rng = np.random.RandomState(a.seed)
    eps = build_episodes(ex, pf, n_per_house=a.n_per_house, seed=a.seed)
    rows = []
    skips = {"no_group": 0, "no_pair_group": 0, "no_region": 0,
             "no_pos": 0, "weak_contrast": 0, "placebo_not_inert": 0}

    for ep in eps:
        tg = group_of(ep["category"])
        if tg is None:
            skips["no_group"] += 1
            continue
        gp = pick_groups(affinity, tg, ep["category"])
        if gp is None:
            skips["no_pair_group"] += 1
            continue
        (g_hi, lift_hi), (g_neu, lift_neu) = gp

        reg = pick_decoy_region(pf, ex, ep["start"], ep["nearest_target"],
                                a.lo_frac, a.hi_frac, a.away_frac, rng)
        if reg is None:
            skips["no_region"] += 1
            continue
        pos = cluster_positions(ex, reg["p_xz"], a.k_cues, a.cluster_r_m, g_hi,
                                rng, near_m=a.near_m,
                                exclude_category=ep["category"])
        if len(pos) < a.k_cues:
            skips["no_pos"] += 1
            continue

        cat_hi = group_member(g_hi, exclude=ep["category"])
        cat_neu = group_member(g_neu, exclude=ep["category"])
        worlds = {"A": ex, "C": with_cues(ex, pos, cat_neu),
                  "B": with_cues(ex, pos, cat_hi)}
        dc = dir_contrast(affinity, tg, worlds["C"]["objects"],
                          worlds["B"]["objects"], reg["p_xz"], reg["ref_xz"],
                          a.near_m, exclude_category=ep["category"])
        if dc["dir_contrast"] < a.min_dir_contrast:
            skips["weak_contrast"] += 1
            continue

        # 卡 19 T4：安慰剂臂必须**几乎不改变语义场**。约束的是场差，不是 lift。
        pd = placebo_field_delta(
            affinity, tg, ex["objects"], worlds["C"]["objects"],
            CFC.sample_positions(ex["free"], ex["origin"], ex["cell"],
                                 a.placebo_samples, rng),
            a.near_m, exclude_category=ep["category"])
        if a.max_placebo_delta >= 0 and pd["placebo_max_delta"] > a.max_placebo_delta:
            skips["placebo_not_inert"] += 1
            continue

        cell = {"category": ep["category"], "target_group": tg,
                "cue_cat_hi": cat_hi, "cue_cat_neutral": cat_neu,
                "cue_group_hi": g_hi, "lift_hi": lift_hi,
                "cue_group_neutral": g_neu, "lift_neutral": lift_neu,
                "n_cues": len(pos), "detour_ratio": reg["detour_ratio"],
                "g_start_p": reg["g_start_p"], "d0": reg["d0"]}
        cell.update(dc)
        cell.update(pd)
        for w, exw in worlds.items():
            for pol in ("fbe", "sem"):
                cell["%s_%s" % (w, pol)] = run_policy(
                    pf, exw, ep, ep["oracle_geodesic_m"], pol, affinity)
        rows.append(cell)
    return {"house": name, "n_episodes": len(eps), "n_paired": len(rows),
            "skips": skips, "pairs": rows}


def _boot(v, seed=0, n=8000, alpha=0.05):
    """建筑级 cluster bootstrap。`alpha` 可设 0.025 走 Bonferroni（SR/SPL 共同主指标）。"""
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    r = np.random.RandomState(seed)
    b = v[r.randint(0, len(v), size=(n, len(v)))].mean(axis=1)
    lo, hi = 100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)
    return float(v.mean()), float(np.percentile(b, lo)), float(np.percentile(b, hi))


def analyse(results, metrics=("reached", "spl", "n_frontier_decisions", "path_len"),
            alpha=0.05):
    H = [h for h in results if "skip" not in h and h.get("n_paired")]
    if not H:
        return {}
    P = [p for h in H for p in h["pairs"]]
    out = {"n_houses": len(H), "n_pairs": len(P), "ci_alpha": float(alpha)}

    worst = 0.0
    for p in P:
        for k in ("reached", "n_frontier_decisions", "path_len"):
            v = [p["%s_fbe" % w][k] for w in ("A", "C", "B")]
            worst = max(worst, float(max(v) - min(v)))
    out["fbe_arms_max_abs_diff"] = worst

    def rate(w):
        nd = sum(p["%s_sem" % w]["n_semantic_decisions"] or 0 for p in P)
        ch = sum(p["%s_sem" % w]["n_semantic_changed_decisions"] or 0 for p in P)
        return float(ch) / max(nd, 1)
    out["changed_rate"] = {w: rate(w) for w in ("A", "C", "B")}
    out["net_dose_changed_per_ep"] = float(
        np.mean([p["B_sem"]["n_semantic_changed_decisions"] or 0 for p in P])
        - np.mean([p["C_sem"]["n_semantic_changed_decisions"] or 0 for p in P]))
    for k in ("dir_contrast", "detour_ratio", "placebo_max_delta"):
        out["%s_p10" % k] = float(np.percentile([p[k] for p in P], 10))
        out["%s_p50" % k] = float(np.percentile([p[k] for p in P], 50))
    out["skips"] = {}
    for h in H:
        for k, v in (h.get("skips") or {}).items():
            out["skips"][k] = out["skips"].get(k, 0) + int(v)

    def per_house(fn):
        return [np.mean([fn(p) for p in h["pairs"]]) for h in H]

    for m in metrics:
        blk = {"%s_%s" % (w, pol): float(np.mean([p["%s_%s" % (w, pol)][m] for p in P]))
               for w in ("A", "C", "B") for pol in ("fbe", "sem")}
        # ⚠ 本旋钮**预期 B 比 C 差**，所以原样报 B−C，不做"正数=更好"的翻转。
        blk["decoy_effect_B_minus_C"] = _boot(
            per_house(lambda p: p["B_sem"][m] - p["C_sem"][m]), 1, alpha=alpha)
        blk["object_count_C_minus_A"] = _boot(
            per_house(lambda p: p["C_sem"][m] - p["A_sem"][m]), 2, alpha=alpha)
        out[m] = blk
    return out


def _print(R, path):
    print("=" * 88)
    print("语义 decoy 旋钮 v3（A 原始 / C 中性提示 / B 高lift提示，**全部堆在错误方向**）")
    print("=" * 88)
    if not R:
        print("[FAIL] 没有配对")
        return
    print("房子 %d 栋 / 配对 %d 条" % (R["n_houses"], R["n_pairs"]))
    d = R["fbe_arms_max_abs_diff"]
    print("阴性对照：FBE 三臂最大差异 = %.10g   %s"
          % (d, "✅ 精确为 0" if d == 0 else "❌ **不为 0，先查 bug**"))
    cr = R["changed_rate"]
    print("处理强度：changed_rate A=%.4f%% C=%.4f%% B=%.4f%% ｜ **净剂量 %.3f 条/episode**"
          % (100 * cr["A"], 100 * cr["C"], 100 * cr["B"], R["net_dose_changed_per_ep"]))
    print("方向对比 dir_contrast p10/p50 = %.3f / %.3f ｜ 绕行比 detour p10/p50 = %.2f / %.2f"
          % (R["dir_contrast_p10"], R["dir_contrast_p50"],
             R["detour_ratio_p10"], R["detour_ratio_p50"]))
    print("安慰剂惰性 placebo_max_delta p10/p50 = %.3f / %.3f  （越小越惰）"
          % (R.get("placebo_max_delta_p10", float("nan")),
             R.get("placebo_max_delta_p50", float("nan"))))
    sk = R.get("skips") or {}
    tot = R["n_pairs"] + sum(sk.values())
    print("弃用统计：%s ｜ 接受率 %.1f%%" % (sk, 100.0 * R["n_pairs"] / max(tot, 1)))
    print("CI 水平：%.1f%%（alpha=%.3f）%s"
          % (100 * (1 - R.get("ci_alpha", 0.05)), R.get("ci_alpha", 0.05),
             "  ← Bonferroni，SR/SPL 共同主指标" if R.get("ci_alpha", 0.05) < 0.05 else ""))
    for m in ("reached", "spl", "n_frontier_decisions", "path_len"):
        if m not in R:
            continue
        b = R[m]
        print("-" * 88)
        print("【%s】 A_sem=%.4f  C_sem=%.4f  B_sem=%.4f" % (m, b["A_sem"], b["C_sem"], b["B_sem"]))
        for lab, key in (("★ 语义 decoy 效应 (B−C)  **预期为「更差」**", "decoy_effect_B_minus_C"),
                         ("  物体数效应 (C−A)  应≈0", "object_count_C_minus_A")):
            mu, lo, hi = b[key]
            star = "  **CI不跨0**" if (lo > 0 or hi < 0) else ""
            print("    %-40s %+9.4f [%+9.4f, %+9.4f]%s" % (lab, mu, lo, hi, star))
    print("=" * 88)
    print("saved: %s" % path)


# ---------------------------------------------------------------------------
def selftest():
    """合成一个「两条岔路等长、一条通目标一条是绕路」的世界，验证选区与方向对比。"""
    from .pathfinder_api import GridPathfinder
    from .semantic_policy import Affinity
    ok = True
    cell = 0.05
    H = W = 240
    free = np.zeros((H, W), dtype=bool)
    free[20:220, 115:125] = True          # 竖直主走廊
    free[20:30, 20:220] = True            # 下横廊（通目标）
    free[210:220, 20:220] = True          # 上横廊（绕路）
    ex = {"free": free, "origin": (0.0, 0.0), "cell": cell, "objects": []}
    pf = GridPathfinder(free, cell=cell, origin=(0.0, 0.0), y=0.0)
    start = np.array([120 * cell, 0.0, 120 * cell], dtype=np.float32)
    target = np.array([25 * cell, 0.0, 30 * cell], dtype=np.float32)
    rng = np.random.RandomState(0)
    reg = pick_decoy_region(pf, ex, start, target, 0.5, 1.3, 0.9, rng)
    checks = [("选出了 decoy 区域", reg is not None, reg is not None)]
    if reg:
        px, pz = reg["p_xz"]
        checks += [
            ("decoy 落在**上**横廊（错误方向）", px > 200 * cell, round(px, 2)),
            ("ref 落在**下**横廊（正确方向）", reg["ref_xz"][0] < 60 * cell,
             round(reg["ref_xz"][0], 2)),
            ("绕行比 > 1.5", reg["detour_ratio"] > 1.5, round(reg["detour_ratio"], 2)),
        ]
        aff = Affinity.load()
        tg = "bathroom"
        hi = next(m for m in sorted(CFC.FUNCTIONAL_GROUPS[tg]) if group_of(m) == tg)
        neu_g = min((g for g in CFC.FUNCTIONAL_GROUPS if g != tg),
                    key=lambda g: abs(aff.lift_of(tg, g) - 1.0))
        neu = next(m for m in sorted(CFC.FUNCTIONAL_GROUPS[neu_g]) if group_of(m) == neu_g)
        pos = cluster_positions(ex, reg["p_xz"], 3, 1.5, tg, rng)
        checks.append(("在 decoy 区域挑到 3 个位置", len(pos) == 3, len(pos)))
        objs_b = [{"category": hi, "center_xz": p, "id": GHOST_ASSET} for p in pos]
        objs_c = [{"category": neu, "center_xz": p, "id": GHOST_ASSET} for p in pos]
        dc = dir_contrast(aff, tg, objs_c, objs_b, reg["p_xz"], reg["ref_xz"],
                          DEFAULT_NEAR)
        checks += [
            ("高 lift 臂把错误方向抬高", dc["contrast_B"] > 1.0, round(dc["contrast_B"], 3)),
            ("中性臂几乎不抬", abs(dc["contrast_C"]) < 0.2, round(dc["contrast_C"], 3)),
            ("方向对比 > 1.0", dc["dir_contrast"] > 1.0, round(dc["dir_contrast"], 3)),
        ]
        # 提示物离正确方向足够远（不会顺带把 ref 也抬高）
        checks.append(("提示物不污染正确方向",
                       dc["score_B_ref"] == 1.0, dc["score_B_ref"]))
    for lab, good, got in checks:
        print("[%s] %-36s got=%s" % ("PASS" if good else "FAIL", lab, got))
        ok &= bool(good)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def do_merge(a):
    parts = sorted(glob.glob(os.path.join(a.out_dir, "sem_decoy_s*of*.json")))
    if not parts:
        print("[FAIL] %s 下没有分片产物" % a.out_dir)
        return 1
    houses, shas = [], set()
    for q in parts:
        with open(q, "r") as fh:
            d = json.load(fh)
        houses += d.get("houses", [])
        shas.add((d.get("report") or {}).get("semantic_prior_sha256"))
    if len(shas) > 1:
        print("[FAIL] 分片之间冻结先验 sha256 不一致：%s" % shas)
        return 1
    print("合并 %d 个分片 / %d 栋房子" % (len(parts), len(houses)))
    rep = analyse(houses, alpha=a.ci_alpha)
    rep["frozen_policy"] = FROZEN
    rep["semantic_prior_sha256"] = shas.pop() if shas else None
    p = os.path.join(a.out_dir, "sem_decoy_merged.json")
    with open(p, "w") as fh:
        json.dump({"report": rep, "houses": houses}, fh, ensure_ascii=False,
                  indent=1, default=str)
    _print(rep, p)
    return 2 if rep.get("fbe_arms_max_abs_diff", 0) else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--houses-dir", default="")
    ap.add_argument("--n-houses", type=int, default=512)
    ap.add_argument("--n-per-house", type=int, default=50)
    ap.add_argument("--min-area-m2", type=float, default=100.0)
    ap.add_argument("--cell", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--house-offset", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    # 选区参数
    ap.add_argument("--lo-frac", type=float, default=0.5)
    ap.add_argument("--hi-frac", type=float, default=1.3)
    ap.add_argument("--away-frac", type=float, default=0.9)
    ap.add_argument("--k-cues", type=int, default=3)
    ap.add_argument("--cluster-r-m", type=float, default=1.5)
    ap.add_argument("--near-m", type=float, default=DEFAULT_NEAR)
    ap.add_argument("--min-dir-contrast", type=float, default=0.5)
    ap.add_argument("--max-placebo-delta", type=float, default=-1.0,
                    help="安慰剂臂允许改变语义场的最大幅度；-1 = 不设限（卡 18 的行为）")
    ap.add_argument("--placebo-samples", type=int, default=128)
    ap.add_argument("--ci-alpha", type=float, default=0.05,
                    help="0.025 = Bonferroni（SR 与 SPL 共同主指标时用）")
    a = ap.parse_args()

    if a.selftest:
        return selftest()
    if not (a.houses_dir and a.out_dir):
        ap.error("需要 --houses-dir 与 --out-dir（或用 --selftest）")
    if a.merge:
        return do_merge(a)

    os.makedirs(a.out_dir, exist_ok=True)
    from .semantic_policy import Affinity, DEFAULT_TABLE
    affinity = Affinity.load()
    with open(DEFAULT_TABLE, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    print("冻结先验 sha256 %s ｜ 冻结策略 %s" % (sha[:8], FROZEN))

    per_shard = int(np.ceil(a.n_houses / max(a.n_shards, 1)))
    files = [f for f in sorted(glob.glob(os.path.join(a.houses_dir, "*.json")))
             if os.path.basename(f) != "manifest.json"][a.house_offset:]
    files = [f for i, f in enumerate(files) if i % max(a.n_shards, 1) == a.shard]
    results, used = [], 0
    for f in files:
        if used >= per_shard:
            break
        with open(f, "r") as fh:
            house = json.load(fh)
        if not isinstance(house, dict) or "rooms" not in house:
            continue
        if not is_fully_connected(house):
            continue
        ex = export_house(house, cell=a.cell, furniture_blocks=True)
        if float(ex["free"].sum()) * a.cell ** 2 < a.min_area_m2:
            continue
        try:
            r = study_house(house, os.path.basename(f), a, affinity)
        except Exception as exc:                        # noqa: BLE001
            r = {"house": os.path.basename(f), "skip": "error: %s" % exc}
        results.append(r)
        if "skip" not in r and r["n_paired"]:
            used += 1
            if used % 25 == 0 or used <= 3:
                print("  [%3d] %-22s 配对 %2d/%2d"
                      % (used, r["house"][:22], r["n_paired"], r["n_episodes"]))

    rep = analyse(results, alpha=a.ci_alpha)
    rep["frozen_policy"] = FROZEN
    rep["semantic_prior_sha256"] = sha
    rep["params"] = vars(a)
    suffix = ("_s%02dof%02d" % (a.shard, a.n_shards)) if a.n_shards > 1 else ""
    p = os.path.join(a.out_dir, "sem_decoy%s.json" % suffix)
    with open(p, "w") as fh:
        json.dump({"report": rep, "houses": results}, fh, ensure_ascii=False,
                  indent=1, default=str)
    _print(rep, p)
    return 2 if rep.get("fbe_arms_max_abs_diff", 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
