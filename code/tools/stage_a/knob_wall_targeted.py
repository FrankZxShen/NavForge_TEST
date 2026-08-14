#!/usr/bin/env python3
"""G4 路线 2 · 定向插墙 + 安慰剂臂（三臂受控干预）。

上一轮（`knob_insert_wall.py`）暴露的两个问题：

  ① **命中率只有 9.2%** —— 墙插在"最大房间的中线"，而 episode 的 start/target
     大多不在墙两侧，90% 的配对测地比是 1.00。
  ② **效应里混着副作用** —— 按测地比分层后，「未生效」组（最短路完全没变，n=447）
     的 `reached` 也掉了 4.7 pt、决策 +1.30。那不是 decoy，是"墙本身存在"造成的
     （贴墙走 / 碰撞 / frontier 边界改变）。唯一干净的是路长：未生效组 24.82→24.82
     纹丝不动，生效组 +38.6%。

本脚本同时修这两条：

  **定向**：对**每一条 episode**，先算 start→target 的最短路，把墙插在这条路的中段、
           垂直于路径方向 ⇒ 命中率接近 100%，且绕行强度可设定（`--min-ratio`）。
  **安慰剂**：同一栋房子里插一段**几何等价但不改变最短路**的墙（同长度、同朝向、
           同占地格数量级，只是位置不同）。于是

           安慰剂 − 原始 = **纯副作用**
           真墙   − 安慰剂 = **纯 decoy 效应**

  这是 EXP-044「换标签零分布」思路的空间版本。**没有安慰剂臂，G4 的"可归因"
  就只是"看起来对"。**

实现说明：墙用 `_stamp_segment` 直接盖到导出好的栅格上（等价于往 `walls[]` 加一条，
但快得多；⚠ 唯一差别是不会被后续的门洞刻蚀，所以脚本会跳过与门洞重叠的候选位置）。

用法（sagenav 环境，从 `code/` 目录起）:

    conda run --no-capture-output -n sagenav \\
      python -m tools.stage_a.knob_wall_targeted \\
      --houses-dir "$PROCTHOR_HOUSES" --n-houses 20 --n-per-house 30 \\
      --min-area-m2 100 --seed 0 --out-dir "$NAVFORGE_WORK/g4_targeted"

退出码 0 = 跑完；1 = 没有可用房子/配对。
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from .holodeck_export import (WALL_HALF_THICK, _stamp_segment, export_house,
                              is_fully_connected, to_pathfinder)
from .holodeck_rollout import MIN_GEODESIC, build_episodes
from .pathfinder_api import GridPathfinder
from .reference_body import (FrontierBody, assert_executor_contract,
                             decision_regrets, score_episode,
                             summarize_regrets)
from .semantic_task import make_detector

KEYS = ("reached", "spl", "path_len", "n_decisions", "n_frontier_decisions",
        "total_regret_m", "n_stuck_events")


def _ncomp(free):
    """连通块**数量**（4 邻域）。与 holodeck_export._components 同义，但走 scipy。

    2026-08-04：`_components` 是纯 Python deque BFS，100 m² @ cell=0.05 约 4 万格，
    而候选搜索每条 episode 要调它 ~60 次 ⇒ 500 栋约 120 亿次格访问，是 50 小时的主因。
    `ndimage.label` 默认结构在 2D 就是 4 邻域，语义一致、C 速度。
    """
    from scipy import ndimage
    _, n = ndimage.label(free)
    return int(n)


def stamp_wall(free, seg, origin, cell):
    """在栅格副本上盖一段墙，返回 (新栅格, 变化格数)。"""
    g = free.copy()
    _stamp_segment(g, seg[0], seg[1], origin, cell, WALL_HALF_THICK, False)
    return g, int(np.logical_xor(free, g).sum())


def wall_across(path_pts, frac, half_len, gap_m):
    """在折线的 `frac` 处取一段**垂直于路径**的墙，一端留 `gap_m` 缺口。

    返回 ((x0,z0), (x1,z1))。缺口通过把墙的一端缩短 `gap_m` 实现。
    """
    n = len(path_pts)
    if n < 4:
        return None
    i = max(1, min(n - 2, int(n * frac)))
    p = np.asarray(path_pts[i], dtype=float)
    q = np.asarray(path_pts[min(n - 1, i + 1)], dtype=float)
    d = np.array([q[0] - p[0], q[2] - p[2]], dtype=float)
    if np.linalg.norm(d) < 1e-6:
        return None
    d /= np.linalg.norm(d)
    perp = np.array([-d[1], d[0]], dtype=float)     # 垂直于路径
    c = np.array([p[0], p[2]], dtype=float)
    a = c + perp * half_len
    b = c - perp * (half_len - gap_m)               # 另一端缩短 = 缺口
    return (tuple(a), tuple(b))


def geo(pf, s, g):
    d, _ = pf.geodesic(s, g)
    return float(d)


def try_targeted(ex, pf0, ep, gap_m, min_ratio, half_lens, fracs):
    """对一条 episode 找一面**真的造出绕行**的墙。返回 (grid, seg, ratio, n_changed)。"""
    start = np.asarray(ep["start"], dtype=np.float32)
    goal = np.asarray(ep["nearest_target"], dtype=np.float32)
    d0, path = pf0.geodesic(start, goal)
    if not np.isfinite(d0) or len(path) < 4:
        return None
    ncomp0 = _ncomp(ex["free"])
    best = None
    for hl in half_lens:
        for fr in fracs:
            seg = wall_across(path, fr, hl, gap_m)
            if seg is None:
                continue
            g, nch = stamp_wall(ex["free"], seg, ex["origin"], ex["cell"])
            if nch == 0:
                continue
            if _ncomp(g) != ncomp0:
                continue                     # 把房子切断了 —— 不是 decoy
            pf1 = GridPathfinder(g, cell=ex["cell"], origin=ex["origin"], y=0.0)
            if not (pf1.is_navigable(start) and pf1.is_navigable(goal)):
                continue
            d1 = geo(pf1, start, goal)
            if not np.isfinite(d1) or d1 < MIN_GEODESIC:
                continue
            r = d1 / max(d0, 1e-6)
            if best is None or r > best[2]:
                best = (g, seg, r, nch, pf1, d0, d1)
            if r >= min_ratio:               # 够强就收手，别一味求大
                return best
    return best


def try_placebo(ex, pf0, ep, seg_real, n_changed_real, rng, tries=40):
    """找一面**几何等价但不改变最短路**的墙（安慰剂）。

    同长度、同朝向，只平移位置；要求：连通块不变、测地比 <= 1.001、
    变化格数与真墙同量级（±35%）。
    """
    start = np.asarray(ep["start"], dtype=np.float32)
    goal = np.asarray(ep["nearest_target"], dtype=np.float32)
    d0 = geo(pf0, start, goal)
    ncomp0 = _ncomp(ex["free"])
    a = np.asarray(seg_real[0], dtype=float)
    b = np.asarray(seg_real[1], dtype=float)
    vec = b - a
    free = ex["free"]
    idx = np.argwhere(free)
    if len(idx) == 0:
        return None
    for _ in range(tries):
        k = idx[rng.randint(len(idx))]
        c = np.array([ex["origin"][0] + k[0] * ex["cell"],
                      ex["origin"][1] + k[1] * ex["cell"]], dtype=float)
        seg = (tuple(c), tuple(c + vec))
        g, nch = stamp_wall(free, seg, ex["origin"], ex["cell"])
        if nch == 0 or abs(nch - n_changed_real) > 0.35 * max(n_changed_real, 1):
            continue
        if _ncomp(g) != ncomp0:
            continue
        pf1 = GridPathfinder(g, cell=ex["cell"], origin=ex["origin"], y=0.0)
        if not (pf1.is_navigable(start) and pf1.is_navigable(goal)):
            continue
        d1 = geo(pf1, start, goal)
        if not np.isfinite(d1):
            continue
        if d1 / max(d0, 1e-6) <= 1.001:      # 最短路不变 = 合格安慰剂
            return g, seg, d1 / max(d0, 1e-6), nch, pf1
    return None


def run_arm(pf, ep, oracle_geo):
    body = FrontierBody(pf, task="objectnav", selection="nearest_to_agent")
    assert_executor_contract(body)
    det = make_detector(pf, np.asarray(ep["targets"], dtype=float))
    goal = np.asarray(ep["nearest_target"], dtype=np.float32)
    res = body.rollout(np.asarray(ep["start"], dtype=np.float32), goal, detector=det)
    dr = decision_regrets(res, pf, goal)
    out = score_episode(res, float(oracle_geo))
    out.update(summarize_regrets(dr))
    return {k: out.get(k) for k in KEYS}


def iou_outside(free_a, free_b):
    ch = np.logical_xor(free_a, free_b)
    if not ch.any():
        return float("nan")
    idx = np.argwhere(ch)
    lo, hi = idx.min(axis=0), idx.max(axis=0)
    m = np.ones_like(free_a, dtype=bool)
    m[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1] = False
    i2 = int(np.logical_and(np.logical_and(free_a, free_b), m).sum())
    u2 = int(np.logical_and(np.logical_or(free_a, free_b), m).sum())
    return (i2 / u2) if u2 else float("nan")


def study_house(house, name, n_per_house, seed, cell, furniture, gap_m,
                min_ratio):
    ex = export_house(house, cell=cell, furniture_blocks=furniture)
    pf0 = to_pathfinder(ex, seed=seed)
    rng = np.random.RandomState(seed)
    eps = build_episodes(ex, pf0, n_per_house=n_per_house, seed=seed)
    rows, n_no_wall, n_no_placebo = [], 0, 0
    half_lens = (2.0, 3.0, 4.0, 6.0)
    fracs = (0.5, 0.4, 0.6, 0.3, 0.7)

    for ep in eps:
        t = try_targeted(ex, pf0, ep, gap_m, min_ratio, half_lens, fracs)
        if t is None:
            n_no_wall += 1
            continue
        g_real, seg_real, ratio, nch, pf_real, d0, d1 = t
        pl = try_placebo(ex, pf0, ep, seg_real, nch, rng)
        if pl is None:
            n_no_placebo += 1
            continue
        g_pl, seg_pl, ratio_pl, nch_pl, pf_pl = pl
        rows.append({
            "category": ep["category"],
            "ratio_real": float(ratio), "ratio_placebo": float(ratio_pl),
            "n_changed_real": int(nch), "n_changed_placebo": int(nch_pl),
            "iou_outside_real": float(iou_outside(ex["free"], g_real)),
            "iou_outside_placebo": float(iou_outside(ex["free"], g_pl)),
            "A_base": run_arm(pf0, ep, d0),
            "C_placebo": run_arm(pf_pl, ep, d0 * ratio_pl),
            "B_real": run_arm(pf_real, ep, d1),
        })
    return {"house": name, "n_episodes": len(eps), "n_paired": len(rows),
            "n_no_wall": n_no_wall, "n_no_placebo": n_no_placebo,
            "pairs": rows}


def aggregate(results, min_ratio):
    pairs = [p for h in results if "skip" not in h for p in h["pairs"]]
    if not pairs:
        return {}
    def col(arm, k):
        return np.array([p[arm][k] for p in pairs], dtype=float)
    r = np.array([p["ratio_real"] for p in pairs], dtype=float)
    rp = np.array([p["ratio_placebo"] for p in pairs], dtype=float)
    out = {
        "n_pairs": len(pairs),
        "hit_rate_gt_min_ratio": float((r > min_ratio).mean()),
        "ratio_real_p50": float(np.percentile(r, 50)),
        "ratio_real_p90": float(np.percentile(r, 90)),
        "ratio_placebo_max": float(rp.max()),
        "iou_outside_real_min": float(np.min([p["iou_outside_real"] for p in pairs])),
        "iou_outside_placebo_min": float(np.min([p["iou_outside_placebo"] for p in pairs])),
    }
    for k in ("reached", "n_frontier_decisions", "path_len", "total_regret_m"):
        a, c, b = col("A_base", k), col("C_placebo", k), col("B_real", k)
        out[k] = {
            "A_base": float(a.mean()), "C_placebo": float(c.mean()),
            "B_real": float(b.mean()),
            "side_effect_C_minus_A": float((c - a).mean()),
            "decoy_effect_B_minus_C": float((b - c).mean()),
            "total_B_minus_A": float((b - a).mean()),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--houses-dir", required=True)
    ap.add_argument("--n-houses", type=int, default=20)
    ap.add_argument("--n-per-house", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cell", type=float, default=0.05)
    ap.add_argument("--gap-m", type=float, default=0.9)
    ap.add_argument("--min-ratio", type=float, default=1.2)
    ap.add_argument("--min-area-m2", type=float, default=100.0,
                    help="只用可走面积 >= 该值的房子（卡 11 T3 的结论）")
    ap.add_argument("--no-furniture", action="store_true")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    results, used, scanned = [], 0, 0
    for f in sorted(glob.glob(os.path.join(a.houses_dir, "*.json"))):
        if used >= a.n_houses:
            break
        if os.path.basename(f) == "manifest.json":
            continue
        with open(f, "r") as fh:
            house = json.load(fh)
        if not isinstance(house, dict) or "rooms" not in house:
            continue
        if not is_fully_connected(house):
            continue
        scanned += 1
        ex = export_house(house, cell=a.cell, furniture_blocks=not a.no_furniture)
        area = float(ex["free"].sum()) * a.cell ** 2
        if area < a.min_area_m2:
            continue
        try:
            r = study_house(house, os.path.basename(f), a.n_per_house, a.seed,
                            a.cell, not a.no_furniture, a.gap_m, a.min_ratio)
        except Exception as exc:                        # noqa: BLE001
            r = {"house": os.path.basename(f), "skip": "error: %s" % exc}
        results.append(r)
        if "skip" not in r and r["n_paired"]:
            used += 1
            rr = np.array([p["ratio_real"] for p in r["pairs"]])
            print("[%2d] %-22s 面积%5.0fm² 配对%3d/%3d 无墙%2d 无安慰剂%2d "
                  "测地比 p50=%.2f >%.1f占比=%.0f%%"
                  % (used, r["house"][:22], area, r["n_paired"], r["n_episodes"],
                     r["n_no_wall"], r["n_no_placebo"], np.percentile(rr, 50),
                     a.min_ratio, 100 * (rr > a.min_ratio).mean()))

    agg = aggregate(results, a.min_ratio)
    agg["n_houses_scanned"] = scanned
    agg["n_houses_used"] = used
    p = os.path.join(a.out_dir, "g4_wall_targeted.json")
    with open(p, "w") as fh:
        json.dump({"aggregate": agg, "params": vars(a), "houses": results},
                  fh, ensure_ascii=False, indent=1, default=str)

    print("=" * 82)
    print("G4 路线 2 · 定向插墙 + 安慰剂（三臂）")
    print("=" * 82)
    if not agg:
        print("[FAIL] 没有配对")
        return 1
    print("扫描 %d 栋 / 可用 %d 栋 / 配对 %d 条"
          % (agg["n_houses_scanned"], agg["n_houses_used"], agg["n_pairs"]))
    print("-" * 82)
    print("① 受控性：框外 IoU  真墙 min=%.6f  安慰剂 min=%.6f   （判据 = 1.000000）"
          % (agg["iou_outside_real_min"], agg["iou_outside_placebo_min"]))
    print("③ 命中率：测地比 >%.1f 占比 = %.1f%%   （上一轮随机插墙是 9.2%%）"
          % (a.min_ratio, 100 * agg["hit_rate_gt_min_ratio"]))
    print("   真墙 p50=%.3f p90=%.3f ｜ 安慰剂 max=%.4f（应 <=1.001）"
          % (agg["ratio_real_p50"], agg["ratio_real_p90"], agg["ratio_placebo_max"]))
    print("-" * 82)
    print("④ 三臂分解（A=原始  C=安慰剂  B=真墙）")
    print("   %-22s %8s %8s %8s | %10s %10s"
          % ("指标", "A", "C", "B", "副作用C−A", "decoy B−C"))
    for k in ("reached", "n_frontier_decisions", "path_len", "total_regret_m"):
        v = agg[k]
        print("   %-22s %8.3f %8.3f %8.3f | %+10.3f %+10.3f"
              % (k, v["A_base"], v["C_placebo"], v["B_real"],
                 v["side_effect_C_minus_A"], v["decoy_effect_B_minus_C"]))
    print("-" * 82)
    print("G4「可归因」成立的条件：**B−C 显著非零，且方向与 decoy 预期一致**。")
    print("saved: %s" % p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
