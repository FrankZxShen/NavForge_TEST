#!/usr/bin/env python3
"""G4 路线 2 · 第二个受控旋钮：**在房间里插一段隔墙**（造 decoy）。

为什么换掉封门旋钮（2026-08-03 实测）：

    ProcTHOR 350 栋全连通房子里，**72.6% 每扇内门都是割边**（户型是树），
    27.1% 根本没有内门 —— 封门要么断开房子，要么无门可封。
    而 decoy = "欧氏近但测地远" **需要环**：树上任意两点只有一条路，没有"绕"可言。
    唯一可用的那 1 栋，封门后测地比 p50 = p90 = max = **1.00**（旋钮空转）。

插隔墙不受户型拓扑限制：**在一个房间中间插一段墙、只在一端留缺口**，
墙两侧的点欧氏距离不变、测地距离必须绕到缺口再回来 —— 这就是 decoy 的定义本身。

**受控性仍按构造成立**：`export_house` 的步骤是 ①地板 ②墙盖上 ③门洞开口
（`holodeck_export.py:196-240`），往 `walls[]` 加一条只会改动那一段墙的footprint，
**其余每一格逐格相同** ⇒ `IoU_outside = 1.0`。

⚠ **有效性判据与封门旋钮不同**：`is_fully_connected()` 只读 `doors` 元数据
（`holodeck_export.py:291`），**对新加的墙完全看不见**。所以必须用
**栅格连通块数**（`_components`）判，不能用门图。这一条踩错就会造出"把房间切成两半"
的世界，退化成 `STAGE_A_AUDIT` §3 判死的"目标不可达"。

用法（sagenav 环境，从 `code/` 目录起）:

    conda run --no-capture-output -n sagenav \\
      python -m tools.stage_a.knob_insert_wall \\
      --houses-dir "$PROCTHOR_HOUSES" --n-houses 20 \\
      --n-per-house 30 --seed 0 --gap-m 0.9 \\
      --out-dir "$NAVFORGE_WORK/g4_wall"

退出码 0 = 跑完；1 = 没有可用房间。
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import os

import numpy as np

from .holodeck_export import (_components, _poly_xz, export_house,
                              is_fully_connected, to_pathfinder)
from .holodeck_rollout import MIN_GEODESIC, build_episodes
from .reference_body import (FrontierBody, assert_executor_contract,
                             decision_regrets, score_episode,
                             summarize_regrets)
from .semantic_task import make_detector

WALL_HEIGHT = 2.5


def room_bbox(room):
    poly = _poly_xz(room["floorPolygon"])
    xs = [p[0] for p in poly]
    zs = [p[1] for p in poly]
    return min(xs), min(zs), max(xs), max(zs)


def make_partition(room, gap_m, margin=0.15):
    """在房间中线插一段墙，**只在一端留缺口**。返回 wall dict 或 None。

    墙垂直于房间的长轴、放在长轴中点：这样绕行距离最大（≈ 2×短轴长）。
    缺口留在短轴的一端，宽 `gap_m`。
    """
    x0, z0, x1, z1 = room_bbox(room)
    w, h = x1 - x0, z1 - z0
    if min(w, h) < 2.0 or max(w, h) < 2.5:
        return None                      # 太小：插进去没有绕行余地
    if h >= w:                           # 长轴是 z ⇒ 墙沿 x 方向
        zc = 0.5 * (z0 + z1)
        a = (x0 + margin, zc)
        b = (x1 - margin - gap_m, zc)    # 右端留缺口
        span = b[0] - a[0]
    else:                                # 长轴是 x ⇒ 墙沿 z 方向
        xc = 0.5 * (x0 + x1)
        a = (xc, z0 + margin)
        b = (xc, z1 - margin - gap_m)
        span = b[1] - a[1]
    if span < 1.0:
        return None                      # 墙太短，形不成绕行
    return {
        "id": "knob_partition|%s" % room.get("id"),
        "roomId": room.get("id"),
        "polygon": [
            {"x": a[0], "y": 0.0, "z": a[1]},
            {"x": b[0], "y": 0.0, "z": b[1]},
            {"x": b[0], "y": WALL_HEIGHT, "z": b[1]},
            {"x": a[0], "y": WALL_HEIGHT, "z": a[1]},
        ],
        "_knob_gap_m": gap_m,
    }


def insert_wall(house, wall):
    after = copy.deepcopy(house)
    after.setdefault("walls", []).append(wall)
    return after


def grid_diff(ex_a, ex_b):
    """封门旋钮用的同一套：变化格 + 编辑框 + 框外 IoU。"""
    fa, fb = ex_a["free"], ex_b["free"]
    if fa.shape != fb.shape or ex_a["origin"] != ex_b["origin"]:
        return None
    changed = np.logical_xor(fa, fb)
    n = int(changed.sum())
    inter = int(np.logical_and(fa, fb).sum())
    union = int(np.logical_or(fa, fb).sum())
    out = {"n_changed_cells": n, "iou_full": (inter / union) if union else float("nan"),
           "changed_area_m2": n * ex_a["cell"] ** 2}
    if n:
        idx = np.argwhere(changed)
        lo, hi = idx.min(axis=0), idx.max(axis=0)
        out["changed_bbox_ij"] = [int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1])]
        m = np.ones_like(fa, dtype=bool)
        m[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1] = False
        i2 = int(np.logical_and(np.logical_and(fa, fb), m).sum())
        u2 = int(np.logical_and(np.logical_or(fa, fb), m).sum())
        out["iou_outside_edit_box"] = (i2 / u2) if u2 else float("nan")
    return out


def run_arm(pf, ep):
    body = FrontierBody(pf, task="objectnav", selection="nearest_to_agent")
    assert_executor_contract(body)
    det = make_detector(pf, np.asarray(ep["targets"], dtype=float))
    goal = np.asarray(ep["nearest_target"], dtype=np.float32)
    res = body.rollout(np.asarray(ep["start"], dtype=np.float32), goal, detector=det)
    dr = decision_regrets(res, pf, goal)
    out = score_episode(res, ep["oracle_geodesic_m"])
    out.update(summarize_regrets(dr))
    return out


def study_house(house, name, n_per_house, seed, cell, furniture, gap_m,
                min_ratio):
    ex_a = export_house(house, cell=cell, furniture_blocks=furniture)
    _, ncomp_a = _components(ex_a["free"])
    pf_a = to_pathfinder(ex_a, seed=seed)

    # 房间按可走面积从大到小试：大房间的绕行余地最大
    rooms = sorted(house.get("rooms", []),
                   key=lambda r: -abs((room_bbox(r)[2] - room_bbox(r)[0])
                                      * (room_bbox(r)[3] - room_bbox(r)[1])))
    chosen = None
    tried = 0
    for room in rooms:
        wall = make_partition(room, gap_m)
        if wall is None:
            continue
        tried += 1
        cand = insert_wall(house, wall)
        ex_b = export_house(cand, cell=cell, furniture_blocks=furniture)
        _, ncomp_b = _components(ex_b["free"])
        # ⚠ 有效性必须用**栅格**连通块：is_fully_connected 只读 doors，看不见新墙。
        if ncomp_b != ncomp_a:
            continue                      # 墙把房子切断了 → 不是 decoy，是不可达
        chosen = (room.get("id"), wall, cand, ex_b, ncomp_b)
        break
    if chosen is None:
        return {"house": name, "skip": "no room admits a partition",
                "n_rooms": len(rooms), "n_tried": tried}
    room_id, wall, house_b, ex_b, ncomp_b = chosen

    pf_b = to_pathfinder(ex_b, seed=seed)
    diff = grid_diff(ex_a, ex_b)

    eps = build_episodes(ex_a, pf_a, n_per_house=n_per_house, seed=seed)
    rows, ratios = [], []
    for ep in eps:
        start = np.asarray(ep["start"], dtype=np.float32)
        goal = np.asarray(ep["nearest_target"], dtype=np.float32)
        if not pf_b.is_navigable(start):
            continue
        gb, _ = pf_b.geodesic(start, goal)
        if not np.isfinite(gb) or gb < MIN_GEODESIC:
            continue
        ga = float(ep["oracle_geodesic_m"])
        ratios.append(float(gb) / max(ga, 1e-6))
        a = run_arm(pf_a, ep)
        b = run_arm(pf_b, dict(ep, oracle_geodesic_m=float(gb)))
        keys = ("reached", "spl", "path_len", "n_decisions",
                "n_frontier_decisions", "total_regret_m", "n_stuck_events")
        rows.append({"category": ep["category"],
                     "geo_before": ga, "geo_after": float(gb),
                     "ratio": float(gb) / max(ga, 1e-6),
                     "before": {k: a.get(k) for k in keys},
                     "after": {k: b.get(k) for k in keys}})

    r = np.asarray(ratios, dtype=float)
    gr = ({"p50": float(np.percentile(r, 50)), "p90": float(np.percentile(r, 90)),
           "max": float(r.max()), "mean": float(r.mean()),
           "frac_gt_1_2": float((r > min_ratio).mean())} if r.size else {})
    return {"house": name, "room_id": room_id, "wall_id": wall["id"],
            "gap_m": gap_m, "n_rooms": len(rooms), "n_tried": tried,
            "grid_components_before": ncomp_a, "grid_components_after": ncomp_b,
            "doors_untouched": bool(is_fully_connected(house_b)),
            "grid_diff": diff, "n_paired_episodes": len(rows),
            "geodesic_ratio": gr, "pairs": rows}


def aggregate(results, min_ratio):
    ok = [x for x in results if "skip" not in x]
    if not ok:
        return {}
    pairs = [p for h in ok for p in h["pairs"]]
    if not pairs:
        return {"n_houses_used": len(ok), "n_paired_episodes": 0}

    def col(side, k):
        return np.array([p[side][k] for p in pairs], dtype=float)
    r = np.array([p["ratio"] for p in pairs], dtype=float)
    iou = [h["grid_diff"]["iou_outside_edit_box"] for h in ok
           if h.get("grid_diff") and "iou_outside_edit_box" in h["grid_diff"]]
    return {
        "n_houses_used": len(ok), "n_paired_episodes": len(pairs),
        "iou_outside_edit_box_min": float(np.min(iou)) if iou else float("nan"),
        "iou_outside_edit_box_mean": float(np.mean(iou)) if iou else float("nan"),
        "geodesic_ratio_p50": float(np.percentile(r, 50)),
        "geodesic_ratio_p90": float(np.percentile(r, 90)),
        "frac_ratio_gt_min": float((r > min_ratio).mean()),
        "reached_before": float(col("before", "reached").mean()),
        "reached_after": float(col("after", "reached").mean()),
        "n_decisions_before": float(col("before", "n_frontier_decisions").mean()),
        "n_decisions_after": float(col("after", "n_frontier_decisions").mean()),
        "path_len_before": float(col("before", "path_len").mean()),
        "path_len_after": float(col("after", "path_len").mean()),
        "total_regret_before": float(col("before", "total_regret_m").mean()),
        "total_regret_after": float(col("after", "total_regret_m").mean()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--houses-dir", required=True)
    ap.add_argument("--n-houses", type=int, default=20)
    ap.add_argument("--n-per-house", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cell", type=float, default=0.05)
    ap.add_argument("--gap-m", type=float, default=0.9,
                    help="隔墙一端留的缺口宽度（米）。太窄会把房间切断。")
    ap.add_argument("--min-ratio", type=float, default=1.2,
                    help="旋钮有效性阈值：测地比 > 该值才算造出了绕行")
    ap.add_argument("--no-furniture", action="store_true")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    results, used = [], 0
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
        try:
            r = study_house(house, os.path.basename(f), a.n_per_house, a.seed,
                            a.cell, not a.no_furniture, a.gap_m, a.min_ratio)
        except Exception as exc:                        # noqa: BLE001
            r = {"house": os.path.basename(f), "skip": "error: %s" % exc}
        results.append(r)
        if "skip" not in r:
            used += 1
            g = r["grid_diff"] or {}
            print("[%2d] %-22s room=%-14s 变化格=%-5s 框外IoU=%s 配对=%-3d "
                  "测地比 p50=%.2f p90=%.2f >%.1f 占比=%.0f%%"
                  % (used, r["house"][:22], str(r["room_id"])[:14],
                     g.get("n_changed_cells"),
                     ("%.6f" % g["iou_outside_edit_box"])
                     if "iou_outside_edit_box" in g else "n/a",
                     r["n_paired_episodes"],
                     r["geodesic_ratio"].get("p50", float("nan")),
                     r["geodesic_ratio"].get("p90", float("nan")),
                     a.min_ratio,
                     100 * r["geodesic_ratio"].get("frac_gt_1_2", float("nan"))))

    from collections import Counter
    skips = Counter(str(x["skip"]).split(":")[0] for x in results if "skip" in x)
    agg = aggregate(results, a.min_ratio)
    agg["n_houses_scanned"] = len(results)
    agg["skip_reasons"] = dict(skips)
    p = os.path.join(a.out_dir, "g4_knob_insert_wall.json")
    with open(p, "w") as fh:
        json.dump({"aggregate": agg, "params": vars(a), "houses": results},
                  fh, ensure_ascii=False, indent=1, default=str)

    print("=" * 78)
    print("G4 路线 2 · 插隔墙旋钮")
    print("=" * 78)
    if not agg or not agg.get("n_paired_episodes"):
        print("[FAIL] 没有可用房间 / 没有配对 episode。skip=%s" % dict(skips))
        return 1
    print("扫描 %d 栋 / 可用 %d 栋 / 配对 episode %d 条  skip=%s"
          % (agg["n_houses_scanned"], agg["n_houses_used"],
             agg["n_paired_episodes"], agg["skip_reasons"]))
    print("-" * 78)
    print("① 受控性：编辑框外 IoU  min=%.6f  mean=%.6f      （判据 = 1.000000）"
          % (agg["iou_outside_edit_box_min"], agg["iou_outside_edit_box_mean"]))
    print("② 有效性：栅格连通块数不变（切断房子的候选已被跳过）")
    print("③ 旋钮强度：测地比 p50=%.3f p90=%.3f  >%.1f 的占比=%.1f%%   （判据 >0）"
          % (agg["geodesic_ratio_p50"], agg["geodesic_ratio_p90"],
             a.min_ratio, 100 * agg["frac_ratio_gt_min"]))
    print("④ 配对效应：reached %.3f→%.3f | 决策 %.2f→%.2f | 路长 %.2f→%.2f | "
          "总regret %.2f→%.2f"
          % (agg["reached_before"], agg["reached_after"],
             agg["n_decisions_before"], agg["n_decisions_after"],
             agg["path_len_before"], agg["path_len_after"],
             agg["total_regret_before"], agg["total_regret_after"]))
    print("-" * 78)
    print("旋钮成立需**同时**满足 ① = 1.000000 与 ③ 占比 > 0；"
          "这次封门旋钮就是 ① 完美而 ③ 为 0 的空旋钮。")
    print("saved: %s" % p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
