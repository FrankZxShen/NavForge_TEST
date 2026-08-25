#!/usr/bin/env python3
"""G4 路线 2 · 第一个受控旋钮：**封掉一扇内门**。

为什么是这个旋钮（对应 `idea.md` §9.3 的首个旋钮 decoy）：

    decoy = 欧氏近但测地远（隔一堵墙，看着近在咫尺、实际要绕整圈）

封一扇门，**欧氏距离逐点不变，测地距离在门两侧成倍增加** —— 这就是 decoy 的定义本身。
而且编辑区域外的可通行栅格**逐格完全相同**，`IoU_outside = 1.0` 是**按构造成立**的，
不是"尽量不变"。这正是 `WORKFLOW_STAGE_A_v9.md` §5.3 第 4 条要的"受控改动"。

**不违反 D7**：这里不生成房子，只对**别人生成好的** house JSON 做确定性编辑。
**不需要 LLM / API / Holodeck 运行时**，ProcTHOR-10k 的多房间房子直接可用。

用法（sagenav 环境，从 `code/` 目录起）:

    conda run --no-capture-output -n sagenav \\
      python -m tools.stage_a.knob_close_door \\
      --houses-dir "$PROCTHOR_HOUSES" --n-houses 20 \\
      --n-per-house 30 --seed 0 \\
      --out-dir "$NAVFORGE_WORK/g4_knob"

退出码 0 = 跑完；1 = 没有可用的候选门。
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import os

import numpy as np

from .holodeck_export import (export_house, is_fully_connected,
                              room_graph_components, to_pathfinder)
from .holodeck_rollout import MIN_GEODESIC, build_episodes
from .reference_body import (FrontierBody, assert_executor_contract,
                             decision_regrets, score_episode,
                             summarize_regrets)
from .semantic_task import make_detector


def interior_doors(house):
    """两端都是真实房间的门（排除通往 exterior 的）。"""
    rooms = {r.get("id") for r in house.get("rooms", [])}
    out = []
    for i, d in enumerate(house.get("doors", []) or []):
        a, b = d.get("room0"), d.get("room1")
        if a in rooms and b in rooms and a != b:
            out.append((i, d.get("id")))
    return out


def close_door(house, door_index):
    """删掉 doors[door_index]。墙不动 —— 门洞不再被开出来，那面墙就是实的。"""
    after = copy.deepcopy(house)
    doors = after.get("doors") or []
    after["doors"] = [d for i, d in enumerate(doors) if i != door_index]
    return after


def grid_diff(ex_a, ex_b):
    """两次导出的可通行栅格之差。房间多边形没动 ⇒ origin/shape 相同，可直接比。"""
    fa, fb = ex_a["free"], ex_b["free"]
    if fa.shape != fb.shape or ex_a["origin"] != ex_b["origin"]:
        return None
    changed = np.logical_xor(fa, fb)
    n = int(changed.sum())
    idx = np.argwhere(changed)
    box = None
    if n:
        lo, hi = idx.min(axis=0), idx.max(axis=0)
        box = (int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1]))
    inter = int(np.logical_and(fa, fb).sum())
    union = int(np.logical_or(fa, fb).sum())
    out = {"n_changed_cells": n, "changed_bbox_ij": box,
           "iou_full": (inter / union) if union else float("nan")}
    if box is not None:
        m = np.ones_like(fa, dtype=bool)
        m[box[0]:box[2] + 1, box[1]:box[3] + 1] = False   # 挖掉编辑区域
        i2 = int(np.logical_and(np.logical_and(fa, fb), m).sum())
        u2 = int(np.logical_and(np.logical_or(fa, fb), m).sum())
        out["iou_outside_edit_box"] = (i2 / u2) if u2 else float("nan")
        out["changed_area_m2"] = n * ex_a["cell"] ** 2
    return out


def run_arm(ex, pf, ep):
    """同一条 episode 在一个世界上跑一遍（冻结 FBE，不带语义）。"""
    body = FrontierBody(pf, task="objectnav", selection="nearest_to_agent")
    assert_executor_contract(body)
    det = make_detector(pf, np.asarray(ep["targets"], dtype=float))
    goal = np.asarray(ep["nearest_target"], dtype=np.float32)
    res = body.rollout(np.asarray(ep["start"], dtype=np.float32), goal,
                       detector=det)
    dr = decision_regrets(res, pf, goal)
    out = score_episode(res, ep["oracle_geodesic_m"])
    out.update(summarize_regrets(dr))
    return out


def study_house(house, name, n_per_house, seed, cell, furniture):
    """对一栋房子：挑一扇可封的内门 → 量三件事 → 配对 rollout。"""
    doors = interior_doors(house)
    if not doors:
        return {"house": name, "skip": "no interior door"}

    ex_a = export_house(house, cell=cell, furniture_blocks=furniture)
    pf_a = to_pathfinder(ex_a, seed=seed)
    comp_a = room_graph_components(house)

    chosen = None
    for di, did in doors:
        after = close_door(house, di)
        # ① 有效性：封门后房子**不能断开**。断开就成了"目标不可达"的同义反复
        #    （STAGE_A_AUDIT §3 判死过），那不是 decoy。
        if is_fully_connected(after):
            chosen = (di, did, after)
            break
    if chosen is None:
        return {"house": name, "skip": "every interior door is a cut edge",
                "n_interior_doors": len(doors)}
    di, did, house_b = chosen

    ex_b = export_house(house_b, cell=cell, furniture_blocks=furniture)
    pf_b = to_pathfinder(ex_b, seed=seed)
    diff = grid_diff(ex_a, ex_b)

    # ② 旋钮强度 + ③ 配对 rollout：episode 在 **BEFORE** 上生成，
    #    再筛出在 AFTER 上仍然成立的那些 ⇒ 两臂逐条相同。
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
        eu = float(np.hypot(start[0] - goal[0], start[2] - goal[2]))
        ratios.append({"geo_before": ga, "geo_after": float(gb),
                       "ratio": float(gb) / max(ga, 1e-6), "euclid": eu})
        a = run_arm(ex_a, pf_a, ep)
        ep_b = dict(ep, oracle_geodesic_m=float(gb))
        b = run_arm(ex_b, pf_b, ep_b)
        rows.append({"category": ep["category"],
                     "before": {k: a.get(k) for k in
                                ("reached", "spl", "path_len", "n_decisions",
                                 "n_frontier_decisions", "total_regret_m",
                                 "n_stuck_events")},
                     "after": {k: b.get(k) for k in
                               ("reached", "spl", "path_len", "n_decisions",
                                "n_frontier_decisions", "total_regret_m",
                                "n_stuck_events")}})

    r = np.array([x["ratio"] for x in ratios], dtype=float) if ratios else np.array([])
    return {
        "house": name, "door_index": di, "door_id": did,
        "n_interior_doors": len(doors),
        "room_graph_components_before": comp_a,
        "room_graph_components_after": room_graph_components(house_b),
        "fully_connected_after": True,
        "grid_diff": diff,
        "n_paired_episodes": len(rows),
        "geodesic_ratio": ({"p50": float(np.percentile(r, 50)),
                            "p90": float(np.percentile(r, 90)),
                            "max": float(r.max()), "mean": float(r.mean()),
                            "frac_gt_1_2": float((r > 1.2).mean())}
                           if r.size else {}),
        "pairs": rows,
    }


def aggregate(results):
    ok = [x for x in results if "skip" not in x]
    if not ok:
        return {}
    def col(path):
        out = []
        for h in ok:
            for p in h["pairs"]:
                a, b = p["before"], p["after"]
                out.append((a[path], b[path]))
        return np.array(out, dtype=float)
    reach = col("reached")
    nd = col("n_frontier_decisions")
    pl = col("path_len")
    iou_out = [h["grid_diff"]["iou_outside_edit_box"] for h in ok
               if h.get("grid_diff") and "iou_outside_edit_box" in h["grid_diff"]]
    return {
        "n_houses_used": len(ok),
        "n_paired_episodes": int(len(reach)),
        "iou_outside_edit_box_min": float(np.min(iou_out)) if iou_out else float("nan"),
        "iou_outside_edit_box_mean": float(np.mean(iou_out)) if iou_out else float("nan"),
        "reached_before": float(reach[:, 0].mean()) if len(reach) else float("nan"),
        "reached_after": float(reach[:, 1].mean()) if len(reach) else float("nan"),
        "n_decisions_before": float(nd[:, 0].mean()) if len(nd) else float("nan"),
        "n_decisions_after": float(nd[:, 1].mean()) if len(nd) else float("nan"),
        "path_len_before": float(pl[:, 0].mean()) if len(pl) else float("nan"),
        "path_len_after": float(pl[:, 1].mean()) if len(pl) else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--houses-dir", required=True)
    ap.add_argument("--n-houses", type=int, default=20)
    ap.add_argument("--n-per-house", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cell", type=float, default=0.05)
    ap.add_argument("--no-furniture", action="store_true")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.houses_dir, "*.json")))
    results, used = [], 0
    for f in files:
        if used >= a.n_houses:
            break
        if os.path.basename(f) == "manifest.json":
            continue
        with open(f, "r") as fh:
            house = json.load(fh)
        if not isinstance(house, dict) or "rooms" not in house:
            continue
        if not is_fully_connected(house):
            continue                     # 基础场景必须先是全连通的
        try:
            r = study_house(house, os.path.basename(f), a.n_per_house,
                            a.seed, a.cell, not a.no_furniture)
        except Exception as exc:                       # noqa: BLE001
            r = {"house": os.path.basename(f), "skip": "error: %s" % exc}
        results.append(r)
        if "skip" not in r:
            used += 1
            g = r["grid_diff"] or {}
            print("[%2d] %-22s door=%-28s 变化格=%-5s 框外IoU=%s 配对=%d 测地比 p50=%.2f"
                  % (used, r["house"][:22], str(r["door_id"])[:28],
                     g.get("n_changed_cells"),
                     ("%.6f" % g["iou_outside_edit_box"])
                     if "iou_outside_edit_box" in g else "n/a",
                     r["n_paired_episodes"],
                     r["geodesic_ratio"].get("p50", float("nan"))))

    from collections import Counter
    skips = Counter(str(r["skip"]).split(":")[0] for r in results if "skip" in r)
    agg = aggregate(results)
    agg["n_houses_scanned"] = len(results)
    agg["skip_reasons"] = dict(skips)
    p = os.path.join(a.out_dir, "g4_knob_close_door.json")
    with open(p, "w") as fh:
        json.dump({"aggregate": agg, "houses": results}, fh,
                  ensure_ascii=False, indent=1, default=str)

    print("=" * 76)
    print("G4 路线 2 · 封门旋钮")
    print("=" * 76)
    if not agg:
        print("[FAIL] 没有可用的候选门（所有内门都是割边，或没有多房间房子）")
        return 1
    print("扫描 %d 栋 / 可用 %d 栋 / 配对 episode %d 条"
          % (agg["n_houses_scanned"], agg["n_houses_used"], agg["n_paired_episodes"]))
    if agg["skip_reasons"]:
        print("跳过原因：%s" % agg["skip_reasons"])
        print("  ⚠ 若 'every interior door is a cut edge' 占多数，说明 ProcTHOR 户型多为树状，"
              "封门旋钮的可用房子有限 —— 这是本轮要量的第一个数。")
    print("-" * 76)
    print("① 受控性：编辑框外 IoU  min=%.6f  mean=%.6f   （G4 判据 >= 0.90）"
          % (agg["iou_outside_edit_box_min"], agg["iou_outside_edit_box_mean"]))
    print("② 有效性：全部房子封门后仍全连通（割边的门已被跳过）")
    print("③ 效应：  reached %.3f → %.3f | 决策 %.2f → %.2f | 路长 %.2f → %.2f"
          % (agg["reached_before"], agg["reached_after"],
             agg["n_decisions_before"], agg["n_decisions_after"],
             agg["path_len_before"], agg["path_len_after"]))
    print("saved: %s" % p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
