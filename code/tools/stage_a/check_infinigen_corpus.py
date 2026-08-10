#!/usr/bin/env python3
"""卡 15 · Infinigen 语料化的三条验收。

**判断的是"Infinigen 场景能不能当第二语料用"，不是任何科学结论。**
三条都过 ⇒ Infinigen 与 ProcTHOR 在我们这套机制下等价可用；任一条不过 ⇒ 停下报告。

  ① **导出正确性（卡 17 重写）**：**最大连通块面积占比 ≥ `--min-main-frac`
     且主块覆盖 ≥ `n_rooms − 1` 个房间**。
     ⚠ 卡 15 原判据写的是"栅格块数 == 图块数"，**那条判据本身是错的**：HM3D 也不是
     单连通（`pathfinder_api.pick_main_component_seed` 就是为此存在），ProcTHOR 则靠
     `is_fully_connected` 过滤掉 28.3%。该问的是"主块够不够大"，不是"块数是不是 1"。

  ② **语义可用性（卡 17 重写）**：**可被 `group_of` 识别的物体密度（件/25 m²）
     ≥ 同一次运行里算出的 ProcTHOR 密度**。
     ⚠ 卡 15 原判据比的是**覆盖率**（认得出的占全部物体的比例），**那也是错的**：
     Infinigen 每栋有 150+ 件物体、ProcTHOR 少得多，比率天然吃亏，但真正决定语义通道
     强弱的是**单位面积上有多少可用地标**。实测 Infinigen 11.5–14.9 件/25 m²，
     ProcTHOR 参照 6.34 件/25 m²（§33.18，且那是全部物体不是可映射的）。
     为什么必须查：ISSUE-A 的教训是**类别切错不会报错，语义 π 会静默退化成 FBE**。

  ③ **配对机制成立**：在 Infinigen 栅格上跑真墙 + 安慰剂，要求
     `IoU_outside == 1.000000`、`ratio_placebo_max ≤ 1.001`。
     这是 A/C/B 三臂设计能不能搬过来的**唯一硬条件**。

用法（sagenav 环境，从 `code/` 目录起）:

    python -m tools.stage_a.check_infinigen_corpus \\
      --scan-dir "$NAVFORGE_OUT" --houses-dir "$PROCTHOR_HOUSES" \\
      --n-per-scene 10 --out "$NAVFORGE_WORK/infinigen_corpus_check.json"

退出码 0 = 三条全过；2 = 有条不过（**停下报告，不要拿它当语料开跑**）。
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os

import numpy as np

from .holodeck_export import export_house, is_fully_connected, object_category
from .holodeck_export import to_pathfinder
from .holodeck_rollout import build_episodes
from .infinigen_export import (export_infinigen, grid_components,
                               infinigen_category, main_component,
                               read_boxes, read_geom,
                               room_graph_components, rooms_in_component)
from .knob_wall_targeted import iou_outside, try_placebo, try_targeted
from .semantic_prior import group_of


def find_tags(scan_dir):
    """`geom_<TAG>.csv` + 同名的 wall/furn 都在 ⇒ 算一个可用场景。"""
    tags = []
    for p in sorted(glob.glob(os.path.join(scan_dir, "geom_*.csv"))):
        tag = os.path.basename(p)[len("geom_"):-len(".csv")]
        w = os.path.join(scan_dir, "wall_boxes_%s.csv" % tag)
        f = os.path.join(scan_dir, "furniture_obst_%s.csv" % tag)
        tags.append({"tag": tag, "geom": p, "walls": w, "furn": f,
                     "has_walls": os.path.exists(w), "has_furn": os.path.exists(f)})
    return tags


# ---------------------------------------------------------------------------
# ② 类别覆盖率（两边同一口径：按**物体实例**加权，而不是按类别去重）
# ---------------------------------------------------------------------------
def coverage(categories):
    n = len(categories)
    if n == 0:
        return 0.0, collections.Counter()
    miss = collections.Counter(c for c in categories if group_of(c) is None)
    return 1.0 - sum(miss.values()) / float(n), miss


def procthor_baseline(houses_dir, n_houses, cell, min_area_m2, max_scan=400):
    cats = []
    area = 0.0
    used = 0
    for p in sorted(glob.glob(os.path.join(houses_dir, "*.json")))[:max_scan]:
        if used >= n_houses:
            break
        if os.path.basename(p) == "manifest.json":
            continue
        with open(p, "r", encoding="utf-8") as fh:
            house = json.load(fh)
        if not isinstance(house, dict) or "rooms" not in house:
            continue
        if not is_fully_connected(house):
            continue
        ex = export_house(house, cell=cell, furniture_blocks=True)
        if float(ex["free"].sum()) * cell ** 2 < min_area_m2:
            continue
        used += 1
        area += float(ex["free"].sum()) * cell ** 2
        cats += [o["category"] for o in ex["objects"]]
    return used, cats, area


# ---------------------------------------------------------------------------
def study_scene(rec, a):
    geom = read_geom(rec["geom"])
    ex = export_infinigen(geom, read_boxes(rec["walls"]), read_boxes(rec["furn"]),
                          cell=a.cell, floor_dilate_m=a.floor_dilate_m,
                          door_carve_pad_m=a.door_carve_pad_m)
    mask, frac, n_grid = main_component(ex["free"])
    n_rooms = sum(1 for r in geom if r["class"] == "floor")
    n_in = rooms_in_component(geom, mask, ex["origin"], ex["cell"])
    n_graph, _nr, n_doors, n_edge = room_graph_components(geom)
    area_all = float(ex["free"].sum()) * a.cell ** 2
    area_main = float(mask.sum()) * a.cell ** 2

    ok1 = bool(frac >= a.min_main_frac and n_in >= max(n_rooms - 1, 1))
    out = {"tag": rec["tag"], "area_all_m2": round(area_all, 1),
           "area_main_m2": round(area_main, 1), "main_frac": round(frac, 4),
           "n_grid_components": n_grid, "n_rooms": n_rooms,
           "rooms_in_main": n_in, "n_doors": n_doors,
           "n_graph_components": n_graph, "n_graph_edges": n_edge,
           "n_doors_carved": ex.get("n_doors_carved", 0),
           "check1_ok": ok1,
           "n_objects": len(ex["objects"]),
           "categories": [o["category"] for o in ex["objects"]]}

    # ③ 配对机制 —— **只在主连通块上**做（与 HM3D 取主块的做法一致）
    if not ok1 or area_main < a.min_area_m2:
        out["check3"] = {"skipped": "main_frac=%.3f rooms %d/%d area %.1f m²"
                                    % (frac, n_in, n_rooms, area_main)}
        return out, ex

    ex_main = dict(ex, free=mask)
    pf0 = to_pathfinder(ex_main, seed=a.seed)
    eps = build_episodes(ex_main, pf0, n_per_house=a.n_per_scene, seed=a.seed)
    rng = np.random.RandomState(a.seed)
    n_hit = n_pair = 0
    iou_min, ratio_pl_max, ratios = 1.0, 0.0, []
    for ep in eps:
        t = try_targeted(ex_main, pf0, ep, a.gap_m, a.min_ratio,
                         (2.0, 3.0, 4.0, 6.0), (0.5, 0.4, 0.6, 0.3, 0.7))
        if t is None:
            continue
        g_real, seg_real, ratio, nch, _pf_real, _d0, _d1 = t
        ratios.append(float(ratio))
        n_hit += int(ratio > a.min_ratio)
        pl = try_placebo(ex_main, pf0, ep, seg_real, nch, rng)
        if pl is None:
            continue
        g_pl, _seg, ratio_pl, _n, _pf = pl
        n_pair += 1
        iou_min = min(iou_min, float(iou_outside(mask, g_real)),
                      float(iou_outside(mask, g_pl)))
        ratio_pl_max = max(ratio_pl_max, float(ratio_pl))

    out["check3"] = {
        "n_episodes": len(eps), "n_paired": n_pair,
        "hit_rate": (n_hit / len(eps)) if eps else 0.0,
        "ratio_real_p50": float(np.percentile(ratios, 50)) if ratios else float("nan"),
        "iou_outside_min": iou_min if n_pair else float("nan"),
        "ratio_placebo_max": ratio_pl_max if n_pair else float("nan"),
        "ok": bool(n_pair > 0 and iou_min == 1.0 and ratio_pl_max <= 1.001),
    }
    return out, ex


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scan-dir", required=True,
                    help="放 geom_*/wall_boxes_*/furniture_obst_*.csv 的目录（通常是 $NAVFORGE_OUT）")
    ap.add_argument("--houses-dir", default="", help="ProcTHOR 目录，用于 ② 的同口径基线")
    ap.add_argument("--baseline-houses", type=int, default=20)
    ap.add_argument("--n-per-scene", type=int, default=10)
    ap.add_argument("--cell", type=float, default=0.05)
    ap.add_argument("--floor-dilate-m", type=float, default=0.0)
    ap.add_argument("--door-carve-pad-m", type=float, default=0.4,
                    help="门 prim bbox 外扩后从墙里挖回可走（卡 17 修）")
    ap.add_argument("--min-main-frac", type=float, default=0.80,
                    help="判据 ①：最大连通块的面积占比下限")
    ap.add_argument("--min-area-m2", type=float, default=100.0)
    ap.add_argument("--gap-m", type=float, default=0.9)
    ap.add_argument("--min-ratio", type=float, default=1.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    recs = find_tags(a.scan_dir)
    if not recs:
        print("[FAIL] %s 下没有 geom_*.csv —— 先跑 T1/T2 的抽取" % a.scan_dir)
        return 2
    miss = [r["tag"] for r in recs if not (r["has_walls"] and r["has_furn"])]
    if miss:
        print("[FAIL] 这些场景缺 wall_boxes/furniture_obst：%s" % miss)
        return 2

    scenes, all_cats = [], []
    for r in recs:
        s, _ex = study_scene(r, a)
        scenes.append(s)
        all_cats += s["categories"]
        c3 = s["check3"]
        print("[%s] 可走 %6.1f m²（主块 %6.1f, %5.1f%%）｜ 房间主块内 %d/%d ｜ 挖门 %d ｜ 物体 %d %s ｜ %s"
              % (s["tag"], s["area_all_m2"], s["area_main_m2"], 100 * s["main_frac"],
                 s["rooms_in_main"], s["n_rooms"], s["n_doors_carved"], s["n_objects"],
                 "✅" if s["check1_ok"] else "❌",
                 ("配对 %d 条 IoU_min=%.6f 安慰剂max=%.4f %s"
                  % (c3["n_paired"], c3["iou_outside_min"], c3["ratio_placebo_max"],
                     "✅" if c3["ok"] else "❌")) if "ok" in c3 else ("跳过：" + c3["skipped"])))

    cov_inf, miss_inf = coverage(all_cats)
    n_base, base_cats, base_area = 0, [], 0.0
    if a.houses_dir:
        n_base, base_cats, base_area = procthor_baseline(
            a.houses_dir, a.baseline_houses, a.cell, a.min_area_m2)
    cov_pro, _ = coverage(base_cats)
    def density(cats, area_m2):
        n = sum(1 for c in cats if group_of(c) is not None)
        return 25.0 * n / area_m2 if area_m2 > 0 else 0.0
    inf_area = sum(s['area_all_m2'] for s in scenes)
    dens_inf = density(all_cats, inf_area)
    dens_pro = density(base_cats, base_area)

    print("=" * 84)
    ok1 = all(s["check1_ok"] for s in scenes)
    ok3_list = [s["check3"] for s in scenes if "ok" in s["check3"]]
    ok3 = bool(ok3_list) and all(c["ok"] for c in ok3_list)
    ok2 = bool(base_cats) and dens_inf >= dens_pro

    print("① 导出正确性（主块占比 ≥%.0f%% 且房间 ≥n−1）  %s   %d/%d 场景通过"
          % (100 * a.min_main_frac, "PASS" if ok1 else "FAIL",
             sum(s["check1_ok"] for s in scenes), len(scenes)))
    print("② 语义地标密度  Infinigen %.2f 件/25m²  vs  ProcTHOR %.2f 件/25m² (%d 栋)   %s"
          % (dens_inf, dens_pro, n_base,
             "PASS" if ok2 else ("FAIL" if base_cats else "SKIP（没给 --houses-dir）")))
    print("   （参考：覆盖率 Infinigen %.1f%% vs ProcTHOR %.1f%% —— **不作判据**，"
          "见模块 docstring）" % (100 * cov_inf, 100 * cov_pro))
    if miss_inf:
        print("   Infinigen 认不出的类别 top10：%s" % miss_inf.most_common(10))
    print("③ 配对机制（IoU=1.000000 且安慰剂≤1.001） %s   可测场景 %d 个"
          % ("PASS" if ok3 else "FAIL", len(ok3_list)))
    print("=" * 84)

    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({"scenes": scenes,
                       "coverage_infinigen": cov_inf, "coverage_procthor": cov_pro,
                       "density_infinigen": dens_inf, "density_procthor": dens_pro,
                       "n_baseline_houses": n_base,
                       "unmapped_top": miss_inf.most_common(30),
                       "check1": ok1, "check2": ok2, "check3": ok3,
                       "params": vars(a)}, fh, ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)

    if ok1 and ok2 and ok3:
        print("[PASS] 三条全过 —— Infinigen 可作为第二语料。放量生成仍需 PI 拍板。")
        return 0
    print("[FAIL] 有条不过 —— **停下报告**，把本输出与 json 一并回传；"
          "这是导出器/映射层的问题，不是场景的问题，别调判据。")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
