#!/usr/bin/env python3
"""验收 Infinigen **真的照规格造了吗** —— 反"假装做到了"的闸门。

# 为什么非有不可

`infinigen_examples/constraints/home.py:479` 的 docstring 自己写着：

> It is quite easy to specify an impossible constraint program, or one that our
> solver cannot solve. **By default, failing to solve the program correctly is
> just printed as a warning, and we still return the scene.**

**默认行为是"解不出来也照样给你一个场景"。** 这和我们踩过三次的坑是同一类：
提示物饱和（干预看着做了其实没做）、门被两个抽取器同时漏掉、判据本身写错。
所以 `abort_unsatisfied_large=True` 只是第一道；**第二道必须是在产物上独立复核**。

# 现在支持的规格：`decoy`

decoy 的定义（`idea.md §9.3`）：**欧氏近、测地远** —— 两个房间贴着（共享墙），
但走过去要绕一大圈（中间没门）。用 DSL 写就是
`shared_length > 0`（贴着）且 `Traverse().count() == 0`（不连通）。

本模块**不看约束程序，只看产物**：从导出的栅格 + floor prim 独立算

    贴着     ：两个 floor bbox 的间隙 ≤ --touch-tol-m
    绕路     ：测地距离 / 欧氏距离 ≥ --min-ratio

⚠ 这两个量与 Infinigen 的求解器**零共享代码** —— 这是它作为独立复核的价值所在
（对照卡 15 的教训：当时"房间图"那条独立路径与栅格化共享 geom，是**必要非充分**的）。

用法：

    python -m tools.stage_a.verify_infinigen_spec --selftest
    python -m tools.stage_a.verify_infinigen_spec --spec decoy \\
      --geom out/geom_inf50.csv --walls out/wall_boxes_inf50.csv \\
      --furn out/furniture_obst_inf50.csv --min-ratio 1.5

退出码 0 = 规格已实现；2 = **没实现**（场景作废，别进语料）。
"""

from __future__ import annotations

import argparse
import itertools
import json

import numpy as np

from .infinigen_export import (export_infinigen, main_component, read_boxes,
                               read_geom, to_ue_m)


def room_boxes(geom_rows):
    """floor prim = 房间，返回 [(name, cx, cz, dx, dz)]（UE 帧，米）。"""
    return [(r["name"], r["x"], r["z"], r["dx"], r["dz"])
            for r in to_ue_m(geom_rows) if r["class"] == "floor"]


def bbox_gap(a, b):
    """两个轴对齐盒的分离距离（<0 表示重叠）。"""
    gx = abs(a[1] - b[1]) - (a[3] + b[3]) / 2.0
    gz = abs(a[2] - b[2]) - (a[4] + b[4]) / 2.0
    return max(gx, gz)


def _center_on_free(mask, origin, cell, cx, cz):
    """把房间中心吸到最近的可走格（房间中心可能压在家具上）。"""
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return None
    w = np.stack([origin[0] + idx[:, 0] * cell, origin[1] + idx[:, 1] * cell], axis=1)
    d = np.hypot(w[:, 0] - cx, w[:, 1] - cz)
    j = int(np.argmin(d))
    return (float(w[j, 0]), float(w[j, 1])), float(d[j])


def check_decoy(ex, geom_rows, touch_tol_m, min_ratio, snap_max_m=2.0):
    """在主连通块上找"贴着但绕远"的房间对。"""
    from .pathfinder_api import GridPathfinder
    mask, frac, _n = main_component(ex["free"])
    pf = GridPathfinder(mask, cell=ex["cell"], origin=ex["origin"], y=0.0)
    rooms = room_boxes(geom_rows)

    pts = {}
    for r in rooms:
        got = _center_on_free(mask, ex["origin"], ex["cell"], r[1], r[2])
        if got and got[1] <= snap_max_m:
            pts[r[0]] = got[0]

    pairs = []
    for a, b in itertools.combinations(rooms, 2):
        if a[0] not in pts or b[0] not in pts:
            continue
        gap = bbox_gap(a, b)
        if gap > touch_tol_m:
            continue                      # 不贴着 ⇒ 不是 decoy 候选
        pa, pb = pts[a[0]], pts[b[0]]
        euclid = float(np.hypot(pa[0] - pb[0], pa[1] - pb[1]))
        g, _ = pf.geodesic(np.array([pa[0], 0.0, pa[1]], dtype=np.float32),
                           np.array([pb[0], 0.0, pb[1]], dtype=np.float32))
        ratio = float(g / max(euclid, 1e-6)) if np.isfinite(g) else float("inf")
        pairs.append({"room_a": a[0], "room_b": b[0], "gap_m": round(gap, 3),
                      "euclid_m": round(euclid, 2),
                      "geodesic_m": (round(float(g), 2) if np.isfinite(g) else None),
                      "ratio": (round(ratio, 3) if np.isfinite(ratio) else None),
                      "is_decoy": bool(ratio >= min_ratio)})
    pairs.sort(key=lambda p: -(p["ratio"] if p["ratio"] is not None else 1e9))
    return {"main_frac": round(frac, 4), "n_rooms": len(rooms),
            "n_touching_pairs": len(pairs),
            "n_decoy_pairs": sum(p["is_decoy"] for p in pairs),
            "pairs": pairs}


# ---------------------------------------------------------------------------
def _synth(with_door):
    """两间 4×8 m 的房贴着共享一堵墙；下方有条走廊把它们绕着连起来。

    `with_door=True` ⇒ 共享墙上留 1 m 门洞（直连，ratio≈1）；
    `with_door=False` ⇒ 墙封死，只能绕走廊（ratio 应当明显 >1.5）——这就是 decoy。
    """
    geom = [
        {"class": "floor", "cx": 0.0, "cy": 0.0, "cz": 0.0,
         "dx": 400.0, "dy": 800.0, "dz": 0.0, "name": "living-room_0_0_floor"},
        {"class": "floor", "cx": 400.0, "cy": 0.0, "cz": 0.0,
         "dx": 400.0, "dy": 800.0, "dz": 0.0, "name": "bedroom_0_0_floor"},
        {"class": "floor", "cx": 200.0, "cy": -500.0, "cz": 0.0,
         "dx": 800.0, "dy": 200.0, "dz": 0.0, "name": "hallway_0_0_floor"},
    ]
    if with_door:
        walls = np.array([[200.0, -250.0, 20.0, 300.0],
                          [200.0, 250.0, 20.0, 300.0]], dtype=float)   # 中间留 1 m 缺口
    else:
        walls = np.array([[200.0, 0.0, 20.0, 800.0]], dtype=float)     # 整堵封死
    return geom, walls


def selftest():
    empty = np.zeros((0, 4), dtype=float)
    ok = True
    res = {}
    for lab, door in (("有门（应当**不是** decoy）", True),
                      ("无门（应当**是** decoy，要绕走廊）", False)):
        geom, walls = _synth(door)
        ex = export_infinigen(geom, walls, empty, cell=0.05)
        r = check_decoy(ex, geom, touch_tol_m=0.3, min_ratio=1.5)
        res[door] = r
        top = r["pairs"][0] if r["pairs"] else {}
        print("  %-28s 贴着的房间对 %d ｜ 最高 ratio=%s ｜ decoy 对 %d"
              % (lab, r["n_touching_pairs"], top.get("ratio"), r["n_decoy_pairs"]))
    a, b = res[True], res[False]

    def top_ratio(r):
        for p in r["pairs"]:
            if {p["room_a"], p["room_b"]} == {"living-room_0_0_floor", "bedroom_0_0_floor"}:
                return p["ratio"]
        return None
    checks = [
        ("两种情形都找到了那对相邻房间", top_ratio(a) is not None and top_ratio(b) is not None,
         (top_ratio(a), top_ratio(b))),
        ("有门 ⇒ ratio 接近 1（不是 decoy）", top_ratio(a) is not None and top_ratio(a) < 1.5,
         top_ratio(a)),
        ("★ 无门 ⇒ ratio 明显 >1.5（是 decoy）", top_ratio(b) is not None and top_ratio(b) >= 1.5,
         top_ratio(b)),
        ("无门时判为 decoy 的对数 ≥1", b["n_decoy_pairs"] >= 1, b["n_decoy_pairs"]),
        ("有门时判为 decoy 的对数 = 0", a["n_decoy_pairs"] == 0, a["n_decoy_pairs"]),
        ("不贴着的房间不进候选（走廊与两房贴着，共 3 对）",
         a["n_touching_pairs"] == 3, a["n_touching_pairs"]),
    ]
    for lab, good, got in checks:
        print("[%s] %-42s got=%s" % ("PASS" if good else "FAIL", lab, got))
        ok &= bool(good)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spec", default="decoy", choices=("decoy",))
    ap.add_argument("--geom", default="")
    ap.add_argument("--walls", default="")
    ap.add_argument("--furn", default="")
    ap.add_argument("--cell", type=float, default=0.05)
    ap.add_argument("--door-carve-pad-m", type=float, default=0.4)
    ap.add_argument("--touch-tol-m", type=float, default=0.3)
    ap.add_argument("--min-ratio", type=float, default=1.5)
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.geom:
        ap.error("需要 --geom（或 --selftest）")

    geom = read_geom(a.geom)
    ex = export_infinigen(geom, read_boxes(a.walls), read_boxes(a.furn),
                          cell=a.cell, door_carve_pad_m=a.door_carve_pad_m)
    r = check_decoy(ex, geom, a.touch_tol_m, a.min_ratio)
    print("=" * 80)
    print("主块占比 %.1f%% ｜ 房间 %d ｜ 贴着的房间对 %d ｜ **decoy 对 %d**"
          % (100 * r["main_frac"], r["n_rooms"], r["n_touching_pairs"], r["n_decoy_pairs"]))
    print("-" * 80)
    for p in r["pairs"][:8]:
        print("  %-26s ↔ %-26s 间隙 %5.2f ｜ 欧氏 %5.2f ｜ 测地 %s ｜ ratio %s %s"
              % (p["room_a"][:26], p["room_b"][:26], p["gap_m"], p["euclid_m"],
                 p["geodesic_m"], p["ratio"], "★" if p["is_decoy"] else ""))
    print("=" * 80)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(r, fh, ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)
    if r["n_decoy_pairs"] > 0:
        print("[PASS] 规格已实现（至少一对 ratio ≥ %.2f）" % a.min_ratio)
        return 0
    print("[FAIL] **规格没实现** —— 求解器很可能悄悄放弃了约束。"
          "该场景不要进语料；把本输出与生成日志一并回传。")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
