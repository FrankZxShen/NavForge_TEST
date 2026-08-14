#!/usr/bin/env python3
"""Infinigen→UE 场景的**可用性闸门** —— 在进语料库之前挡掉"地板没建出 navmesh"那一类。

# 为什么要这个

W26-005d 记了一个诚实的发现，原文：

> *可导航点落在 **z=0.67–3.07m、XY 仅 6.4×3.3m 的连通 patch**，**不是 z≈0 主地板**。
> → Infinigen 地板"渲染网格当复杂碰撞"**没生成连续地面 navmesh**，
> Recast 只在抬升面（家具/台面）找到可走区。*

M1/Multi 后来修到 NAVIGABLE 1500/1500，但**这是按场景变化的质量问题**：
放量到几十栋时一定会有一部分场景重现它，而它在下游长这样 ——
episode 能生成、图能渲、什么都不报错，**只是机器人在台面上走路**。

⇒ 和 `procthor_ingest` 同一个位置的工具：**入库那一刻就查**，四条

    ① navmesh 点是不是集中在**一个贴地的高度层**（不是散在家具高度）
    ② 主连通块占比（碎成十几块 = 门/碰撞有问题）
    ③ navmesh 覆盖的 XY 范围 vs 地板包围盒（只覆盖一小片 = 就是 005d 那个病）
    ④ 语义类别数（下游要拿它当目标，太少不能用）

⚠ 纯读 CSV，不起 UE、不渲染。几十栋也就几秒。

用法：

    python -m tools.stage_a.ue_scene_health --selftest
    python -m tools.stage_a.ue_scene_health --out-dir $NAVFORGE_OUT --tags M1,Multi,inf_0001 \\
      --corpus $CORPUS --tag-prefix c38b_infinigen --out $WORK/c38b_health.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os

import numpy as np

from .category_names import canonical_category


def _load_geom(out_dir, tag):
    """`geom_<tag>.csv`：`cls,cx,cy,cz,dx,dy,dz,name`。**Y 翻转照 qc_navmesh.py 的口径。**"""
    p = os.path.join(out_dir, "geom_%s.csv" % tag)
    rows = []
    if not os.path.isfile(p):
        return rows
    with open(p, encoding="utf-8") as fh:
        next(fh, None)
        for ln in fh:
            q = ln.strip().split(",")
            if len(q) < 8:
                continue
            try:
                rows.append({"cls": q[0], "cx": float(q[1]), "cy": -float(q[2]),
                             "cz": float(q[3]), "dx": float(q[4]), "dy": float(q[5]),
                             "dz": float(q[6]), "name": q[7]})
            except ValueError:
                continue
    return rows


def _load_nav(out_dir, tag):
    for name in ("nav_points_%s_dense.csv" % tag, "nav_points_%s.csv" % tag):
        p = os.path.join(out_dir, name)
        if os.path.isfile(p):
            try:
                a = np.loadtxt(p, delimiter=",", skiprows=1)
            except Exception:                                   # noqa: BLE001
                continue
            return np.atleast_2d(a)[:, :3]
    return np.zeros((0, 3))


def floor_bbox(geom):
    """地板 actor 的 XY 包围盒（UE cm）。没有 floor 行就退回全体几何。"""
    fl = [g for g in geom if g["cls"] == "floor"] or geom
    if not fl:
        return None
    x0 = min(g["cx"] - g["dx"] / 2 for g in fl)
    x1 = max(g["cx"] + g["dx"] / 2 for g in fl)
    y0 = min(g["cy"] - g["dy"] / 2 for g in fl)
    y1 = max(g["cy"] + g["dy"] / 2 for g in fl)
    return (x0, y0, x1, y1)


def ground_layer(z, band_cm=30.0):
    """★ 005d 的判据：可导航点是不是集中在**最低的那个高度带**。

    返回 (贴地点占比, 该带中位高度)。家具台面通常比地板高 40–90 cm，
    所以 30 cm 带足以把"地板层"和"台面层"分开。
    """
    if z.size == 0:
        return 0.0, 0.0
    lo = float(np.percentile(z, 2))          # 2% 分位，抗离群
    inband = z <= lo + band_cm
    return float(inband.mean()), float(np.median(z[inband])) if inband.any() else 0.0


def components(pts, link_cm=35.0, max_pts=1500):
    """可达点的连通块（网格并查集近似）。`link_cm` 略大于采样间距即可。"""
    if pts.shape[0] == 0:
        return []
    p = pts[:max_pts, :2]
    cell = {}
    for i, (x, y) in enumerate(p):
        cell.setdefault((int(x // link_cm), int(y // link_cm)), []).append(i)
    parent = list(range(len(p)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for (cx, cy), idxs in cell.items():
        for dx in (0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy < 0:
                    continue
                for j in cell.get((cx + dx, cy + dy), []):
                    for i in idxs:
                        if i != j:
                            union(i, j)
    return sorted(collections.Counter(find(i) for i in range(len(p))).values(), reverse=True)


def inspect(out_dir, tag):
    geom = _load_geom(out_dir, tag)
    nav = _load_nav(out_dir, tag)
    z = nav[:, 2] if nav.shape[0] else np.zeros(0)

    frac_ground, z_ground = ground_layer(z)
    comps = components(nav)
    bb = floor_bbox(geom)

    if nav.shape[0] and bb:
        nx0, ny0 = float(nav[:, 0].min()), float(nav[:, 1].min())
        nx1, ny1 = float(nav[:, 0].max()), float(nav[:, 1].max())
        nav_area = max(nx1 - nx0, 1.0) * max(ny1 - ny0, 1.0)
        floor_area = max(bb[2] - bb[0], 1.0) * max(bb[3] - bb[1], 1.0)
        cover = float(min(nav_area / floor_area, 1.0))
    else:
        cover = 0.0

    cats = collections.Counter()
    for g in geom:
        if g["cls"] in ("floor", "wall", "ceiling"):
            continue
        c = canonical_category(g["name"])
        if c:
            cats[c] += 1

    return {"tag": tag, "n_nav": int(nav.shape[0]), "n_geom": len(geom),
            "frac_on_ground": round(frac_ground, 4),
            "z_ground_cm": round(z_ground, 1),
            "z_spread_cm": round(float(z.max() - z.min()), 1) if z.size else 0.0,
            "n_components": len(comps),
            "main_component_frac": round(comps[0] / sum(comps), 4) if comps else 0.0,
            "xy_coverage": round(cover, 4),
            "n_categories": len(cats),
            "top_categories": [c for c, _ in cats.most_common(8)]}


def usable(pf, min_nav=300, min_ground=0.80, min_main=0.70,
           min_cover=0.35, min_categories=6):
    bad = []
    if pf["n_nav"] < min_nav:
        bad.append("可达点只有 %d < %d" % (pf["n_nav"], min_nav))
    if pf["frac_on_ground"] < min_ground:
        bad.append("**只有 %.0f%% 的可达点在贴地层（要 %.0f%%）—— 这就是 W26-005d "
                   "那个「在家具台面上走路」" % (100 * pf["frac_on_ground"], 100 * min_ground))
    if pf["main_component_frac"] < min_main:
        bad.append("主连通块只占 %.0f%%（碎成 %d 块）—— 门/碰撞有问题"
                   % (100 * pf["main_component_frac"], pf["n_components"]))
    if pf["xy_coverage"] < min_cover:
        bad.append("navmesh 只覆盖地板的 %.0f%%（要 %.0f%%）"
                   % (100 * pf["xy_coverage"], 100 * min_cover))
    if pf["n_categories"] < min_categories:
        bad.append("语义类别只有 %d < %d（能当目标的太少）"
                   % (pf["n_categories"], min_categories))
    return (not bad), bad


def summarize(rows):
    ok = [r for r in rows if r.get("ok")]
    why = collections.Counter()
    for r in rows:
        for w in r.get("why", []):
            why[w.split("（")[0][:28]] += 1
    return {"n": len(rows), "n_usable": len(ok),
            "usable_rate": round(len(ok) / max(len(rows), 1), 4),
            "mean_nav": round(sum(r["n_nav"] for r in ok) / max(len(ok), 1), 1),
            "mean_categories": round(sum(r["n_categories"] for r in ok) / max(len(ok), 1), 1),
            "reject_reasons": dict(why.most_common(6))}


# ---------------------------------------------------------------------------
def _write(d, tag, nav, geom):
    with open(os.path.join(d, "nav_points_%s_dense.csv" % tag), "w", encoding="utf-8") as fh:
        fh.write("x,y,z\n")
        for p in nav:
            fh.write("%f,%f,%f\n" % tuple(p))
    with open(os.path.join(d, "geom_%s.csv" % tag), "w", encoding="utf-8") as fh:
        fh.write("cls,cx,cy,cz,dx,dy,dz,name\n")
        for g in geom:
            fh.write("%s,%f,%f,%f,%f,%f,%f,%s\n" % g)


def selftest():
    import shutil
    import tempfile
    d = tempfile.mkdtemp(prefix="ueh_")
    rng = np.random.default_rng(0)

    floor = [("floor", 0.0, 0.0, 0.0, 1200.0, 800.0, 10.0, "Floor")]
    # ⚠ 名字必须是**不同类别** —— 八个 `Chair_N` 会被 canonical_category 归成同一类，
    #   那样健康场景反而会被"类别太少"挡下（第一版 fixture 就栽在这）。
    _CATS = ("Chair", "Table", "Bed", "Sofa", "Lamp", "Shelf", "Desk", "Cabinet")
    furn = [("furniture", 100.0 * i, 50.0 * i, 40.0, 60.0, 60.0, 80.0,
             "%s_%d" % (_CATS[i], i)) for i in range(8)]

    # ① 健康：点铺满地板、贴地、一整块
    good = np.column_stack([rng.uniform(-580, 580, 900), rng.uniform(-380, 380, 900),
                            rng.normal(5, 2, 900)])
    _write(d, "good", good, floor + furn)

    # ② ★ 005d：点全在家具高度、只占一小片
    bad = np.column_stack([rng.uniform(0, 320, 400), rng.uniform(0, 165, 400),
                           rng.uniform(67, 307, 400)])
    _write(d, "onfurn", bad, floor + furn)

    # ③ 碎成两块（相距很远）
    a = np.column_stack([rng.uniform(-580, -300, 400), rng.uniform(-380, 380, 400),
                         rng.normal(5, 2, 400)])
    b = np.column_stack([rng.uniform(300, 580, 400), rng.uniform(-380, 380, 400),
                         rng.normal(5, 2, 400)])
    _write(d, "split", np.vstack([a, b]), floor + furn)

    # ④ 语义太少
    _write(d, "poor", good, floor + furn[:2])

    pf = {t: inspect(d, t) for t in ("good", "onfurn", "split", "poor")}
    res = {t: usable(v) for t, v in pf.items()}

    checks = [
        ("健康场景放行", res["good"][0], pf["good"]["frac_on_ground"]),
        ("★★ 点全在家具高度 ⇒ 挡住（W26-005d 那个病）",
         (not res["onfurn"][0]) and any("台面上走路" in w for w in res["onfurn"][1]),
         pf["onfurn"]["frac_on_ground"]),
        ("★ 覆盖率也一并抓到", pf["onfurn"]["xy_coverage"] < 0.35,
         pf["onfurn"]["xy_coverage"]),
        ("★ navmesh 碎成两块 ⇒ 挡住",
         (not res["split"][0]) and any("主连通块" in w for w in res["split"][1]),
         (pf["split"]["n_components"], pf["split"]["main_component_frac"])),
        ("语义类别太少 ⇒ 挡住", not res["poor"][0], pf["poor"]["n_categories"]),
        ("类别走统一规范化（Chair_3 → chair）",
         "chair" in pf["good"]["top_categories"], pf["good"]["top_categories"][:3]),
        ("缺文件不炸，判成不可用", not usable(inspect(d, "nope"))[0], "ok"),
        ("汇总给出剔除原因",
         "reject_reasons" in summarize([dict(pf["onfurn"], ok=False,
                                             why=res["onfurn"][1])]), "ok"),
        ("地板包围盒从 floor 行算", floor_bbox(_load_geom(d, "good")) is not None, "ok"),
    ]
    ok = True
    for lab, g, got in checks:
        print("[%s] %-50s got=%s" % ("PASS" if g else "FAIL", lab, got))
        ok &= bool(g)
    shutil.rmtree(d, ignore_errors=True)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=os.environ.get("NAVFORGE_OUT", ""))
    ap.add_argument("--tags", default="", help="逗号分隔；留空则扫 out-dir 下所有 geom_*.csv")
    ap.add_argument("--min-nav", type=int, default=300)
    ap.add_argument("--min-ground", type=float, default=0.80)
    ap.add_argument("--min-main", type=float, default=0.70)
    ap.add_argument("--min-cover", type=float, default=0.35)
    ap.add_argument("--min-categories", type=int, default=6)
    ap.add_argument("--corpus", default="", help="给了就把可用场景的 geom/nav CSV 入库")
    ap.add_argument("--tag-prefix", default="c38b_infinigen")
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.out_dir:
        ap.error("需要 --out-dir（或设 NAVFORGE_OUT）")

    if a.tags:
        tags = [t.strip() for t in a.tags.split(",") if t.strip()]
    else:
        tags = sorted(f[5:-4] for f in os.listdir(a.out_dir)
                      if f.startswith("geom_") and f.endswith(".csv"))

    rows = []
    for t in tags:
        pf = inspect(a.out_dir, t)
        good, bad = usable(pf, min_nav=a.min_nav, min_ground=a.min_ground,
                           min_main=a.min_main, min_cover=a.min_cover,
                           min_categories=a.min_categories)
        rows.append(dict(pf, ok=good, why=bad))
    s = summarize(rows)

    print("=" * 88)
    print("扫了 %d 个场景 ｜ **可用 %d（%.1f%%）**" % (s["n"], s["n_usable"],
                                                100 * s["usable_rate"]))
    print("-" * 88)
    for r in rows:
        flag = "OK  " if r["ok"] else "**剔**"
        print("%s %-14s nav=%-5d 贴地=%.2f 主块=%.2f 覆盖=%.2f 类别=%-3d %s"
              % (flag, r["tag"], r["n_nav"], r["frac_on_ground"],
                 r["main_component_frac"], r["xy_coverage"], r["n_categories"],
                 ("" if r["ok"] else r["why"][0][:44])))
    if s["reject_reasons"]:
        print("-" * 88)
        print("剔除原因：%s" % s["reject_reasons"])
    print("=" * 88)

    if a.corpus:
        from .corpus import add, verify
        files = []
        for r in rows:
            if not r["ok"]:
                continue
            for n in ("geom_%s.csv" % r["tag"], "nav_points_%s_dense.csv" % r["tag"]):
                p = os.path.join(a.out_dir, n)
                if os.path.isfile(p):
                    files.append(p)
        res = add(a.corpus, files, tag=a.tag_prefix)
        v = verify(a.corpus)
        print("入库 %d 个文件 ｜ 已有跳过 %d ｜ 库内共 %d ｜ verify %s"
              % (len(res["added"]), len(res["duplicates"]), res["n_total"],
                 "PASS" if v["ok"] else "**FAIL**"))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({"summary": s, "rows": rows}, fh, ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)
    return 0 if s["n_usable"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
