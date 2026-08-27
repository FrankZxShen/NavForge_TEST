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


def _load_walls(out_dir, tag):
    """`wall_boxes_<tag>.csv`：`cx,cy,dx,dy,zmin,zmax` → (M,4) 的 cx,cy,dx,dy（UE cm）。

    ⚠ 这个 CSV **已经是 UE 空间**（cy 为负），和 `nav_points_*` 同一坐标系，
    **不要**像 `_load_geom` 那样再翻一次 Y —— 实测 M1：wall_boxes 首行 cy=-2146，
    nav 的 y∈[-2108,-89]，同号；而 geom 的 cy 是 +1639（USD 空间）才需要翻。
    """
    p = os.path.join(out_dir, "wall_boxes_%s.csv" % tag)
    if not os.path.isfile(p):
        return None
    try:
        import warnings
        with warnings.catch_warnings():                         # 只有表头的空文件不该刷警告
            warnings.simplefilter("ignore")
            a = np.atleast_2d(np.loadtxt(p, delimiter=",", skiprows=1))
    except Exception:                                           # noqa: BLE001
        return None
    if a.size == 0 or a.shape[1] < 4:
        return None
    return a[:, :4].astype(float)


def _seg_blocked(P, Q, walls, chunk=2048):
    """线段 P[i]→Q[i] 是否穿过任一墙盒。轴对齐 slab 法，对 (点对 × 墙盒) 分块向量化。"""
    K = 0 if P is None else len(P)
    out = np.zeros(K, dtype=bool)
    if walls is None or len(walls) == 0 or K == 0:
        return out
    lo = walls[:, :2] - walls[:, 2:4] / 2.0                     # (M,2)
    hi = walls[:, :2] + walls[:, 2:4] / 2.0
    for s in range(0, K, chunk):
        p, q = P[s:s + chunk], Q[s:s + chunk]
        d = q - p
        t0 = np.zeros((len(p), len(walls)))
        t1 = np.ones((len(p), len(walls)))
        ok = np.ones((len(p), len(walls)), dtype=bool)
        for k in range(2):
            dk = d[:, k:k + 1]
            par = np.abs(dk) < 1e-12                            # 该轴上线段不动
            safe = np.where(par, 1.0, dk)
            a = np.where(par, 0.0, (lo[None, :, k] - p[:, k:k + 1]) / safe)
            b = np.where(par, 1.0, (hi[None, :, k] - p[:, k:k + 1]) / safe)
            t0 = np.maximum(t0, np.minimum(a, b))
            t1 = np.minimum(t1, np.maximum(a, b))
            inside = ((p[:, k:k + 1] >= lo[None, :, k]) &
                      (p[:, k:k + 1] <= hi[None, :, k]))
            ok &= np.where(par, inside, True)                   # 平行轴：只要求起点在带内
        out[s:s + chunk] = (ok & (t0 <= t1)).any(axis=1)
    return out


# ★ 建栅格的参数**必须**和 `InfinigenBackend.__init__` 的默认值一致 ——
#   闸门量的图和后端真正会走的图必须是同一张，否则闸门和仿真器各说各话。
#   `selftest()` 里有一条断言直接对着后端的签名核对，改了这里那边会红。
#   实测 M1：漏掉 door_carve_pad（门洞没打通）判 22 块、主块 0.23，
#   参数对齐后与后端一致。
GRID_CELL_M = 0.05
GRID_AGENT_RADIUS_M = 0.10
GRID_DOOR_CARVE_PAD_M = 0.4
GRID_FLOOR_DILATE_M = 0.0


def _load_geom_raw(out_dir, tag):
    """`geom_<tag>.csv` 原样（**不翻 Y**）—— `export_infinigen` 内部自己翻。"""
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
                rows.append({"class": q[0], "cx": float(q[1]), "cy": float(q[2]),
                             "cz": float(q[3]), "dx": float(q[4]), "dy": float(q[5]),
                             "dz": float(q[6]), "name": q[7]})
            except ValueError:
                continue
    return rows


def _load_boxes(out_dir, stem, tag):
    p = os.path.join(out_dir, "%s_%s.csv" % (stem, tag))
    if not os.path.isfile(p):
        return None
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = np.atleast_2d(np.loadtxt(p, delimiter=",", skiprows=1))
    except Exception:                                           # noqa: BLE001
        return None
    return None if (a.size == 0 or a.shape[1] < 4) else a.astype(float)


def _grid_params_match_backend():
    """闸门建栅格的四个参数 vs `InfinigenBackend.__init__` 的默认值，逐个对。

    两边一旦漂开，闸门量的就不是后端真正会走的那张图 —— 那种不一致会
    悄悄放行后端根本走不通的场景，或者反过来剔掉好场景（M1 就是后者：
    少传 door_carve_pad 判 22 块 0.23，对齐后与后端一致）。
    """
    import inspect as _ins
    from .intervene_infinigen import InfinigenBackend
    d = {k: v.default for k, v in
         _ins.signature(InfinigenBackend.__init__).parameters.items()}
    return (d.get("cell") == GRID_CELL_M
            and d.get("agent_radius") == GRID_AGENT_RADIUS_M
            and d.get("door_carve_pad_m") == GRID_DOOR_CARVE_PAD_M
            and d.get("floor_dilate_m") == GRID_FLOOR_DILATE_M)


def grid_connectivity(out_dir, tag, nav):
    """★ 连通性的**正确仪器**：在 geom+墙盒建出的栅格上量，不在稀疏点云上量。

    ## 为什么不能用点云邻近图（2026-08-24，两轮实测得出）

    原实现把 1500 个 Recast 随机点连成邻近图数连通块。对一栋 357 m² 的房子，
    这个点云的密度是**不够的**：最近邻 p95 = 48 cm、max = 93 cm、57 个孤立点。
    实测真场景 M1：

        点云图（link=60，认墙）      主块 0.24，102 块
        点云图（link=60，不认墙）    主块 0.24， 66 块   ← 认不认墙都一样
        **几何栅格（81178 格）**     主块 **0.984**，3 块
        后端测地抽查                  中心点 → 随机 400 点，**400 个可达**

    ⇒ 差别不在"认不认墙"，在**仪器分辨率**。稀疏随机点的邻近图既补不出
    真实通路（欠合并），把 link 调大又会穿过 8 cm 薄墙（过合并）—— `components()`
    的注释里有该结论的穷举证据（10–100 cm 无一取值算得对）。

    ## 现在的口径

    用 `infinigen_export.export_infinigen` 建 0.05 m 栅格（**这套导出已有 10/10 自测**），
    `main_component` 取最大连通块，再把每个 nav 点映射进格子。返回的是
    **落在主连通块里的 nav 点占比** —— 既用了几何的高分辨率，
    又问的是"Recast 真建出来的那些点"，两边都不放过。

    墙盒/几何缺失时返回 None，由 `usable()` 判不可用；不许退回已证伪的点云口径。
    """
    gp = os.path.join(out_dir, "geom_%s.csv" % tag)
    wp = os.path.join(out_dir, "wall_boxes_%s.csv" % tag)
    if not (os.path.isfile(gp) and os.path.isfile(wp)):
        return None
    try:
        from .infinigen_export import export_infinigen, main_component, read_boxes, read_geom
        from .intervene_infinigen import _erode_by_radius
        walls = read_boxes(wp)
        if len(walls) == 0:
            return None                                         # 只有表头 = 没有墙盒
        ex = export_infinigen(
            read_geom(gp), walls,
            read_boxes(os.path.join(out_dir, "furniture_obst_%s.csv" % tag)),
            cell=GRID_CELL_M, floor_dilate_m=GRID_FLOOR_DILATE_M,
            door_carve_pad_m=GRID_DOOR_CARVE_PAD_M)
        # ★ 必须跟着腐蚀。闸门要回答的是"**后端**能不能用这栋房子"，
        #   后端 (`InfinigenBackend.load`) 建完栅格第一件事就是按 agent 半径腐蚀。
        #   少这一步，闸门量的就不是下游真正会走的那张图。
        eroded, _ = _erode_by_radius(np.asarray(ex["free"], dtype=bool),
                                     float(ex["cell"]), GRID_AGENT_RADIUS_M)
        mask, area_frac, n_comp = main_component(eroded)
    except Exception as e:                                      # noqa: BLE001
        return {"error": "%s: %s" % (type(e).__name__, e)}

    free, cell = eroded, float(ex["cell"])
    ox, oz = ex["origin"]
    nx, nz = free.shape
    # nav 是 UE cm 的 (x, y)；栅格第二轴就是 UE y（墙盒用 cy 不翻号，见 export_infinigen）
    n_in = n_off = 0
    R = max(1, int(round(0.20 / cell)))                         # 20 cm 内找主块格子
    for x_cm, y_cm in np.asarray(nav, dtype=float)[:, :2]:
        i = int(round((x_cm / 100.0 - ox) / cell))
        j = int(round((y_cm / 100.0 - oz) / cell))
        if not (0 <= i < nx and 0 <= j < nz):
            n_off += 1
            continue
        sub = mask[max(i - R, 0):i + R + 1, max(j - R, 0):j + R + 1]
        if sub.any():                                           # 点或其近旁落在主块
            n_in += 1
    # —— 只报不判的诊断：nav 点把主块铺到了多少 —— #
    # 闸门 ③ 的 xy_coverage 是**包围盒**口径，看不见"中间有个洞"（点铺在两头、
    # 中段一个点没有，bbox 照样是满的）。这里按 0.5 m 分箱量真实铺开程度。
    # ⚠ 故意**不设阈值、不参与放行**：给它定线要拿一批场景标，不是一个 fixture
    #   能决定的。先出数，标定完再谈要不要升成闸门。
    step = max(1, int(round(0.5 / cell)))
    pad_x = (-nx) % step
    pad_z = (-nz) % step
    def _bin(m):
        q = np.zeros((nx + pad_x, nz + pad_z), dtype=bool)
        q[:nx, :nz] = m
        return q.reshape(q.shape[0] // step, step,
                         q.shape[1] // step, step).any(axis=(1, 3))
    main_bins = _bin(mask)
    hit = np.zeros_like(mask)
    for x_cm, y_cm in np.asarray(nav, dtype=float)[:, :2]:
        i = int(round((x_cm / 100.0 - ox) / cell))
        j = int(round((y_cm / 100.0 - oz) / cell))
        if 0 <= i < nx and 0 <= j < nz:
            hit[i, j] = True
    nav_bins = _bin(hit) & main_bins
    cov_main = float(nav_bins.sum()) / float(max(int(main_bins.sum()), 1))

    n = len(nav)
    return {"nav_in_main_frac": round(n_in / max(n, 1), 4),
            "nav_coverage_of_main_frac": round(cov_main, 4),   # 诊断，不是闸门
            "grid_area_main_frac": round(float(area_frac), 4),
            "n_grid_components": int(n_comp),
            "n_free_cells": int(free.sum()),
            "n_nav_outside_grid": int(n_off),
            "cell_m": cell}


def nn_spacing(pts, q=95.0, max_pts=1500):
    """可达点最近邻间距的 q 分位（cm）。用来判断 `link_cm` 对该场景够不够大。"""
    p = np.asarray(pts, dtype=float)[:max_pts, :2]
    if len(p) < 2:
        return 0.0
    best = np.full(len(p), np.inf)
    for s in range(0, len(p), 512):                             # 分块，省内存
        d = np.linalg.norm(p[s:s + 512, None, :] - p[None, :, :], axis=2)
        d[np.arange(len(d)), np.arange(s, min(s + 512, len(p)))] = np.inf
        best[s:s + 512] = d.min(axis=1)
    return float(np.percentile(best, q))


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


def components(pts, link_cm=60.0, max_pts=1500, walls=None):
    """可达点的邻近连通块。**已退役，不要再拿它判场景** —— 只留给自测当反例。

    ★ 2026-08-24。这曾经是闸门 ② 的实现，判出真场景 M1「主连通块只占 24%，
    门/碰撞有问题」。**那是假 FAIL**：同一份几何在 0.05 m 栅格上算是 **98.4%**，
    后端测地抽查中心点 → 随机 400 点 **400 个可达**。

    退役的理由不是"没认墙"，而是**仪器分辨率不够**。两件事都实测过：

    ① 认墙修不好它。M1 上加了穿墙判定后仍是 0.24（102 块）；
       去掉穿墙判定也是 0.24（66 块）—— 穿墙边只占 0.46%，根本不是主因。
       真正的原因是 1500 个 Recast 随机点铺在 357 m² 上太稀：
       最近邻 p95 = 48 cm、max = 93 cm、57 个孤立点。

    ② 调 `link_cm` 也修不好它。合成的 sealed fixture（8 cm 墙、无门洞、
       真值 0.5）上穷举 10–100 cm，**没有任何取值算得对**：
       ≤25 cm 欠合并到 ~0.01，≥35 cm 直接穿过 8 cm 墙到 ~1.00。
       安全窗口在 M1 上同样是空的（穿墙点对最近 15 cm < 同侧要跨的 77 cm）。

    ⇒ 闸门 ② 现在走 `grid_connectivity()`（几何栅格）。`min_main=0.70`
       这个阈值**一个字没动** —— 换的是仪器，不是及格线。

    `walls` 给了就顺带剔除穿墙边；给不给都不改变上面的结论。
    """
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

    # ① 先收候选点对：相邻桶 + **显式按 link_cm 卡距离**。
    #    （旧版只靠桶相邻，对角实际能连到 ~2.8×link_cm，`link_cm` 名不副实。）
    cand = []
    for (cx, cy), idxs in cell.items():
        for dx in (0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy < 0:
                    continue
                for j in cell.get((cx + dx, cy + dy), []):
                    for i in idxs:
                        # ⚠ 这里**必须**是 i != j，不能写成 i < j。跨桶只走半邻域
                        # （dx,dy 被限制成一半方向），若再按索引大小过滤，
                        # 就会把 i>j 的那一半跨桶边整个丢掉 —— 实测真场景 M1
                        # 因此从 1 块碎成 184 块，是个纯粹的假 FAIL。
                        # 同桶会产生 (i,j) 和 (j,i) 两份，union 幂等，无害。
                        if i != j:
                            cand.append((i, j))
    if not cand:
        return sorted(collections.Counter(find(i) for i in range(len(p))).values(),
                      reverse=True)
    ij = np.asarray(cand, dtype=int)
    A, B = p[ij[:, 0]], p[ij[:, 1]]
    keep = np.linalg.norm(A - B, axis=1) <= float(link_cm)
    ij, A, B = ij[keep], A[keep], B[keep]

    # ② 再把穿墙的候选剔掉，剩下的才合并。
    if len(ij):
        ij = ij[~_seg_blocked(A, B, walls)]
    for i, j in ij:
        union(int(i), int(j))
    return sorted(collections.Counter(find(i) for i in range(len(p))).values(), reverse=True)


def inspect(out_dir, tag):
    geom = _load_geom(out_dir, tag)
    nav = _load_nav(out_dir, tag)
    z = nav[:, 2] if nav.shape[0] else np.zeros(0)

    frac_ground, z_ground = ground_layer(z)
    gc = grid_connectivity(out_dir, tag, nav) if nav.shape[0] else None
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
            # ★ 连通性走几何栅格，不走点云邻近图（见 grid_connectivity 的注释）。
            #   口径必须随数一起出账，否则下游没法判断这个数可不可信。
            "main_component_frac": (gc.get("nav_in_main_frac", 0.0)
                                    if isinstance(gc, dict) and "error" not in gc else 0.0),
            "connectivity_basis": ("geometry-grid" if isinstance(gc, dict)
                                   and "error" not in gc else "unavailable"),
            "connectivity_detail": gc,
            "xy_coverage": round(cover, 4),
            "n_categories": len(cats),
            "nn_spacing_p95_cm": round(nn_spacing(nav), 1) if nav.shape[0] else 0.0,
            "top_categories": [c for c, _ in cats.most_common(8)]}


def usable(pf, min_nav=300, min_ground=0.80, min_main=0.70,
           min_cover=0.35, min_categories=6):
    bad = []
    if pf["n_nav"] < min_nav:
        bad.append("可达点只有 %d < %d" % (pf["n_nav"], min_nav))
    if pf["frac_on_ground"] < min_ground:
        bad.append("**只有 %.0f%% 的可达点在贴地层（要 %.0f%%）—— 这就是 W26-005d "
                   "那个「在家具台面上走路」" % (100 * pf["frac_on_ground"], 100 * min_ground))
    # ★ 连通性这条，先查口径可不可信，再看数 —— 顺序反了就会拿一个
    #   已证明不可靠的数去判场景（2026-08-24 M1 假 FAIL 的教训）。
    if pf.get("connectivity_basis") != "geometry-grid":
        det = pf.get("connectivity_detail")
        why = det.get("error") if isinstance(det, dict) else "缺 geom/wall_boxes CSV"
        bad.append("连通性无从核验（%s）—— 稀疏点云口径已证伪（M1 实测判 24%%，"
                   "几何栅格 98%%），不拿它放行" % why)
    elif pf["main_component_frac"] < min_main:
        det = pf.get("connectivity_detail") or {}
        bad.append("只有 %.0f%% 的可达点落在主连通块里（栅格主块占面积 %.0f%%）"
                   "—— 门/碰撞有问题"
                   % (100 * pf["main_component_frac"],
                      100 * det.get("grid_area_main_frac", 0.0)))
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
def _write(d, tag, nav, geom, walls=()):
    with open(os.path.join(d, "nav_points_%s_dense.csv" % tag), "w", encoding="utf-8") as fh:
        fh.write("x,y,z\n")
        for p in nav:
            fh.write("%f,%f,%f\n" % tuple(p))
    with open(os.path.join(d, "geom_%s.csv" % tag), "w", encoding="utf-8") as fh:
        fh.write("class,cx,cy,cz,dx,dy,dz,name\n")
        for g in geom:
            fh.write("%s,%f,%f,%f,%f,%f,%f,%s\n" % g)
    # 墙盒是连通性判据的输入；不写就是 proximity-only，会被 usable() 挡下。
    with open(os.path.join(d, "wall_boxes_%s.csv" % tag), "w", encoding="utf-8") as fh:
        fh.write("cx,cy,dx,dy,zmin,zmax\n")
        for w in walls:
            fh.write("%f,%f,%f,%f,0.000000,280.000000\n" % tuple(w))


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

    # 外圈墙：地板是 1200×800，点只落在 ±580/±380 以内，所以任何两点的连线
    # 都碰不到外圈 —— 它只是让这些 fixture 有墙盒可读（否则算 proximity-only）。
    PERIM = [(-600.0, 0.0, 8.0, 800.0), (600.0, 0.0, 8.0, 800.0),
             (0.0, -400.0, 1200.0, 8.0), (0.0, 400.0, 1200.0, 8.0)]

    # ① 健康：点铺满地板、贴地、一整块
    good = np.column_stack([rng.uniform(-580, 580, 900), rng.uniform(-380, 380, 900),
                            rng.normal(5, 2, 900)])
    _write(d, "good", good, floor + furn, walls=PERIM)

    # ② ★ 005d：点全在家具高度、只占一小片
    bad = np.column_stack([rng.uniform(0, 320, 400), rng.uniform(0, 165, 400),
                           rng.uniform(67, 307, 400)])
    _write(d, "onfurn", bad, floor + furn, walls=PERIM)

    # ③ 真·碎成两块：两簇点之间**隔一堵到底的墙**（无门洞）。
    #   ⚠ 2026-08-24 改：原 fixture 只是把两簇点拉开 600cm、中间不放墙 ——
    #   那块地板其实是**连通**的，只是 Recast 中段没采到点。旧的点云口径靠
    #   "点之间够不着"判它碎，判对了结论、用错了理由；换成几何栅格后它
    #   正确地判成 1.0。要测"门/碰撞有问题"，fixture 就得真的把路堵死。
    #   （"采样有洞"那个失效模式改由 nav_coverage_of_main_frac 出诊断数，
    #     暂不设闸门，见 grid_connectivity 的注释。）
    a = np.column_stack([rng.uniform(-580, -300, 400), rng.uniform(-380, 380, 400),
                         rng.normal(5, 2, 400)])
    b = np.column_stack([rng.uniform(300, 580, 400), rng.uniform(-380, 380, 400),
                         rng.normal(5, 2, 400)])
    _write(d, "split", np.vstack([a, b]), floor + furn,
           walls=PERIM + [(0.0, 0.0, 8.0, 800.0)])

    # ④ 语义太少
    _write(d, "poor", good, floor + furn[:2], walls=PERIM)

    # ⑤⑥ ★ 薄墙一对（2026-08-24 加）。同一份点云、同一堵 8cm 墙，
    #      唯一差别是**有没有门洞** —— 用来卡住新判据的两个方向：
    #        thinwall（有门洞）必须放行  ← 旧判据在真场景 M1 上判成 24% 的那种假 FAIL
    #        sealed  （无门洞）必须挡住  ← 旧判据会直接穿墙合并，空过
    dense = np.column_stack([rng.uniform(-590, 590, 1400), rng.uniform(-390, 390, 1400),
                             rng.normal(5, 2, 1400)])
    dense = dense[np.abs(dense[:, 0]) > 10.0]          # 墙占的那条缝里没有可达点
    _write(d, "thinwall", dense, floor + furn,                            # 中间留 200cm 门洞
           walls=PERIM + [(0.0, -250.0, 8.0, 300.0), (0.0, 250.0, 8.0, 300.0)])
    _write(d, "sealed", dense, floor + furn,                              # 一堵到底，无门洞
           walls=PERIM + [(0.0, 0.0, 8.0, 800.0)])

    # ⑦ 有点云有几何、但**没有墙盒** ⇒ 连通性无从核验，必须挡下而不是照旧放行
    _write(d, "nowalls", good, floor + furn, walls=())

    pf = {t: inspect(d, t) for t in ("good", "onfurn", "split", "poor",
                                     "thinwall", "sealed")}
    res = {t: usable(v) for t, v in pf.items()}

    # 不认墙的口径（walls=None）在 sealed 上扫一遍 link —— 用来证明这条修的不是摆设。
    # 命题不是"旧值恰好是多少"，而是**没有任何 link 同时可用**：
    #   小了欠合并（把一个连通空间判碎），大了直接穿过 8cm 墙（把两个空间判连）。
    # 这正是真场景 M1 上量到的形状（穿墙点对最近 15cm < 同侧要跨的 77cm）。
    _nav_sealed = _load_nav(d, "sealed")

    def _blind_main(link):
        c = components(_nav_sealed, link_cm=link, walls=None)
        return c[0] / sum(c) if c else 0.0

    _LINKS = (10.0, 15.0, 20.0, 25.0, 35.0, 45.0, 60.0, 80.0, 100.0)
    _blind = {L: _blind_main(L) for L in _LINKS}
    _blind_best = min(abs(v - 0.5) for v in _blind.values())     # 离真值最近还差多少

    checks = [
        ("健康场景放行", res["good"][0], pf["good"]["frac_on_ground"]),
        ("★★ 点全在家具高度 ⇒ 挡住（W26-005d 那个病）",
         (not res["onfurn"][0]) and any("台面上走路" in w for w in res["onfurn"][1]),
         pf["onfurn"]["frac_on_ground"]),
        ("★ 覆盖率也一并抓到", pf["onfurn"]["xy_coverage"] < 0.35,
         pf["onfurn"]["xy_coverage"]),
        ("★ navmesh 碎成两块 ⇒ 挡住",
         (not res["split"][0]) and any("主连通块" in w for w in res["split"][1]),
         pf["split"]["main_component_frac"]),
        ("语义类别太少 ⇒ 挡住", not res["poor"][0], pf["poor"]["n_categories"]),
        ("类别走统一规范化（Chair_3 → chair）",
         "chair" in pf["good"]["top_categories"], pf["good"]["top_categories"][:3]),
        ("缺文件不炸，判成不可用", not usable(inspect(d, "nope"))[0], "ok"),
        ("汇总给出剔除原因",
         "reject_reasons" in summarize([dict(pf["onfurn"], ok=False,
                                             why=res["onfurn"][1])]), "ok"),
        ("地板包围盒从 floor 行算", floor_bbox(_load_geom(d, "good")) is not None, "ok"),

        # ---- 连通性判据认墙（2026-08-24）----
        ("★ 薄墙有门洞 ⇒ 放行（旧判据在真场景 M1 上判成 24% 的那种假 FAIL）",
         res["thinwall"][0], pf["thinwall"]["main_component_frac"]),
        ("★★ 薄墙无门洞 ⇒ 挡住（8cm 墙，旧判据直接穿过去合并）",
         (not res["sealed"][0]) and any("主连通块" in w for w in res["sealed"][1]),
         pf["sealed"]["main_component_frac"]),
        # 同一份 sealed（8cm 墙、无门洞、真值 = 两块各 0.5）：
        #   不认墙时 link 小 ⇒ 欠合并判碎，link 大 ⇒ 穿墙判连，**没有可用值**；
        #   认墙后一次给对。这就是"修测量而不是调阈值"的全部理由。
        ("★★ 不认墙时**没有任何 link 取值**能算对（穷举 10–100cm）",
         _blind_best > 0.05,
         "最接近真值 0.50 的也差 %.2f ｜ " % _blind_best +
         " ".join("%d:%.2f" % (L, _blind[L]) for L in _LINKS)),
        ("★★ 认墙后一次落到真值 0.5",
         abs(pf["sealed"]["main_component_frac"] - 0.5) < 0.02,
         "%.4f" % pf["sealed"]["main_component_frac"]),
        ("缺 wall_boxes ⇒ 判 proximity-only 并挡下，不静默放行",
         (not usable(inspect(d, "nowalls"))[0]), "ok"),
        ("口径与采样密度随数一起出账",
         all(k in pf["good"] for k in ("connectivity_basis", "nn_spacing_p95_cm",
                                       "connectivity_detail")), "ok"),
        ("★ 连通性口径就是几何栅格，不是点云",
         pf["good"]["connectivity_basis"] == "geometry-grid",
         pf["good"]["connectivity_basis"]),
        ("★★ 建栅格的参数与 InfinigenBackend 默认值一致（闸门和后端同一张图）",
         _grid_params_match_backend(), "ok"),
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
    ap.add_argument("--corpus", default="",
                    help="场景库：只放 scene_<TAG>.json（thor_efficiency 读的就是它）")
    ap.add_argument("--geom-corpus", default="",
                    help="存证库：放 geom/nav CSV，下游不读。留空则用 <corpus>_geom")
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
        # ★★ 2026-08-25 · 产线隔离（严格模式）。**两个语料库，别合成一个。**
        #
        #   `--corpus`      只放场景描述 JSON —— 这是 `thor_efficiency` 要读的
        #   `--geom-corpus` 放 geom / nav_points CSV —— 存证用，下游不读
        #
        # 为什么要拆：`thor_efficiency.corpus_entries` 对语料库里每个文件做
        # `json.load`，原样的 geom CSV 会让它直接崩；而且它在 `--tag` 为空时
        # **不过滤**，一个语料库混了 RoboTHOR 存根和 Infinigen 场景时，
        # `--backend` 只有一个，必然拿 A 的场景名喂 B 的后端。
        #
        # 这两件事都能在 `thor_efficiency`（**共享层**）里加保护解决 ——
        # 2026-08-24 就是那么干的，也确实管用。但那会改到 Holodeck 线共用的文件。
        # PI 2026-08-25 定的隔离口径是 **A + B 全冻**，UE 线只许动 C 类。
        # ⇒ 改成**物理隔离**：UE 有自己的语料库、里面只有描述 JSON，
        #   于是上面两个问题在构造上就不存在，共享层一行不用改。
        #   （`line_guard.py` 负责把这条纪律变成机器判定。）
        from .corpus import add, verify
        descs, geoms = [], []
        for r in rows:
            if not r["ok"]:
                continue
            for n in ("geom_%s.csv" % r["tag"], "nav_points_%s_dense.csv" % r["tag"],
                      "nav_points_%s.csv" % r["tag"]):
                p = os.path.join(a.out_dir, n)
                if os.path.isfile(p):
                    geoms.append(p)
            desc = os.path.join(a.out_dir, "scene_%s.json" % r["tag"])
            with open(desc, "w", encoding="utf-8") as fh:
                json.dump({"scene": r["tag"], "source": "infinigen",
                           "health": {k: r.get(k) for k in
                                      ("n_nav", "frac_on_ground", "xy_coverage",
                                       "main_component_frac", "n_categories",
                                       "connectivity_basis")}},
                          fh, ensure_ascii=False, indent=1)
            descs.append(desc)
        res = add(a.corpus, descs, tag=a.tag_prefix)
        v = verify(a.corpus)
        print("场景库 %s ｜ 入库 %d ｜ 已有跳过 %d ｜ 库内共 %d ｜ verify %s"
              % (a.corpus, len(res["added"]), len(res["duplicates"]),
                 res["n_total"], "PASS" if v["ok"] else "**FAIL**"))
        gc = a.geom_corpus or (a.corpus.rstrip("/") + "_geom")
        if geoms:
            gres = add(gc, geoms, tag=a.tag_prefix + "_geom")
            gv = verify(gc)
            print("存证库 %s ｜ 入库 %d ｜ 已有跳过 %d ｜ 库内共 %d ｜ verify %s"
                  % (gc, len(gres["added"]), len(gres["duplicates"]),
                     gres["n_total"], "PASS" if gv["ok"] else "**FAIL**"))
        # 隔离自检：场景库里**必须**全是 JSON，否则下游读它就会崩
        bad = [f for f in os.listdir(os.path.join(a.corpus, "houses"))
               if not f.endswith(".json")] if os.path.isdir(
                   os.path.join(a.corpus, "houses")) else []
        if bad:
            raise SystemExit(
                "场景库 %s 里混进了非 JSON 文件：%s\n"
                "thor_efficiency 会在这些文件上崩。CSV 应当进存证库 (--geom-corpus)。"
                % (a.corpus, bad[:5]))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({"summary": s, "rows": rows}, fh, ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)
    return 0 if s["n_usable"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
