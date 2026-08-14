#!/usr/bin/env python3
# stage_a/scene_semantics.py — **无标注**场景语义理解（后续场景没有 semantic.txt 时的主路线）
#
# 背景（PI 2026-07-28c）：后续实验中会有**没有 semantic.txt** 的场景，
# 因此语义理解不能依赖 HM3D 的人工标注。
#
# ---------------------------------------------------------------------------
# 设计：三档语义源，按"要多少外部依赖"从少到多
# ---------------------------------------------------------------------------
#   L0 · 几何自解（本模块，**零依赖、零标注、sim-agnostic**）
#        只用 navmesh 栅格就能算出来的房间画像：
#          家具占位 = **free 空间里的洞**（binary_fill_holes(free) − free）
#            —— 墙在房间外围，家具在房间内部形成孔洞，这条区分是免费的；
#          房间画像 = 面积 / 细长度 / 门数 / 门宽 / 净空分布 / 家具数 / 家具占比
#        → 已足够回答"这个 frontier 通向一个**什么样的空间**"（大厅?走廊?塞满家具的小间?）
#   L1 · 标注（`semantic_scene.py`）：有 semantic.txt 时可用，本模块用它做**验证集**
#   L2 · 渲染 + 开放词表检测（Detic/GroundingDINO/CLIP，SAGE 感知栈那套）
#        需要渲染器 → 属 Stage B/部署基座，本地 mac 暂不可用
#
# 纪律：**L0 先在有标注的场景上被证明有效，再拿去无标注场景用**——
#       与 C3 的 real→calibrate→freeze→apply 同构，方向单向不可逆。

from __future__ import print_function

import numpy as np
from scipy import ndimage

# 家具孔洞的尺寸门限（m²）：小于此当作栅格噪声，大于此当作"中庭/天井"而非家具
MIN_BLOB_M2 = 0.06
MAX_BLOB_M2 = 12.0


def obstacle_blobs(grid, min_m2=MIN_BLOB_M2, max_m2=MAX_BLOB_M2):
    """**家具占位** = 可通行区内部的孔洞。

    `binary_fill_holes(free) − free` 恰好取出被自由空间包围的不可通行块：
    墙位于房间外缘不会被填成孔，家具/柜体/浴缸在房间内部则会。
    完全不需要任何标注或网格文件。
    """
    free = grid.free
    holes = ndimage.binary_fill_holes(free) & (~free)
    if not holes.any():
        return []
    lbl, n = ndimage.label(holes, structure=np.ones((3, 3), dtype=bool))
    cell_area = grid.cell * grid.cell
    out = []
    for k in range(1, n + 1):
        m = lbl == k
        a = float(m.sum()) * cell_area
        if a < min_m2 or a > max_m2:
            continue
        xs, ys = np.nonzero(m)
        ex = (xs.max() - xs.min() + 1) * grid.cell
        ez = (ys.max() - ys.min() + 1) * grid.cell
        cxz = grid.cell_to_world(xs.mean(), ys.mean())
        out.append({
            "area_m2": a,
            "extent_m": [float(ex), float(ez)],
            "diag_m": float(np.hypot(ex, ez)),
            "elongation": float(max(ex, ez) / max(min(ex, ez), 1e-6)),
            "xz": [float(cxz[0]), float(cxz[1])],
            "cells": int(m.sum()),
        })
    return out


def assign_blobs_to_regions(grid, blobs):
    """把家具孔洞归到最近的区域（孔洞本身不属于任何 free 区域，取邻域多数）。"""
    if grid.labels is None or not blobs:
        return {}
    out = {}
    for b in blobs:
        ix, iy = grid.world_to_cell([b["xz"]])
        ix, iy = int(ix[0]), int(iy[0])
        r = 1
        rid = 0
        while r <= 12 and rid == 0:
            x0, x1 = max(0, ix - r), min(grid.nx, ix + r + 1)
            y0, y1 = max(0, iy - r), min(grid.ny, iy + r + 1)
            patch = grid.labels[x0:x1, y0:y1]
            vals, cnts = np.unique(patch[patch > 0], return_counts=True)
            if len(vals):
                rid = int(vals[int(np.argmax(cnts))])
            r += 2
        if rid:
            out.setdefault(rid, []).append(b)
    return out


def region_profile(grid, G, rid, blobs_by_region=None):
    """**无标注的房间画像** —— 只用几何，回答"这是个什么样的空间"。"""
    node = G.nodes[rid]
    mask = grid.labels == rid
    n_cells = int(mask.sum())
    area = float(n_cells) * grid.cell * grid.cell
    xs, ys = np.nonzero(mask)
    if len(xs) > 1:
        ex = (xs.max() - xs.min() + 1) * grid.cell
        ez = (ys.max() - ys.min() + 1) * grid.cell
        elong = float(max(ex, ez) / max(min(ex, ez), 1e-6))
        rect_fill = float(area / max(ex * ez, 1e-6))     # 面积 / 外接矩形 ⇒ 形状规整度
    else:
        ex = ez = elong = rect_fill = 0.0
    cl = grid.clearance[mask]
    gws = [d.get("gate_width_m", np.nan) for _, _, d in G.edges(rid, data=True)]
    bl = (blobs_by_region or {}).get(rid, [])
    blob_area = float(sum(b["area_m2"] for b in bl))
    return {
        "region_id": int(rid),
        "area_m2": area,
        "extent_m": [float(ex), float(ez)],
        "elongation": elong,
        "rect_fill": rect_fill,
        "degree": int(G.degree(rid)),
        "gate_width_min_m": float(np.nanmin(gws)) if gws else float("nan"),
        "gate_width_max_m": float(np.nanmax(gws)) if gws else float("nan"),
        "clearance_mean_m": float(cl.mean()) if n_cells else 0.0,
        "clearance_max_m": float(cl.max()) if n_cells else 0.0,
        # ---- 家具画像（无标注）----
        "n_furniture": len(bl),
        "furniture_area_m2": blob_area,
        "furniture_density_per_m2": float(len(bl) / max(area, 1e-6)),
        "furniture_area_frac": float(blob_area / max(area + blob_area, 1e-6)),
        "furniture_diag_median_m": (float(np.median([b["diag_m"] for b in bl]))
                                    if bl else 0.0),
        "deep_xz": node["deep_xz"],
    }


def scene_profiles(scene):
    """整层的无标注语义画像：{rid: profile}。"""
    grid, G = scene["grid"], scene["G"]
    blobs = obstacle_blobs(grid)
    by_r = assign_blobs_to_regions(grid, blobs)
    return {int(r): region_profile(grid, G, r, by_r) for r in G.nodes}, blobs


# ---------------------------------------------------------------------------
# frontier → 它通向哪个区域（诊断特征的接入点）
# ---------------------------------------------------------------------------
def frontier_region(grid, xz, max_radius_cells=14):
    """frontier 点落在/贴近哪个已分割区域。"""
    if grid.labels is None:
        return 0
    ix, iy = grid.world_to_cell([xz])
    ix, iy = int(ix[0]), int(iy[0])
    r = 0
    while r <= max_radius_cells:
        x0, x1 = max(0, ix - r), min(grid.nx, ix + r + 1)
        y0, y1 = max(0, iy - r), min(grid.ny, iy + r + 1)
        patch = grid.labels[x0:x1, y0:y1]
        vals, cnts = np.unique(patch[patch > 0], return_counts=True)
        if len(vals):
            return int(vals[int(np.argmax(cnts))])
        r += 2
    return 0


# ---------------------------------------------------------------------------
# 验证：L0 的无标注画像 vs L1 的人工标注（只在有标注的场景上做）
# ---------------------------------------------------------------------------
def validate_against_labels(scene, instances, floor_band=1.2):
    """把 L0 的"家具孔洞"与 L1 的标注实例逐区域对照。

    ⚠ 这是 L0 能否**替代**标注的证据；通过后才允许在无标注场景上使用。
    """
    from . import semantic_scene as S
    grid, G = scene["grid"], scene["G"]
    floor_y = scene.get("floor_height")
    profs, blobs = scene_profiles(scene)

    # GT：把标注实例按位置归到我们的区域
    gt = {int(r): 0 for r in G.nodes}
    for o in S.searchable_instances(instances):
        c = np.asarray(o["center"], dtype=float)
        if floor_y is not None and abs(c[1] - floor_y) > floor_band:
            continue
        rid = frontier_region(grid, (c[0], c[2]))
        if rid:
            gt[rid] = gt.get(rid, 0) + 1

    rows = []
    for rid, p in profs.items():
        rows.append({"region_id": rid, "area_m2": p["area_m2"],
                     "l0_n_furniture": p["n_furniture"],
                     "l0_furniture_area_frac": p["furniture_area_frac"],
                     "gt_n_labeled": int(gt.get(rid, 0))})
    return rows, profs, blobs


# ===========================================================================
# L0b · 基于网格高度带的家具检测（孔洞法失败后的替代，见 §验证）
# ===========================================================================
# 为什么孔洞法不够（2026-07-28c 实测）：家具**通常贴墙**，贴墙的沙发不会在自由
# 空间里形成封闭孔洞，只在边界留缺口 —— 55 个区域只测出 17 件，而标注有 294 件。
#
# 高度带法：墙从地面通到天花板，家具不会。于是
#     家具占位 = 地面以上 [FURN_LO, FURN_HI] 有几何、且**不通到天花板**的格
#     墙       = 通到 WALL_HI 以上的格
# 只需要场景网格（.glb），**不需要任何标注**。
FURN_LO, FURN_HI = 0.25, 1.90     # m，家具高度带
WALL_HI = 2.10                    # m，超过此高度视为墙/门框/柜到顶
N_SURFACE_SAMPLES = 400000        # 面采样点数（顶点太稀，平桌面可能只有 4 个顶点）


def mesh_height_map(scene_dir, grid, floor_y, n_samples=N_SURFACE_SAMPLES, cache={}):
    """把场景网格采样成"每格离地最大高度"图（habitat 坐标系）。"""
    import glob
    import os
    import trimesh
    from .semantic_scene import TRIMESH_TO_HABITAT

    key = (scene_dir, n_samples)
    if key not in cache:
        cands = [p for p in glob.glob(os.path.join(scene_dir, "*.glb"))
                 if "semantic" not in os.path.basename(p)]
        if not cands:
            raise RuntimeError("no scene .glb in %s" % scene_dir)
        sc = trimesh.load(cands[0], process=False, force="mesh")
        pts, _ = trimesh.sample.sample_surface(sc, int(n_samples))
        cache[key] = np.asarray(pts, dtype=float) @ TRIMESH_TO_HABITAT.T
    P = cache[key]

    rel = P[:, 1] - float(floor_y)
    m = (rel > 0.05) & (rel < 3.2)
    if not m.any():
        return np.zeros(grid.free.shape)
    Q, R = P[m], rel[m]
    ix, iy = grid.world_to_cell(Q[:, [0, 2]])
    hmax = np.zeros(grid.free.shape)
    np.maximum.at(hmax, (ix, iy), R)
    return hmax


def furniture_mask_from_mesh(scene_dir, grid, floor_y, **kw):
    """→ (家具掩码, 墙掩码, 高度图)。家具 = 高度带内且不通顶。"""
    hmax = mesh_height_map(scene_dir, grid, floor_y, **kw)
    wall = hmax >= WALL_HI
    furn = (hmax >= FURN_LO) & (hmax < FURN_HI) & (~wall)
    return furn, wall, hmax


def furniture_blobs_mesh(scene_dir, grid, floor_y, min_m2=0.06, max_m2=12.0, **kw):
    """网格高度带 → 家具 blob 列表（接口与 obstacle_blobs 一致）。"""
    furn, _, _ = furniture_mask_from_mesh(scene_dir, grid, floor_y, **kw)
    lbl, n = ndimage.label(furn, structure=np.ones((3, 3), dtype=bool))
    cell_area = grid.cell * grid.cell
    out = []
    for k in range(1, n + 1):
        m = lbl == k
        a = float(m.sum()) * cell_area
        if a < min_m2 or a > max_m2:
            continue
        xs, ys = np.nonzero(m)
        ex = (xs.max() - xs.min() + 1) * grid.cell
        ez = (ys.max() - ys.min() + 1) * grid.cell
        cxz = grid.cell_to_world(xs.mean(), ys.mean())
        out.append({"area_m2": a, "extent_m": [float(ex), float(ez)],
                    "diag_m": float(np.hypot(ex, ez)),
                    "elongation": float(max(ex, ez) / max(min(ex, ez), 1e-6)),
                    "xz": [float(cxz[0]), float(cxz[1])], "cells": int(m.sum())})
    return out
