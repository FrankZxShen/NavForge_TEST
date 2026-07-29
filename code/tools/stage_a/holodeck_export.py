#!/usr/bin/env python3
# stage_a/holodeck_export.py — Holodeck / ProcTHOR house JSON → 可通行栅格 + 带标签物体
#
# 这是 W3-a（MIGRATION §4 第 2 条验收）的落地件。
#
# 为什么可以不碰 Unity / AI2-THOR / GPU：
#   `FrontierBody` 对世界的全部要求就两条 —— ①哪些格子能走 ②哪里有什么类别的物体。
#   Holodeck 产出的是 ProcTHOR 式 house JSON，这两条**都直接写在 JSON 里**：
#     rooms[].floorPolygon  → 地板多边形（能走的区域）
#     walls[].polygon       → 墙（挡住）
#     doors[]               → 门洞（在墙上重新开口）
#     objects[].id          → "Bed|4|2" 前缀就是类别，**不需要 objathor 标注包**
#     objects[].position    → 世界坐标
#   → 于是本模块只做几何光栅化，零渲染、零资产依赖。
#
# ⚠ 已知保真度缺口（**别当成已解决**）：
#   house JSON 的 objects 只给 `position`，不给尺寸（尺寸在 asset 元数据里，要装 ai2thor）。
#   所以本导出器把家具当**点标记**，家具**不阻挡通行**。而真实 HM3D 的 navmesh 是被
#   家具腐蚀过的（见 memory: "clearance 被家具主导"）。
#   → 影响：栅格比真实房子"更空旷"。做干预实验做**结构类**旋钮（死胡同/连通性）不受影响；
#     做**家具遮挡类**旋钮之前必须先补上家具占地，否则测的东西是空的。
#
# 用法:
#   python -m tools.stage_a.holodeck_export --house <house.json> --stats
#   python -m tools.stage_a.holodeck_export --selftest --sample-dir <装了若干 house.json 的目录>

from __future__ import print_function

import os
import json
import glob

import numpy as np

DEFAULT_CELL = 0.05          # m/格，与 GridPathfinder 默认一致
WALL_HALF_THICK = 0.06       # m，墙半厚；ProcTHOR 的墙是零厚度平面，必须给它一个厚度
DOOR_MARGIN = 0.02           # m，门洞两侧各留一点，免得被墙格重新封死


# ---------------------------------------------------------------------------
# 几何小工具
# ---------------------------------------------------------------------------
def _xz(p):
    return (float(p["x"]), float(p["z"]))


def _poly_xz(points):
    """floorPolygon → [(x,z), ...]（去掉重复的收尾点）。"""
    pts = [_xz(p) for p in points]
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    return pts


def _wall_segment(wall):
    """walls[].polygon(4 个点，竖直面) → 它在地面上的线段 ((x0,z0),(x1,z1))。"""
    pts = sorted(set(_xz(p) for p in wall["polygon"]))
    if len(pts) < 2:
        return None
    # 竖直墙面在地面的投影就是两个端点（其余点只是 y 不同）
    return pts[0], pts[-1]


def _rasterize_polygon(poly, origin, cell, shape):
    """点在多边形内测试（射线法），返回 bool 栅格。栅格索引 [ix, iz]，与 GridPathfinder 一致。"""
    nx, nz = shape
    out = np.zeros((nx, nz), dtype=bool)
    if len(poly) < 3:
        return out
    px = np.array([p[0] for p in poly], dtype=float)
    pz = np.array([p[1] for p in poly], dtype=float)
    # 只在多边形 bbox 内扫，省时间
    i0 = max(0, int((px.min() - origin[0]) / cell) - 1)
    i1 = min(nx, int((px.max() - origin[0]) / cell) + 2)
    j0 = max(0, int((pz.min() - origin[1]) / cell) - 1)
    j1 = min(nz, int((pz.max() - origin[1]) / cell) + 2)
    if i1 <= i0 or j1 <= j0:
        return out
    xs = origin[0] + np.arange(i0, i1) * cell
    zs = origin[1] + np.arange(j0, j1) * cell
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    inside = np.zeros(X.shape, dtype=bool)
    n = len(poly)
    for k in range(n):
        x1, z1 = poly[k]
        x2, z2 = poly[(k + 1) % n]
        cond = ((z1 > Z) != (z2 > Z))
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (x2 - x1) * (Z - z1) / (z2 - z1 + 1e-12) + x1
        inside ^= cond & (X < xint)
    out[i0:i1, j0:j1] = inside
    return out


def _stamp_segment(grid, a, b, origin, cell, half_thick, value):
    """把一条线段按给定半厚度盖到栅格上（用于墙/门洞）。"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    L = float(np.linalg.norm(b - a))
    steps = max(2, int(L / (cell * 0.5)) + 1)
    r = int(np.ceil(half_thick / cell))
    nx, nz = grid.shape
    for t in np.linspace(0.0, 1.0, steps):
        p = a + (b - a) * t
        ix = int(round((p[0] - origin[0]) / cell))
        iz = int(round((p[1] - origin[1]) / cell))
        i0, i1 = max(0, ix - r), min(nx, ix + r + 1)
        j0, j1 = max(0, iz - r), min(nz, iz + r + 1)
        if i1 > i0 and j1 > j0:
            grid[i0:i1, j0:j1] = value


def _door_span(door, wall_by_id):
    """门 → 它在地面上开口的线段。

    ProcTHOR 的门用 `boundingBox.min.x / max.x` 表示**沿墙的局部坐标**，
    再加 `assetOffset.x`。所以要先拿到墙的线段，再按比例取那一段。
    """
    w = wall_by_id.get(door.get("wall0")) or wall_by_id.get(door.get("wall1"))
    if w is None:
        return None
    seg = _wall_segment(w)
    if seg is None:
        return None
    (x0, z0), (x1, z1) = seg
    a = np.array([x0, z0], dtype=float)
    b = np.array([x1, z1], dtype=float)
    L = float(np.linalg.norm(b - a))
    if L < 1e-6:
        return None
    d = (b - a) / L
    bb = door.get("boundingBox", {})
    off = float(door.get("assetOffset", {}).get("x", 0.0))
    lo = float(bb.get("min", {}).get("x", 0.0)) + off
    hi = float(bb.get("max", {}).get("x", 0.0)) + off
    lo, hi = min(lo, hi), max(lo, hi)
    lo = max(0.0, lo - DOOR_MARGIN)
    hi = min(L, hi + DOOR_MARGIN)
    if hi <= lo:
        return None
    return a + d * lo, a + d * hi


def object_category(obj):
    """`"Bed|4|2"` → `"Bed"`。类别直接在 id 里，**不需要 objathor 标注包**。"""
    oid = str(obj.get("id", ""))
    return oid.split("|")[0] if oid else str(obj.get("assetId", "unknown"))


# ---------------------------------------------------------------------------
# 主导出
# ---------------------------------------------------------------------------
def export_house(house, cell=DEFAULT_CELL, pad=0.5):
    """house JSON(dict) → {"free", "origin", "cell", "objects", "rooms", ...}

    步骤：①房间地板多边形取并集 → 能走 ②所有墙盖上去 → 挡住 ③门洞重新开口。
    只用 ②③ 这个顺序才对：房间多边形彼此相邻，若不盖墙，机器人会**穿墙**从一个房间
    直接走到隔壁，连通性就是假的（门就没意义了）。
    """
    rooms = house.get("rooms", [])
    if not rooms:
        raise ValueError("house 没有 rooms")

    polys = [_poly_xz(r["floorPolygon"]) for r in rooms]
    allpts = [p for poly in polys for p in poly]
    xs = [p[0] for p in allpts]
    zs = [p[1] for p in allpts]
    origin = (min(xs) - pad, min(zs) - pad)
    nx = int((max(xs) + pad - origin[0]) / cell) + 2
    nz = int((max(zs) + pad - origin[1]) / cell) + 2

    # ① 地板
    free = np.zeros((nx, nz), dtype=bool)
    room_of = np.full((nx, nz), -1, dtype=np.int32)
    for k, poly in enumerate(polys):
        m = _rasterize_polygon(poly, origin, cell, (nx, nz))
        free |= m
        room_of[m] = k

    # ② 墙
    walls = house.get("walls", [])
    for w in walls:
        seg = _wall_segment(w)
        if seg:
            _stamp_segment(free, seg[0], seg[1], origin, cell, WALL_HALF_THICK, False)

    # ③ 门洞（必须在墙之后）
    wall_by_id = {w.get("id"): w for w in walls}
    n_doors_ok = 0
    for d in house.get("doors", []):
        span = _door_span(d, wall_by_id)
        if span is None:
            continue
        _stamp_segment(free, span[0], span[1], origin, cell, WALL_HALF_THICK, True)
        n_doors_ok += 1

    objs = []
    for o in house.get("objects", []):
        p = o.get("position") or {}
        objs.append({
            "category": object_category(o),
            "center_xz": (float(p.get("x", 0.0)), float(p.get("z", 0.0))),
            "y": float(p.get("y", 0.0)),
            "id": o.get("id"),
        })

    return {
        "free": free, "origin": origin, "cell": float(cell),
        "objects": objs,
        "rooms": [{"id": r.get("id"), "type": r.get("roomType")} for r in rooms],
        "n_doors": len(house.get("doors", [])), "n_doors_rasterized": n_doors_ok,
        "n_walls": len(walls),
    }


def to_pathfinder(exported, seed=0):
    """导出结果 → `GridPathfinder`（`FrontierBody` 可以直接吃）。"""
    from .pathfinder_api import GridPathfinder
    return GridPathfinder(exported["free"], cell=exported["cell"],
                          origin=exported["origin"], y=0.0, seed=seed)


# ---------------------------------------------------------------------------
# 体检
# ---------------------------------------------------------------------------
def _components(free):
    """连通块标记（4 邻域，与 GridPathfinder 的走法一致）。"""
    from collections import deque
    lab = np.full(free.shape, -1, dtype=np.int32)
    n = 0
    for s in np.argwhere(free):
        s = tuple(s)
        if lab[s] >= 0:
            continue
        q = deque([s])
        lab[s] = n
        while q:
            i, j = q.popleft()
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = i + di, j + dj
                if 0 <= a < free.shape[0] and 0 <= b < free.shape[1] \
                        and free[a, b] and lab[a, b] < 0:
                    lab[a, b] = n
                    q.append((a, b))
        n += 1
    return lab, n


def audit(exported):
    """一栋房子的体检报告。不判过关 —— 判过关是 `selftest` 的事。"""
    free = exported["free"]
    lab, ncomp = _components(free)
    sizes = sorted((int((lab == k).sum()) for k in range(ncomp)), reverse=True)
    cell = exported["cell"]
    area = float(free.sum()) * cell * cell
    big = sizes[0] if sizes else 0
    return {
        "n_rooms": len(exported["rooms"]),
        "n_doors": exported["n_doors"],
        "n_doors_rasterized": exported["n_doors_rasterized"],
        "n_objects": len(exported["objects"]),
        "free_area_m2": area,
        "n_components": ncomp,
        "largest_component_frac": (big / float(free.sum())) if free.sum() else 0.0,
        "categories": sorted(set(o["category"] for o in exported["objects"])),
    }


def selftest(sample_dir, cell=DEFAULT_CELL, limit=None, verbose=True):
    """在若干真实 house JSON 上跑结构检查。

    检查的是**导出器**，不是科学结论。对应 MIGRATION §4 第 2/3 条验收。
    """
    files = sorted(glob.glob(os.path.join(sample_dir, "*.json")))
    if limit:
        files = files[:limit]
    if not files:
        raise SystemExit("没有找到 house json：%s" % sample_dir)

    checks = []
    stats = []
    for f in files:
        with open(f, "r") as fh:
            house = json.load(fh)
        ex = export_house(house, cell=cell)
        a = audit(ex)
        stats.append(a)

        # T1 有可走区域
        checks.append(("[%s] 有可走格" % os.path.basename(f), a["free_area_m2"] > 1.0,
                       "%.1f m2" % a["free_area_m2"]))
        # T2 门全部落到栅格上（落不上=门洞没开，房间会假性隔离）
        checks.append(("[%s] 门全部光栅化" % os.path.basename(f),
                       a["n_doors_rasterized"] == a["n_doors"],
                       "%d/%d" % (a["n_doors_rasterized"], a["n_doors"])))
        # T3 房子基本是连通的（门开对了，所有房间应该连成一片）
        checks.append(("[%s] 最大连通块 >=90%%" % os.path.basename(f),
                       a["largest_component_frac"] >= 0.90,
                       "%.0f%%" % (100 * a["largest_component_frac"])))
        # T4 物体有类别标签（W3-a 的核心：不靠 objathor 也能拿到类别）
        checks.append(("[%s] 物体都有类别" % os.path.basename(f),
                       a["n_objects"] > 0 and all(c and c != "unknown" for c in a["categories"]),
                       "%d 个 / %d 类" % (a["n_objects"], len(a["categories"]))))
        # T5 栅格与 pathfinder 逐格一致（坐标约定对齐，selftest_dsl 里同款检查）
        pf = to_pathfinder(ex)
        bad = 0
        idx = np.argwhere(ex["free"])
        for ix, iz in idx[:: max(1, len(idx) // 400)]:
            w = (ex["origin"][0] + ix * cell, 0.0, ex["origin"][1] + iz * cell)
            if not pf.is_navigable(w):
                bad += 1
        checks.append(("[%s] 栅格与 pathfinder 一致" % os.path.basename(f), bad == 0,
                       "不一致 %d 格" % bad))

    if verbose:
        print("=" * 78)
        print("holodeck_export 自测 —— %d 栋房子, cell=%.3f m" % (len(files), cell))
        print("=" * 78)
        for name, ok, val in checks:
            print("  [%s] %-46s %s" % ("PASS" if ok else "FAIL", name, val))
        nfail = sum(1 for _, ok, _ in checks if not ok)
        print("-" * 78)
        print("%d 项检查，%d 项失败" % (len(checks), nfail))
        # 多样性（对应第 3 条验收：同一套 schema 能出多个不同房子）
        rt = set()
        for a in stats:
            rt.update(a["categories"])
        print("房间数分布: %s" % [a["n_rooms"] for a in stats])
        print("可走面积 m2: %s" % ["%.0f" % a["free_area_m2"] for a in stats])
        print("物体类别合计 %d 种" % len(rt))
    return checks, stats


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Holodeck/ProcTHOR house JSON → 栅格 + 带标签物体")
    ap.add_argument("--house", default=None, help="单栋 house json")
    ap.add_argument("--sample-dir", default=None, help="一堆 house json 的目录")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--cell", type=float, default=DEFAULT_CELL)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    if a.selftest:
        checks, _ = selftest(a.sample_dir or ".", cell=a.cell, limit=a.limit)
        return 0 if all(ok for _, ok, _ in checks) else 1

    if a.house:
        with open(a.house, "r") as fh:
            house = json.load(fh)
        ex = export_house(house, cell=a.cell)
        print(json.dumps(audit(ex), ensure_ascii=False, indent=2))
        return 0

    ap.error("要 --house 或 --selftest")


if __name__ == "__main__":
    raise SystemExit(main())
