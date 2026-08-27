#!/usr/bin/env python3
# stage_a/navgrid.py — 从「可导航点云」重建区域邻接图 G（sim-agnostic 拓扑层）
#
# 为什么要重写（见 logs/STAGE_A_AUDIT.md）：
#   旧 stage_a_navmesh_qc.py 把 navmesh 的「island」当成 dead-end 口袋。这是错的：
#   Recast 的 island = **互不连通**的分量，机器人根本走不进去；而 dead-end 口袋是
#   **连通且度=1** 的房间。本模块回到 Phase 1 的正确定义：在**同一连通分量内**做
#   房间分割 → 邻接图 → 度=1 = dead-end。
#
# 算法（只依赖 numpy/scipy/networkx，不依赖 habitat，可离线自测）：
#   1. 可导航点云 (x,z) 栅格化 → free 占据栅格
#   2. EDT(free) → 每格的「净空半径」clearance(m)
#   3. core = clearance >= R_CORE：把门/窄廊腐蚀掉，只剩房间核心 → connected components = 房间种子
#   4. 逐圈膨胀（**只在 free 内**，不穿墙）把每个 free 格判给最近的房间种子 → 区域分割 labels
#   5. 相邻区域的 frontier 上取 min(clearance)*2 = **门洞净宽**（旧代码此处算的是
#      distance_transform(~boundary)，恒为 0/默认 1.0，见 AUDIT §2）
#   6. G: 节点=区域(area/深点/质心)，边=(门洞净宽)
#
# 坐标约定：habitat 为 Y-up，地面平面取 (x, z)，单位 m。

import numpy as np
import networkx as nx
from scipy import ndimage

# ---- 默认判据参数（**全部可扫，见 calibrate.robustness_band**）----
CELL = 0.08          # m/格。HM3D 整栋 ~40m → ~500 格，够用且快
R_CORE = 0.55        # m，房间核心的最小净空半径。必须 > 门净宽的一半，否则门口切不断
                     # （实测：0.8m 门在 0.45 下切不干净、0.55 下干净；见 STAGE_A_AUDIT §5）
MIN_REGION_M2 = 1.0  # m²，小于此的区域并入邻居（滤掉采样噪声）
CLOSE_ITERS = 1      # 形态学闭运算圈数（补采样空洞），1 圈 = CELL，不足以穿墙
MAX_EXPAND_ITERS = 4000


def rasterize_topdown(pf, cell=CELL, floor_height=None, largest_component=True,
                      close_iters=CLOSE_ITERS):
    """用 Recast 自带的 `get_topdown_view` 精确栅格化**某一层**。

    ⚠ 这是 2026-07-28 起的默认路线。旧的「逐格 is_navigable + 稀疏高度场」在 HM3D 上
    会大面积漏检（00861 只捞到 2%、00803 只捞到 6% 的可导航面积），因为 HM3D 地面不平
    且**多层户型是常态**——高度估计一超容差就整片返回 False。详见
    `pathfinder_api.PathfinderAdapter.topdown_view` 的注释。

    返回 (free_mask[x,z], lo_xz, height_map)。
    """
    if floor_height is None:
        lv = pf.floor_levels(cell=max(cell, 0.10))
        if not lv:
            raise RuntimeError("no floor level detected")
        floor_height = lv[0]["height"]

    free, lo, cell_x, cell_z = pf.topdown_view(cell, floor_height)
    # NavGrid 是各向同性单 cell；topdown 的 x/z 步长可能差 <0.3%（bounds 取整所致），
    # 取均值，误差远低于其它来源。
    eff_cell = float((cell_x + cell_z) / 2.0)

    if close_iters > 0:
        free = ndimage.binary_closing(free, iterations=close_iters)
    if largest_component and free.any():
        lbl, n = ndimage.label(free)
        if n > 1:
            sizes = ndimage.sum(np.ones_like(lbl), lbl, index=range(1, n + 1))
            free = (lbl == (int(np.argmax(sizes)) + 1))
    hmap = np.full(free.shape, float(floor_height))
    return free, np.asarray(lo, dtype=float), hmap, eff_cell


def rasterize_pathfinder(pf, cell=CELL, pad=0.6, n_probe=1500, floor_band=0.75,
                         largest_component=True):
    """**确定性**栅格化：对每个格心调 pf.is_navigable，得到稠密 free 栅格。

    为什么不用「随机采点再栅格化」（旧做法/上一版）：
      随机点云在 5–8cm 栅格上永远是稀疏的（几千点 vs 上万格），EDT 因此恒为 0，
      核心腐蚀取不到任何房间核心 → 整栋房子退化成 1 个区域。稠密扫描没有这个问题，
      而且完全可复现（无采样噪声）。

    返回 (free_mask, lo_xz, height_map)。
    """
    probes = []
    for _ in range(n_probe):
        p = pf.random_point()
        if pf.is_navigable(p):
            probes.append(np.asarray(p, dtype=float))
    if len(probes) < 30:
        raise RuntimeError("pathfinder gave too few navigable probes (%d)" % len(probes))
    probes = np.asarray(probes)

    floor_h = float(np.median(probes[:, 1]))
    probes = probes[np.abs(probes[:, 1] - floor_h) < floor_band]
    lo = probes[:, [0, 2]].min(axis=0) - pad
    hi = probes[:, [0, 2]].max(axis=0) + pad
    nx = int(np.ceil((hi[0] - lo[0]) / cell)) + 1
    ny = int(np.ceil((hi[1] - lo[1]) / cell)) + 1

    # 高度场：由探针点最近邻填充（应对 HM3D 楼层的轻微起伏）
    hmap = np.full((nx, ny), np.nan)
    pix = np.clip(((probes[:, 0] - lo[0]) / cell).astype(int), 0, nx - 1)
    piy = np.clip(((probes[:, 2] - lo[1]) / cell).astype(int), 0, ny - 1)
    hmap[pix, piy] = probes[:, 1]
    known = np.isfinite(hmap)
    _, idx = ndimage.distance_transform_edt(~known, return_indices=True)
    hmap = hmap[idx[0], idx[1]]

    free = np.zeros((nx, ny), dtype=bool)
    for i in range(nx):
        x = lo[0] + (i + 0.5) * cell
        row = free[i]
        hrow = hmap[i]
        for j in range(ny):
            z = lo[1] + (j + 0.5) * cell
            row[j] = pf.is_navigable((x, hrow[j], z))

    if largest_component and free.any():
        lbl, n = ndimage.label(free)
        if n > 1:
            sizes = ndimage.sum(np.ones_like(lbl), lbl, index=range(1, n + 1))
            free = (lbl == (int(np.argmax(sizes)) + 1))
    return free, lo, hmap


class NavGrid(object):
    """可导航栅格 → EDT / 区域分割 / 邻接图。"""

    @classmethod
    def from_mask(cls, free, lo, cell, height_map=None):
        obj = cls.__new__(cls)
        obj.cell = float(cell)
        obj.lo = np.asarray(lo, dtype=float)
        obj.nx, obj.ny = free.shape
        obj.raw = np.asarray(free, dtype=bool)
        obj.free = obj.raw
        obj.height = (np.asarray(height_map, dtype=float).copy()
                      if height_map is not None else np.zeros(free.shape))
        obj._fill_heights()
        obj.clearance = ndimage.distance_transform_edt(obj.free) * obj.cell
        obj.labels = None
        obj.regions = {}
        return obj

    @classmethod
    def from_pathfinder(cls, pf, cell=CELL, pad=0.6, n_probe=1500, floor_height=None):
        """优先走 topdown 精确路线（habitat）；合成 stub 无此能力时回落到逐格扫描。"""
        if hasattr(pf, "topdown_view"):
            free, lo, hmap, eff_cell = rasterize_topdown(pf, cell=cell,
                                                         floor_height=floor_height)
            return cls.from_mask(free, lo, eff_cell, hmap)
        free, lo, hmap = rasterize_pathfinder(pf, cell=cell, pad=pad, n_probe=n_probe)
        return cls.from_mask(free, lo, cell, hmap)

    def __init__(self, pts_xz, heights=None, cell=CELL, pad=0.6, close_iters=CLOSE_ITERS):
        pts_xz = np.asarray(pts_xz, dtype=float)
        if pts_xz.ndim != 2 or pts_xz.shape[1] != 2:
            raise ValueError("pts_xz must be (N,2)")
        if len(pts_xz) == 0:
            raise ValueError("empty point cloud")

        self.cell = float(cell)
        self.lo = pts_xz.min(axis=0) - pad
        hi = pts_xz.max(axis=0) + pad
        self.nx = int(np.ceil((hi[0] - self.lo[0]) / self.cell)) + 1
        self.ny = int(np.ceil((hi[1] - self.lo[1]) / self.cell)) + 1

        ix, iy = self.world_to_cell(pts_xz)
        raw = np.zeros((self.nx, self.ny), dtype=bool)
        raw[ix, iy] = True
        self.raw = raw
        self.free = ndimage.binary_closing(raw, iterations=close_iters) if close_iters > 0 else raw

        # 每格高度（用于把 2D 结论映射回 3D 采样点）
        self.height = np.full((self.nx, self.ny), np.nan, dtype=float)
        if heights is not None:
            h = np.asarray(heights, dtype=float)
            self.height[ix, iy] = h
        self._fill_heights()

        # clearance(m) = EDT * cell，即每格到最近不可导航格的距离
        self.clearance = ndimage.distance_transform_edt(self.free) * self.cell

        self.labels = None
        self.regions = {}

    # ---------- 坐标 ----------
    def world_to_cell(self, pts_xz):
        p = np.atleast_2d(np.asarray(pts_xz, dtype=float))
        ix = np.clip(((p[:, 0] - self.lo[0]) / self.cell).astype(int), 0, self.nx - 1)
        iy = np.clip(((p[:, 1] - self.lo[1]) / self.cell).astype(int), 0, self.ny - 1)
        return ix, iy

    def cell_to_world(self, ix, iy):
        return np.array([self.lo[0] + (ix + 0.5) * self.cell,
                         self.lo[1] + (iy + 0.5) * self.cell], dtype=float)

    def height_at(self, ix, iy):
        h = self.height[ix, iy]
        return float(h) if np.isfinite(h) else float(np.nanmedian(self.height))

    def _fill_heights(self):
        """把稀疏的高度值扩散到所有 free 格（最近邻），供 2D→3D 还原用。"""
        known = np.isfinite(self.height)
        if not known.any():
            self.height[:] = 0.0
            return
        _, idx = ndimage.distance_transform_edt(~known, return_indices=True)
        self.height = self.height[idx[0], idx[1]]

    @property
    def free_area_m2(self):
        return float(self.free.sum()) * self.cell * self.cell

    # ---------- 区域分割 ----------
    def segment(self, r_core=R_CORE, min_region_m2=MIN_REGION_M2):
        """核心腐蚀 + free 内逐圈膨胀 → 区域 labels（0 = 非 free）。"""
        core = self.free & (self.clearance >= r_core)
        lbl, n = ndimage.label(core)
        if n == 0:
            # 整个连通块都比 r_core 窄：退化为单区域
            lbl = self.free.astype(np.int32)
            n = 1

        labels = lbl.astype(np.int32)
        # 逐圈膨胀：每圈 = 测地距离 +1 格，只在 free 内扩散，永不穿墙
        it = 0
        pending = self.free & (labels == 0)
        while pending.any() and it < MAX_EXPAND_ITERS:
            grown = ndimage.grey_dilation(labels, size=3)
            labels = np.where(pending, grown, labels)
            newpending = self.free & (labels == 0)
            if newpending.sum() == pending.sum():
                # 该批 free 格与任何 core 不连通（孤立碎片）→ 丢弃
                labels[newpending] = 0
                break
            pending = newpending
            it += 1
        labels[~self.free] = 0

        labels = self._merge_small(labels, min_region_m2)
        self.labels = labels
        self.regions = self._region_meta(labels)
        return labels

    def _merge_small(self, labels, min_region_m2):
        """面积不足的区域并入 frontier 最宽的邻居；无邻居则丢弃。"""
        cell_area = self.cell * self.cell
        min_cells = max(1, int(min_region_m2 / cell_area))
        for _ in range(20):  # 迭代直到稳定（合并后可能仍偏小）
            ids, counts = np.unique(labels[labels > 0], return_counts=True)
            small = [int(i) for i, c in zip(ids, counts) if c < min_cells]
            if not small:
                break
            changed = False
            for s in small:
                mask = labels == s
                nbrs = self._neighbour_counts(labels, mask)
                nbrs.pop(s, None)
                nbrs.pop(0, None)
                if nbrs:
                    tgt = max(nbrs.items(), key=lambda kv: kv[1])[0]
                    labels[mask] = tgt
                else:
                    labels[mask] = 0
                changed = True
            if not changed:
                break
        return labels

    @staticmethod
    def _neighbour_counts(labels, mask):
        """mask 四邻域上其它 label 的接触格数。"""
        out = {}
        for shift, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
            nb = np.roll(labels, shift, axis=axis)
            vals, cnts = np.unique(nb[mask], return_counts=True)
            for v, c in zip(vals, cnts):
                out[int(v)] = out.get(int(v), 0) + int(c)
        return out

    def _region_meta(self, labels):
        meta = {}
        cell_area = self.cell * self.cell
        for rid in np.unique(labels[labels > 0]):
            rid = int(rid)
            mask = labels == rid
            n_cells = int(mask.sum())
            # 深点 = 该区域内 clearance 最大处（房间中心，远离墙）
            cl = np.where(mask, self.clearance, -1.0)
            dix, diy = np.unravel_index(int(np.argmax(cl)), cl.shape)
            xs, ys = np.nonzero(mask)
            cxz = self.cell_to_world(xs.mean(), ys.mean())
            deep_xz = self.cell_to_world(dix, diy)
            meta[rid] = {
                "id": rid,
                "n_cells": n_cells,
                "area_m2": n_cells * cell_area,
                "centroid_xz": [float(cxz[0]), float(cxz[1])],
                "deep_xz": [float(deep_xz[0]), float(deep_xz[1])],
                "deep_cell": [int(dix), int(diy)],
                "deep_clearance_m": float(self.clearance[dix, diy]),
                "deep_y": self.height_at(dix, diy),
            }
        return meta

    # ---------- 邻接图 ----------
    def build_graph(self):
        """节点=区域，边=(门洞净宽 gate_width_m, 门洞中心 gate_xz)。"""
        if self.labels is None:
            self.segment()
        labels = self.labels
        G = nx.Graph()
        for rid, m in self.regions.items():
            G.add_node(rid, **m)

        # 四邻域找 frontier：pair -> 参与格的 clearance
        pair_cells = {}
        for shift, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
            nb = np.roll(labels, shift, axis=axis)
            m = (labels > 0) & (nb > 0) & (labels != nb)
            if not m.any():
                continue
            a = labels[m]
            b = nb[m]
            cl = self.clearance[m]
            idx = np.nonzero(m)
            for k in range(len(a)):
                key = (int(min(a[k], b[k])), int(max(a[k], b[k])))
                rec = pair_cells.setdefault(key, {"cl": [], "ix": [], "iy": []})
                rec["cl"].append(float(cl[k]))
                rec["ix"].append(int(idx[0][k]))
                rec["iy"].append(int(idx[1][k]))

        for (u, v), rec in pair_cells.items():
            if u not in self.regions or v not in self.regions:
                continue
            cl = np.asarray(rec["cl"])
            # 门洞净宽：frontier 是横切通道的一条割线，割线上净空半径**最大**处即通道中心，
            # 净宽 = 该半径 × 2。（取 min 是错的——那是割线端点贴门框处，恒等于 1 格）
            j = int(np.argmax(cl))
            gate_w = float(cl[j] * 2.0)
            gxz = self.cell_to_world(rec["ix"][j], rec["iy"][j])
            G.add_edge(u, v,
                       gate_width_m=gate_w,
                       gate_xz=[float(gxz[0]), float(gxz[1])],
                       gate_y=self.height_at(rec["ix"][j], rec["iy"][j]),
                       frontier_cells=int(len(cl)))
        return G

    # ---------- 3D 还原 ----------
    def to3d(self, xz, y=None):
        ix, iy = self.world_to_cell([xz])
        yy = self.height_at(int(ix[0]), int(iy[0])) if y is None else y
        return np.array([xz[0], yy, xz[1]], dtype=np.float32)


def largest_component_mask(G):
    """图上最大连通分量的节点集合（HM3D 一层内偶有孤立碎片）。"""
    if G.number_of_nodes() == 0:
        return set()
    return max(nx.connected_components(G), key=len)


def build_navgraph(pts_xyz, cell=CELL, r_core=R_CORE, min_region_m2=MIN_REGION_M2):
    """便捷入口：(N,3) habitat 点 → (NavGrid, G)。"""
    pts_xyz = np.asarray(pts_xyz, dtype=float)
    grid = NavGrid(pts_xyz[:, [0, 2]], heights=pts_xyz[:, 1], cell=cell)
    grid.segment(r_core=r_core, min_region_m2=min_region_m2)
    return grid, grid.build_graph()
