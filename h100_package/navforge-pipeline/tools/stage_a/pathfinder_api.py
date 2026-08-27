#!/usr/bin/env python3
# stage_a/pathfinder_api.py — 统一的 pathfinder 适配层
#
# 目的：
#   1. 让上层（判据 / 参考执行体 / 标定）**不直接依赖 habitat_sim**，从而可以在
#      mac 上用合成栅格世界做完整自测（--selftest），再原样上 Ubuntu 跑 HM3D。
#   2. 只暴露 habitat-sim 里**版本稳定**的 5 个能力：
#        is_navigable / snap_point / try_step / geodesic(find_path) / random_point
#      不用 island_radius / num_islands / get_island —— 这些在 0.2.x 各版本签名不一致，
#      且旧 Stage A 脚本正是误用 island 语义才把结论做废（见 AUDIT §1）。
#
# ⚠ 反循环论证纪律：try_step 是「局部滑动」，**参考执行体只许用 try_step**；
#   find_path（全局测地 oracle）**只允许在构造样本/事后度量时使用，禁止喂给执行体**。

import numpy as np


class PathfinderAdapter(object):
    """habitat_sim.nav.PathFinder 的薄适配。"""

    kind = "habitat"

    def __init__(self, pathfinder):
        self._pf = pathfinder

    # --- 执行体可用（观测受限） ---
    def is_navigable(self, p):
        return bool(self._pf.is_navigable(np.asarray(p, dtype=np.float32)))

    def try_step(self, start, end):
        """沿 start→end 走一步，遇障贴墙滑动，返回落点。无全局地图。"""
        return np.asarray(self._pf.try_step(np.asarray(start, dtype=np.float32),
                                            np.asarray(end, dtype=np.float32)), dtype=np.float32)

    # --- 仅标定/取样可用（全知） ---
    def snap_point(self, p):
        return np.asarray(self._pf.snap_point(np.asarray(p, dtype=np.float32)), dtype=np.float32)

    def geodesic(self, a, b, want_path=True):
        import habitat_sim
        sp = habitat_sim.ShortestPath()
        sp.requested_start = np.asarray(a, dtype=np.float32)
        sp.requested_end = np.asarray(b, dtype=np.float32)
        if not self._pf.find_path(sp):
            return float("inf"), []
        return float(sp.geodesic_distance), [np.asarray(p, dtype=float) for p in sp.points]

    def random_point(self):
        return np.asarray(self._pf.get_random_navigable_point(), dtype=np.float32)

    @property
    def navigable_area(self):
        try:
            return float(self._pf.navigable_area)
        except Exception:
            return float("nan")

    # --- 仅建图可用（全知，但只用于**结构分析**，绝不喂执行体）---
    def bounds(self):
        mn, mx = self._pf.get_bounds()
        return np.asarray(mn, dtype=float), np.asarray(mx, dtype=float)

    def topdown_view(self, cell, height):
        """Recast 自带的**精确**俯视可导航栅格（C++ 实现，比逐格 is_navigable 快 ~20×）。

        为什么必须用它（2026-07-28 实测）：逐格 `is_navigable((x, y_est, z))` 依赖一个
        由稀疏采样点最近邻填充的高度场 y_est；HM3D 扫描的地面不平、且**多为多层户型**，
        y_est 误差一超过 habitat 的垂直容差就整片返回 False —— 实测 00861 只捞到
        3.1 m²（真实可导航 125.9 m²，2%）、00803 只捞到 6%。topdown 没有这个问题。

        返回 (free[x, z], lo_xz, cell_x, cell_z)。
        """
        mn, mx = self.bounds()
        td = np.asarray(self._pf.get_topdown_view(float(cell), float(height)))
        nz, nx = td.shape                      # habitat: [z, x]
        cell_x = (mx[0] - mn[0]) / max(nx, 1)
        cell_z = (mx[2] - mn[2]) / max(nz, 1)
        return td.T.astype(bool), np.array([mn[0], mn[2]], dtype=float), cell_x, cell_z

    def floor_levels(self, cell=0.10, n_probe=4000, bin_m=0.25, min_area_m2=12.0,
                     merge_within_m=1.0):
        """检测楼层：按可导航点的 y 直方图找峰 → 每个候选高度用 topdown 量面积。

        HM3D 的 val 场景**普遍是多层的**（实测 4 个场景里 3 个 ≥2 层）。
        Stage A 的结构分析是 2D 的，所以必须**逐层**做，否则整栋楼被压成一张图。
        """
        pts = np.asarray([self.random_point() for _ in range(int(n_probe))], dtype=float)
        ys = pts[:, 1]
        if len(ys) == 0:
            return []
        hist, edges = np.histogram(ys, bins=np.arange(ys.min() - bin_m, ys.max() + 2 * bin_m, bin_m))
        cands = []
        for k in np.argsort(hist)[::-1]:
            if hist[k] <= 0:
                continue
            h = float(edges[k]) + bin_m / 2.0
            if any(abs(h - c["height"]) < merge_within_m for c in cands):
                continue
            try:
                free, lo, cx, cz = self.topdown_view(cell, h)
            except Exception:
                continue
            area = float(free.sum()) * cx * cz
            if area >= min_area_m2:
                cands.append({"height": h, "area_m2": area, "n_probes": int(hist[k])})
        cands.sort(key=lambda c: -c["area_m2"])
        return cands

    def sample_points(self, n, seed=0, reachable_from=None, max_tries_mult=4):
        """采样可导航点；reachable_from 给定时只保留与之**同连通分量**的点。

        用 find_path 判同分量（而非 island API），跨 habitat 版本稳定。
        """
        rng = np.random.RandomState(seed)
        del rng  # habitat 自带 RNG，此处仅保留签名一致
        out = []
        tries = 0
        while len(out) < n and tries < n * max_tries_mult:
            tries += 1
            p = self.random_point()
            if not self.is_navigable(p):
                continue
            if reachable_from is not None:
                d, _ = self.geodesic(reachable_from, p)
                if not np.isfinite(d):
                    continue
            out.append(p)
        return np.asarray(out, dtype=float)

    def pick_main_component_seed(self, n_probe=200):
        """取「多数点可达」的种子点，代表最大连通分量。"""
        cands = [self.random_point() for _ in range(min(n_probe, 60))]
        cands = [c for c in cands if self.is_navigable(c)]
        if not cands:
            raise RuntimeError("no navigable point")
        probes = [self.random_point() for _ in range(min(n_probe, 40))]
        best, best_score = cands[0], -1
        for c in cands[:12]:
            score = sum(1 for q in probes if np.isfinite(self.geodesic(c, q)[0]))
            if score > best_score:
                best, best_score = c, score
        return np.asarray(best, dtype=np.float32)


# ---------------------------------------------------------------------------
# 合成栅格世界：同一接口，纯 numpy，用于 mac 离线自测
# ---------------------------------------------------------------------------
class GridPathfinder(object):
    """2D 占据栅格上的 pathfinder stub，接口与 PathfinderAdapter 一致。

    仅供 --selftest：验证「建图 → 判据 → 参考执行体 → A+B 统计」整条链的数学正确性，
    不替代 HM3D 上的真实实验。
    """

    kind = "grid-stub"

    def __init__(self, occ_free, cell=0.05, origin=(0.0, 0.0), y=0.0, seed=0):
        self.free = np.asarray(occ_free, dtype=bool)
        self.cell = float(cell)
        self.origin = np.asarray(origin, dtype=float)
        self.y = float(y)
        self.rng = np.random.RandomState(seed)
        self._nav_idx = np.argwhere(self.free)
        if len(self._nav_idx) == 0:
            raise ValueError("no free cells")
        self._csr = None          # 惰性构建的稀疏栅格图
        self._node_id = None
        self._dij_cache = {}      # src_cell -> (dist, predecessors)
        self._flat_cells = None

    # --- 坐标 ---
    def _cell(self, p):
        x = int(round((float(p[0]) - self.origin[0]) / self.cell))
        z = int(round((float(p[2]) - self.origin[1]) / self.cell))
        return x, z

    def _world(self, ix, iz):
        return np.array([self.origin[0] + ix * self.cell, self.y,
                         self.origin[1] + iz * self.cell], dtype=np.float32)

    def _ok(self, ix, iz):
        return 0 <= ix < self.free.shape[0] and 0 <= iz < self.free.shape[1] and self.free[ix, iz]

    # --- 执行体可用 ---
    def is_navigable(self, p):
        return self._ok(*self._cell(p))

    def try_step(self, start, end):
        """沿直线细分推进；撞墙时分别尝试仅 x / 仅 z 分量（贴墙滑动）。"""
        s = np.asarray(start, dtype=float)
        e = np.asarray(end, dtype=float)
        d = e - s
        d[1] = 0.0
        dist = float(np.linalg.norm(d))
        if dist < 1e-9:
            return np.asarray(start, dtype=np.float32)
        n = max(1, int(np.ceil(dist / (self.cell * 0.5))))
        cur = s.copy()
        for i in range(n):
            step = d / n
            cand = cur + step
            if self.is_navigable(cand):
                cur = cand
                continue
            slid = False
            for axis in (0, 2):
                c2 = cur.copy()
                c2[axis] += step[axis]
                if self.is_navigable(c2):
                    cur = c2
                    slid = True
                    break
            if not slid:
                break
        cur[1] = self.y
        return np.asarray(cur, dtype=np.float32)

    # --- 仅标定/取样可用 ---
    def snap_point(self, p):
        ix, iz = self._cell(p)
        if self._ok(ix, iz):
            return self._world(ix, iz)
        d2 = ((self._nav_idx - np.array([ix, iz])) ** 2).sum(axis=1)
        j = int(np.argmin(d2))
        return self._world(*self._nav_idx[j])

    def _build_csr(self):
        """一次性把 free 栅格建成 8 邻域稀疏图（scipy 的 C 实现比纯 python 快两个量级）。"""
        from scipy.sparse import coo_matrix
        H, W = self.free.shape
        node_id = np.full((H, W), -1, dtype=np.int64)
        node_id[self.free] = np.arange(int(self.free.sum()))
        rows, cols, vals = [], [], []
        for dx, dz, w in ((1, 0, 1.0), (0, 1, 1.0), (1, 1, 1.4142136), (1, -1, 1.4142136)):
            a = node_id[max(0, -dx):H - max(0, dx), max(0, -dz):W - max(0, dz)]
            b = node_id[max(0, dx):H - max(0, -dx), max(0, dz):W - max(0, -dz)]
            m = (a >= 0) & (b >= 0)
            rows.append(a[m]); cols.append(b[m]); vals.append(np.full(int(m.sum()), w * self.cell))
        r = np.concatenate(rows); c = np.concatenate(cols); v = np.concatenate(vals)
        n = int(self.free.sum())
        g = coo_matrix((np.concatenate([v, v]), (np.concatenate([r, c]), np.concatenate([c, r]))),
                       shape=(n, n)).tocsr()
        self._csr, self._node_id = g, node_id
        self._flat_cells = np.argwhere(self.free)

    def _dijkstra(self, src_cell):
        if self._csr is None:
            self._build_csr()
        if src_cell in self._dij_cache:
            return self._dij_cache[src_cell]
        from scipy.sparse.csgraph import dijkstra
        s = int(self._node_id[src_cell])
        d, pred = dijkstra(self._csr, indices=s, return_predecessors=True)
        if len(self._dij_cache) > 256:
            self._dij_cache.clear()
        self._dij_cache[src_cell] = (d, pred)
        return d, pred

    def geodesic(self, a, b, want_path=True):
        """8 邻域最短路（scipy dijkstra + 按源缓存），返回 (距离, 折线点)。"""
        sa, sb = self._cell(self.snap_point(a)), self._cell(self.snap_point(b))
        if not (self._ok(*sa) and self._ok(*sb)):
            return float("inf"), []
        if sa == sb:
            return 0.0, [self._world(*sa)]
        dist, pred = self._dijkstra(sa)
        t = int(self._node_id[sb])
        if not np.isfinite(dist[t]):
            return float("inf"), []
        if not want_path:
            return float(dist[t]), []
        # 反向回溯节点 → 世界坐标折线
        flat_to_cell = self._flat_cells
        pts, cur = [], t
        guard = 0
        while cur >= 0 and guard < len(flat_to_cell) + 5:
            ix, iz = flat_to_cell[cur]
            pts.append(self._world(int(ix), int(iz)))
            cur = int(pred[cur])
            guard += 1
        pts.reverse()
        return float(dist[t]), pts

    def random_point(self):
        j = self.rng.randint(len(self._nav_idx))
        return self._world(*self._nav_idx[j])

    @property
    def navigable_area(self):
        return float(self.free.sum()) * self.cell * self.cell

    # 与 PathfinderAdapter 同名工具
    sample_points = PathfinderAdapter.sample_points
    pick_main_component_seed = PathfinderAdapter.pick_main_component_seed
