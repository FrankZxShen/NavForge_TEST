#!/usr/bin/env python3
"""Infinigen **静态基座**上的 `intervene_api` 契约实现（不需要 UE / SPEAR）。

# 为什么是"静态基座"而不是直接连 UE

`GOALS.md §5.1 D10-a` 定的就是这个形态：

> Infinigen 照样是内环的一等公民，只是它的角色从"每轮造新房子"变成
> **"一次性造出底座场景池，之后在其上做配对干预"**。

⇒ Infinigen 跑一次 → USD → `code/pipeline/extract_*` → `geom/wall_boxes/furniture_obst`
   三个 CSV → `infinigen_export.export_infinigen` → `ex` 栅格 → **本模块**。
   之后所有干预都在这个确定性产物上做，**同一栋房子开/关旋钮**，
   这正是 EXP-042 证明的"干净干预"（干预式 0.54 < 观察式 0.71 的教训：
   从零生成是最脏的干预）。

# 与 SPEAR 后端的分工（**不是二选一**）

| | 本模块 `--backend infinigen` | `--backend spear` |
|---|---|---|
| 依赖 | 只要 numpy + scipy，**mac 可跑** | UE5.5 + SPEAR + 已 build 的关卡 |
| 几何真值 | 栅格 A*（本模块自带 Dijkstra） | Recast navmesh（`code/sim/ue_bridge.py`） |
| **像素** | **没有** —— `render()` 直接报错，见下 | 有（BP_CameraSensor RGB/depth/objid） |
| 用途 | 效率指标、配对干预、闸门、课程编译 | 需要 ego 图的一切（π 推理、CG-DATA 渲染） |

**`render()` 故意不返回合成图。** 上层两次栽在"字段合法但语义为空"上
（决策帧丢了、`image_goal.png` 丢了，都是下游拿到了形状对但内容空的东西还继续跑）。
静态栅格没有像素这件事必须**响亮地失败**，不许悄悄给一张噪声图糊过去。

# 诚实边界（**必须读**）

1. **`remove()` 对 Infinigen 原生物体只改语义，不开路。**
   `ex` 里的 `objects` 来自 `geom` 的 furniture prim，而挡路的是
   `furniture_obst_<TAG>.csv` 的 bbox —— 两者在导出时就已经分开，
   栅格里没有"这块 free 是被哪个物体挡的"这层对应关系。
   ⇒ 想改几何，用 `spawn(..., blocking=True)`；`remove` 原生物体只是把它从语义表拿掉。
2. **墙/家具是 bbox 矩形，不是真多边形**（`infinigen_export` 的诚实边界，原样继承）。
3. **可达点做了 agent 半径腐蚀**，默认 0.18 m。腐蚀后为空则回退不腐蚀并在
   `stats()["eroded"]` 里记 False —— 不静默。

用法：

    # 契约验收（需要 geom_<TAG>.csv 等三件套在 --dir 下）
    python -m tools.stage_a.intervene_api --backend infinigen --scene M1 --conformance

    # 自测（合成两房一门，秒级，不需要任何 CSV）
    python -m tools.stage_a.intervene_infinigen --selftest

退出码 0 = 正常；2 = selftest 失败。
"""

from __future__ import annotations

import heapq
import math
import os

import numpy as np

from .intervene_api import InterveneBackend

_SQRT2 = math.sqrt(2.0)


# ---------------------------------------------------------------------------
def _erode_by_radius(free, cell, radius_m):
    """保留"离最近障碍 ≥ radius_m"的格子。返回 (mask, 是否真的腐蚀了)。

    用 EDT 而不是 binary_erosion：EDT 一次算出连续距离，半径改了不用换结构元，
    且边界外一律当障碍（`distance_transform_edt` 对 False 就是 0），符合"墙外不可走"。
    """
    if radius_m <= 0:
        return free.copy(), False
    from scipy import ndimage
    # 外围补一圈 False，保证贴边的格子也被算成靠近障碍
    pad = np.zeros((free.shape[0] + 2, free.shape[1] + 2), dtype=bool)
    pad[1:-1, 1:-1] = free
    d = ndimage.distance_transform_edt(pad)[1:-1, 1:-1] * float(cell)
    out = free & (d >= float(radius_m))
    if not out.any():
        return free.copy(), False          # ★ 腐蚀干净了就回退，并如实记账
    return out, True


def _main_component(free):
    """最大连通块掩码 + 占比 + 块数（口径与 `infinigen_export.main_component` 一致）。"""
    from scipy import ndimage
    lab, n = ndimage.label(free)
    if n == 0:
        return np.zeros_like(free), 0.0, 0
    sizes = np.bincount(lab.ravel())[1:]
    k = int(np.argmax(sizes)) + 1
    return (lab == k), float(sizes.max()) / float(sizes.sum()), int(n)


def _dijkstra(free, src):
    """八连通 octile 距离场（**格数**，不是米）。`src=(i,j)` 必须在 free 上。

    为什么自带一个而不复用 `pathfinder_api.GridPathfinder`：
    `GOALS §5.2` 把栅格世界 (`world_dsl`/`navgrid`/`GridPathfinder`) 判了退役。
    退役的是**那个玩具实验基座**，不是"任何栅格表示"——
    但为免歧义，本模块不 import 它，自己带 40 行 Dijkstra，独立可测。
    """
    nx, nz = free.shape
    INF = float("inf")
    dist = np.full(free.shape, INF, dtype=np.float64)
    si, sj = src
    dist[si, sj] = 0.0
    pq = [(0.0, si, sj)]
    nbr = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
           (1, 1, _SQRT2), (1, -1, _SQRT2), (-1, 1, _SQRT2), (-1, -1, _SQRT2))
    while pq:
        d, i, j = heapq.heappop(pq)
        if d > dist[i, j]:
            continue
        for di, dj, w in nbr:
            a, b = i + di, j + dj
            if a < 0 or a >= nx or b < 0 or b >= nz or not free[a, b]:
                continue
            # 对角不许贴角穿墙：两个正交邻格至少一个可走
            if di and dj and not (free[i + di, j] or free[i, j + dj]):
                continue
            nd = d + w
            if nd < dist[a, b]:
                dist[a, b] = nd
                heapq.heappush(pq, (nd, a, b))
    return dist


# ---------------------------------------------------------------------------
class InfinigenBackend(InterveneBackend):
    """`ex` 栅格上的干预后端。`scene_id` = Infinigen 的 TAG（如 `M1` / `Multi`）。"""

    kind = "infinigen"
    can_render = False
    # Infinigen 的资产目录里没有"toilet"这个工厂名的保证，但本后端的 spawn
    # 是登记式的（不依赖资产目录），任何类别都能 spawn ⇒ 保持契约默认值不弱化。
    conformance_spawn_category = "toilet"

    def __init__(self, dir=None, cell=0.05, nav_cell=0.25, agent_radius=0.10,
                 door_carve_pad_m=0.4, floor_dilate_m=0.0, ex=None):
        self.dir = dir or os.environ.get("NAVFORGE_INFINIGEN_DIR", "")
        self.cell = float(cell)
        self.nav_cell = float(nav_cell)
        self.agent_radius = float(agent_radius)
        self.door_carve_pad_m = float(door_carve_pad_m)
        self.floor_dilate_m = float(floor_dilate_m)
        self._ex = ex
        self._scene = None
        self._objs = {}          # spawn 出来的（我们自己的）
        self._native = {}        # ex 带来的 Infinigen 原生物体
        self._next = 0
        self._gen = 0            # rebuild_nav 代号，用来废掉距离场缓存
        self._dist_cache = {}
        self._free_base = None   # 未被干预的可走掩码（已腐蚀、已取主块）
        self._free_eff = None    # 叠加了 blocking 干预之后的
        self._eroded = None
        self._main_frac = None
        self._n_components = None

    # --- 坐标：栅格 ↔ 世界（契约是 habitat 约定 [x, y_up, z]，索引 1 是高度）---
    def _to_world(self, i, j):
        ox, oz = self._ex["origin"]
        return [float(ox + (i + 0.5) * self.cell), 0.0,
                float(oz + (j + 0.5) * self.cell)]

    def _to_grid(self, p):
        ox, oz = self._ex["origin"]
        return (int(math.floor((float(p[0]) - ox) / self.cell)),
                int(math.floor((float(p[2]) - oz) / self.cell)))

    def _snap(self, p):
        """把任意点吸到**最近的可走格**，返回 `(i, j, 吸附代价_米)` 或 None。

        ★ 吸附代价必须计入测地距离，否则**干预会被吸附悄悄抹掉**：
        契约验收把 blocker 放在起点近旁（半径 1.5 m），起点因此落进被堵的圆里；
        若只吸不计价，`geodesic` 会从圆外重新起算，得出"干预没影响"的假象。
        物体中心天然落在家具里（不可走），所以不能简单返回 inf —— 计价才是既
        不炸、又不撒谎的做法。
        """
        free = self._free_eff
        i, j = self._to_grid(p)
        nx, nz = free.shape
        if 0 <= i < nx and 0 <= j < nz and free[i, j]:
            return (i, j, 0.0)
        idx = np.argwhere(free)
        if idx.shape[0] == 0:
            return None
        d2 = (idx[:, 0] - i) ** 2 + (idx[:, 1] - j) ** 2
        k = int(np.argmin(d2))
        return (int(idx[k, 0]), int(idx[k, 1]),
                float(math.sqrt(float(d2[k]))) * self.cell)

    # --- 契约十方法 ---
    def load(self, scene_id):
        self._scene = str(scene_id)
        if self._ex is None:
            self._ex = self._load_ex(self._scene)
        if self._ex is None:
            return False
        free = np.asarray(self._ex["free"], dtype=bool)
        free, self._eroded = _erode_by_radius(free, self.cell, self.agent_radius)
        main, frac, ncomp = _main_component(free)
        self._main_frac, self._n_components = frac, ncomp
        self._free_base = main
        self._objs, self._next = {}, 0
        self._native = {
            str(o["id"]): {"category": str(o["category"]),
                           "center": [float(o["center_xz"][0]), 0.0,
                                      float(o["center_xz"][1])],
                           "native": True}
            for o in self._ex.get("objects", [])}
        self.rebuild_nav()
        return bool(self._free_eff.any())

    def _load_ex(self, tag):
        from .infinigen_export import export_infinigen, read_geom, read_boxes
        if not self.dir:
            raise RuntimeError(
                "没有指定 Infinigen 产物目录。用 InfinigenBackend(dir=...) 或设\n"
                "  export NAVFORGE_INFINIGEN_DIR=<装 geom_<TAG>.csv 的目录>")
        geom = os.path.join(self.dir, "geom_%s.csv" % tag)
        if not os.path.exists(geom):
            raise RuntimeError(
                "找不到 %s。\n"
                "⚠ 这是 Phase 1 抽取脚本的产物，**不在 mac 上**：\n"
                "    code/pipeline/extract_scene_geometry.py  → geom_<TAG>.csv\n"
                "  仓库里现有的 wall_boxes_/furniture_obst_ 只是三件套的两件，\n"
                "  缺 geom 就没有地板和语义物体，栅格建不出来。" % geom)
        return export_infinigen(
            read_geom(geom),
            read_boxes(os.path.join(self.dir, "wall_boxes_%s.csv" % tag)),
            read_boxes(os.path.join(self.dir, "furniture_obst_%s.csv" % tag)),
            cell=self.cell, floor_dilate_m=self.floor_dilate_m,
            door_carve_pad_m=self.door_carve_pad_m)

    def reachable(self):
        """主连通块上、按 `nav_cell` 抽稀的可走点，(N,3) 米。

        抽稀是必须的：cell=0.05 时一栋房子有十几万格，
        下游 `thor_efficiency.InterveneGraphPathfinder` 会给每个点建图。
        0.25 m 与 THOR `GetReachablePositions` 同量级，可比。
        """
        free = self._free_eff
        step = max(1, int(round(self.nav_cell / self.cell)))
        sub = np.zeros_like(free)
        sub[::step, ::step] = True
        idx = np.argwhere(free & sub)
        if idx.shape[0] == 0:                      # 抽稀抽空了就退回全格
            idx = np.argwhere(free)
        return np.array([self._to_world(i, j) for i, j in idx], dtype=np.float64)

    def geodesic(self, a, b):
        """真测地距离（米）。不可达返回 inf。"""
        sa, sb = self._snap(a), self._snap(b)
        if sa is None or sb is None:
            return float("inf")
        extra = sa[2] + sb[2]
        sa, sb = (sa[0], sa[1]), (sb[0], sb[1])
        key = (self._gen, sa)
        d = self._dist_cache.get(key)
        if d is None:
            d = _dijkstra(self._free_eff, sa)
            if len(self._dist_cache) > 8:          # 只缓存最近几个源点
                self._dist_cache.clear()
            self._dist_cache[key] = d
        v = float(d[sb[0], sb[1]])
        return v * self.cell + extra if math.isfinite(v) else float("inf")

    def list_objects(self):
        out = [{"id": k, "category": v["category"], "position": list(v["center"])}
               for k, v in sorted(self._native.items())]
        out += [{"id": k, "category": v["category"], "position": list(v["position"])}
                for k, v in sorted(self._objs.items())]
        return out

    def spawn(self, category, position, blocking=True, radius=0.35, **kw):
        oid = "%s_%d" % (category, self._next)
        self._next += 1
        self._objs[oid] = {"category": str(category), "position": list(position),
                           "blocking": bool(blocking), "radius": float(radius)}
        return oid

    def move(self, object_id, position):
        if object_id in self._objs:
            self._objs[object_id]["position"] = list(position)
            return True
        if object_id in self._native:
            # 原生物体只有语义位置可以动（栅格里没有它的占位）
            self._native[object_id]["center"] = list(position)
            return True
        return False

    def remove(self, object_id):
        if self._objs.pop(object_id, None) is not None:
            return True
        # ★ 见模块头「诚实边界 1」：原生物体只从语义表移除，不开路
        return self._native.pop(object_id, None) is not None

    def rebuild_nav(self):
        """把 blocking 干预盖回可走掩码，并作废距离场缓存。"""
        free = self._free_base.copy()
        for o in self._objs.values():
            if not o["blocking"]:
                continue
            self._stamp_disc(free, o["position"], o["radius"])
        self._free_eff = free
        self._gen += 1
        self._dist_cache.clear()
        return True

    def _stamp_disc(self, free, pos, radius):
        ox, oz = self._ex["origin"]
        r = float(radius)
        i0 = int(math.floor((float(pos[0]) - r - ox) / self.cell))
        i1 = int(math.ceil((float(pos[0]) + r - ox) / self.cell))
        j0 = int(math.floor((float(pos[2]) - r - oz) / self.cell))
        j1 = int(math.ceil((float(pos[2]) + r - oz) / self.cell))
        nx, nz = free.shape
        i0, j0 = max(i0, 0), max(j0, 0)
        i1, j1 = min(i1, nx), min(j1, nz)
        if i1 <= i0 or j1 <= j0:
            return
        ii = np.arange(i0, i1)[:, None]
        jj = np.arange(j0, j1)[None, :]
        cx = ox + (ii + 0.5) * self.cell
        cz = oz + (jj + 0.5) * self.cell
        hit = (cx - float(pos[0])) ** 2 + (cz - float(pos[2])) ** 2 <= r * r
        free[i0:i1, j0:j1] &= ~hit

    def render(self, pos, yaw):
        raise RuntimeError(
            "infinigen 后端是**静态栅格，没有像素**。\n"
            "需要 ego RGB/depth ⇒ 用 `--backend spear`（UE5.5 + SPEAR，\n"
            "基元见 code/sim/ue_bridge.py，W29 契约验收 8/8）。\n"
            "★ 这里故意不返回合成图 —— 上层两次栽在'字段合法但语义为空'上。")

    def semantic_objects(self):
        out = {k: {"category": v["category"], "center": list(v["center"]),
                   "native": True}
               for k, v in self._native.items()}
        out.update({k: {"category": v["category"], "center": list(v["position"]),
                        "native": False}
                    for k, v in self._objs.items()})
        return out

    # --- 记账：闸门要读的实算数，不许手写 ---
    def stats(self):
        free = self._free_eff
        return {"scene": self._scene, "cell": self.cell, "nav_cell": self.nav_cell,
                "agent_radius": self.agent_radius, "eroded": bool(self._eroded),
                "n_free_cells": int(free.sum()),
                "free_area_m2": float(free.sum()) * self.cell ** 2,
                "main_component_frac": self._main_frac,
                "n_components_before_main": self._n_components,
                "n_native_objects": len(self._native),
                "n_reachable_points": int(self.reachable().shape[0]),
                "n_rooms": len(self._ex.get("rooms", [])),
                "source": self._ex.get("source")}


# ---------------------------------------------------------------------------
# --selftest：不碰任何 CSV，用 infinigen_export 自己的合成两房一门做基座
# ---------------------------------------------------------------------------
def _synthetic_ex(door_open=True):
    """两个 4×4 m 房间，中间一道墙，门洞可开可关。几何与
    `infinigen_export.selftest` 同源，但在这里显式构造以便控制开/关。"""
    from .infinigen_export import export_infinigen
    C = 100.0                                     # m → cm
    geom = [
        {"class": "floor", "cx": 0, "cy": 0, "cz": 0,
         "dx": 4 * C, "dy": 4 * C, "dz": 1.0, "name": "bedroom_0"},
        {"class": "floor", "cx": 4.0 * C, "cy": 0, "cz": 0,
         "dx": 4 * C, "dy": 4 * C, "dz": 1.0, "name": "kitchen_0"},
        {"class": "furniture", "cx": -1.0 * C, "cy": 1.0 * C, "cz": 0,
         "dx": 60.0, "dy": 60.0, "dz": 60.0, "name": "BedFactory(0)"},
        {"class": "furniture", "cx": 5.0 * C, "cy": -1.0 * C, "cz": 0,
         "dx": 60.0, "dy": 60.0, "dz": 60.0, "name": "TableDiningFactory_7319263_"},
        {"class": "furniture", "cx": 5.4 * C, "cy": 1.2 * C, "cz": 0,
         "dx": 40.0, "dy": 40.0, "dz": 90.0, "name": "SinkFactory(2)"},
    ]
    if door_open:
        geom.append({"class": "door", "cx": 2.0 * C, "cy": 0, "cz": 0,
                     "dx": 20.0, "dy": 90.0, "dz": 200.0, "name": "door_0"})
    walls = np.array([[2.0 * C, 0.0, 20.0, 4.4 * C]], dtype=float)   # 隔墙
    furn = np.zeros((0, 4), dtype=float)
    return export_infinigen(geom, walls, furn, cell=0.05,
                            door_carve_pad_m=0.4 if door_open else 0.0)


def selftest():
    from .intervene_api import conformance
    ok = True

    def check(name, cond, got=""):
        nonlocal ok
        ok = ok and bool(cond)
        print("[%s] %-46s %s" % ("PASS" if cond else "FAIL", name,
                                 ("got=%s" % (got,)) if got != "" else ""))

    # ① 契约十一条
    env = InfinigenBackend(ex=_synthetic_ex(door_open=True))
    r = conformance(env, "synthetic_two_room", verbose=False)
    for k, v in r.items():
        check("契约 · %s" % k, v)

    # ② 测地距离是**真绕行**，不是直线
    env2 = InfinigenBackend(ex=_synthetic_ex(door_open=True))
    env2.load("s")
    pts = env2.reachable()
    a = min(pts, key=lambda p: (p[0], p[2]))
    b = max(pts, key=lambda p: (p[0], p[2]))
    g = env2.geodesic(a, b)
    straight = math.hypot(a[0] - b[0], a[2] - b[2])
    check("测地 ≥ 直线（有墙必须绕）", g >= straight - 1e-9, "%.2f vs %.2f" % (g, straight))
    check("测地有限（门开着 ⇒ 连通）", math.isfinite(g), "%.2f m" % g)

    # ③ 门关死 ⇒ 主连通块只剩一个房间 ⇒ 两房之间不可达
    env3 = InfinigenBackend(ex=_synthetic_ex(door_open=False))
    env3.load("s")
    st3 = env3.stats()
    check("门关死 ⇒ 主块面积明显变小", st3["free_area_m2"] < 0.75 * env2.stats()["free_area_m2"],
          "%.1f vs %.1f m²" % (st3["free_area_m2"], env2.stats()["free_area_m2"]))

    # ④ blocking 干预确实改测地，remove 之后**完全复原**（配对干预的命门）
    env2.rebuild_nav()
    d0 = env2.geodesic(a, b)
    mid = [(a[0] + b[0]) / 2.0, 0.0, (a[2] + b[2]) / 2.0]
    oid = env2.spawn("wall_block", mid, blocking=True, radius=1.2)
    env2.rebuild_nav()
    d1 = env2.geodesic(a, b)
    check("★ 干预改变测地", (not math.isfinite(d1)) or d1 > d0 + 1e-6,
          "%.2f → %s" % (d0, "inf" if not math.isfinite(d1) else "%.2f" % d1))
    env2.remove(oid)
    env2.rebuild_nav()
    d2 = env2.geodesic(a, b)
    check("★ 撤销后逐位复原（安慰剂的前提）", abs(d2 - d0) < 1e-9, "%.9f vs %.9f" % (d2, d0))

    # ⑤ 语义物体来自 Infinigen 工厂名且已归一化
    cats = sorted({v["category"] for v in env2.semantic_objects().values() if v["native"]})
    check("原生语义类别已归一化", "bed" in cats and any("table" in c for c in cats), cats)

    # ⑥ render 必须**响亮地失败**，不许返回合成图
    try:
        env2.render([0, 0, 0], 0.0)
        check("render 拒绝返回合成图", False, "居然返回了")
    except RuntimeError:
        check("render 拒绝返回合成图", True, "RuntimeError")

    # ⑦ 缺 geom 时报人话而不是 KeyError/FileNotFoundError
    try:
        InfinigenBackend(dir="/nonexistent").load("NOPE")
        check("缺 geom 报人话", False, "居然没报错")
    except RuntimeError as e:
        check("缺 geom 报人话", "geom" in str(e), "RuntimeError 含 geom")

    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dir", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--cell", type=float, default=0.05)
    ap.add_argument("--nav-cell", type=float, default=0.25)
    ap.add_argument("--agent-radius", type=float, default=0.10)
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.tag:
        ap.error("需要 --tag（或用 --selftest）")
    env = InfinigenBackend(dir=a.dir or None, cell=a.cell, nav_cell=a.nav_cell,
                           agent_radius=a.agent_radius)
    if not env.load(a.tag):
        print("load 失败")
        return 2
    import json
    print(json.dumps(env.stats(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
