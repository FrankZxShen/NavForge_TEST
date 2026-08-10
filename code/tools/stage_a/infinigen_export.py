#!/usr/bin/env python3
"""Infinigen 场景 → 与 `holodeck_export.export_house` **同一份契约**的 `ex` 字典。

为什么要这个（卡 15 PART 0）：

  ProcTHOR-10K 的 ≥100 m² 池子跑完 G3-v2 就见底（约 990 栋，已烧 433，本轮再用 ~500）。
  Infinigen 场景数无上限，且是真实感几何 —— 但**只有把它变成"可确定性编辑的静态产物"**，
  A/C/B 配对机制才用得上。做法：Infinigen 生成一次 → 栅格化 → 之后的编辑全在栅格上做。

输入是 Phase 1 三个抽取脚本的产物（**schema 早已固定，见 `code/pipeline/`**）：

  geom_<TAG>.csv           class,cx,cy,cz,dx,dy,dz,name     USD 帧，cm
  wall_boxes_<TAG>.csv     cx,cy,dx,dy,zmin,zmax            UE 帧，cm（门洞是**缺口**）
  furniture_obst_<TAG>.csv cx,cy,dx,dy,zmin,zmax            UE 帧，cm（已滤掉地毯/门/窗）

帧约定（`extract_furniture.py:33` 是唯一权威）：**UE_Y = −USD_Y**。
本模块内部统一到 UE 帧的米，再映射成 `ex` 的 (x, z) 平面。

⚠ **诚实边界**：墙/家具是 **bbox 矩形**，不是真多边形 —— 这与 `build_level_infinigen.py`
   在 UE 里实际生成的碰撞体是**同一层抽象**，但比 ProcTHOR 的多边形墙粗。
   这正是验收 ① 存在的理由：栅格连通块数必须与独立路径推出的房间图连通块数一致。

用法（从 `code/` 目录起；`--inspect` 不做任何断言，只报家底）:

    python -m tools.stage_a.infinigen_export --inspect --geom out/geom_P1deadend.csv \\
        --walls out/wall_boxes_P1deadend.csv --furn out/furniture_obst_P1deadend.csv \\
        --solve-state <生成目录>/solve_state.json

    python -m tools.stage_a.infinigen_export --selftest      # 合成数据自测，秒级

退出码 0 = 正常；2 = selftest 失败。
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re

import numpy as np

DEFAULT_CELL = 0.05
DOOR_WORDS = ("door", "doorway", "opening")
# 门洞在几何上被 extract_walls 当作 wallish 处理（门框挡路），但门**本身**的 bbox
# 给了我们"两个房间在这里相通"的位置线索 —— 验收 ① 的独立路径就靠它。


# ---------------------------------------------------------------------------
# 读 CSV
# ---------------------------------------------------------------------------
def read_geom(path):
    """geom_<TAG>.csv → list of dict（USD 帧 cm 原样保留，不做任何转换）。"""
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        head = fh.readline().strip().split(",")
        if head[:8] != ["class", "cx", "cy", "cz", "dx", "dy", "dz", "name"]:
            raise ValueError("geom CSV 表头不是预期的 class,cx,cy,cz,dx,dy,dz,name：%s" % head)
        for line in fh:
            q = line.rstrip("\n").split(",")
            if len(q) < 8:
                continue
            rows.append({"class": q[0],
                         "cx": float(q[1]), "cy": float(q[2]), "cz": float(q[3]),
                         "dx": float(q[4]), "dy": float(q[5]), "dz": float(q[6]),
                         "name": ",".join(q[7:])})
    return rows


def read_boxes(path):
    """wall_boxes / furniture_obst → (N,4) 数组 [cx, cy, dx, dy]，UE 帧 cm。"""
    if not path or not os.path.exists(path):
        return np.zeros((0, 4), dtype=float)
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        head = fh.readline().strip().split(",")
        if head[:4] != ["cx", "cy", "dx", "dy"]:
            raise ValueError("box CSV 表头不是预期的 cx,cy,dx,dy,...：%s" % head)
        for line in fh:
            q = line.rstrip("\n").split(",")
            if len(q) < 4:
                continue
            out.append([float(q[0]), float(q[1]), float(q[2]), float(q[3])])
    return np.asarray(out, dtype=float) if out else np.zeros((0, 4), dtype=float)


def to_ue_m(rows):
    """geom 行（USD cm）→ UE 帧的米：x/100, **−y/100**（extract_furniture.py:33）。"""
    return [{"class": r["class"], "name": r["name"],
             "x": r["cx"] / 100.0, "z": -r["cy"] / 100.0,
             "dx": abs(r["dx"]) / 100.0, "dz": abs(r["dy"]) / 100.0,
             "y_bot": (r["cz"] - r["dz"] / 2.0) / 100.0,
             "y_top": (r["cz"] + r["dz"] / 2.0) / 100.0} for r in rows]


# ---------------------------------------------------------------------------
# 类别归一化（ISSUE-A 的教训：id 切错不会报错，语义 π 会**静默**退化成 FBE）
# ---------------------------------------------------------------------------
def infinigen_category(name):
    """`"BedFactory(3)"` → `"bed"`；`"TVStandFactory"` → `"tv stand"`。

    ⚠ 这一层是 **导出层归一化**，`group_of` 与冻结先验表一个字不动
    （ISSUE-A 的处置口径：允许在导出层/类别层归一化，不许动先验）。
    """
    s = str(name).split("/")[-1].split("|")[0]
    s = re.sub(r"\(.*?\)", " ", s)                        # 去掉 (0) / (room) 后缀
    # 卡 17 修：实测名字长这样 `TableDiningFactory_7319263__spawn_asset_3090433_`。
    # 旧版用 `Factory\b` 匹配不上（后面跟的是下划线，`_` 是词字符、没有词边界），
    # 且 `_spawn_asset_...` 整段留了下来 ⇒ 归一化结果是 "table dining factory spawn asset"。
    s = re.sub(r"_+spawn_asset.*$", " ", s)               # 实例后缀整段剥掉
    s = re.sub(r"Factory", " ", s)                        # Infinigen 资产工厂后缀
    s = re.sub(r"[_\-.]+", " ", s)
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", s)         # camelCase → 空格
    s = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", s)       # TVStand → TV Stand
    s = re.sub(r"\d+", " ", s)
    return " ".join(s.lower().split())


# ---------------------------------------------------------------------------
# 栅格化
# ---------------------------------------------------------------------------
def _stamp_rect(grid, origin, cell, cx, cz, dx, dz, value):
    """把一个轴对齐矩形盖到 grid[ix, iz] 上（半开区间，向外取整保守）。"""
    i0 = int(np.floor((cx - dx / 2.0 - origin[0]) / cell))
    i1 = int(np.ceil((cx + dx / 2.0 - origin[0]) / cell))
    j0 = int(np.floor((cz - dz / 2.0 - origin[1]) / cell))
    j1 = int(np.ceil((cz + dz / 2.0 - origin[1]) / cell))
    i0, j0 = max(i0, 0), max(j0, 0)
    i1, j1 = min(i1, grid.shape[0]), min(j1, grid.shape[1])
    if i1 > i0 and j1 > j0:
        grid[i0:i1, j0:j1] = value


def export_infinigen(geom_rows, wall_boxes, furn_boxes, cell=DEFAULT_CELL,
                     pad=0.5, furniture_blocks=True, floor_dilate_m=0.0,
                     door_carve_pad_m=0.0):
    """三份 CSV → `ex` 字典（键与 `holodeck_export.export_house` 一致）。

    `floor_dilate_m`：若 Infinigen 的 floor prim **彼此不相邻**（房间之间留了墙厚的缝），
    地板并集会在每个门口断开，栅格连通块数必然虚高。此时把每块地板向外扩这么多米即可
    搭上桥。**默认 0 = 不猜**；该不该开由 `--inspect` 报的「相邻房间最小间隙」决定。
    """
    g = to_ue_m(geom_rows)
    floors = [r for r in g if r["class"] == "floor"]
    if not floors:
        raise ValueError("geom 里一个 class=floor 的 prim 都没有 —— 先跑 --inspect 看家底")

    lo_x = min(r["x"] - r["dx"] / 2.0 for r in floors) - pad
    hi_x = max(r["x"] + r["dx"] / 2.0 for r in floors) + pad
    lo_z = min(r["z"] - r["dz"] / 2.0 for r in floors) - pad
    hi_z = max(r["z"] + r["dz"] / 2.0 for r in floors) + pad
    origin = (float(lo_x), float(lo_z))
    nx = int(np.ceil((hi_x - lo_x) / cell)) + 1
    nz = int(np.ceil((hi_z - lo_z) / cell)) + 1

    free = np.zeros((nx, nz), dtype=bool)
    d2 = 2.0 * float(floor_dilate_m)
    for r in floors:                                   # ① 地板 → 可走
        _stamp_rect(free, origin, cell, r["x"], r["z"],
                    r["dx"] + d2, r["dz"] + d2, True)
    n_floor_cells = int(free.sum())
    for b in wall_boxes:                               # ② 墙盒 → 挖掉（门洞是缺口）
        _stamp_rect(free, origin, cell, b[0] / 100.0, b[1] / 100.0,
                    b[2] / 100.0, b[3] / 100.0, False)
    n_after_wall = int(free.sum())
    n_furn = 0
    if furniture_blocks:
        for b in furn_boxes:                           # ③ 家具占地 → 挖掉
            _stamp_rect(free, origin, cell, b[0] / 100.0, b[1] / 100.0,
                        b[2] / 100.0, b[3] / 100.0, False)
            n_furn += 1

    # 卡 17 修：门在 geom 里是 class=furniture、名字含 Door —— `extract_walls.is_wall`
    # 因为"含 factory"把它排除了，`extract_furniture` 又按名字把 door 丢了 ⇒ **门被漏掉**。
    # 而相邻两个房间各有自己的墙壳、门洞只开在其中一侧，两层叠起来就把门口封死了。
    # 实测（卡 15 的两个真场景）：只有地板时 1 块，加 wall_boxes 后 12/15 块。
    # 把门 prim 的 bbox 挖回可走（限制在地板范围内），pad=0.4 m 时最大连通块回到 83%/93%。
    n_door = 0
    if door_carve_pad_m > 0:
        floor_mask = np.zeros_like(free)
        for r in floors:
            _stamp_rect(floor_mask, origin, cell, r["x"], r["z"],
                        r["dx"] + d2, r["dz"] + d2, True)
        for r in g:
            if not any(w in r["name"].lower() for w in DOOR_WORDS):
                continue
            _stamp_rect(free, origin, cell, r["x"], r["z"],
                        r["dx"] + 2 * door_carve_pad_m,
                        r["dz"] + 2 * door_carve_pad_m, True)
            n_door += 1
        free &= floor_mask

    objs = [{"id": r["name"], "category": infinigen_category(r["name"]),
             "center_xz": (r["x"], r["z"])}
            for r in g if r["class"] == "furniture"]

    return {
        "free": free, "origin": origin, "cell": float(cell),
        "objects": objs,
        "rooms": [{"id": r["name"], "type": r["name"].split("_")[0]} for r in floors],
        "n_walls": int(len(wall_boxes)), "n_furniture_boxes": n_furn,
        "n_floor_cells": n_floor_cells, "n_cells_after_walls": n_after_wall,
        "furniture_blocks": bool(furniture_blocks),
        "floor_dilate_m": float(floor_dilate_m),
        "door_carve_pad_m": float(door_carve_pad_m), "n_doors_carved": n_door,
        "source": "infinigen",
    }


def main_component(free):
    """最大连通块的掩码与面积占比 —— HM3D 也不是单连通，`pathfinder_api` 早有
    `pick_main_component_seed`；ProcTHOR 则是靠 `is_fully_connected` 过滤掉 28.3%。
    所以对 Infinigen 该问的是"主块够不够大"，不是"块数是不是 1"。"""
    from scipy import ndimage
    lab, n = ndimage.label(free)
    if n == 0:
        return np.zeros_like(free), 0.0, 0
    sizes = np.bincount(lab.ravel())[1:]
    k = int(np.argmax(sizes)) + 1
    return (lab == k), float(sizes.max()) / float(sizes.sum()), int(n)


def rooms_in_component(geom_rows, mask, origin, cell, min_frac=0.30):
    """主块覆盖了多少个 floor prim（覆盖 ≥ min_frac 才算"这个房间在主块里"）。"""
    hit = 0
    for r in to_ue_m(geom_rows):
        if r["class"] != "floor":
            continue
        box = np.zeros_like(mask)
        _stamp_rect(box, origin, cell, r["x"], r["z"], r["dx"], r["dz"], True)
        tot = int(box.sum())
        if tot and int((box & mask).sum()) / float(tot) >= min_frac:
            hit += 1
    return hit


# ---------------------------------------------------------------------------
# 验收 ① 的**独立路径**：房间图连通块（只看 geom 的 floor/door bbox，不碰栅格）
# ---------------------------------------------------------------------------
def room_graph_components(geom_rows, tol_m=0.35):
    """floor prim = 房间，门 prim 落在两个房间 bbox（外扩 tol）内 ⇒ 连一条边。

    ⚠ **它比 ProcTHOR 版弱**：ProcTHOR 的 `doors[].room0/room1` 是**显式元数据**，
    与几何零共享；这里的房间归属是从 bbox **推**出来的，与栅格化共享 geom 这一个源。
    因此验收 ① 在 Infinigen 上是**必要非充分**条件 —— 不一致一定有问题，一致不等于没问题。
    如果生成目录里的 `solve_state.json` 带房间邻接，请一并回传，卡 16 换成真·独立路径。
    """
    g = to_ue_m(geom_rows)
    rooms = [r for r in g if r["class"] == "floor"]
    doors = [r for r in g if any(w in r["name"].lower() for w in DOOR_WORDS)]
    par = list(range(len(rooms)))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    def inside(r, x, z, tol):
        return (abs(x - r["x"]) <= r["dx"] / 2.0 + tol
                and abs(z - r["z"]) <= r["dz"] / 2.0 + tol)

    n_edge = 0
    for d in doors:
        hit = [i for i, r in enumerate(rooms) if inside(r, d["x"], d["z"], tol_m)]
        for k in range(1, len(hit)):
            a, b = find(hit[0]), find(hit[k])
            if a != b:
                par[a] = b
                n_edge += 1
    return len({find(i) for i in range(len(rooms))}), len(rooms), len(doors), n_edge


def grid_components(free):
    from scipy import ndimage
    _, n = ndimage.label(free)
    return int(n)


# ---------------------------------------------------------------------------
# --inspect：只报家底，不做任何断言
# ---------------------------------------------------------------------------
def inspect(a):
    print("=" * 78)
    print("geom  : %s" % a.geom)
    rows = read_geom(a.geom)
    print("行数 %d" % len(rows))
    hist = collections.Counter(r["class"] for r in rows)
    print("class 直方图：%s" % dict(hist))
    for cls in sorted(hist):
        names = [r["name"] for r in rows if r["class"] == cls]
        print("  [%-10s] n=%-5d 样例：%s" % (cls, len(names), names[:6]))
    g = to_ue_m(rows)
    floors = [r for r in g if r["class"] == "floor"]
    if floors:
        area = sum(r["dx"] * r["dz"] for r in floors)
        print("floor prim %d 个，bbox 面积合计 %.1f m²（含重叠，仅供量级判断）"
              % (len(floors), area))
        print("  房间名：%s" % [r["name"] for r in floors][:12])
        print("  x 范围 [%.2f, %.2f] m ｜ z 范围 [%.2f, %.2f] m"
              % (min(r["x"] - r["dx"] / 2 for r in floors),
                 max(r["x"] + r["dx"] / 2 for r in floors),
                 min(r["z"] - r["dz"] / 2 for r in floors),
                 max(r["z"] + r["dz"] / 2 for r in floors)))
        # 决定要不要开 --floor-dilate-m：房间之间如果留了墙厚的缝，地板并集会在每个
        # 门口断开 ⇒ 栅格连通块数虚高 ⇒ 验收 ① 必然不过，但那是导出器的问题不是场景的。
        gaps = []
        for i in range(len(floors)):
            for j in range(i + 1, len(floors)):
                p, q = floors[i], floors[j]
                gx = abs(p["x"] - q["x"]) - (p["dx"] + q["dx"]) / 2.0
                gz = abs(p["z"] - q["z"]) - (p["dz"] + q["dz"]) / 2.0
                gaps.append(max(gx, gz))               # 轴对齐盒的分离距离
        if gaps:
            near = sorted(g for g in gaps if g < 1.0)
            print("  相邻房间间隙（<1 m 的那些，m）：%s"
                  % [round(v, 3) for v in near[:10]])
            print("  → 若这些值明显 > 0（房间之间有缝），必须开 --floor-dilate-m "
                  "≈ 最大间隙/2 + 0.02，否则每个门口都会断开")
    doors = [r for r in g if any(w in r["name"].lower() for w in DOOR_WORDS)]
    print("门样 prim %d 个（名字含 %s）：%s"
          % (len(doors), "/".join(DOOR_WORDS), [r["name"] for r in doors][:8]))
    furn = [r for r in g if r["class"] == "furniture"]
    print("furniture prim %d 个，样例名：%s" % (len(furn), [r["name"] for r in furn][:12]))

    for lab, p in (("walls", a.walls), ("furn", a.furn)):
        if p and os.path.exists(p):
            b = read_boxes(p)
            print("%-6s: %s  行数 %d" % (lab, p, len(b)))
        else:
            print("%-6s: **缺失** %s" % (lab, p))

    if a.solve_state:
        if os.path.exists(a.solve_state):
            try:
                with open(a.solve_state, "r", encoding="utf-8") as fh:
                    d = json.load(fh)
                print("solve_state.json 顶层键：%s" % (list(d)[:20] if isinstance(d, dict) else type(d)))
                print("  ⚠ 请把这个文件一并回传 —— 若含房间邻接，验收 ① 就能换成真·独立路径")
            except Exception as exc:                      # noqa: BLE001
                print("solve_state.json 读失败：%s" % exc)
        else:
            print("solve_state.json **不存在**：%s" % a.solve_state)
    print("=" * 78)
    print("⚠ 若上面任何一项与卡 15 的假设不符（比如没有 class=floor、或每栋只有 1 个 floor "
          "prim 而不是每房间一个），**停下把本段输出回传**，不要硬跑验收。")
    return 0


# ---------------------------------------------------------------------------
# --selftest：合成两房一门，验证栅格化与独立路径都对
# ---------------------------------------------------------------------------
def _synth(gap_cm=0.0):
    """两个 4×4 m 房间并排，中缝一堵 20 cm 墙、中间留 1 m 门洞。

    `gap_cm` > 0 时模拟"房间之间留了墙厚的缝"这种布局，用来验证 `--floor-dilate-m`。
    """
    x2 = 400.0 + gap_cm                      # 第二间的中心
    geom = [
        {"class": "floor", "cx": 0.0, "cy": 0.0, "cz": 0.0,
         "dx": 400.0, "dy": 400.0, "dz": 1.0, "name": "bedroom_0/0"},
        {"class": "floor", "cx": x2, "cy": 0.0, "cz": 0.0,
         "dx": 400.0, "dy": 400.0, "dz": 1.0, "name": "kitchen_0/0"},
        {"class": "wall", "cx": 200.0, "cy": 0.0, "cz": 130.0,
         "dx": 20.0, "dy": 400.0, "dz": 260.0, "name": "wall_mid"},
        {"class": "wall", "cx": 200.0, "cy": 0.0, "cz": 100.0,
         "dx": 20.0, "dy": 100.0, "dz": 200.0, "name": "door_mid"},
        {"class": "furniture", "cx": -100.0, "cy": 100.0, "cz": 40.0,
         "dx": 80.0, "dy": 80.0, "dz": 80.0, "name": "TableFactory(0)"},
    ]
    # 墙盒：中缝整条，但中间 100 cm 留缺口（这就是 extract_walls 的门洞语义）
    walls = np.array([[200.0, -150.0, 20.0, 100.0],
                      [200.0, 150.0, 20.0, 100.0]], dtype=float)
    sealed = np.array([[200.0, 0.0, 20.0, 400.0]], dtype=float)
    return geom, walls, sealed


def selftest():
    """门洞开着 ⇒ 栅格 1 块；堵死 ⇒ 2 块。直接检验取整方向、门洞语义与 dilate 开关。"""
    ok = True
    empty = np.zeros((0, 4), dtype=float)
    geom, walls, sealed = _synth(gap_cm=0.0)

    ex = export_infinigen(geom, walls, empty, cell=DEFAULT_CELL)
    ex_f = export_infinigen(geom, walls, np.array([[-100.0, -100.0, 80.0, 80.0]]),
                            cell=DEFAULT_CELL)
    ex_s = export_infinigen(geom, sealed, empty, cell=DEFAULT_CELL)
    ncomp_g, n_rooms, n_doors, _ = room_graph_components(geom)

    # 房间之间有 20 cm 缝的布局：不开 dilate 必断，开了应当接上
    geom2, walls2, _ = _synth(gap_cm=20.0)
    n_gap_off = grid_components(export_infinigen(geom2, walls2, empty)["free"])
    n_gap_on = grid_components(
        export_infinigen(geom2, walls2, empty, floor_dilate_m=0.12)["free"])

    checks = [
        ("门洞开着 ⇒ 栅格 1 个连通块", grid_components(ex["free"]) == 1,
         grid_components(ex["free"])),
        ("门洞堵死 ⇒ 栅格 2 个连通块", grid_components(ex_s["free"]) == 2,
         grid_components(ex_s["free"])),
        ("家具挡路会减少可走格", int(ex_f["free"].sum()) < int(ex["free"].sum()),
         int(ex["free"].sum()) - int(ex_f["free"].sum())),
        ("objects 抽到 furniture prim 且类别归一化", 
         [o["category"] for o in ex["objects"]] == ["table"],
         [o["category"] for o in ex["objects"]]),
        ("独立路径找到 2 个房间", n_rooms == 2, n_rooms),
        ("独立路径找到门 prim", n_doors >= 1, n_doors),
        ("独立路径 ⇒ 1 个连通块", ncomp_g == 1, ncomp_g),
        ("可走面积 ≈ 32 m²", 30.0 < ex["free"].sum() * DEFAULT_CELL ** 2 < 34.0,
         round(float(ex["free"].sum()) * DEFAULT_CELL ** 2, 1)),
        ("房间有缝 + 不 dilate ⇒ 断开（该断就断）", n_gap_off == 2, n_gap_off),
        ("房间有缝 + dilate 0.12 ⇒ 接上", n_gap_on == 1, n_gap_on),
    ]
    for lab, good, got in checks:
        print("[%s] %-34s got=%s" % ("PASS" if good else "FAIL", lab, got))
        ok &= bool(good)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--geom", default="")
    ap.add_argument("--walls", default="")
    ap.add_argument("--furn", default="")
    ap.add_argument("--solve-state", default="")
    ap.add_argument("--cell", type=float, default=DEFAULT_CELL)
    ap.add_argument("--door-carve-pad-m", type=float, default=0.4,
                    help="把门 prim 的 bbox 外扩这么多米后从墙里挖回可走；0 = 关闭")
    ap.add_argument("--floor-dilate-m", type=float, default=0.0,
                    help="地板向外扩这么多米；房间之间有缝时才需要，见 --inspect")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.geom:
        ap.error("需要 --geom（或用 --selftest）")
    if a.inspect:
        return inspect(a)
    ex = export_infinigen(read_geom(a.geom), read_boxes(a.walls), read_boxes(a.furn),
                          cell=a.cell, floor_dilate_m=a.floor_dilate_m,
                          door_carve_pad_m=a.door_carve_pad_m)
    print("free %d 格 / %.1f m² ｜ 连通块 %d ｜ objects %d ｜ rooms %d"
          % (ex["free"].sum(), ex["free"].sum() * a.cell ** 2,
             grid_components(ex["free"]), len(ex["objects"]), len(ex["rooms"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
