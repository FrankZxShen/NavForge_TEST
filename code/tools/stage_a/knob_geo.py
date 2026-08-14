#!/usr/bin/env python3
"""卡 30 的 geo.json 接线 —— 本卡**唯一要新写的代码**。

`knob_dsl_semantic --verify-house --geo` 需要两个量，都是栅格侧算的：

    geodesic_by_room : {room_id: 测地距离(m)}
        从**锚点**（默认是房子的 exterior 门，即入口）到每个房间可走中心的最短路。
        `verify_on_product` 用它给 correct_room 排位：near ⇒ 排第 0，far ⇒ 排最后。

    branch_room_types : [房间类型, ...]
        参考执行体在一次 objectnav rollout 的**frontier 决策分叉处**，各候选 frontier
        通向的房间类型。全同类型 ⇒ "选靠近厕所的那个"无从谈起，这条 house 白造。

    ★ 纪律：这两个量全用模拟器/栅格侧算出来的**既成事实**，不从生成器侧抄答案
    （卡 15：验收只看产物）。frontier 提取直接复用冻结参考执行体 `FrontierBody`。

用法（szxnzero，code/ 目录）：

    python -m tools.stage_a.knob_geo --selftest
    python -m tools.stage_a.knob_geo --house house.json --out geo.json \
      [--start x z] [--target-category toilet] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .holodeck_export import export_house, to_pathfinder
from .knob_dsl_semantic import _norm_room_type
from .reference_body import FrontierBody
from .semantic_task import make_detector


# ---------------------------------------------------------------------------
# 锚点
# ---------------------------------------------------------------------------
def _snap_xyz(pf, x, z):
    """世界坐标 (x, z) → 吸附到可走格，返回 (x, y, z)；不可走就退回最近可走点。"""
    p = np.asarray([x, 0.0, z], dtype=np.float32)
    p = pf.snap_point(p)
    return (float(p[0]), float(p[2]))


def find_anchor(house, ex, pf):
    """房子入口锚点：exterior 门（room0/1 里含 "exterior" 的那扇）的 assetPosition。

    Holodeck 生成的公寓都有 exterior 门（"门口" = 探索起点最自然的参照）。
    找不到 exterior 门就退回最大的房间中心 —— 至少保证 near/far 口径跨房子一致。
    """
    for d in (house or {}).get("doors", []) or []:
        r0 = str(d.get("room0", "")).lower()
        r1 = str(d.get("room1", "")).lower()
        if "exterior" in (r0 + r1):
            ap = d.get("assetPosition") or {}
            x, z = float(ap.get("x", 0.0)), float(ap.get("z", 0.0))
            return _snap_xyz(pf, x, z)
    # 退回最大房间的可走质心
    room_of = ex.get("room_of")
    if room_of is not None and len(room_of) > 0:
        best, best_n = None, -1
        for k in range(int(np.max(room_of)) + 1):
            m = room_of == k
            if int(m.sum()) > best_n:
                best, best_n = k, int(m.sum())
        if best is not None:
            xs, zs = np.nonzero(room_of == best)
            cx = ex["origin"][0] + int(xs.mean()) * ex["cell"]
            cz = ex["origin"][1] + int(zs.mean()) * ex["cell"]
            return _snap_xyz(pf, cx, cz)
    # 最后退回 free 网格质心
    xs, zs = np.nonzero(ex["free"])
    cx = ex["origin"][0] + int(xs.mean()) * ex["cell"]
    cz = ex["origin"][1] + int(zs.mean()) * ex["cell"]
    return _snap_xyz(pf, cx, cz)


# ---------------------------------------------------------------------------
# geodesic_by_room
# ---------------------------------------------------------------------------
def _room_center(ex, pf, k):
    """第 k 个房间的可走中心：房间栅格质心吸附到可走格。"""
    room_of = ex.get("room_of")
    if room_of is None or not (room_of == k).any():
        return None
    xs, zs = np.nonzero(room_of == k)
    cx = ex["origin"][0] + int(xs.mean()) * ex["cell"]
    cz = ex["origin"][1] + int(zs.mean()) * ex["cell"]
    return _snap_xyz(pf, cx, cz)


def geodesic_by_room(ex, pf, anchor_xz):
    """{room_id: 从锚点到房间可走中心的测地距离}。不可达记 inf（排在最后）。"""
    out = {}
    ax = np.asarray([anchor_xz[0], 0.0, anchor_xz[1]], dtype=np.float32)
    for k, r in enumerate(ex["rooms"]):
        c = _room_center(ex, pf, k)
        if c is None:
            out[str(r["id"])] = float("inf")
            continue
        d, _ = pf.geodesic(ax, np.asarray([c[0], 0.0, c[1]], dtype=np.float32))
        out[str(r["id"])] = float(d) if np.isfinite(d) else float("inf")
    return out


# ---------------------------------------------------------------------------
# branch_room_types —— 参考执行体的 frontier 决策分叉处，各 frontier 通向的房间
# ---------------------------------------------------------------------------
def classify_xz(ex, pf, xz):
    """世界坐标 (x,z) → 所在房间类型。用 room_of 栅格（产物侧自算，不碰生成器）。"""
    room_of = ex.get("room_of")
    if room_of is None:
        return None
    ix = int(round((float(xz[0]) - ex["origin"][0]) / ex["cell"]))
    iz = int(round((float(xz[1]) - ex["origin"][1]) / ex["cell"]))
    if not (0 <= ix < room_of.shape[0] and 0 <= iz < room_of.shape[1]):
        return None
    k = int(room_of[ix, iz])
    if k < 0 or k >= len(ex["rooms"]):
        return None
    # 归一到词表形态（"bedroom 2" → "bedroom"），与 knob_dsl_semantic 的
    # `verify_on_product` 口径一致 —— 否则 `t == distractor_room` 永远对不上。
    return _norm_room_type(ex["rooms"][k].get("type") or "")


def branch_room_types(ex, pf, start_xz, target_category):
    """跑一次冻结参考执行体（FBE 选择，objectnav），收集 frontier 决策分叉处
    各候选 frontier 的房间类型。

    返回 [房间类型, ...]（含重复 —— 调用方 `verify_on_product` 用 set 判 ≥2）。
    用 FBE 而不是语义 π：候选 frontier 集合只取决于地图拓扑+观测，与选择规则无关；
    FBE 不需要 semantic_sensor，接线最薄、可复现。
    """
    inst = [o["center_xz"] for o in ex["objects"]
            if (o.get("category") or "").lower() == str(target_category).lower()]
    if not inst:
        return []
    targets = np.asarray([(x, 0.0, z) for (x, z) in inst], dtype=np.float32)
    body = FrontierBody(pf, task="objectnav", selection="nearest_to_agent")
    det = make_detector(pf, targets)
    res = body.rollout(np.asarray([start_xz[0], 0.0, start_xz[1]], dtype=np.float32),
                       targets[0], detector=det)
    bt = []
    for d in res.get("decisions", []):
        if d.get("kind") != "frontier":
            continue
        for c in (d.get("candidates") or []):
            t = classify_xz(ex, pf, c.get("xz"))
            if t is not None:
                bt.append(t)
    return bt


# ---------------------------------------------------------------------------
def make_geo(house, seed=0, start_xz=None, target_category="toilet"):
    """house JSON → geo dict（`verify_on_product` 直接吃）。"""
    ex = export_house(house)
    pf = to_pathfinder(ex, seed=seed)
    if start_xz is None:
        start_xz = find_anchor(house, ex, pf)
    gd = geodesic_by_room(ex, pf, start_xz)
    bt = branch_room_types(ex, pf, start_xz, target_category)
    return {"geodesic_by_room": gd, "branch_room_types": bt,
            "anchor_xz": list(start_xz), "n_rooms": len(ex["rooms"])}


# ---------------------------------------------------------------------------
# 自测：合成房子上验证 near/far 翻脸 + 分叉分类 + 与 verify_on_product 一致
# ---------------------------------------------------------------------------
def _synthetic_house():
    """4 个房间一字排开：bathroom 最左，bedroom 在右。exterior 门开在 bedroom 那侧。"""
    def poly(x0, z0, x1, z1):
        return [{"x": x0, "z": z0}, {"x": x1, "z": z0},
                {"x": x1, "z": z1}, {"x": x0, "z": z1}]
    rooms = [{"id": "bathroom", "roomType": "bathroom", "floorPolygon": poly(0, 0, 2, 2)},
             {"id": "bedroom1", "roomType": "bedroom", "floorPolygon": poly(2, 0, 4, 2)},
             {"id": "bedroom2", "roomType": "bedroom", "floorPolygon": poly(4, 0, 6, 2)},
             {"id": "bedroom3", "roomType": "bedroom", "floorPolygon": poly(6, 0, 8, 2)}]
    doors = [{"id": "exterior_door", "room0": "exterior", "room1": "bathroom",
              "assetPosition": {"x": 0.5, "z": 1.0}}]
    objs = [{"id": "toilet-0 (bathroom)", "roomId": "bathroom",
             "position": {"x": 1.0, "z": 1.0}, "assetId": "Toilet"}]
    return {"rooms": rooms, "doors": doors, "objects": objs, "walls": []}


def selftest():
    from .knob_dsl_semantic import (SPEC, rooms_of, verify_on_product, verdict)
    house = _synthetic_house()
    ex = export_house(house)
    pf = to_pathfinder(ex, seed=0)
    # exterior 门在 bathroom 侧 → 锚点在 bathroom → bathroom 最近（near 成立）
    anchor = find_anchor(house, ex, pf)
    gd = geodesic_by_room(ex, pf, anchor)
    gd_near = {r: gd[r] for r in ("bathroom", "bedroom1", "bedroom2", "bedroom3")}
    near_ok = (gd_near["bathroom"] <= gd_near["bedroom1"]
               <= gd_near["bedroom2"] <= gd_near["bedroom3"])

    # 反向锚点：从最右（bedroom3 那侧）出发 → bathroom 最远（far 成立）
    far_anchor = _snap_xyz(pf, 7.5, 1.0)
    gd_far = geodesic_by_room(ex, pf, far_anchor)
    far_ok = (gd_far["bathroom"] >= gd_far["bedroom1"]
              >= gd_far["bedroom2"] >= gd_far["bedroom3"])

    spec = dict(SPEC, n_distractor=3, geometry_arm="far")
    geo_near = {"geodesic_by_room": gd, "branch_room_types": ["bedroom"]}
    # 4 间房、bathroom 近侧、锚点近 → far 臂判不过（bathroom 排第 0）
    c1 = verify_on_product(spec, house, geo_near)
    far_rejected = not c1["几何臂 far：目标房间测地最远"][0]
    geo_far = {"geodesic_by_room": gd_far, "branch_room_types": ["bedroom", "bathroom"]}
    c2 = verify_on_product(spec, house, geo_far)
    far_accepted = c2["几何臂 far：目标房间测地最远"][0]
    branch_ok = c2["★ 分叉处 ≥2 个 frontier 通向不同房间类型"][0]
    # 全同类型分叉 ⇒ 判出来
    geo_flat = {"geodesic_by_room": gd_far, "branch_room_types": ["bedroom"]}
    c3 = verify_on_product(spec, house, geo_flat)
    flat_rejected = not c3["★ 分叉处 ≥2 个 frontier 通向不同房间类型"][0]
    # rooms_of 归一化已由 knob_dsl_semantic selftest 覆盖；这里抽查一致性
    rt = rooms_of(house)
    rt_ok = rt["bathroom"] == "bathroom" and rt["bedroom1"] == "bedroom"

    checks = [
        ("锚点落在 exterior 门（bathroom 侧）", anchor[0] < 1.0, anchor),
        ("near：bathroom 测地最近", near_ok, gd_near),
        ("far：从对侧出发 bathroom 测地最远", far_ok, gd_far),
        ("far 臂 + 近侧锚点 ⇒ 判不过（几何臂真的在筛）", far_rejected, c1["几何臂 far：目标房间测地最远"]),
        ("far 臂 + 远侧锚点 ⇒ 判过", far_accepted, c2["几何臂 far：目标房间测地最远"]),
        ("★ 分叉处有不同房间类型 ⇒ 过", branch_ok, c2["★ 分叉处 ≥2 个 frontier 通向不同房间类型"]),
        ("★ 分叉处全同类 ⇒ 判出来（这条 house 白造）", flat_rejected,
         c3["★ 分叉处 ≥2 个 frontier 通向不同房间类型"]),
        ("rooms_of 归一化与 knob_dsl 一致", rt_ok, rt),
    ]
    ok = True
    for lab, good, got in checks:
        print("[%s] %-48s got=%s" % ("PASS" if good else "FAIL", lab, got))
        ok &= bool(good)
    print("knob_geo selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--house", default="")
    ap.add_argument("--start", nargs=2, type=float, default=None,
                    help="锚点 x z（缺省自动找 exterior 门）")
    ap.add_argument("--target-category", default="toilet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.house:
        ap.error("需要 --house（或 --selftest）")
    with open(a.house, "r", encoding="utf-8") as fh:
        house = json.load(fh)
    geo = make_geo(house, seed=a.seed, start_xz=tuple(a.start) if a.start else None,
                   target_category=a.target_category)
    print(json.dumps(geo, ensure_ascii=False, indent=1))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(geo, fh, ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
