#!/usr/bin/env python3
"""房间平面图的**重叠检测与修复** —— 生成器 100% → 0% 的直接对策。

# 事故

| 卡 | Holodeck 生成成功率 |
|---|---|
| 30 | **16/16 = 100%**（加了三道防线：去重 + 重试 + 行级容错） |
| 33 | **0/13 = 0%** —— "13 条 query 全部因 room overlap 解析失败" |

**没有房子，放量、旋钮、训练全部无从谈起。** 这是当前唯一的硬阻塞。

# 为什么"重试"不够

卡 30 的三道防线里，重试是最弱的一环：**同一个 prompt 再问一遍，
DeepSeek 大概率再犯同样的错**。卡 33 的 13/13 全败就是证据 ——
重试只是把一次失败变成三次失败。

⇒ 本模块不重试，**直接改几何**：把 LLM 给的矩形拿过来，
**检测重叠 → 按最小改动量裁掉 → 复核**。改完还不合法才放弃。

# 三条纪律

    ① **只裁不长**：修复只允许缩小房间，绝不放大 —— 放大会产生新的重叠，
       而且会把房间推到墙外
    ② **保面积**：任何房间被裁到原面积的 `--min-keep`（默认 0.60）以下就判失败，
       宁可丢弃这一版也不要一个畸形户型
    ③ **复核**：修完必须重新跑一遍重叠检测，**通过才算修好**（不信自己的修复）

⚠ 只处理**轴对齐矩形**（Holodeck 的 floor plan 就是矩形）。非矩形直接判失败，
不做近似 —— 近似会悄悄改变拓扑。

用法：

    python -m tools.stage_a.floorplan_repair --selftest
    python -m tools.stage_a.floorplan_repair --rooms rooms.json --out fixed.json
"""

from __future__ import annotations

import argparse
import json

EPS = 1e-6


def as_rect(poly):
    """多边形 → `(x0, z0, x1, z1)`；不是轴对齐矩形返回 None。"""
    pts = [(float(p["x"]), float(p["z"])) if isinstance(p, dict)
           else (float(p[0]), float(p[-1])) for p in poly]
    if len(pts) < 4:
        return None
    xs = sorted({round(x, 4) for x, _ in pts})
    zs = sorted({round(z, 4) for _, z in pts})
    if len(xs) != 2 or len(zs) != 2:
        return None                       # 非矩形 ⇒ 不近似，直接判失败
    return (xs[0], zs[0], xs[1], zs[1])


def rect_to_poly(r):
    x0, z0, x1, z1 = r
    return [{"x": x0, "z": z0}, {"x": x1, "z": z0},
            {"x": x1, "z": z1}, {"x": x0, "z": z1}]


def area(r):
    return max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])


def overlap(a, b):
    """两个矩形的重叠面积。共边（面积 0）不算重叠。"""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def find_overlaps(rects, min_area=1e-3):
    out = []
    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            if rects[i] is None or rects[j] is None:
                continue
            ov = overlap(rects[i], rects[j])
            if ov > min_area:
                out.append({"i": i, "j": j, "area": round(ov, 4)})
    return out


def _trim(a, b):
    """把 `b` 沿**改动最小**的那个方向裁掉，使其不再与 `a` 重叠。返回新的 b。"""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return b
    # 四种裁法，各自的损失 = 被裁掉的面积；取损失最小的
    cands = [
        (w * (b[3] - b[1]), (max(a[2], b[0]), b[1], b[2], b[3])),   # 左边界右推
        (w * (b[3] - b[1]), (b[0], b[1], min(a[0], b[2]), b[3])),   # 右边界左推
        (h * (b[2] - b[0]), (b[0], max(a[3], b[1]), b[2], b[3])),   # 下边界上推
        (h * (b[2] - b[0]), (b[0], b[1], b[2], min(a[1], b[3]))),   # 上边界下推
    ]
    cands = [(loss, r) for loss, r in cands if area(r) > EPS]
    if not cands:
        return b
    cands.sort(key=lambda t: t[0])
    return cands[0][1]


def adjacency(rects, tol=1e-6):
    """哪些房间对共边。**门只能开在共边上**，所以这是拓扑意义上的连通候选。"""
    out = set()
    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            a, b = rects[i], rects[j]
            if a is None or b is None:
                continue
            # 共边 = 一个方向紧贴、另一个方向有正的重叠长度
            tx = (abs(a[2] - b[0]) < tol or abs(b[2] - a[0]) < tol) and \
                min(a[3], b[3]) - max(a[1], b[1]) > tol
            tz = (abs(a[3] - b[1]) < tol or abs(b[3] - a[1]) < tol) and \
                min(a[2], b[2]) - max(a[0], b[0]) > tol
            if tx or tz:
                out.add((i, j))
    return out


def repair(rects, min_keep=0.60, max_rounds=8):
    """裁掉重叠。**只缩不放**；任何房间掉到原面积的 `min_keep` 以下就判失败。"""
    orig = [area(r) if r else 0.0 for r in rects]
    adj_before = adjacency(rects)
    cur = list(rects)
    log = []
    for _rd in range(max_rounds):
        ovs = find_overlaps(cur)
        if not ovs:
            break
        # 每轮只修最大的那一处，避免连锁误裁
        ovs.sort(key=lambda o: -o["area"])
        o = ovs[0]
        i, j = o["i"], o["j"]
        # 裁面积大的那个（改动相对更小）
        vic, keep = (j, i) if area(cur[j]) >= area(cur[i]) else (i, j)
        new = _trim(cur[keep], cur[vic])
        log.append({"trimmed": vic, "against": keep,
                    "overlap": o["area"],
                    "area_before": round(area(cur[vic]), 3),
                    "area_after": round(area(new), 3)})
        cur[vic] = new

    # ★ 复核：不信自己的修复
    left = find_overlaps(cur)
    shrink = [(area(c) / o if o > EPS else 1.0) for c, o in zip(cur, orig)]
    worst = min(shrink) if shrink else 1.0
    # ★★ 卡 35 加：裁边会**悄悄拆掉原本共享的边** —— 而**门只能开在共边上**。
    #   在卡 34 那份真实 LLM 输出上实测：修复把 `bedroom 2 ↔ living room` 的共边裁没了。
    #   若 Holodeck 原本要在那条边上开门，门就没了，拓扑被无声改变。
    lost = sorted(adj_before - adjacency(cur))
    ok = (not left) and worst >= min_keep
    return {"ok": ok, "rects": cur, "rounds": len(log), "log": log,
            "remaining_overlaps": left,
            "worst_area_kept": round(worst, 4),
            "lost_adjacencies": lost,
            "why": ("修好了" + ("（⚠ 但拆掉了 %d 对共边，门可能没了）" % len(lost)
                              if lost else "") if ok else
                    ("还剩 %d 处重叠" % len(left) if left else
                     "有房间被裁到原面积的 %.0f%%（< %.0f%%）⇒ 宁可丢弃"
                     % (100 * worst, 100 * min_keep)))}


def repair_rooms(rooms, min_keep=0.60):
    """输入 Holodeck 的 `rooms` 列表，返回修好的列表（或 None）+ 诊断。"""
    rects, bad = [], []
    for k, r in enumerate(rooms):
        poly = r.get("floorPolygon") or r.get("floor_polygon") or r.get("vertices") or []
        rc = as_rect(poly)
        if rc is None:
            bad.append({"idx": k, "id": r.get("id") or r.get("roomType"),
                        "why": "不是轴对齐矩形（%d 个顶点）" % len(poly)})
        rects.append(rc)
    if bad:
        return None, {"ok": False, "non_rect": bad,
                      "why": "有 %d 个房间不是矩形 —— **不做近似**，近似会悄悄改变拓扑"
                             % len(bad)}
    res = repair(rects, min_keep)
    if not res["ok"]:
        return None, res
    out = []
    for r, rc in zip(rooms, res["rects"]):
        nr = dict(r)
        nr["floorPolygon"] = rect_to_poly(rc)
        out.append(nr)
    return out, res


# ---------------------------------------------------------------------------
def _lost_adj_case():
    """卡 34 的真实输出：bathroom×bedroom2 重叠 3 m²，裁完 bedroom2↔living room 的共边没了。"""
    rects = [(0, 0, 6, 6), (6, 0, 10, 4), (6, 4, 9, 7), (0, 6, 5, 11), (5, 6, 10, 11)]
    res = repair(rects)
    return res["ok"] and res["lost_adjacencies"] == [(0, 4)] and "门可能没了" in res["why"]


def _r(x0, z0, x1, z1):
    return {"roomType": "room", "floorPolygon": rect_to_poly((x0, z0, x1, z1))}


def selftest():
    ok = True
    # ① 不重叠：原样通过
    clean = [_r(0, 0, 4, 4), _r(4, 0, 8, 4)]
    o_clean, d_clean = repair_rooms(clean)
    # ② 小重叠：可修
    small = [_r(0, 0, 4, 4), _r(3.5, 0, 8, 4)]
    o_small, d_small = repair_rooms(small)
    # ③ ★ 复刻卡 33：DeepSeek 出了先小后大两版，旧版整个压在新版里
    nested = [_r(0, 0, 10, 10), _r(2, 2, 6, 6)]
    o_nest, d_nest = repair_rooms(nested, min_keep=0.60)
    # ④ 非矩形：不近似
    tri = [{"roomType": "room",
            "floorPolygon": [{"x": 0, "z": 0}, {"x": 4, "z": 0}, {"x": 2, "z": 3}]}]
    o_tri, d_tri = repair_rooms(tri)

    checks = [
        ("不重叠的原样通过", o_clean is not None and d_clean["rounds"] == 0,
         d_clean["why"]),
        ("★ 共边不算重叠（房间本来就该贴着）",
         not find_overlaps([(0, 0, 4, 4), (4, 0, 8, 4)]), "shared-edge-ok"),
        ("★ 小重叠能修，且修完真的不重叠（复核过）",
         o_small is not None and not d_small["remaining_overlaps"],
         (d_small["rounds"], d_small["worst_area_kept"])),
        ("★ 只裁不放：修复后每个房间面积都不大于原来",
         all(area(c) <= area(o) + EPS for c, o in
             zip(d_small["rects"], [as_rect(r["floorPolygon"]) for r in small])),
         "shrink-only"),
        ("★ 复刻卡 33 的嵌套重叠：裁得太狠就判失败，不交畸形户型",
         o_nest is None and "宁可丢弃" in d_nest["why"], d_nest["why"][:28]),
        ("★ 非矩形不做近似（近似会悄悄改变拓扑）",
         o_tri is None and d_tri.get("non_rect"), d_tri["why"][:24]),
        # ★ 卡 35：在卡 34 的真实 LLM 输出上实测出来的隐患
        ("★ 修复拆掉共边时要报出来（门只能开在共边上）",
         _lost_adj_case(), "reported"),
        ("没拆共边时 lost_adjacencies 为空",
         repair([(0, 0, 4, 4), (3.5, 0, 8, 4)])["lost_adjacencies"] == [], []),
        ("修复日志留痕（改了谁、改了多少）",
         d_small["log"] and "area_before" in d_small["log"][0], d_small["log"][:1]),
        ("重叠面积算对（1×4=4）",
         abs(find_overlaps([(0, 0, 4, 4), (3, 0, 8, 4)])[0]["area"] - 4.0) < 1e-6,
         4.0),
        ("三房连环重叠也能收敛",
         repair([(0, 0, 4, 4), (3, 0, 7, 4), (6, 0, 10, 4)])["ok"], "converged"),
        ("退化输入不炸（空列表）", repair_rooms([])[0] == [], "ok"),
    ]
    for lab, good, got in checks:
        print("[%s] %-54s got=%s" % ("PASS" if good else "FAIL", lab, got))
        ok &= bool(good)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rooms", default="", help="rooms 列表 JSON，或含 rooms 的 house JSON")
    ap.add_argument("--min-keep", type=float, default=0.60)
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.rooms:
        ap.error("需要 --rooms（或 --selftest）")

    with open(a.rooms, encoding="utf-8") as fh:
        d = json.load(fh)
    rooms = d.get("rooms", d) if isinstance(d, dict) else d
    fixed, diag = repair_rooms(rooms, a.min_keep)

    print("=" * 84)
    print("房间 %d ｜ 重叠 %d 处 ｜ **修复 %s**"
          % (len(rooms), len(find_overlaps([as_rect(r.get("floorPolygon") or [])
                                            for r in rooms])),
             "成功" if fixed is not None else "失败"))
    print("-" * 84)
    for e in (diag.get("log") or [])[:8]:
        print("  裁房间 %d（避让 %d）：重叠 %.2f ｜ 面积 %.2f → %.2f"
              % (e["trimmed"], e["against"], e["overlap"],
                 e["area_before"], e["area_after"]))
    for e in (diag.get("non_rect") or [])[:6]:
        print("  非矩形：%s —— %s" % (e["id"], e["why"]))
    print("-" * 84)
    print("**%s**" % diag.get("why", ""))
    print("⚠ 只裁不放、保面积 ≥%.0f%%、修完复核。修不好就该丢弃这一版重采，"
          "**不要交一个畸形户型**。" % (100 * a.min_keep))
    print("=" * 84)
    if fixed is not None and a.out:
        payload = dict(d, rooms=fixed) if isinstance(d, dict) else fixed
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)
    return 0 if fixed is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
