#!/usr/bin/env python3
# stage_a/world_dsl.py — 约束 DSL → 栅格世界（v8 §2 的**最小可跑实现**）
#
# 目的（PI 2026-07-29）：用最小代价验一个赌注——
#   **干预式验证的效应量，是否真的比观察式大。**
# 所以本模块只做够用的事，不追求通用生成器：
#   手写 spec（不经 Agent）→ 生成 N 个随机世界 + N 个**配对对照** → 同一冻结执行体跑
#   → 比 regret_fraction。
#
# 三条设计纪律：
#   ① **词表闭合**：spec 里出现词表外的键/值一律 raise，绝不"尽力理解"。
#      （Agent 发明 `trap_frequency` 那类问题必须在 schema 层被挡住，而不是靠人眼。）
#   ② **配对**：treatment 与 control 用**同一个 seed**，且几何/物体/起点的采样
#      走**并集 spec**（两个变体的连接取并集来决定哪些墙面带门）→ 除了那**一处**
#      差异之外，两个世界逐格相同。方差被构造掉，不是被统计掉。
#   ③ **生成即拒绝**（学 SceneSmith 的反应式）：不做预测式约束满足，采样→校验→丢弃。
#      一个世界毫秒级，丢弃率高无所谓。
#
# ⚠ 外部效度边界：栅格世界 ≠ 真实扫描。这里只回答"效应量能不能被干预放大"，
#   不回答"机制在真实建筑上成立"。后者的锚点是"机制从真实执行中提出"。

from __future__ import print_function

import copy
import json

import numpy as np

from .pathfinder_api import GridPathfinder

# ---------------------------------------------------------------------------
# 冻结词表（v8）。超出即拒收——这正是 DSL 相对自由文本的全部意义。
# ---------------------------------------------------------------------------
ROOM_ROLES = {"start_room", "target_room", "distractor", "corridor", "filler"}
RELATION_TYPES = {"against_wall", "in_corner", "room_center", "near",
                  "far_from_door", "visible_from_room", "occluded_from_room"}
CONTROL_TARGETS = {"connections", "objects"}

# 受控家具表：类别 → (宽 m, 深 m, 是否阻挡通行)
# 尺寸取常见家具的粗略中位；阻挡与否决定它是否从 navmesh 上抠掉。
FURNITURE = {
    "couch":        (1.90, 0.85, True),
    "chair":        (0.55, 0.55, True),
    "tv":           (1.10, 0.35, True),
    "dining table": (1.40, 0.85, True),
    "bed":          (2.00, 1.50, True),
    "toilet":       (0.65, 0.40, True),
    "sink":         (0.55, 0.45, True),
    "potted plant": (0.45, 0.45, True),
    "refrigerator": (0.70, 0.70, True),
    "oven":         (0.60, 0.60, True),
}

CELL = 0.06          # m/格。0.06 在 ~20×14m 的户型上是 ~330×230，dijkstra 够快。
WALL = 0.50          # m，墙厚。**必须 >= 3 × 执行体 PartialMap 的格宽（0.15m）**。
                     # 实测：墙厚 0.30m 时，跨墙的那一格会同时覆盖墙与自由空间，
                     # 射线打到该格的自由那半边就把整格写成 FREE → 部分图上墙是**通的**
                     # → 执行体规划出一条穿墙 0.64m 的"路"，走不动、frontier 永不消解、
                     # 400 步全耗在原地。真实 HM3D 没这个问题是因为 navmesh 已按
                     # agent 半径腐蚀过，房间之间的不可通行带远宽于 0.3m。
MARGIN = 0.30        # m，物体中心离墙的最小余量
FLUSH = 0.12         # m，贴墙家具压进墙里的深度（消灭"家具与墙之间的细缝"）
ACCESS_MAX = 1.30    # m，目标"可看见点"离物体中心的最大搜索半径
ACCESS_CLEAR = 0.28  # m，可看见点周围必须全空的半径（须 > PartialMap 的 0.15m 格）
DOOR_KEEPOUT = 0.35  # m，家具必须离门口这么远（否则会把整间房堵死）
MIN_ROOM_KEEP = 0.55 # 修复后每个房间至少要保住这么大比例的自由格，否则丢弃该世界


class SpecError(ValueError):
    """spec 违反闭合词表 / 结构不合法。**不允许降级为警告**。"""


# ---------------------------------------------------------------------------
# schema 校验
# ---------------------------------------------------------------------------
def _need(d, key, where):
    if key not in d:
        raise SpecError("%s 缺少必填字段 %r" % (where, key))
    return d[key]


def _interval(v, where, lo=0.0):
    if not (isinstance(v, (list, tuple)) and len(v) == 2):
        raise SpecError("%s 必须是 [min, max] 区间，得到 %r" % (where, v))
    a, b = float(v[0]), float(v[1])
    if not (lo <= a <= b):
        raise SpecError("%s 区间非法: %r" % (where, v))
    return a, b


def validate_spec(spec):
    """逐字段校验。返回规范化后的副本；任何词表外的东西都 raise。"""
    s = copy.deepcopy(spec)
    for k in ("spec_id", "grid", "layout", "task", "control_condition"):
        _need(s, k, "spec")

    g = s["grid"]
    cols, rows = int(_need(g, "cols", "grid")), int(_need(g, "rows", "grid"))
    if cols < 1 or rows < 1:
        raise SpecError("grid.cols/rows 必须 >= 1")

    lay = s["layout"]
    rooms = _need(lay, "rooms", "layout")
    ids, slots = set(), {}
    for r in rooms:
        rid = _need(r, "id", "room")
        if rid in ids:
            raise SpecError("房间 id 重复: %s" % rid)
        ids.add(rid)
        role = _need(r, "role", "room %s" % rid)
        if role not in ROOM_ROLES:
            raise SpecError("room %s 的 role=%r 不在词表 %s 内" % (rid, role, sorted(ROOM_ROLES)))
        c, rr = _need(r, "slot", "room %s" % rid)
        if not (0 <= c < cols and 0 <= rr < rows):
            raise SpecError("room %s 的 slot=%r 越界" % (rid, (c, rr)))
        if (c, rr) in slots:
            raise SpecError("slot %r 被 %s 与 %s 同时占用" % ((c, rr), slots[(c, rr)], rid))
        slots[(c, rr)] = rid
        _interval(_need(r, "area_m2", "room %s" % rid), "room %s.area_m2" % rid, lo=1.0)
        _interval(_need(r, "elongation", "room %s" % rid), "room %s.elongation" % rid, lo=1.0)
        for k in r:
            if k not in ("id", "role", "slot", "area_m2", "elongation"):
                raise SpecError("room %s 出现词表外字段 %r" % (rid, k))

    def _check_conns(conns, where):
        for cn in conns:
            a, b = _need(cn, "a", where), _need(cn, "b", where)
            if a not in ids or b not in ids:
                raise SpecError("%s 引用了不存在的房间: %s/%s" % (where, a, b))
            sa = [k for k, v in slots.items() if v == a][0]
            sb = [k for k, v in slots.items() if v == b][0]
            if abs(sa[0] - sb[0]) + abs(sa[1] - sb[1]) != 1:
                raise SpecError("%s: %s 与 %s 的 slot 不相邻，无法开门" % (where, a, b))
            if "door_width_m" in cn:
                _interval(cn["door_width_m"], "%s.door_width_m" % where, lo=0.5)
            for k in cn:
                if k not in ("a", "b", "door_width_m"):
                    raise SpecError("%s 出现词表外字段 %r" % (where, k))

    _check_conns(lay.get("connections", []), "connections")
    for cn in lay.get("forbid_connections", []):
        for k in cn:
            if k not in ("a", "b"):
                raise SpecError("forbid_connections 出现词表外字段 %r" % k)
        if cn["a"] not in ids or cn["b"] not in ids:
            raise SpecError("forbid_connections 引用了不存在的房间")

    for ob in s.get("objects", []):
        cat = _need(ob, "category", "object")
        if cat not in FURNITURE:
            raise SpecError("object 类别 %r 不在受控家具表内 %s" % (cat, sorted(FURNITURE)))
        if _need(ob, "in_room", "object %s" % cat) not in ids:
            raise SpecError("object %s 的 in_room 不存在" % cat)
        cnt = ob.get("count", 1)
        if isinstance(cnt, (list, tuple)):
            _interval(cnt, "object %s.count" % cat, lo=0)
        for rel in ob.get("relations", []):
            t = _need(rel, "type", "object %s relation" % cat)
            if t not in RELATION_TYPES:
                raise SpecError("relation type=%r 不在词表 %s 内" % (t, sorted(RELATION_TYPES)))
            if t == "near" and ("target_category" not in rel or "max_m" not in rel):
                raise SpecError("near 关系必须带 target_category 与 max_m")
            if t == "far_from_door" and "min_m" not in rel:
                raise SpecError("far_from_door 必须带 min_m")
            if t in ("visible_from_room", "occluded_from_room") and rel.get("room") not in ids:
                raise SpecError("%s 必须带存在的 room" % t)
        for k in ob:
            if k not in ("id", "category", "in_room", "count", "relations"):
                raise SpecError("object %s 出现词表外字段 %r" % (cat, k))

    t = s["task"]
    tc = _need(t, "target_category", "task")
    if tc not in FURNITURE:
        raise SpecError("task.target_category=%r 不在受控家具表内" % tc)
    if _need(t, "start_room", "task") not in ids:
        raise SpecError("task.start_room 不存在")
    if not any(ob["category"] == tc for ob in s.get("objects", [])):
        raise SpecError("task.target_category=%s 在 objects 里没有实例" % tc)

    cc = s["control_condition"]
    mod = _need(cc, "modify", "control_condition")
    if mod not in CONTROL_TARGETS:
        raise SpecError("control_condition.modify=%r 不在 %s 内" % (mod, sorted(CONTROL_TARGETS)))
    n_edits = len(cc.get("add", [])) + len(cc.get("remove", []))
    if n_edits != 1:
        raise SpecError("control_condition 只允许改**一处**，当前 %d 处" % n_edits)
    if mod == "connections":
        _check_conns(cc.get("add", []), "control_condition.add")
        _check_conns([{"a": c["a"], "b": c["b"]} for c in cc.get("remove", [])],
                     "control_condition.remove")
    else:
        for oid in cc.get("remove", []):
            if not any(ob.get("id") == oid for ob in s.get("objects", [])):
                raise SpecError("control_condition 要删除的 object id=%r 不存在" % oid)
        for ob in cc.get("add", []):
            if ob.get("category") not in FURNITURE:
                raise SpecError("control_condition.add 的类别不在受控家具表内")
    return s


# ---------------------------------------------------------------------------
# 变体：把 control_condition 应用到 spec 上
# ---------------------------------------------------------------------------
def apply_control(spec):
    """返回对照 spec（只改一处）。"""
    s = copy.deepcopy(spec)
    cc = s["control_condition"]
    if cc["modify"] == "connections":
        conns = s["layout"].setdefault("connections", [])
        for c in cc.get("add", []):
            conns.append(copy.deepcopy(c))
        for c in cc.get("remove", []):
            key = {c["a"], c["b"]}
            s["layout"]["connections"] = [x for x in conns if {x["a"], x["b"]} != key]
    else:
        rm = set(cc.get("remove", []))
        s["objects"] = [o for o in s.get("objects", []) if o.get("id") not in rm]
        s["objects"].extend(copy.deepcopy(cc.get("add", [])))
    return s


def union_connections(spec_t, spec_c):
    """两变体连接的并集——用于**同步随机流**：哪些墙面带门在两边一致，
    于是房间尺寸/物体位置/起点在两个世界里逐格相同，只有那一处门不同。"""
    out, seen = [], set()
    for s in (spec_t, spec_c):
        for c in s["layout"].get("connections", []):
            k = tuple(sorted([c["a"], c["b"]]))
            if k not in seen:
                seen.add(k)
                out.append(copy.deepcopy(c))
    return out


# ---------------------------------------------------------------------------
# 求解器：采样 → 校验 → 拒绝
# ---------------------------------------------------------------------------
class _Layout(object):
    """一次几何采样的结果（两个变体共用）。"""

    def __init__(self):
        self.rects = {}          # rid -> (x0, z0, x1, z1)
        self.doors = {}          # frozenset({a,b}) -> (x0, z0, x1, z1)
        self.slot_of = {}
        self.extent = (0.0, 0.0)


def _sample_layout(spec, conns_union, rng, slot_range=(3.4, 6.2), max_inset=1.2,
                   tries=400):
    """槽位网格 + 每房间四边可缩进。带门的边缩进强制为 0（否则门开在空气里）。"""
    lay = spec["layout"]
    rooms = lay["rooms"]
    cols, rows = int(spec["grid"]["cols"]), int(spec["grid"]["rows"])
    slot_of = {r["id"]: tuple(r["slot"]) for r in rooms}

    # 哪些房间的哪条边带门（用**并集**，保证两变体几何一致）
    door_sides = {r["id"]: set() for r in rooms}
    for c in conns_union:
        sa, sb = slot_of[c["a"]], slot_of[c["b"]]
        if sa[0] != sb[0]:                    # 左右相邻 → 竖直墙
            (l, r_) = (c["a"], c["b"]) if sa[0] < sb[0] else (c["b"], c["a"])
            door_sides[l].add("x1"); door_sides[r_].add("x0")
        else:                                 # 上下相邻 → 水平墙
            (d, u) = (c["a"], c["b"]) if sa[1] < sb[1] else (c["b"], c["a"])
            door_sides[d].add("z1"); door_sides[u].add("z0")

    for _ in range(tries):
        cw = rng.uniform(slot_range[0], slot_range[1], size=cols)
        rh = rng.uniform(slot_range[0], slot_range[1], size=rows)
        X = np.concatenate([[0.0], np.cumsum(cw)])
        Z = np.concatenate([[0.0], np.cumsum(rh)])
        L = _Layout()
        L.slot_of = slot_of
        ok = True
        for r in rooms:
            c, rr = slot_of[r["id"]]
            x0, x1 = X[c] + WALL / 2.0, X[c + 1] - WALL / 2.0
            z0, z1 = Z[rr] + WALL / 2.0, Z[rr + 1] - WALL / 2.0
            ins = {}
            for side in ("x0", "x1", "z0", "z1"):
                ins[side] = 0.0 if side in door_sides[r["id"]] else rng.uniform(0.0, max_inset)
            x0 += ins["x0"]; x1 -= ins["x1"]; z0 += ins["z0"]; z1 -= ins["z1"]
            w, h = x1 - x0, z1 - z0
            if w < 1.4 or h < 1.4:
                ok = False; break
            area = w * h
            elo = max(w, h) / min(w, h)
            a_lo, a_hi = r["area_m2"]
            e_lo, e_hi = r["elongation"]
            if not (a_lo <= area <= a_hi and e_lo <= elo <= e_hi):
                ok = False; break
            L.rects[r["id"]] = (x0, z0, x1, z1)
        if not ok:
            continue

        # 门：在共享边界的重叠段上随机取中心
        for c in conns_union:
            a, b = c["a"], c["b"]
            ra, rb = L.rects[a], L.rects[b]
            dw = rng.uniform(*c.get("door_width_m", [0.8, 1.0]))
            sa, sb = slot_of[a], slot_of[b]
            if sa[0] != sb[0]:
                lo = max(ra[1], rb[1]) + 0.25
                hi = min(ra[3], rb[3]) - 0.25
                if hi - lo < dw:
                    ok = False; break
                zc = rng.uniform(lo + dw / 2.0, hi - dw / 2.0)
                # 门 = 跨越两房之间那条墙缝的矩形（左房 x1 → 右房 x0）
                L.doors[frozenset((a, b))] = (min(ra[2], rb[2]), zc - dw / 2.0,
                                              max(ra[0], rb[0]), zc + dw / 2.0)
            else:
                lo = max(ra[0], rb[0]) + 0.25
                hi = min(ra[2], rb[2]) - 0.25
                if hi - lo < dw:
                    ok = False; break
                xc = rng.uniform(lo + dw / 2.0, hi - dw / 2.0)
                L.doors[frozenset((a, b))] = (xc - dw / 2.0, min(ra[3], rb[3]),
                                              xc + dw / 2.0, max(ra[1], rb[1]))
        if not ok:
            continue
        L.extent = (float(X[-1]), float(Z[-1]))
        return L
    return None


# ⚠ 坐标约定：**必须与 GridPathfinder 一致**——格 k 的世界坐标是 k*cell（中心制），
#   而不是 [k*cell, (k+1)*cell) 的区间制。两者差半格(0.03m)，会在每一条家具/墙的
#   边界上造出宽 1 格的"自由细条"：规划器以为能走、try_step 走不动，于是
#   **frontier 永不消解 + 反复卡停**（实测 pair2 control：97 次卡停、317 次决策、
#   预算耗尽）。这类 bug 不会报错，只会把统计量淹没在噪声里。
def _cell_range(lo, hi, cell, n):
    """返回 [lo, hi] 内**格中心**落入的格下标区间 [i0, i1)。"""
    i0 = max(0, int(np.ceil(lo / cell - 1e-9)))
    i1 = min(n, int(np.floor(hi / cell + 1e-9)) + 1)
    return i0, i1


def _rect_cells(free, rect, cell, value=True):
    x0, z0, x1, z1 = rect
    i0, i1 = _cell_range(x0, x1, cell, free.shape[0])
    j0, j1 = _cell_range(z0, z1, cell, free.shape[1])
    if i1 > i0 and j1 > j0:
        free[i0:i1, j0:j1] = value


def _xz_to_cell(p, cell):
    return int(round(float(p[0]) / cell)), int(round(float(p[1]) / cell))


def _los_grid(free, a_xz, b_xz, cell, max_blocked=0.10):
    a = np.asarray(a_xz, dtype=float); b = np.asarray(b_xz, dtype=float)
    d = float(np.linalg.norm(b - a))
    if d < 1e-6:
        return True
    n = max(3, int(d / (cell * 2)))
    blocked = 0
    for t in np.linspace(0.0, 1.0, n):
        i, j = _xz_to_cell(a + (b - a) * t, cell)
        if not (0 <= i < free.shape[0] and 0 <= j < free.shape[1] and free[i, j]):
            blocked += 1
    return (float(blocked) / n) <= max_blocked


def _place_objects(spec, L, free_base, cell, rng, tries=300):
    """按关系约束采样物体位置。返回 [{category, center_xz, rect, blocking}]。

    注意：采样用的是**并集几何下的 free_base**（房间矩形，未扣家具），
    因此两个变体的物体位置逐格相同。
    """
    placed = []
    for ob in spec.get("objects", []):
        cat = ob["category"]
        w, dep, blocking = FURNITURE[cat]
        cnt = ob.get("count", 1)
        n = int(rng.randint(int(cnt[0]), int(cnt[1]) + 1)) if isinstance(cnt, (list, tuple)) else int(cnt)
        rels = ob.get("relations", [])
        rect = L.rects[ob["in_room"]]
        doors_here = [v for k, v in L.doors.items() if ob["in_room"] in k]
        for _ in range(n):
            got = None
            for _t in range(tries):
                # 朝向随机（长边贴墙时会被 against_wall 覆盖）
                hw, hd = w / 2.0, dep / 2.0
                kind = next((r["type"] for r in rels
                             if r["type"] in ("against_wall", "in_corner", "room_center")), None)
                x0, z0, x1, z1 = rect
                if kind == "against_wall":
                    # ⚠ 必须**压进墙里** FLUSH 而不是留 5cm 缝：留缝会在家具与墙之间造出
                    #   一条既自由又几乎走不进去的细带 → PartialMap 上是**永不消解的
                    #   frontier** → 最近-frontier 的 FBE 会永远在那儿打转（实测 pair3/4
                    #   400 步耗尽预算就是这么来的）。真实 navmesh 里家具是贴墙的。
                    side = rng.randint(4)
                    if side == 0:   c = (rng.uniform(x0 + hw + MARGIN, x1 - hw - MARGIN), z0 + hd - FLUSH)
                    elif side == 1: c = (rng.uniform(x0 + hw + MARGIN, x1 - hw - MARGIN), z1 - hd + FLUSH)
                    elif side == 2: c = (x0 + hd - FLUSH, rng.uniform(z0 + hw + MARGIN, z1 - hw - MARGIN))
                    else:           c = (x1 - hd + FLUSH, rng.uniform(z0 + hw + MARGIN, z1 - hw - MARGIN))
                    if side >= 2:
                        hw, hd = hd, hw
                elif kind == "in_corner":
                    c = (x0 + hw - FLUSH if rng.rand() < 0.5 else x1 - hw + FLUSH,
                         z0 + hd - FLUSH if rng.rand() < 0.5 else z1 - hd + FLUSH)
                elif kind == "room_center":
                    cx, cz = (x0 + x1) / 2.0, (z0 + z1) / 2.0
                    c = (cx + rng.uniform(-0.15, 0.15) * (x1 - x0),
                         cz + rng.uniform(-0.15, 0.15) * (z1 - z0))
                else:
                    c = (rng.uniform(x0 + hw + MARGIN, x1 - hw - MARGIN),
                         rng.uniform(z0 + hd + MARGIN, z1 - hd - MARGIN))
                if not (x0 + hw - FLUSH - 1e-6 <= c[0] <= x1 - hw + FLUSH + 1e-6
                        and z0 + hd - FLUSH - 1e-6 <= c[1] <= z1 - hd + FLUSH + 1e-6):
                    continue
                orect = (c[0] - hw, c[1] - hd, c[0] + hw, c[1] + hd)
                # 与已放物体不重叠
                if any(not (orect[2] <= p["rect"][0] or orect[0] >= p["rect"][2]
                            or orect[3] <= p["rect"][1] or orect[1] >= p["rect"][3])
                       for p in placed):
                    continue
                # **不许堵门**：家具压住门口会让整个房间从起点不可达，事后修复随即把
                # 那个房间整片填掉 —— 于是一次"语义"干预顺手截肢掉一间房，
                # 两臂差异从 ~1% 暴涨到 33%，效应量全是几何的（实测 S2 首版）。
                if any(not (orect[2] <= dr[0] - DOOR_KEEPOUT or orect[0] >= dr[2] + DOOR_KEEPOUT
                            or orect[3] <= dr[1] - DOOR_KEEPOUT or orect[1] >= dr[3] + DOOR_KEEPOUT)
                       for dr in doors_here):
                    continue
                bad = False
                for r in rels:
                    if r["type"] == "far_from_door":
                        for dr in doors_here:
                            dc = ((dr[0] + dr[2]) / 2.0, (dr[1] + dr[3]) / 2.0)
                            if np.hypot(c[0] - dc[0], c[1] - dc[1]) < float(r["min_m"]):
                                bad = True; break
                    elif r["type"] == "near":
                        tg = [p for p in placed if p["category"] == r["target_category"]]
                        if not tg or min(np.hypot(c[0] - p["center_xz"][0],
                                                 c[1] - p["center_xz"][1]) for p in tg) > float(r["max_m"]):
                            bad = True
                    elif r["type"] in ("visible_from_room", "occluded_from_room"):
                        rr = L.rects[r["room"]]
                        oc = ((rr[0] + rr[2]) / 2.0, (rr[1] + rr[3]) / 2.0)
                        vis = _los_grid(free_base, oc, c, cell)
                        if (r["type"] == "visible_from_room") != vis:
                            bad = True
                    if bad:
                        break
                if bad:
                    continue
                got = {"category": cat, "center_xz": [float(c[0]), float(c[1])],
                       "rect": [float(v) for v in orect], "blocking": bool(blocking),
                       "room": ob["in_room"], "id": ob.get("id")}
                break
            if got is None:
                return None
            placed.append(got)
    return placed


def _access_point(free, center_xz, cell, max_r=ACCESS_MAX, clear=ACCESS_CLEAR):
    """物体的"可看见点"：离中心最近、且**周围 `clear` 米全空**的可通行格。

    为什么需要接近点：家具本身把 navmesh 抠掉了，若把检测目标设在物体中心，
    `line_of_sight` 的射线末段永远穿过它自己的实体 → 判为看不见。
    真实 ObjectNav 也是"从家具正面看见它"，所以用可达的接近点。

    为什么还要 `clear` 余量（实测 pair0 的失败）：执行体的 PartialMap 是 0.15m 格，
    紧贴家具的那一格在粗图上会被并进 BLOCKED → 目标点在部分图上"不可达" →
    执行体明明看见了目标却规划不过去，最后 `no_frontier_left` 在 1m 外放弃。
    """
    i0, j0 = _xz_to_cell(center_xz, cell)
    R = int(max_r / cell)
    K = max(1, int(np.ceil(clear / cell)))
    best, bd = None, 1e9
    for di in range(-R, R + 1):
        for dj in range(-R, R + 1):
            i, j = i0 + di, j0 + dj
            if not (K <= i < free.shape[0] - K and K <= j < free.shape[1] - K):
                continue
            if not free[i - K:i + K + 1, j - K:j + K + 1].all():
                continue
            d = np.hypot(di, dj)
            if d < bd:
                bd, best = d, (i, j)
    if best is None:
        return None
    return [float(best[0] * cell), float(best[1] * cell)]


def _keep_start_component(free, start_xz, cell):
    """**事后修复**（学 SceneSmith 的非穿透投影/重力沉降那一步）：
    只保留与起点连通的自由区，其余一律填成障碍。

    这一步消灭所有"自由但走不到"的口袋与细缝——它们在 PartialMap 上表现为
    **永不消解的 frontier**，最近-frontier 的 FBE 会在那里空耗掉整个预算，
    把真正的机制效应淹没在噪声里。
    """
    from scipy import ndimage
    lbl, n = ndimage.label(free, structure=np.ones((3, 3), dtype=bool))
    i, j = _xz_to_cell(start_xz, cell)
    if not (0 <= i < free.shape[0] and 0 <= j < free.shape[1]):
        return None
    k = int(lbl[i, j])
    if k == 0:
        return None
    return lbl == k


# ---------------------------------------------------------------------------
# 世界构建
# ---------------------------------------------------------------------------
def _build_variant(spec, L, objects, cell, seed):
    """把（共享的）几何 + 物体，按**该变体的连接集**烧成一个 GridPathfinder。"""
    W, H = L.extent
    nx, nz = int(np.ceil(W / cell)) + 2, int(np.ceil(H / cell)) + 2
    free = np.zeros((nx, nz), dtype=bool)
    for rid, rect in L.rects.items():
        _rect_cells(free, rect, cell, True)
    for c in spec["layout"].get("connections", []):
        k = frozenset((c["a"], c["b"]))
        if k in L.doors:
            _rect_cells(free, L.doors[k], cell, True)
    for o in objects:
        if o["blocking"]:
            _rect_cells(free, o["rect"], cell, False)
    return free


def build_pair(spec, seed, cell=CELL, min_geodesic=4.0, max_geodesic=60.0):
    """生成一对（treatment, control）配对世界。返回 None 表示本次采样被拒绝。

    配对保证：房间尺寸、门位置、物体位置、起点**逐格相同**；
    只有 `control_condition` 指定的那一处不同。
    """
    spec_t = validate_spec(spec)
    spec_c = apply_control(spec_t)
    conns_u = union_connections(spec_t, spec_c)
    rng = np.random.RandomState(seed)

    L = _sample_layout(spec_t, conns_u, rng)
    if L is None:
        return None

    # 并集几何下的底图（未扣家具）——物体采样与起点采样都在它上面做
    W, H = L.extent
    nx, nz = int(np.ceil(W / cell)) + 2, int(np.ceil(H / cell)) + 2
    base = np.zeros((nx, nz), dtype=bool)
    for rect in L.rects.values():
        _rect_cells(base, rect, cell, True)
    for c in conns_u:
        _rect_cells(base, L.doors[frozenset((c["a"], c["b"]))], cell, True)

    objs_t = _place_objects(spec_t, L, base, cell, rng)
    if objs_t is None:
        return None
    # 对照若改的是 objects，则按 id 过滤/追加；改 connections 时物体完全一致
    if spec_t["control_condition"]["modify"] == "objects":
        rm = set(spec_t["control_condition"].get("remove", []))
        objs_c = [o for o in objs_t if o.get("id") not in rm]
        if spec_t["control_condition"].get("add"):
            extra = _place_objects({"objects": spec_t["control_condition"]["add"]},
                                   L, base, cell, rng)
            if extra is None:
                return None
            objs_c = objs_c + extra
    else:
        objs_c = objs_t

    # 起点：start_room 内、离墙 >=0.5m 的随机点（用并集几何 → 两变体相同）
    sr = L.rects[spec_t["task"]["start_room"]]
    start_xz = (rng.uniform(sr[0] + 0.5, sr[2] - 0.5), rng.uniform(sr[1] + 0.5, sr[3] - 0.5))

    out = {}
    for tag, sp, objs in (("treatment", spec_t, objs_t), ("control", spec_c, objs_c)):
        raw = _build_variant(sp, L, objs, cell, seed)
        free = _keep_start_component(raw, start_xz, cell)       # 事后修复
        if free is None:
            return None
        # 修复不得截肢：每个房间都必须基本保留下来，否则两臂差的就不是"那一处"了
        for rid, rect in L.rects.items():
            i0, i1 = _cell_range(rect[0], rect[2], cell, free.shape[0])
            j0, j1 = _cell_range(rect[1], rect[3], cell, free.shape[1])
            keep = float(free[i0:i1, j0:j1].sum())
            tot = float(raw[i0:i1, j0:j1].sum())
            if tot < 1 or keep / tot < MIN_ROOM_KEEP:
                return None
        pf = GridPathfinder(free, cell=cell, origin=(0.0, 0.0), y=0.0, seed=seed)
        if not pf.is_navigable((start_xz[0], 0.0, start_xz[1])):
            return None
        tc = sp["task"]["target_category"]
        tgt = []
        objs_v = []
        for o in objs:
            ap = _access_point(free, o["center_xz"], cell)
            if o["category"] == tc and ap is None:
                return None            # 目标够不着 → 丢弃这个世界
            o = dict(o)
            # `access_xz` = 从哪儿能"看见"它。语义特征与检测**都用它**，
            # 因为射向家具中心的视线必然穿过家具自身的实体，永远判为遮挡
            # （首版实测：M1 谓词 `chosen_nearby_seen_categories contains couch`
            #   在 626 次决策里命中 0 次，就是这么来的）。
            o["access_xz"] = ap if ap is not None else o["center_xz"]
            objs_v.append(o)
            if o["category"] == tc:
                tgt.append(ap)
        objs = objs_v
        if not tgt:
            return None
        s3 = np.array([start_xz[0], 0.0, start_xz[1]], dtype=np.float32)
        best = np.inf
        best_t = None
        for t in tgt:
            g, _ = pf.geodesic(s3, np.array([t[0], 0.0, t[1]], dtype=np.float32))
            if np.isfinite(g) and g < best:
                best, best_t = g, t
        if best_t is None or not (min_geodesic <= best <= max_geodesic):
            return None
        out[tag] = {
            "variant": tag, "seed": int(seed), "spec_id": spec_t["spec_id"],
            "pf": pf, "free": free, "cell": cell,
            "rooms": {k: [float(x) for x in v] for k, v in L.rects.items()},
            "doors": {"|".join(sorted(k)): [float(x) for x in v] for k, v in L.doors.items()
                      if any({c["a"], c["b"]} == set(k) for c in sp["layout"].get("connections", []))},
            "objects": objs,
            "target_category": tc,
            "targets_xz": tgt,
            "start_xz": [float(start_xz[0]), float(start_xz[1])],
            "nearest_target_xz": best_t,
            "oracle_geodesic_m": float(best),
            "extent_m": [float(W), float(H)],
        }
    return out


def generate_pairs(spec, n_pairs, seed0=0, cell=CELL, max_attempts_mult=8, verbose=False):
    """采样直到拿到 n_pairs 对合格世界。丢弃率高是正常的（一个世界毫秒级）。"""
    pairs, seed, attempts = [], int(seed0), 0
    while len(pairs) < n_pairs and attempts < n_pairs * max_attempts_mult:
        attempts += 1
        p = build_pair(spec, seed, cell=cell)
        seed += 1
        if p is not None:
            pairs.append(p)
    if verbose:
        print("  generate_pairs: %d/%d 对，尝试 %d 次（丢弃率 %.0f%%）"
              % (len(pairs), n_pairs, attempts, 100.0 * (1 - len(pairs) / max(attempts, 1))))
    return pairs


def load_spec(path):
    with open(path) as fh:
        return validate_spec(json.load(fh))
