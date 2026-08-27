#!/usr/bin/env python3
"""**世界干预适配层** —— 一套契约，两个可互换的后端（THOR / SPEAR），外加一个离线 stub。

# 为什么要这一层

PI 2026-08-10 定的方向：**内环不造房子，改物体**（`GOALS.md` D10-a）。
依据是 EXP-042 的实测 —— 从零生成两栋房子做对比，干预式效应量 **0.54–0.55**
< 观察式 **0.71–0.77**（门限 0.65，n=7031，p=1e-9）。**从零生成是最脏的干预**，
同一栋房子开/关旋钮的**配对干预**才干净。

而"改物体"这件事，两个栈都能做，且各有各的强项：

| | **THOR 后端** | **SPEAR 后端** |
|---|---|---|
| 底座 | RoboTHOR 60+15 栋**内置固定**场景 | Infinigen **参数化生成**的场景 |
| 起步成本 | `pip install ai2thor`，秒级 | 要 UE5.5 + SPEAR + Infinigen 全栈 |
| `objectType` | 真枚举（Bed / Toilet / Television） | Infinigen 工厂名 → 类别映射 |
| 房型可控 | ❌ 固定公寓，**造不出"两卧一卫"** | ✅ **参数化户型是它的强项** |
| 纹理 | 风格化 | 更接近真实 |
| 已验证 | 卡 36/37：910/442 样本、12 闸门全过 | W26/W29：navmesh 1500/1500、契约 8/8 |

**两者互补，谁先通谁当主力，另一个当增量实验臂。**（PI 2026-08-10）
所以上层（旋钮编译 / 配对验收 / 证据包）**不许直接 import 任何一个仿真器**，
一律走本模块 —— 和 `pathfinder_api.py` 当初把 habitat 隔开是同一个理由。

# 契约（9 个方法，两个后端都必须实现）

    load(scene_id)                  加载底座场景
    reachable()                     -> (N,3) 可达点
    geodesic(a, b)                  -> float（inf 表示不可达）
    list_objects()                  -> [{id, category, position}]
    spawn(category, position, ...)  -> object_id
    move(object_id, position)       -> bool
    remove(object_id)               -> bool
    render(pos, yaw)                -> {rgb, depth, seg}
    semantic_objects()              -> {id: {category, center}}   **必须含 spawn 出来的**

⚠ **`semantic_objects()` 必须把 spawn 的物体算进去。** 这是卡 37 踩过的坑：
`ue_bridge.get_semantic_objects()` 读的是磁盘上的静态 `geom_<scene>.csv`，
新 spawn 的物体永远不在里面 —— 于是"放了个马桶"这件事下游完全看不见。

⚠ **navmesh 时序**：SPEAR 那边 `SimEnv.__init__` 是**先 spawn 再 build navmesh**
（`ue_bridge.py:83-84`），所以干预天然被 Recast 碾进去，**不需要动态重建**。
THOR 那边物体是运行时放的，放完要重新问一次 `GetReachablePositions`。
本层用 `rebuild_nav()` 把这个差异吃掉。

# 用法

    python -m tools.stage_a.intervene_api --selftest              # stub 上跑全套契约
    python -m tools.stage_a.intervene_api --backend thor  --scene FloorPlan_Train1_1 --conformance
    python -m tools.stage_a.intervene_api --backend infinigen --scene M1 --conformance
    python -m tools.stage_a.intervene_api --backend spear --scene M1 --conformance

`--conformance` 是**两个后端共用的验收**。谁先全过谁当主力。
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

CONTRACT = ("load", "reachable", "geodesic", "list_objects", "spawn", "move",
            "remove", "rebuild_nav", "render", "semantic_objects")


# ===========================================================================
class InterveneBackend(object):
    """契约本身。后端继承它，未实现的方法抛 NotImplementedError。"""

    kind = "abstract"
    #: 后端能不能真渲图。stub 不能，`render` 返回合成图。
    can_render = False
    #: A category that the backend's bundled asset catalog can duplicate during
    #: conformance.  Backends may override this without weakening the semantic
    #: visibility check (RoboTHOR does not ship a spawnable Toilet prefab).
    conformance_spawn_category = "toilet"

    def load(self, scene_id):
        raise NotImplementedError

    def reachable(self):
        raise NotImplementedError

    def geodesic(self, a, b):
        raise NotImplementedError

    def list_objects(self):
        raise NotImplementedError

    def spawn(self, category, position, **kw):
        raise NotImplementedError

    def move(self, object_id, position):
        raise NotImplementedError

    def remove(self, object_id):
        raise NotImplementedError

    def rebuild_nav(self):
        """干预之后刷新可达图。SPEAR 侧是空操作（干预在 build 之前做）。"""
        return True

    def render(self, pos, yaw):
        raise NotImplementedError

    def semantic_objects(self):
        raise NotImplementedError

    def close(self):
        return None

    # --- 配对干预的公共实现（两个后端共用，别各写一份）---
    def apply_spec(self, spec):
        """把一条旋钮 spec 落成实际干预。返回 `{"added": [...], "moved": [...]}`。

        `spec` 只读 `generation_params` 里的闭合词表字段；出词表的键**忽略并记账**，
        不猜、不放行（和 `knob_dsl_semantic.validate_spec` 同一个纪律）。
        """
        gp = dict(spec.get("generation_params") or {})
        placebo = bool(spec.get("_placebo", False))
        # Card 41 operational placement knob.  It is deliberately outside the
        # generation vocabulary: only four pre-registered reachable-point
        # quantiles are legal, so curricula can select *where to intervene*
        # without opening a continuous parameter search.
        anchor_quantile = spec.get("_anchor_quantile")
        legal_quantiles = (0.2, 0.4, 0.6, 0.8)
        if anchor_quantile is not None:
            anchor_quantile = float(anchor_quantile)
            if not any(abs(anchor_quantile - q) < 1e-9 for q in legal_quantiles):
                raise ValueError("_anchor_quantile must be one of %s" %
                                 (legal_quantiles,))
        rec = {"added": [], "moved": [], "ignored_keys": [],
               "spawn_failures": [], "placebo": placebo,
               "placement_basis": "deterministic quantiles of backend reachable()",
               "anchor_quantile": anchor_quantile}
        known = {"distractor_near_frontier", "target_deeper",
                 "visible_non_target_categories", "distinct_room_types",
                 "furniture_per_room_min", "target_room_association", "n_worlds"}
        for k in gp:
            if k not in known:
                rec["ignored_keys"].append(k)

        # Compile the closed generation vocabulary into actual contract calls.
        # The upper layer deliberately knows nothing about THOR/SPEAR.  Categories
        # are selected only from list_objects(), because both real backends can
        # duplicate only assets already present in the loaded base world.
        points = np.asarray(self.reachable(), dtype=float)
        objects = self.list_objects()
        structural = ("floor", "wall", "ceiling", "door", "window", "room")
        categories = sorted({str(o.get("category", "")) for o in objects
                             if o.get("category") and not any(
                                 token in str(o.get("category", "")).casefold()
                                 for token in structural)})
        if points.ndim != 2 or points.shape[0] == 0 or not categories:
            rec["compile_error"] = "loaded world has no reachable points or spawnable categories"
            return rec

        preferred = ["AlarmClock", "Apple", "BaseballBat", "BasketBall", "Bowl",
                     "GarbageCan", "HousePlant", "Laptop", "Mug", "SprayBottle",
                     "Television", "Vase", "Bed", "Sofa", "Sink", "Toilet"]
        neutral = ["Chair", "Bottle", "Book", "DeskLamp", "Painting", "Pillow",
                   "RemoteControl", "TableTopDecor", "TeddyBear", "Box"]
        first = neutral if placebo else preferred
        category_lookup = {c.casefold(): c for c in categories}
        chosen_pool = [category_lookup[c.casefold()] for c in first
                       if c.casefold() in category_lookup]
        chosen_pool.extend(c for c in categories if c not in chosen_pool)

        n_distractors = (int(gp.get("visible_non_target_categories", 0))
                         if gp.get("distractor_near_frontier") else 0)
        room_types = list(gp.get("distinct_room_types") or [])
        per_room = int(gp.get("furniture_per_room_min", 0)) if room_types else 0
        requested_signature = len(room_types) * per_room
        n_target = int(bool(gp.get("target_deeper") or gp.get("target_room_association")))
        # Targets already exist in the selected ProcTHOR houses.  Moving that
        # actual instance is a more faithful intervention than duplicating a
        # second "target proxy" (and THOR cannot duplicate some static types,
        # notably Toilet).  Spawn budget therefore covers distractors/signature
        # objects only; treatment and placebo each move one existing target.
        # A backend may expose room-aware reachable anchors without expanding
        # the public 10-method contract.  ProcTHOR does; generic/stub backends
        # retain deterministic whole-world anchors for conformance development.
        room_slots = []
        room_provider = getattr(self, "room_spawn_points", None)
        if room_types and callable(room_provider):
            room_points = room_provider(room_types, per_room)
            for room in room_types:
                norm_room = str(room).casefold().replace("livingroom", "living room")
                for p in room_points.get(norm_room, []):
                    room_slots.append((norm_room, list(p)))
            missing_rooms = [str(r) for r in room_types
                             if not room_points.get(
                                 str(r).casefold().replace("livingroom", "living room"))]
            rec["room_constraints"] = {
                "requested": room_types, "missing": missing_rooms,
                "placement": "inside ProcTHOR room floor polygons"}
        else:
            missing_rooms = []
            room_slots = [(str(room), None) for room in room_types
                          for _ in range(per_room)]
            if room_types:
                rec["room_constraints"] = {
                    "requested": room_types, "missing": [],
                    "placement": "backend has no room polygon provider; global anchors"}
        n_signature = len(room_slots)
        n_spawn = n_distractors + n_signature
        rec["requested"] = {"distractor_spawns": n_distractors,
                            "room_signature_spawns": requested_signature,
                            "target_spawns": 0,
                            "total_spawns": n_distractors + requested_signature,
                            "move_operations": n_target,
                            "distinct_room_types": room_types}
        if n_spawn == 0 and n_target == 0:
            return rec

        # Spread actions throughout the same base house; treatment and placebo
        # use identical anchors and action counts, changing only categories.
        if anchor_quantile is None:
            ids = np.linspace(0, len(points) - 1, n_distractors + n_target,
                              dtype=int).tolist()
        else:
            spawn_index = int(round(anchor_quantile * (len(points) - 1)))
            deep_index = int(round((1.0 - anchor_quantile) * (len(points) - 1)))
            ids = ([spawn_index] * n_distractors) + ([deep_index] * n_target)
            rec["placement_basis"] = (
                "pre-registered reachable quantile %.1f; mirrored target anchor"
                % anchor_quantile)
        global_anchors = [points[i].tolist() for i in ids]
        spawn_anchors = list(global_anchors[:n_distractors])
        fallback_ids = np.linspace(0, len(points) - 1, max(n_signature, 1),
                                   dtype=int).tolist()
        for i, (_room, point) in enumerate(room_slots):
            spawn_anchors.append(point if point is not None
                                 else points[fallback_ids[i]].tolist())
        deep_anchor = (global_anchors[-1] if n_target else points[-1].tolist())
        # Treatment changes the task-relevant target; placebo moves a neutral
        # category selected through derive_placebo at the orchestration layer.
        target_name = str(spec.get("_target_category")
                          or ("Chair" if placebo else "Toilet"))
        target_category = category_lookup.get(target_name.casefold())
        rec["target_category"] = target_category
        room_preferences = {
            "bedroom": ["Bed", "AlarmClock", "Pillow"],
            "kitchen": ["Bowl", "Mug", "Apple"],
            "living room": ["Sofa", "Television", "HousePlant"],
            "office": ["Laptop", "DeskLamp", "Book"],
        }
        for i in range(n_spawn):
            room_pool = []
            if i < n_distractors or placebo:
                primary = chosen_pool[i % len(chosen_pool)]
            else:
                room, _point = room_slots[i - n_distractors]
                names = room_preferences.get(room, preferred)
                room_pool = [category_lookup[name.casefold()] for name in names
                             if name.casefold() in category_lookup]
                room_offset = sum(1 for prev, _ in room_slots[:i - n_distractors]
                                  if prev == room)
                wanted = names[room_offset % len(names)]
                primary = category_lookup.get(wanted.casefold(),
                                              chosen_pool[i % len(chosen_pool)])
            candidates = ([primary]
                          + [c for c in room_pool if c != primary]
                          + [c for c in chosen_pool
                             if c != primary and c not in room_pool])
            # Runtime duplication is asset-dependent: e.g. a static painting
            # may fail while a pickupable book succeeds.  Retry *at the same
            # anchor* within the arm's closed category pool.  Thus a failed
            # prefab never silently makes treatment/placebo realized budgets
            # unequal, and no house is selected or rejected for the outcome.
            for category in candidates:
                oid = self.spawn(category, spawn_anchors[i], blocking=False)
                if oid:
                    row = {"id": oid, "category": category,
                           "position": spawn_anchors[i], "slot": i}
                    rec["added"].append(row)
                    break
                rec["spawn_failures"].append({"category": category,
                                              "position": spawn_anchors[i],
                                              "slot": i})

        # Move an existing target one metre toward a deterministic deep anchor.
        # Fixed displacement makes treatment/placebo physical strength exactly
        # comparable while their semantic category differs.
        current_objects = self.list_objects()
        target_options = [o for o in current_objects
                          if str(o.get("category", "")).casefold()
                          == str(target_category or "").casefold()]
        if n_target and target_options:
            target = target_options[0]
            source = np.asarray(target["position"], dtype=float)
            deep = np.asarray(deep_anchor, dtype=float)
            direction = deep[[0, 2]] - source[[0, 2]]
            norm = float(np.linalg.norm(direction))
            if norm < 1e-9:
                direction = np.asarray([1.0, 0.0])
                norm = 1.0
            destination = source.copy()
            destination[[0, 2]] += direction / norm
            destination = destination.tolist()
            if self.move(target["id"], destination):
                rec["moved"].append({"id": target["id"],
                                     "category": target["category"],
                                     "from": source.tolist(), "to": destination,
                                     "distance": float(np.linalg.norm(
                                         source[[0, 2]]
                                         - np.asarray(destination)[[0, 2]]))})
        self.rebuild_nav()
        rec["realized"] = {"n_added": len(rec["added"]),
                           "n_moved": len(rec["moved"]),
                           "n_spawn_failures": len(rec["spawn_failures"])}
        return rec


# ===========================================================================
class StubBackend(InterveneBackend):
    """**纯 Python 的合成后端** —— 没有任何仿真器依赖。

    存在的理由和 `pathfinder_api.GridPathfinder` 一样：让上层（旋钮编译、
    配对验收、证据包、闸门）能在 mac 上离线开发和自测，**再原样换成真后端**。
    栅格是 `cell` 米一格的自由平面，障碍物挡路。
    """

    kind = "stub"
    can_render = False

    def __init__(self, w=12.0, h=8.0, cell=0.25, seed=0):
        self.w, self.h, self.cell = float(w), float(h), float(cell)
        self._rng = np.random.default_rng(seed)
        self._objs = {}
        self._next = 0
        self._scene = None

    def load(self, scene_id):
        self._scene = scene_id
        self._objs, self._next = {}, 0
        for c in ("bed", "table", "chair", "lamp", "sink", "sofa", "toilet"):
            self.spawn(c, self._rand_pos(), blocking=False)
        return True

    def _rand_pos(self):
        return [float(self._rng.uniform(0.5, self.w - 0.5)), 0.0,
                float(self._rng.uniform(0.5, self.h - 0.5))]

    def reachable(self):
        xs = np.arange(self.cell, self.w, self.cell)
        zs = np.arange(self.cell, self.h, self.cell)
        pts = np.array([[x, 0.0, z] for x in xs for z in zs])
        blk = [o for o in self._objs.values() if o["blocking"]]
        if blk:
            keep = np.ones(len(pts), dtype=bool)
            for o in blk:
                d = np.linalg.norm(pts[:, [0, 2]] - np.array(o["position"])[[0, 2]], axis=1)
                keep &= d > o["radius"]
            pts = pts[keep]
        return pts

    def geodesic(self, a, b):
        """A* 的廉价替身：直线距离；被挡住就绕一个固定罚项，全挡死返回 inf。"""
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = float(np.linalg.norm(a[[0, 2]] - b[[0, 2]]))
        pen, n = 0.0, 24
        for t in np.linspace(0, 1, n):
            p = a + (b - a) * t
            for o in self._objs.values():
                if not o["blocking"]:
                    continue
                if np.linalg.norm(p[[0, 2]] - np.array(o["position"])[[0, 2]]) < o["radius"]:
                    pen += 2.0 * o["radius"]
        if pen > 6.0 * d + 1.0:
            return float("inf")
        return d + pen

    def list_objects(self):
        return [{"id": k, "category": v["category"], "position": v["position"]}
                for k, v in sorted(self._objs.items())]

    def spawn(self, category, position, blocking=True, radius=0.35, **kw):
        oid = "%s_%d" % (category, self._next)
        self._next += 1
        self._objs[oid] = {"category": str(category), "position": list(position),
                           "blocking": bool(blocking), "radius": float(radius)}
        return oid

    def move(self, object_id, position):
        if object_id not in self._objs:
            return False
        self._objs[object_id]["position"] = list(position)
        return True

    def remove(self, object_id):
        return self._objs.pop(object_id, None) is not None

    def render(self, pos, yaw):
        """合成图：不是真渲染，只保证形状/dtype 对，让上层能跑通。"""
        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        rgb[:, :, 0] = int(64 + 32 * math.cos(yaw)) % 256
        return {"rgb": rgb, "depth": np.ones((64, 64), np.float32),
                "seg": np.zeros((64, 64), np.uint8), "synthetic": True}

    def semantic_objects(self):
        return {k: {"category": v["category"], "center": v["position"]}
                for k, v in self._objs.items()}


# ===========================================================================
def get_backend(name, **kw):
    """`stub` / `thor` / `infinigen` / `spear`。真后端**延迟 import**，缺依赖时报人话。"""
    n = (name or "stub").lower()
    if n == "stub":
        return StubBackend(**kw)
    if n == "thor":
        try:
            from .intervene_thor import ThorBackend           # noqa: F401
        except ImportError as e:                              # noqa: BLE001
            raise RuntimeError(
                "THOR 后端未就绪（%s）。先 `pip install ai2thor` 并跑通\n"
                "  python -m tools.stage_a.intervene_api --backend thor "
                "--scene FloorPlan_Train1_1 --conformance" % e)
        return ThorBackend(**kw)
    if n == "infinigen":
        # Infinigen **静态基座**：不需要 UE/SPEAR，mac 可跑。
        # 角色见 GOALS §5.1 D10-a：「一次性造出底座场景池，之后在其上做配对干预」。
        from .intervene_infinigen import InfinigenBackend          # noqa: F401
        return InfinigenBackend(**kw)
    if n == "spear":
        try:
            from .intervene_spear import SpearBackend         # noqa: F401
        except ImportError as e:                              # noqa: BLE001
            raise RuntimeError(
                "SPEAR 后端未就绪（%s）。需要 UE5.5 + SPEAR + 已导入的 Infinigen 关卡；\n"
                "  参考 code/sim/ue_bridge.py（W29 契约验收 8/8）与 "
                "cards/UBUNTU_RUN_CARD_38A_2026-08-10.md（冒烟八条）" % e)
        return SpearBackend(**kw)
    raise ValueError("未知后端 %r（可选 stub / thor / infinigen / spear）" % name)


# ===========================================================================
def conformance(env, scene_id, verbose=True):
    """**两个后端共用的验收。** 谁先全过谁当主力，另一个当增量实验臂。

    十条，每一条都对应上层真实要用到的能力；**不测渲染质量**（那是
    `check_navdataset` 的活），只测"干预这件事做不做得了、下游看不看得见"。
    """
    r = {}

    r["load"] = bool(env.load(scene_id))

    pts = np.asarray(env.reachable())
    r["reachable_nonempty"] = pts.shape[0] > 0

    if pts.shape[0] >= 2:
        i, j = 0, pts.shape[0] // 2
        d = env.geodesic(pts[i], pts[j])
        r["geodesic_finite"] = math.isfinite(d) and d > 0
    else:
        r["geodesic_finite"] = False

    objs0 = env.list_objects()
    r["list_objects_nonempty"] = len(objs0) > 0
    r["objects_have_category"] = all(o.get("category") for o in objs0)

    # --- 干预三件套 ---
    pos = list(pts[len(pts) // 3]) if pts.shape[0] else [0.0, 0.0, 0.0]
    spawn_category = str(getattr(env, "conformance_spawn_category", "toilet"))
    sem_before = env.semantic_objects()            # ★ 必须在 spawn **之前**取
    oid = env.spawn(spawn_category, pos)
    r["spawn"] = bool(oid)

    env.rebuild_nav()
    sem = env.semantic_objects()
    # ★ 卡 37 的坑：spawn 的物体必须出现在语义表里，否则下游完全看不见。
    #
    # ⚠ 2026-08-11 修：原来这里判的是"语义表里有没有这个**类别**"。
    #   那是空过的 —— THOR 后端把 spawn 实现为复制场景已有实例，
    #   `conformance_spawn_category="AlarmClock"`，而 FloorPlan_Train1_1
    #   **加载后未 spawn 时就已经有 1 个 AlarmClock** ⇒ 即使 spawn 完全不工作
    #   这条也 PASS。stub 上没暴露，只因为 stub 的 load() 不造 toilet。
    #   改成判**这一次 spawn 出来的那个 id**在不在表里，与类别选择无关。
    r["spawned_in_semantics"] = bool(oid) and (
        str(oid) in {str(k) for k in sem}
        or any(str(v.get("logical_id", "")) == str(oid) for v in sem.values()))
    # 附带记账：语义表条目数应当**净增**（能抓住"复制了但没登记"这一类）
    r["semantics_grew_after_spawn"] = len(sem) > len(sem_before)

    r["move"] = bool(env.move(oid, [pos[0] + 0.5, pos[1], pos[2]]))

    # --- 干预要能改变可达性（否则"干预"是装饰） ---
    #
    # ⚠ 2026-08-11 修：原来把 blocker 放在**两点直线的中点**。小公寓里那就是路径上
    #   （RoboTHOR 227 个可达点，过），但 10 房间的 ProcTHOR 大宅里绕得开
    #   —— 实测 d0=16.25 m 纹丝不动，判了个**假 FAIL**。
    #   改成放在**起点近旁**（沿 i→j 方向 2%），那必定在任何一条 i→j 路径上。
    if pts.shape[0] >= 2:
        on_path = list(pts[i] + (pts[j] - pts[i]) * 0.02)
        blocker = env.spawn("wall_block", on_path, blocking=True, radius=1.5)
        env.rebuild_nav()
        d2 = env.geodesic(pts[i], pts[j])
        r["intervention_changes_geodesic"] = (not math.isfinite(d2)) or d2 > d + 1e-6
        env.remove(blocker)
        env.rebuild_nav()
    else:
        r["intervention_changes_geodesic"] = False

    r["remove"] = bool(env.remove(oid))

    if verbose:
        print("=" * 76)
        print("干预契约验收 ｜ backend=%s ｜ scene=%s" % (env.kind, scene_id))
        print("-" * 76)
        for k, v in r.items():
            star = "★ " if k in ("spawned_in_semantics",
                                 "intervention_changes_geodesic") else "  "
            print("  [%s] %s%s" % ("PASS" if v else "FAIL", star, k))
        print("-" * 76)
        print("**%d/%d** —— %s" % (sum(r.values()), len(r),
                                   "可当主力后端" if all(r.values())
                                   else "**不可用作内环**，见上面 FAIL 项"))
        print("=" * 76)
    return r



def _not_vacuous_on_preexisting_category():
    """回归：底座里**本来就有**同类物体、且 spawn 是空操作时，这条检查必须判 FAIL。

    这正是 THOR 后端上发生过的事 —— 场景自带 1 个 AlarmClock，
    `conformance_spawn_category="AlarmClock"`，于是旧版判据无条件成立。
    """
    class _PreExisting(StubBackend):
        conformance_spawn_category = "toilet"

        def load(self, scene_id):
            StubBackend.load(self, scene_id)
            # 底座自带一个同类物体
            StubBackend.spawn(self, "toilet", [1.0, 0.0, 1.0], blocking=False)
            return True

        def spawn(self, category, position, **kw):     # 空操作，假装 spawn 成功
            return "fake_id_not_registered"

    r = conformance(_PreExisting(seed=3), "s", verbose=False)
    return r["spawned_in_semantics"] is False


# ---------------------------------------------------------------------------
def selftest():
    env = StubBackend(seed=1)
    r = conformance(env, "stub_scene", verbose=False)

    # 契约完整性：两个后端都必须实现这 10 个方法
    missing_stub = [m for m in CONTRACT if getattr(StubBackend, m, None) is
                    getattr(InterveneBackend, m, None) and m != "rebuild_nav"]

    # 配对纪律：同一底座、开/关两臂
    base = StubBackend(seed=2); base.load("s")
    trt = StubBackend(seed=2); trt.load("s")
    p = np.asarray(base.reachable())
    a, b = p[0], p[len(p) // 2]
    d_ctrl = base.geodesic(a, b)
    trt.spawn("blocker", list((a + b) / 2.0), blocking=True, radius=1.2)
    d_trt = trt.geodesic(a, b)

    # 出词表的键要被记账，不能静默放行
    rec = base.apply_spec({"generation_params": {"target_deeper": True,
                                                 "make_it_cooler": 3}})
    operational = {"generation_params": {"distractor_near_frontier": True,
                                           "visible_non_target_categories": 3,
                                           "target_deeper": True}}
    op_t = StubBackend(seed=7); op_t.load("paired")
    op_p = StubBackend(seed=7); op_p.load("paired")
    rec_t = op_t.apply_spec(operational)
    rec_p = op_p.apply_spec(dict(operational, _placebo=True))

    checks = [
        ("stub 过全部契约验收", all(r.values()), "%d/%d" % (sum(r.values()), len(r))),
        ("★ spawn 的物体出现在语义表里（卡 37 那个坑）",
         r["spawned_in_semantics"], True),
        ("★★ 该检查不靠「类别恰好已存在」过关（2026-08-11 修）",
         _not_vacuous_on_preexisting_category(), "ok"),
        ("★ 干预真的改变可达性（否则干预是装饰）",
         r["intervention_changes_geodesic"], True),
        ("契约方法 stub 都实现了", not missing_stub, missing_stub),
        ("配对：同 seed 两臂的对照测地一致",
         abs(StubBackend(seed=2).geodesic(a, b) - d_ctrl) < 1e-9, round(d_ctrl, 3)),
        ("配对：处理臂测地更长", d_trt > d_ctrl, (round(d_ctrl, 2), round(d_trt, 2))),
        ("★ 出闭合词表的键被记账，不静默放行",
         rec["ignored_keys"] == ["make_it_cooler"], rec["ignored_keys"]),
        ("★ apply_spec 真改同一底座：spawn + move 都落地",
         len(rec_t["added"]) == 3 and len(rec_t["moved"]) == 1,
         (len(rec_t["added"]), len(rec_t["moved"]))),
        ("处理/安慰剂同预算、同位置，只换干预类别",
         (len(rec_t["added"]) == len(rec_p["added"])
          and [x["position"] for x in rec_t["added"]]
          == [x["position"] for x in rec_p["added"]]
          and [x["category"] for x in rec_t["added"]]
          != [x["category"] for x in rec_p["added"]]),
         ([x["category"] for x in rec_t["added"]],
          [x["category"] for x in rec_p["added"]])),
        ("未知后端名报错", _raises(lambda: get_backend("nope")), "ok"),
        ("thor/spear 缺依赖时报人话（不是 ImportError 裸抛）",
         _friendly(lambda: get_backend("thor")) and _friendly(lambda: get_backend("spear")),
         "ok"),
        ("render 形状/dtype 对得上", (lambda o: o["rgb"].shape == (64, 64, 3)
                                and o["rgb"].dtype == np.uint8)(env.render([0, 0, 0], 0.0)),
         "ok"),
    ]
    ok = True
    for lab, g, got in checks:
        print("[%s] %-48s got=%s" % ("PASS" if g else "FAIL", lab, got))
        ok &= bool(g)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def _raises(fn):
    try:
        fn()
    except Exception:                                          # noqa: BLE001
        return True
    return False


def _friendly(fn):
    """缺依赖时应当抛 RuntimeError + 人话，而不是让 ImportError 冒到顶。"""
    try:
        fn()
        return True                                            # 装好了也算过
    except RuntimeError:
        return True
    except Exception:                                          # noqa: BLE001
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", default="stub",
                    choices=["stub", "thor", "infinigen", "spear"])
    ap.add_argument("--scene", default="stub_scene")
    ap.add_argument("--conformance", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()

    env = get_backend(a.backend)
    try:
        r = conformance(env, a.scene)
    finally:
        env.close()
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({"backend": a.backend, "scene": a.scene, "checks": r,
                       "n_pass": int(sum(r.values())), "n_total": len(r),
                       "usable_as_primary": bool(all(r.values()))}, fh,
                      ensure_ascii=False, indent=1)
        print("saved: %s" % a.out)
    return 0 if all(r.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
