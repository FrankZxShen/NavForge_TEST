#!/usr/bin/env python3
"""AI2-THOR implementation of the :mod:`intervene_api` contract.

The simulator is the source of truth for object operations and reachable points.
Geodesics are computed on the latest ``GetReachablePositions`` grid so runtime
objects participate in the path calculation even though Unity's baked NavMesh
does not change after an object is spawned.
"""

from __future__ import annotations

import heapq

import numpy as np

from .intervene_api import InterveneBackend


_CATEGORY_TO_THOR = {
    "alarm_clock": "AlarmClock",
    "alarmclock": "AlarmClock",
    "armchair": "ArmChair",
    "bed": "Bed",
    "chair": "Chair",
    "dining_table": "DiningTable",
    "lamp": "FloorLamp",
    "mug": "Mug",
    "sink": "Sink",
    "sofa": "Sofa",
    "table": "DiningTable",
    "television": "Television",
    "toilet": "Toilet",
    # Contract-only obstacle: use a large, collidable household asset.
    "wall_block": "DiningTable",
}


def _vec3(value):
    if isinstance(value, dict):
        return [float(value[k]) for k in ("x", "y", "z")]
    a = np.asarray(value, dtype=float).reshape(-1)
    if len(a) < 3:
        raise ValueError("expected xyz position, got %r" % (value,))
    return [float(a[0]), float(a[1]), float(a[2])]


def _dict3(value):
    x, y, z = _vec3(value)
    return {"x": x, "y": y, "z": z}


def _thor_type(category):
    raw = str(category).strip()
    key = raw.lower().replace("-", "_").replace(" ", "_")
    if key in _CATEGORY_TO_THOR:
        return _CATEGORY_TO_THOR[key]
    # Preserve an already canonical AI2-THOR object type.
    return "".join(part[:1].upper() + part[1:] for part in key.split("_") if part)


class ThorBackend(InterveneBackend):
    """RoboTHOR-backed paired-intervention environment."""

    kind = "thor"
    can_render = True
    # RoboTHOR's player build has scene assets but no runtime prefab catalog for
    # Toilet. AlarmClock is present and pickupable in every challenge scene.
    conformance_spawn_category = "AlarmClock"

    def __init__(self, width=512, height=512, hfov=120.0, grid_size=0.25,
                 visibility_distance=5.0, asset_directory=None,
                 **controller_kwargs):
        self.width = int(width)
        self.height = int(height)
        self.hfov = float(hfov)
        self.grid_size = float(grid_size)
        self.visibility_distance = float(visibility_distance)
        # Holodeck scenes reference Objaverse runtime assets.  Keeping hook
        # construction inside the backend preserves the intervene_api boundary:
        # callers pass only a directory and never import simulator internals.
        self.asset_directory = asset_directory
        self.controller_kwargs = dict(controller_kwargs)
        self.controller = None
        self.scene_id = None
        self._reachable_raw = np.empty((0, 3), dtype=np.float32)
        self._reachable = np.empty((0, 3), dtype=np.float32)
        self._grid = {}
        self._spawned = {}
        self._next_id = 0
        self._house = None
        self.last_error = ""

    # ------------------------------------------------------------------
    def _event_ok(self, event):
        return bool(event.metadata.get("lastActionSuccess", False))

    def _error(self, event):
        return str(event.metadata.get("errorMessage") or "unknown AI2-THOR error")

    def _step(self, **action):
        if self.controller is None:
            raise RuntimeError("THOR scene is not loaded")
        return self.controller.step(**action)

    def load(self, scene_id):
        from ai2thor.controller import Controller

        self.close()
        # ★ 2026-08-11：`scene` 可以是内置场景名（RoboTHOR），**也可以是一整个 house dict**
        #   （ProcTHOR-10k 走 `prior.load_dataset` 拿到的就是 dict）。原来无条件 str()
        #   会把 dict 变成字符串，ProcTHOR 那条路直接死在这里。
        scene_arg = scene_id if isinstance(scene_id, dict) else str(scene_id)
        args = dict(
            scene=scene_arg,
            width=self.width,
            height=self.height,
            fieldOfView=self.hfov,
            gridSize=self.grid_size,
            visibilityDistance=self.visibility_distance,
            renderDepthImage=True,
            renderInstanceSegmentation=True,
        )
        if self.asset_directory:
            try:
                from ai2thor.hooks.procedural_asset_hook import ProceduralAssetHookRunner
            except ImportError as exc:
                raise RuntimeError(
                    "Holodeck asset loading requires ProceduralAssetHookRunner: %s"
                    % exc)
            args["action_hook_runner"] = ProceduralAssetHookRunner(
                asset_directory=self.asset_directory,
                asset_symlink=True,
                verbose=False)
        args.update(self.controller_kwargs)
        self.controller = Controller(**args)
        self._house = scene_id if isinstance(scene_id, dict) else None
        self.scene_id = (scene_id.get("id") or scene_id.get("scene")
                         or "procthor_house") if isinstance(scene_id, dict) else str(scene_id)
        self._spawned = {}
        self._next_id = 0
        self.rebuild_nav()
        meta = self.controller.last_event.metadata
        return bool(meta.get("lastActionSuccess", True)) and len(self._reachable) > 0

    def room_spawn_points(self, room_types, per_room):
        """Return reachable anchors inside requested ProcTHOR room polygons."""
        if not isinstance(self._house, dict):
            return {}

        def norm(value):
            return str(value or "").casefold().replace("livingroom", "living room")

        def inside(x, z, polygon):
            hit = False
            j = len(polygon) - 1
            for i in range(len(polygon)):
                xi, zi = float(polygon[i]["x"]), float(polygon[i]["z"])
                xj, zj = float(polygon[j]["x"]), float(polygon[j]["z"])
                if ((zi > z) != (zj > z)):
                    cross = (xj - xi) * (z - zi) / (zj - zi) + xi
                    if x < cross:
                        hit = not hit
                j = i
            return hit

        out = {}
        for requested in room_types:
            key = norm(requested)
            polygons = [r.get("floorPolygon") or []
                        for r in self._house.get("rooms", [])
                        if norm(r.get("roomType")) == key]
            eligible = [p for p in self._reachable
                        if any(len(poly) >= 3 and inside(float(p[0]), float(p[2]), poly)
                               for poly in polygons)]
            if eligible:
                take = np.linspace(0, len(eligible) - 1, int(per_room),
                                   dtype=int).tolist()
                out[key] = [eligible[i].tolist() for i in take]
            else:
                out[key] = []
        return out

    # ------------------------------------------------------------------
    def _blocking_overlays(self):
        return [r for r in self._spawned.values() if r.get("blocking")]

    def rebuild_nav(self):
        event = self._step(action="GetReachablePositions", gridSize=self.grid_size)
        if not self._event_ok(event):
            raise RuntimeError("GetReachablePositions failed: %s" % self._error(event))
        points = np.asarray([_vec3(p) for p in (event.metadata.get("actionReturn") or [])],
                            dtype=np.float32)
        if points.size == 0:
            self._reachable_raw = np.empty((0, 3), dtype=np.float32)
            self._reachable = self._reachable_raw.copy()
            self._grid = {}
            return False
        points = points.reshape((-1, 3))
        self._reachable_raw = points

        # GetReachablePositions is collision-aware.  Keep an explicit overlay as
        # a conservative guard for builds whose dynamic objects do not refresh it.
        keep = np.ones(len(points), dtype=bool)
        for rec in self._blocking_overlays():
            p = np.asarray(rec["position"], dtype=float)
            radius = float(rec.get("radius", 0.65))
            keep &= np.linalg.norm(points[:, [0, 2]] - p[[0, 2]], axis=1) > radius
        self._reachable = points[keep]
        self._grid = {}
        for idx, p in enumerate(self._reachable):
            key = (int(round(float(p[0]) / self.grid_size)),
                   int(round(float(p[2]) / self.grid_size)))
            self._grid[key] = idx
        return len(self._reachable) > 0

    def reachable(self):
        return self._reachable.copy()

    def _nearest_index(self, point):
        if len(self._reachable) == 0:
            return None
        p = np.asarray(_vec3(point), dtype=float)
        d2 = np.sum((self._reachable[:, [0, 2]] - p[[0, 2]]) ** 2, axis=1)
        idx = int(np.argmin(d2))
        if float(d2[idx]) > (1.6 * self.grid_size) ** 2:
            return None
        return idx

    def geodesic(self, a, b):
        ia, ib = self._nearest_index(a), self._nearest_index(b)
        if ia is None or ib is None:
            return float("inf")
        if ia == ib:
            return 0.0
        pa, pb = self._reachable[ia], self._reachable[ib]
        goal = (int(round(float(pb[0]) / self.grid_size)),
                int(round(float(pb[2]) / self.grid_size)))
        start = (int(round(float(pa[0]) / self.grid_size)),
                 int(round(float(pa[2]) / self.grid_size)))
        pq = [(0.0, start)]
        best = {start: 0.0}
        # RoboTHOR's grid agent advances along its current cardinal heading;
        # diagonal edges would cut through obstacle corners the agent cannot cross.
        moves = ((1, 0, 1.0), (-1, 0, 1.0),
                 (0, 1, 1.0), (0, -1, 1.0))
        while pq:
            dist, node = heapq.heappop(pq)
            if dist != best.get(node):
                continue
            if node == goal:
                return float(dist * self.grid_size)
            for dx, dz, cost in moves:
                nxt = (node[0] + dx, node[1] + dz)
                if nxt not in self._grid:
                    continue
                nd = dist + cost
                if nd < best.get(nxt, float("inf")):
                    best[nxt] = nd
                    heapq.heappush(pq, (nd, nxt))
        return float("inf")

    # ------------------------------------------------------------------
    def _metadata_objects(self):
        if self.controller is None:
            return []
        return list(self.controller.last_event.metadata.get("objects") or [])

    def _object_by_id(self, object_id):
        for obj in self._metadata_objects():
            if obj.get("objectId") == object_id:
                return obj
        return None

    def list_objects(self):
        physical_spawned = {r.get("physical_id") for r in self._spawned.values()}
        out = []
        for obj in self._metadata_objects():
            if obj.get("objectId") in physical_spawned:
                continue
            out.append({"id": obj.get("objectId"),
                        "category": obj.get("objectType"),
                        "position": _vec3(obj.get("position"))})
        out.extend({"id": oid, "category": rec["category"],
                    "position": list(rec["position"])}
                   for oid, rec in sorted(self._spawned.items()))
        return out

    def _floor_y_near(self, position):
        if len(self._reachable_raw) == 0:
            return float(_vec3(position)[1])
        p = np.asarray(_vec3(position), dtype=float)
        j = int(np.argmin(np.sum(
            (self._reachable_raw[:, [0, 2]] - p[[0, 2]]) ** 2, axis=1)))
        return float(self._reachable_raw[j, 1])

    def _refresh_physical_ids(self):
        """Object ids encode position, so TeleportObject can change the id."""
        objects = self._metadata_objects()
        used = set()
        for rec in self._spawned.values():
            want = np.asarray(rec.get("actual_position", rec["position"]), dtype=float)
            candidates = [o for o in objects
                          if o.get("objectType") == rec.get("physical_type")
                          and o.get("objectId") not in used]
            if not candidates:
                continue
            obj = min(candidates, key=lambda o: float(np.linalg.norm(
                np.asarray(_vec3(o["position"])) - want)))
            rec["physical_id"] = str(obj["objectId"])
            used.add(rec["physical_id"])

    def _duplicate_at(self, object_type, position):
        """Duplicate a scene asset with SetObjectPoses, preserving all movable objects."""
        objects = self._metadata_objects()
        templates = [o for o in objects if o.get("objectType") == object_type]
        if not templates:
            raise RuntimeError("scene has no %s template to duplicate" % object_type)
        template = templates[0]
        poses = [{"objectName": o["name"], "position": o["position"],
                  "rotation": o["rotation"]}
                 for o in objects if o.get("moveable") or o.get("pickupable")]
        pos = _vec3(position)
        template_floor = self._floor_y_near(template["position"])
        y_offset = float(template["position"]["y"]) - template_floor
        actual = [pos[0], pos[1] + y_offset, pos[2]]
        poses.append({"objectName": template["name"],
                      "position": _dict3(actual),
                      "rotation": template["rotation"]})
        event = self._step(action="SetObjectPoses", objectPoses=poses,
                           placeStationary=True)
        if not self._event_ok(event):
            raise RuntimeError("SetObjectPoses failed: %s" % self._error(event))

        assigned = {r.get("physical_id") for r in self._spawned.values()}
        candidates = [o for o in self._metadata_objects()
                      if o.get("objectType") == object_type
                      and o.get("objectId") not in assigned]
        if not candidates:
            raise RuntimeError("SetObjectPoses reported success but no duplicate appeared")
        obj = min(candidates, key=lambda o: float(np.linalg.norm(
            np.asarray(_vec3(o["position"])) - np.asarray(actual))))
        return str(obj["objectId"]), actual, y_offset

    def spawn(self, category, position, blocking=True, radius=None, **kw):
        requested = str(category)
        object_type = _thor_type(requested)
        # Only the abstract blocker may use a physical proxy.  Semantic objects
        # such as toilet must match the requested THOR type or the call fails.
        candidates = [object_type]
        if requested.lower() == "wall_block":
            candidates = ["DiningTable", "Sofa", "ArmChair", "Chair"]
        last = None
        for candidate in candidates:
            try:
                physical_id, actual, y_offset = self._duplicate_at(candidate, position)
                last = None
                break
            except RuntimeError as exc:
                last = exc
        else:
            self.last_error = str(last or "no THOR proxy candidate for %s" % requested)
            return ""

        obj = self._object_by_id(physical_id)
        actual = _vec3(obj.get("position")) if obj else actual
        logical_id = "navforge_%s_%d" % (requested.lower(), self._next_id)
        self._next_id += 1
        base_radius = 0.85 if requested.lower() == "wall_block" else 0.35
        self._spawned[logical_id] = {
            "category": requested,
            "physical_type": candidate,
            "physical_id": physical_id,
            "position": _vec3(position),
            "actual_position": actual,
            "y_offset": float(y_offset),
            "blocking": bool(blocking),
            "radius": float(base_radius if radius is None else radius),
        }
        return logical_id

    def move(self, object_id, position):
        rec = self._spawned.get(object_id)
        if rec is None:
            # The contract permits moving an object returned by list_objects(),
            # not just one created in this session.  This is required for a
            # paired "move the target deeper" intervention when the target is a
            # static ProcTHOR fixture such as Toilet.
            obj = self._object_by_id(object_id)
            if obj is None:
                return False
            pos = _vec3(position)
            event = self._step(action="TeleportObject", objectId=object_id,
                               positions=[_dict3(pos)],
                               rotation=obj.get("rotation") or {"x": 0, "y": 0, "z": 0},
                               forceAction=True, forceKinematic=True,
                               allowTeleportOutOfHand=True, makeUnbreakable=True)
            if not self._event_ok(event):
                self.last_error = self._error(event)
                return False
            return True
        pos = _vec3(position)
        actual = [pos[0], pos[1] + float(rec.get("y_offset", 0.0)), pos[2]]
        event = self._step(action="TeleportObject", objectId=rec["physical_id"],
                           positions=[_dict3(actual)], rotation={"x": 0, "y": 0, "z": 0},
                           forceAction=True, forceKinematic=True,
                           allowTeleportOutOfHand=True, makeUnbreakable=True)
        if not self._event_ok(event):
            self.last_error = self._error(event)
            return False
        rec["position"] = pos
        rec["actual_position"] = actual
        self._refresh_physical_ids()
        return True

    def remove(self, object_id):
        rec = self._spawned.get(object_id)
        if rec is None:
            return False
        # A later SetObjectPoses call can rewrite ids of earlier duplicates.
        self._refresh_physical_ids()
        # RoboTHOR 5.0 can hang indefinitely when RemoveFromScene targets an
        # object duplicated by SetObjectPoses. DisableObject removes rendering,
        # collisions and metadata immediately, which is the contract's required
        # observable behavior and remains recoverable during debugging.
        event = self._step(action="DisableObject", objectId=rec["physical_id"])
        if not self._event_ok(event):
            self.last_error = self._error(event)
            return False
        del self._spawned[object_id]
        return True

    # ------------------------------------------------------------------
    def render(self, pos, yaw):
        p = _vec3(pos)
        event = self._step(action="TeleportFull", x=p[0], y=p[1], z=p[2],
                           rotation={"x": 0, "y": float(yaw), "z": 0},
                           horizon=0.0, standing=True, forceAction=True)
        if not self._event_ok(event):
            raise RuntimeError("TeleportFull failed: %s" % self._error(event))
        return {"rgb": np.asarray(event.frame),
                "depth": np.asarray(event.depth_frame),
                "seg": np.asarray(event.instance_segmentation_frame),
                "synthetic": False,
                "fov": event.metadata.get("fov")}

    def semantic_objects(self):
        out = {}
        physical_spawned = {r.get("physical_id") for r in self._spawned.values()}
        for obj in self._metadata_objects():
            oid = obj.get("objectId")
            if not oid or oid in physical_spawned:
                continue
            out[str(oid)] = {"category": obj.get("objectType"),
                             "center": _vec3(obj.get("position"))}
        for oid, rec in self._spawned.items():
            out[oid] = {"category": rec["category"],
                        "center": list(rec["position"]),
                        "physical_id": rec["physical_id"],
                        "physical_type": rec["physical_type"]}
        return out

    def close(self):
        if self.controller is not None:
            try:
                self.controller.stop()
            finally:
                self.controller = None
                self._house = None
