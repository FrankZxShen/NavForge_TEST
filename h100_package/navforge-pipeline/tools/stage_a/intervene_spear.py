#!/usr/bin/env python3
"""SPEAR/UE implementation of the :mod:`intervene_api` contract.

What this is
============

The backend adapts ``code/sim/ue_bridge.py::SimEnv`` instead of introducing a
second navigation or rendering stack.  Coordinates at this boundary are Habitat
style metres ``[x, y_up, z]``; Recast, RGB, depth and object-id pixels all come
from the live UE world.

Honest boundaries
=================

* Runtime objects are visible, collidable UE cubes.  Their requested category is
  registered in the dynamic semantic table, but their appearance is still a
  proxy; category-specific asset duplication is not implemented here.
* Native Infinigen entries come from the static ``geom_<scene>.csv`` registry.
  They can be listed and rendered, but this first adapter cannot reliably map a
  CSV component name back to a unique live actor, so only objects spawned through
  this backend can be moved or removed.
* ``rebuild_nav()`` removes the ``Custom`` navigation build lock installed by
  ``SimEnv``, forces a bounded Recast rebuild, refreshes the sampled pool and
  component labels, then restores the lock.  A timeout raises loudly; the backend
  never reports success while retaining a known-stale navigation pool.

Two traps this module closes explicitly
========================================

1. ``SimEnv.get_semantic_objects()`` is backed by a static CSV.  Spawned objects
   are merged by logical id here, so ``spawned_in_semantics`` cannot pass merely
   because the base scene already contained the same category.
2. ``SimEnv._build_navmesh()`` ends with ``AddNavigationBuildLock(Custom)``.
   Calling ``Build`` again without removing that lock can leave a visually present
   blocker absent from Recast; the rebuild sequence below always unlocks first.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

from .intervene_api import CONTRACT, InterveneBackend, StubBackend, conformance


class SpearBackend(InterveneBackend):
    """Live UE/SPEAR paired-intervention backend."""

    kind = "spear"
    can_render = True
    conformance_spawn_category = "furniture"

    def __init__(self, user_config=None, out_dir=None, img_wh=512, nav_pool=3000,
                 rebuild_timeout_seconds=30.0):
        self.user_config = user_config or os.environ.get("SPEAR_USER_CONFIG", "")
        self.out_dir = out_dir or os.environ.get("NAVFORGE_OUT", "")
        self.img_wh = int(img_wh)
        self.nav_pool = int(nav_pool)
        self.rebuild_timeout_seconds = float(rebuild_timeout_seconds)
        self.scene_id = None
        self._env = None
        self._native = {}
        self._spawned = {}
        self._next_id = 0
        self._nav_dirty = False
        self._last_reachable_stats = {}
        self.last_error = ""

    def _require_env(self):
        if self._env is None:
            raise RuntimeError("SPEAR scene is not loaded; call load(scene_id) first")
        return self._env

    @staticmethod
    def _vec3(value):
        a = np.asarray(value, dtype=float).reshape(-1)
        if len(a) < 3:
            raise ValueError("expected xyz position, got %r" % (value,))
        return [float(a[0]), float(a[1]), float(a[2])]

    def load(self, scene_id):
        self.close()
        if not self.user_config:
            raise RuntimeError(
                "没有指定 SPEAR Editor 配置。请设置\n"
                "  export SPEAR_USER_CONFIG=<user_config_editor.yaml>")
        if not self.out_dir:
            raise RuntimeError(
                "没有指定 Infinigen 导出目录。请设置\n"
                "  export NAVFORGE_OUT=<含 geom_<scene>.csv 的目录>")
        try:
            from sim.ue_bridge import SimEnv
        except ImportError as exc:
            raise RuntimeError(
                "无法导入 code/sim/ue_bridge.py 或 SPEAR Python 包：%s。\n"
                "请从 repo/code 运行，并使用已安装 spear/spear_ext 的环境。" % exc)

        cfg = {"user_config": self.user_config,
               "out_dir": self.out_dir,
               "img_wh": self.img_wh,
               "nav_pool": self.nav_pool}
        self._env = SimEnv(scene_id=str(scene_id), cfg=cfg)
        self.scene_id = str(scene_id)
        self._native = {
            str(oid): {"category": str(obj.get("category", "")),
                       "center": self._vec3(obj.get("center", [0.0, 0.0, 0.0])),
                       "name": str(obj.get("name", ""))}
            for oid, obj in self._env.get_semantic_objects().items()
        }
        self._spawned = {}
        self._next_id = 0
        self._nav_dirty = False
        self._last_reachable_stats = {}
        self.last_error = ""
        return len(self._env._nav_pool) > 0

    def reachable(self):
        env = self._require_env()
        pool = np.asarray(env._nav_pool, dtype=np.float64)
        comp = np.asarray(env._comp, dtype=int).reshape(-1)
        if len(comp) != len(pool):
            raise RuntimeError("SPEAR navigation pool/component labels disagree")
        labels, counts = np.unique(comp[comp >= 0], return_counts=True)
        if not len(labels):
            raise RuntimeError("SPEAR navigation pool has no labelled component")
        main = int(labels[int(np.argmax(counts))])
        keep = comp == main
        main_pool = pool[keep]
        # ``_comp`` can over-merge when UE returns a partial path during its
        # repair pass.  Use the largest label to choose a representative seed,
        # then ask UE for points actually reachable from that seed.  This keeps
        # conformance endpoints in one live Recast component.
        seed = main_pool[np.argmin(np.linalg.norm(
            main_pool - main_pool.mean(axis=0), axis=1))]
        verified = np.asarray(env._reachable_from(
            seed, n=max(2, int(keep.sum())), radius_cm=8000.0), dtype=np.float64)
        if len(verified) < 2:
            raise RuntimeError("SPEAR main component reachable flood is empty")
        # RPC sampling is unseeded; impose a pre-intervention spatial order so
        # contract endpoint selection does not inherit random return ordering.
        verified = verified[np.lexsort((verified[:, 1], verified[:, 0]))]
        self._last_reachable_stats = {
            "total": int(len(pool)), "main": int(keep.sum()),
            "fraction": float(keep.mean()), "label": main,
            "verified": int(len(verified)),
        }
        return np.asarray([env._ext_m(p) for p in verified], dtype=np.float64)

    def _inside_blocking_proxy(self, position):
        p = np.asarray(self._vec3(position), dtype=float)
        for obj in self._spawned.values():
            # Only geometry that was both registered with UE navigation and
            # carried through a completed Recast build can justify this
            # endpoint rejection.  A Python-only object record is not proof.
            if (not obj["blocking"] or not obj.get("affects_navigation", True)
                    or not obj.get("nav_applied", False)):
                continue
            center = np.asarray(obj["position"], dtype=float)
            if np.linalg.norm(p[[0, 2]] - center[[0, 2]]) <= obj["radius"]:
                return True
        return False

    def _recast_path(self, a, b):
        """Ask live Recast about the exact external-frame endpoints.

        ``SimEnv.geodesic_distance`` deliberately snaps arbitrary callers to a
        random navigation sample pool.  That is useful for rollout recovery,
        but a pool refresh after an intervention would move the measurement
        endpoints and confound the before/after comparison.  Contract points
        originate from Recast itself, so querying those exact coordinates is
        both valid and stable across rebuilds.
        """
        env = self._require_env()
        start = env._ue_cm(self._vec3(a))[None, :].astype(np.float64)
        end = env._ue_cm(self._vec3(b))[None, :].astype(np.float64)
        try:
            with env._instance.begin_frame():
                paths = env._game.navigation_service.find_paths(
                    navigation_system=env._nav_sys,
                    navigation_data=env._nav_data,
                    num_paths=1, start_points=start, end_points=end)
            with env._instance.end_frame():
                pass
        except Exception:
            env._recover_frame()
            return []
        if not paths or len(paths[0]) < 2:
            return []
        path = np.asarray(paths[0], dtype=np.float64).copy()
        # UE can report a successful *partial* path whose last point is the
        # nearest reachable location, not the requested endpoint.  Treating it
        # as a full geodesic can even produce length < endpoint displacement.
        if (np.linalg.norm(path[0] - start[0]) > 5.0
                or np.linalg.norm(path[-1] - end[0]) > 5.0):
            return []
        return path

    def geodesic(self, a, b):
        # Exact endpoints go straight to live Recast.  Python proxy records are
        # bookkeeping only and must never manufacture a navigation outcome.
        path = self._recast_path(a, b)
        if len(path) < 2:
            return float("inf")
        return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()/100.0)

    def list_objects(self):
        out = [{"id": oid, "category": obj["category"],
                "position": list(obj["center"])}
               for oid, obj in sorted(self._native.items())]
        out.extend({"id": oid, "category": obj["category"],
                    "position": list(obj["position"])}
                   for oid, obj in sorted(self._spawned.items()))
        return out

    def spawn(self, category, position, blocking=True, radius=0.35, **kw):
        env = self._require_env()
        pos = self._vec3(position)
        radius = max(float(radius), 0.11)
        height = max(float(kw.get("height", 2.5 if blocking else 0.5)), 0.1)
        affects_navigation = bool(kw.get("affects_navigation", blocking))
        ue = env._ue_cm(pos)
        location = {"X": float(ue[0]), "Y": float(ue[1]),
                    "Z": float(ue[2] + height*50.0)}
        try:
            with env._instance.begin_frame():
                mesh = env._us.load_object(
                    uclass="UStaticMesh", name="/Engine/BasicShapes/Cube.Cube")
                actor = env._us.spawn_actor(
                    uclass="AStaticMeshActor",
                    location=location,
                    rotation={"Pitch": 0.0, "Yaw": 0.0, "Roll": 0.0},
                    spawn_parameters={"SpawnCollisionHandlingOverride": "AlwaysSpawn"})
                component = env._us.get_component_by_class(
                    actor=actor, uclass="UStaticMeshComponent")
                # UE rejects SetStaticMesh on a Static component at runtime.
                # Configure the complete proxy while movable, then freeze it
                # before registering its final bounds with navigation.
                component.SetMobility(NewMobility="Movable")
                component.SetStaticMesh(NewMesh=mesh)
                if blocking:
                    component.SetCollisionEnabled(NewType="QueryAndPhysics")
                    component.SetCollisionProfileName(
                        InCollisionProfileName="BlockAll")
                else:
                    component.SetCollisionEnabled(NewType="NoCollision")
                actor.SetActorScale3D(
                    NewScale3D={"X": 2.0*radius, "Y": 2.0*radius, "Z": height})
                if affects_navigation:
                    component.SetMobility(NewMobility="Static")
                # Navigation registration comes last so UE observes the final
                # collision profile, mobility and scaled bounds.
                sp_actor_component = env._game.get_unreal_object(
                    uclass="USpActorComponent")
                sp_actor_component.SetCanEverAffectNavigation(
                    ActorComponent=component,
                    bCanEverAffectNavigation=affects_navigation)
            with env._instance.end_frame():
                pass
        except Exception as exc:
            self.last_error = "%s: %s" % (type(exc).__name__, exc)
            return ""

        oid = "navforge_spear_%d" % self._next_id
        self._next_id += 1
        self._spawned[oid] = {
            "actor": actor,
            "category": str(category),
            "position": pos,
            "blocking": bool(blocking),
            "affects_navigation": affects_navigation,
            "nav_applied": False,
            "radius": radius,
            "height": height,
        }
        self._nav_dirty |= bool(blocking)
        return oid

    def move(self, object_id, position):
        env = self._require_env()
        oid = str(object_id)
        obj = self._spawned.get(oid)
        if obj is None:
            self.last_error = (
                "native Infinigen object %s has no unique live-actor mapping; "
                "only backend-spawned objects are movable" % oid)
            return False
        pos = self._vec3(position)
        ue = env._ue_cm(pos)
        location = {"X": float(ue[0]), "Y": float(ue[1]),
                    "Z": float(ue[2] + obj["height"]*50.0)}
        try:
            with env._instance.begin_frame():
                if obj["affects_navigation"]:
                    component = env._us.get_component_by_class(
                        actor=obj["actor"], uclass="UStaticMeshComponent")
                    component.SetMobility(NewMobility="Movable")
                moved = obj["actor"].K2_SetActorLocation(
                    NewLocation=location, bSweep=False, bTeleport=True)
                if obj["affects_navigation"]:
                    component.SetMobility(NewMobility="Static")
            with env._instance.end_frame():
                pass
        except Exception as exc:
            self.last_error = "%s: %s" % (type(exc).__name__, exc)
            return False
        obj["position"] = pos
        self._nav_dirty |= bool(obj["blocking"])
        return bool(moved)

    def remove(self, object_id):
        env = self._require_env()
        oid = str(object_id)
        obj = self._spawned.get(oid)
        if obj is None:
            self.last_error = (
                "native Infinigen object %s has no unique live-actor mapping; "
                "only backend-spawned objects are removable" % oid)
            return False
        try:
            with env._instance.begin_frame():
                removed = env._us.destroy_actor(actor=obj["actor"])
            with env._instance.end_frame():
                pass
        except Exception as exc:
            self.last_error = "%s: %s" % (type(exc).__name__, exc)
            return False
        if removed:
            self._spawned.pop(oid, None)
            self._nav_dirty |= bool(obj["blocking"])
        return bool(removed)

    def rebuild_nav(self):
        env = self._require_env()
        if not self._nav_dirty:
            return True
        deadline = time.time() + self.rebuild_timeout_seconds
        remaining = running = None
        try:
            env._instance.step(num_frames=3)
            with env._instance.begin_frame():
                env._sp_nav.RemoveNavigationBuildLock(
                    NavigationSystem=env._nav_sys,
                    Flags="Custom",
                    RebuildAction="NoRebuild")
                env._nav_sys.bAutoCreateNavigationData = True
                env._nav_sys.bSupportRebuilding = True
                env._sp_nav.Build(NavigationSystem=env._nav_sys)
            with env._instance.end_frame():
                pass

            while time.time() < deadline:
                env._instance.step(num_frames=3)
                with env._instance.begin_frame():
                    remaining = env._sp_nav.GetNumRemainingBuildTasks(
                        NavigationSystem=env._nav_sys)
                    running = env._sp_nav.GetNumRunningBuildTasks(
                        NavigationSystem=env._nav_sys)
                with env._instance.end_frame():
                    pass
                if (remaining or 0) == 0 and (running or 0) == 0:
                    break
                time.sleep(0.05)
            else:
                raise RuntimeError(
                    "Recast rebuild timeout: remaining=%s running=%s" %
                    (remaining, running))

            with env._instance.begin_frame():
                env._sp_nav.AddNavigationBuildLock(
                    NavigationSystem=env._nav_sys, Flags="Custom")
                env._nav_data = env._sp_nav.GetNavDataForAgentName(
                    NavigationSystem=env._nav_sys, AgentName="Default")
            with env._instance.end_frame():
                pass
            if env._nav_data is None:
                raise RuntimeError("Recast rebuild returned nav_data=None")

            env._nav_pool = env._sample_pool(env._pool_n)
            if env._nav_pool.shape[0] == 0:
                raise RuntimeError("Recast rebuild returned an empty navigable pool")
            env._comp = env._label_components()
            env._bad_pairs.clear()
            env._floor_z_cm = float(np.median(env._nav_pool[:, 2]))
            env.floor_height = env._floor_z_cm/100.0
            for obj in self._spawned.values():
                obj["nav_applied"] = bool(obj["affects_navigation"])
            self._nav_dirty = False
            return True
        except Exception as exc:
            self.last_error = "%s: %s" % (type(exc).__name__, exc)
            raise RuntimeError("SPEAR navmesh rebuild failed: %s" % self.last_error)

    def render(self, pos, yaw):
        obs = self._require_env().get_observation(pos, yaw)
        return {"rgb": obs["rgb"], "depth": obs["depth"],
                "seg": obs["semantic"], "synthetic": False,
                "cam_pose": obs.get("cam_pose")}

    def semantic_objects(self):
        out = {oid: {"category": obj["category"],
                     "center": list(obj["center"]),
                     "name": obj["name"], "native": True}
               for oid, obj in self._native.items()}
        out.update({oid: {"category": obj["category"],
                          "center": list(obj["position"]),
                          "logical_id": oid, "native": False}
                    for oid, obj in self._spawned.items()})
        return out

    def apply_spec(self, spec):
        """Apply a shared spec, but never hide an unsupported native move."""
        rec = super().apply_spec(spec)
        requested = int((rec.get("requested") or {}).get("move_operations", 0))
        realized = int((rec.get("realized") or {}).get("n_moved", 0))
        if requested > realized:
            detail = self.last_error or "requested native target was not movable"
            raise RuntimeError(
                "SPEAR apply_spec move failed loudly: requested=%d realized=%d; %s"
                % (requested, realized, detail))
        return rec

    def close(self):
        if self._env is not None:
            self._env.close()
        self._env = None
        self._native = {}
        self._spawned = {}
        self._nav_dirty = False


class _StubRecastLayer:
    """The single SimEnv layer needed by inherited SPEAR geodesic queries."""

    def __init__(self, grid):
        self.grid = grid

    def close(self):
        return None


class _NoOpRegisteredSpawnSpear(SpearBackend):
    """SpearBackend regression double: records blockers but creates no UE actor."""

    def __init__(self):
        super().__init__(user_config="stub", out_dir="stub")
        self._grid = StubBackend(seed=17)

    def load(self, scene_id):
        self._grid.load(scene_id)
        self._env = _StubRecastLayer(self._grid)
        self._spawned = {}
        self._next_id = 0
        return True

    def reachable(self):
        return self._grid.reachable()

    def _recast_path(self, a, b):
        d = self._grid.geodesic(a, b)
        if not math.isfinite(d):
            return []
        aa = np.asarray(a, dtype=float)*100.0
        bb = np.asarray(b, dtype=float)*100.0
        return np.asarray([aa, bb])

    def list_objects(self):
        return self._grid.list_objects()

    def spawn(self, category, position, blocking=True, radius=0.35, **kw):
        oid = "python_only_%d" % self._next_id
        self._next_id += 1
        self._spawned[oid] = {
            "category": str(category), "position": self._vec3(position),
            "blocking": bool(blocking), "affects_navigation": bool(blocking),
            "nav_applied": False, "radius": float(radius), "height": 1.0,
        }
        return oid

    def move(self, object_id, position):
        return str(object_id) in self._spawned

    def remove(self, object_id):
        return self._spawned.pop(str(object_id), None) is not None

    def rebuild_nav(self):
        return True

    def render(self, pos, yaw):
        return self._grid.render(pos, yaw)

    def semantic_objects(self):
        return self._grid.semantic_objects()


def _registered_noop_spawn_is_rejected():
    result = conformance(_NoOpRegisteredSpawnSpear(), "fake_spear", verbose=False)
    return result["intervention_changes_geodesic"] is False, result


def _proxy_record_never_overrides_recast(nav_applied):
    backend = _NoOpRegisteredSpawnSpear()
    backend.load("fake_spear")
    oid = backend.spawn("wall_block", [1.0, 0.0, 1.0],
                        blocking=True, radius=0.5)
    backend._spawned[oid]["nav_applied"] = bool(nav_applied)
    distance = backend.geodesic([1.0, 0.0, 1.0], [2.0, 0.0, 1.0])
    return distance, backend._inside_blocking_proxy([1.0, 0.0, 1.0])


def _reachable_main_component_isolated():
    class ComponentPool:
        _nav_pool = np.asarray([[0.0, 0.0, 0.0],
                                [1.0, 0.0, 0.0],
                                [2.0, 0.0, 0.0],
                                [3.0, 0.0, 0.0]])
        _comp = np.asarray([0, 1, 1, 1])

        @staticmethod
        def _ext_m(p):
            return np.asarray(p, dtype=float)

        @classmethod
        def _reachable_from(cls, seed, n, radius_cm):
            return cls._nav_pool[cls._comp == 1]

    backend = SpearBackend()
    backend._env = ComponentPool()
    filtered = backend.reachable()
    raw = ComponentPool._nav_pool
    raw_crosses = ComponentPool._comp[0] != ComponentPool._comp[len(raw)//2]
    return filtered, raw_crosses, backend._last_reachable_stats


def _native_move_failure_is_loud():
    class NativeMoveFailure(_NoOpRegisteredSpawnSpear):
        def spawn(self, category, position, blocking=True, radius=0.35, **kw):
            return self._grid.spawn(category, position, blocking=blocking,
                                    radius=radius, **kw)

        def semantic_objects(self):
            return self._grid.semantic_objects()

    spec = {"generation_params": {"target_deeper": True},
            "_target_category": "toilet"}
    legacy = NativeMoveFailure()
    legacy.load("fake_spear")
    # Negative control: explicitly bypass the override to reproduce the frozen
    # parent behavior.  It returns normally despite realizing zero of one move.
    legacy_rec = InterveneBackend.apply_spec(legacy, spec)
    legacy_silent = (
        legacy_rec["requested"]["move_operations"] == 1
        and legacy_rec["realized"]["n_moved"] == 0)

    backend = NativeMoveFailure()
    backend.load("fake_spear")
    try:
        backend.apply_spec(spec)
    except RuntimeError as exc:
        fixed_loud = "requested=1 realized=0" in str(exc)
        return fixed_loud, str(exc), legacy_silent, {
            "requested": legacy_rec["requested"]["move_operations"],
            "realized": legacy_rec["realized"]["n_moved"],
            "returned_normally": True,
        }
    return False, "no exception", legacy_silent, legacy_rec


def _choose_recast_trial(backend, radius=1.5):
    env = backend._require_env()
    pool = np.asarray(env._nav_pool, dtype=np.float64)
    if len(pool) < 2:
        raise RuntimeError("R1 proof needs at least two reachable points")
    # Two sweeps through UE's reachable-point API keep both endpoints in one
    # real component.  Selection is fixed before any intervention and never
    # searches on the measured outcome.
    first = pool[0]
    reach1 = env._reachable_from(first, n=1500, radius_cm=8000.0)
    if len(reach1) < 2:
        raise RuntimeError("R1 first reachable-component sweep was empty")
    q_ue = reach1[np.argmax(np.linalg.norm(reach1[:, :2] - first[:2], axis=1))]
    reach2 = env._reachable_from(q_ue, n=1500, radius_cm=8000.0)
    if len(reach2) < 2:
        raise RuntimeError("R1 second reachable-component sweep was empty")
    p_ue = reach2[np.argmax(np.linalg.norm(reach2[:, :2] - q_ue[:2], axis=1))]
    p, q = env._ext_m(p_ue), env._ext_m(q_ue)
    path = backend._recast_path(p, q)
    if len(path) < 2:
        raise RuntimeError("fixed R1 endpoint pair has no complete Recast path")
    ext_path = np.asarray([env._ext_m(x) for x in path])
    seg = np.linalg.norm(np.diff(ext_path, axis=0), axis=1)
    # R6: use an actual pre-intervention Recast waypoint, not a point on the
    # p->q chord and not an interpolation that merely approximates the path.
    k = len(ext_path)//2
    center = ext_path[k].copy()
    endpoint_clearance = min(
        np.linalg.norm(p[[0, 2]] - center[[0, 2]]),
        np.linalg.norm(q[[0, 2]] - center[[0, 2]]))
    if endpoint_clearance <= radius:
        raise RuntimeError("R1 endpoints are not outside blocker radius")
    return p.tolist(), q.tolist(), center.tolist(), endpoint_clearance, {
        "before_path_points": int(len(ext_path)),
        "before_path_segments": int(len(ext_path) - 1),
        "before_path_length": float(seg.sum()),
        "waypoint_index": int(k),
    }


def _choose_centered_recast_trial(backend, center_xz, axis, radius=1.5):
    """Select live navmesh endpoints on opposite sides of a known wall gap."""
    env = backend._require_env()
    pts = np.asarray(backend.reachable(), dtype=np.float64)
    center = np.asarray([float(center_xz[0]), env.floor_height,
                         float(center_xz[1])])
    normal = np.asarray([1.0, 0.0, 0.0] if axis == "x"
                        else [0.0, 0.0, 1.0])
    offset = radius + 1.0
    endpoints = []
    for sign in (-1.0, 1.0):
        desired = center + sign*offset*normal
        i = int(np.argmin(np.linalg.norm(
            pts[:, [0, 2]] - desired[[0, 2]], axis=1)))
        endpoints.append(pts[i])
    p, q = endpoints
    path = backend._recast_path(p, q)
    if len(path) < 2:
        raise RuntimeError("wall-gap R1 endpoints have no complete Recast path")
    ext_path = np.asarray([env._ext_m(x) for x in path])
    path_to_center = float(np.min(np.linalg.norm(
        ext_path[:, [0, 2]] - center[[0, 2]], axis=1)))
    clearance = min(float(np.linalg.norm(p[[0, 2]] - center[[0, 2]])),
                    float(np.linalg.norm(q[[0, 2]] - center[[0, 2]])))
    if clearance <= radius:
        raise RuntimeError("wall-gap R1 endpoints are inside blocker radius")
    if path_to_center > 0.75:
        raise RuntimeError(
            "baseline path misses requested wall gap by %.3fm" % path_to_center)
    seg = np.linalg.norm(np.diff(ext_path, axis=0), axis=1)
    return p.tolist(), q.tolist(), center.tolist(), clearance, {
        "before_path_points": int(len(ext_path)),
        "before_path_segments": int(len(ext_path) - 1),
        "before_path_length": float(seg.sum()),
        "waypoint_index": None,
    }


def recast_proof(backend, scene_id, center_xz=None, axis="x"):
    """Positive Recast intervention plus SetCanEverAffectNavigation control."""
    backend.load(scene_id)
    radius = 1.5
    if center_xz is None:
        p, q, center, clearance, path_meta = _choose_recast_trial(
            backend, radius=radius)
    else:
        p, q, center, clearance, path_meta = _choose_centered_recast_trial(
            backend, center_xz, axis, radius=radius)
    d_before = backend.geodesic(p, q)
    positive = backend.spawn("wall_block", center, blocking=True, radius=radius)
    if not positive:
        raise RuntimeError("positive-control spawn failed: %s" % backend.last_error)
    backend.rebuild_nav()
    d_after = backend.geodesic(p, q)
    backend.remove(positive)
    backend.rebuild_nav()

    # Same visible, collidable cube; only UE navigation registration is off.
    negative = backend.spawn("wall_block", center, blocking=True, radius=radius,
                             affects_navigation=False)
    if not negative:
        raise RuntimeError("negative-control spawn failed: %s" % backend.last_error)
    backend.rebuild_nav()
    d_negative = backend.geodesic(p, q)
    backend.remove(negative)
    backend.rebuild_nav()
    changed = (not math.isfinite(d_after)) or d_after > d_before + 1e-6
    negative_fails = not ((not math.isfinite(d_negative))
                          or d_negative > d_before + 1e-6)
    result = {
        "p": p, "q": q, "blocker_center": center,
        "blocker_radius": radius, "endpoint_clearance": clearance,
        "d_before": d_before, "d_after": d_after,
        "d_navigation_disabled": d_negative,
        "positive_changed": changed,
        "disabled_control_fails_change_predicate": negative_fails,
    }
    result.update(path_meta)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=True))
    return 0 if changed and negative_fails else 2


def selftest():
    missing = [name for name in CONTRACT
               if getattr(SpearBackend, name, None) is
               getattr(InterveneBackend, name, None)]
    proxy = SpearBackend()
    proxy._spawned["block"] = {
        "blocking": True, "affects_navigation": True, "nav_applied": True,
        "position": [1.0, 0.0, 1.0], "radius": 0.5}
    noop_ok, noop_result = _registered_noop_spawn_is_rejected()
    move_ok, move_detail, legacy_ok, legacy_detail = _native_move_failure_is_loud()
    applied_distance, applied_record_hit = _proxy_record_never_overrides_recast(True)
    unapplied_distance, unapplied_record_hit = _proxy_record_never_overrides_recast(False)
    component_points, raw_crosses, component_stats = _reachable_main_component_isolated()
    checks = [
        ("SPEAR backend 实现契约全部十方法", not missing, missing),
        ("★★ SpearBackend 登记 blocker 但空 spawn 时改路判据 FAIL",
         noop_ok, noop_result["intervention_changes_geodesic"]),
        ("已 Recast 的 blocker 记录也不能短路精确 Recast 查询",
         applied_record_hit and abs(applied_distance - 1.0) < 1e-9,
         {"record_hit": applied_record_hit, "recast_distance": applied_distance}),
        ("未 Recast 的 Python blocker 记录同样不改变测地结果",
         (not unapplied_record_hit
          and abs(unapplied_distance - applied_distance) < 1e-9),
         {"record_hit": unapplied_record_hit,
          "recast_distance": unapplied_distance}),
        ("reachable 以最大标签选种并返回 UE 可达 flood",
         (component_points[:, 0].tolist() == [1.0, 2.0, 3.0]
          and component_stats["main"] == 3
          and component_stats["verified"] == 3), component_stats),
        ("证伪：不做过滤时 conformance 两端可跨分量",
         raw_crosses, {"raw_endpoint_components": [0, 1]}),
        ("apply_spec 请求原生 move 失败时响亮抛错",
         move_ok, move_detail),
        ("证伪：绕过 override 时请求 1 次、实现 0 次仍正常返回",
         legacy_ok, legacy_detail),
        ("坐标解析保持 [x,y_up,z]", SpearBackend._vec3([1, 2, 3]) == [1.0, 2.0, 3.0],
         SpearBackend._vec3([1, 2, 3])),
    ]
    ok = True
    for label, passed, got in checks:
        print("[%s] %-52s got=%s" %
              ("PASS" if passed else "FAIL", label, got))
        ok &= bool(passed)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--recast-proof", action="store_true")
    parser.add_argument("--scene", default="M1")
    parser.add_argument(
        "--proof-center-xz", default="",
        help="optional wall-gap center as external-frame x,z metres")
    parser.add_argument("--proof-axis", choices=("x", "z"), default="x")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if args.recast_proof:
        backend = SpearBackend()
        try:
            center_xz = None
            if args.proof_center_xz:
                center_xz = [float(x) for x in args.proof_center_xz.split(",")]
                if len(center_xz) != 2:
                    parser.error("--proof-center-xz needs exactly x,z")
            return recast_proof(backend, args.scene, center_xz=center_xz,
                                axis=args.proof_axis)
        finally:
            backend.close()
    parser.error("use --selftest/--recast-proof, or run conformance through intervene_api")


if __name__ == "__main__":
    raise SystemExit(main())
