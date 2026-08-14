"""
sage_bridge.py — minimal wrapper around SAGE's Habitat utilities for Exp-A.

REFRACTORED (2026-05-29):
    HM3D-Semantics-v0.2 public distributions often DO NOT ship
    `*.basis.scene_instance.json` files.  The stock
    `hm3d_annotated_basis.scene_dataset_config.json` references them via a
    glob, so passing that dataset config to habitat-sim crashes with:
        "No Glob path result found for *.basis.scene_instance.json"

    The first workaround we tried was loading the `.basis.glb` directly and
    relying on `load_semantic_mesh=True` to discover the adjacent
    `.semantic.glb`.  On the user's HM3D layout this still produced a semantic
    sensor full of zeros because habitat-sim never registered a semantic scene
    descriptor for the stage.

    The stable solution implemented here is:
      • for each scene, auto-generate a tiny per-scene SceneDataset config in
        `data/expA/habitat_scene_meta/<scene_id>/`;
      • explicitly register the stage render mesh, semantic mesh,
        semantic descriptor (`.semantic.txt`), and navmesh there;
      • instantiate the scene via a generated SceneInstance handle, so
        habitat-sim loads the stage through its normal metadata path.

    We still keep the observation-scan fallback that triangulates object
    centres from semantic + depth views, because `sim.semantic_scene.objects`
    can remain sparse even when the semantic sensor itself is correct.

SAGE files are still NOT modified — we import nothing scene-specific
from SAGE anymore (only the coordinate utilities, which are pure-Python).
"""

from __future__ import annotations

import json
import logging
import os
import sys
from typing import Optional

import numpy as np

# ── Locate SAGE root (only for src.habitat coordinate helpers) ───────────
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
SAGE_ROOT = os.path.join(_PROJECT_ROOT, "SAGE")

if SAGE_ROOT not in sys.path:
    sys.path.insert(0, SAGE_ROOT)

# ── Habitat imports ──────────────────────────────────────────────────────
try:
    import habitat_sim
    import quaternion as np_quaternion
    # We still re-use SAGE's small math helpers (pure Python, no scene loading)
    from src.habitat import (  # type: ignore[import]
        get_quaternion,
    )
    HABITAT_AVAILABLE = True
except ImportError as _hab_err:
    HABITAT_AVAILABLE = False
    _HABITAT_IMPORT_ERROR = _hab_err

log = logging.getLogger(__name__)


def _require_habitat() -> None:
    if not HABITAT_AVAILABLE:
        raise ImportError(
            "habitat_sim is required but not installed or importable. "
            f"Original error: {_HABITAT_IMPORT_ERROR}"
        )


# ─────────────────────────────────────────────────────────────────────────
# Per-scene metadata generation
# ─────────────────────────────────────────────────────────────────────────


def _json_equal_on_disk(path: str, payload: dict) -> bool:
    if not os.path.exists(path):
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        return existing == payload
    except Exception:
        return False


def _write_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if _json_equal_on_disk(path, payload):
        return
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _relpath_from(base_dir: str, target_path: str) -> str:
    return os.path.relpath(target_path, start=base_dir)


def _ensure_scene_dataset_metadata(
    scene_id: str,
    scene_mesh_path: str,
    semantic_glb_path: str,
    semantic_txt_path: str,
    navmesh_path: str,
    data_dir: str,
) -> tuple[str, str]:
    """
    Generate a minimal per-scene Habitat SceneDataset config that explicitly
    registers render/semantic/nav assets, avoiding the broken stock HM3D glob
    config that expects missing `*.basis.scene_instance.json` files.

    Returns
    -------
    (dataset_config_path, scene_instance_handle)
    """
    meta_root = os.path.join(_PROJECT_ROOT, data_dir, "habitat_scene_meta", scene_id)
    os.makedirs(meta_root, exist_ok=True)

    stage_handle = f"{scene_id}.stage"
    scene_handle = f"{scene_id}.scene_instance"
    nav_handle = f"{scene_id}.navmesh"
    semantic_handle = f"{scene_id}.semantic_descriptor"

    dataset_cfg = {
        "stages": {
            "default_attributes": {
                "shader_type": "flat",
                "up": [0, 0, 1],
                "front": [0, 1, 0],
                "origin": [0, 0, 0],
            },
            "configs": [
                {
                    "template_handle": stage_handle,
                    "attributes": {
                        "render_asset": _relpath_from(meta_root, scene_mesh_path),
                        "collision_asset": _relpath_from(meta_root, scene_mesh_path),
                        "semantic_asset": _relpath_from(meta_root, semantic_glb_path),
                        "semantic_descriptor_filename": _relpath_from(meta_root, semantic_txt_path),
                        "nav_asset": _relpath_from(meta_root, navmesh_path),
                        "force_flat_shading": True,
                        "units_to_meters": 1.0,
                    },
                }
            ],
        },
        "objects": {},
        "light_setups": {},
        "scene_instances": {
            "default_attributes": {
                "default_lighting": "no_lights",
            },
            "configs": [
                {
                    "template_handle": scene_handle,
                    "attributes": {
                        "stage_instance": {
                            "template_name": stage_handle,
                        },
                        "default_lighting": "no_lights",
                        "navmesh_instance": nav_handle,
                        "semantic_scene_instance": semantic_handle,
                    },
                }
            ],
        },
        "navmesh_instances": {
            nav_handle: _relpath_from(meta_root, navmesh_path),
        },
        "semantic_scene_descriptor_instances": {
            semantic_handle: _relpath_from(meta_root, semantic_txt_path),
        },
    }

    dataset_cfg_path = os.path.join(meta_root, f"{scene_id}.scene_dataset_config.json")
    _write_json(dataset_cfg_path, dataset_cfg)
    return dataset_cfg_path, scene_handle


# ─────────────────────────────────────────────────────────────────────────
# Simulator config builder (generated scene_dataset_config_file)
# ─────────────────────────────────────────────────────────────────────────


def _build_sim_cfg_with_dataset(settings: dict):
    """
    Build a habitat-sim Configuration using a generated per-scene dataset config.
    This is the most reliable way to ensure the render mesh, semantic mesh,
    semantic descriptor, and navmesh are all registered under a single scene.
    """
    _require_habitat()

    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = settings["scene"]
    sim_cfg.scene_dataset_config_file = settings["scene_dataset_config_file"]
    sim_cfg.load_semantic_mesh = True
    sim_cfg.allow_sliding = True
    try:
        sim_cfg.create_renderer = True
    except Exception:
        pass  # older habitat-sim doesn't have this attribute

    # ── Agent + sensors ──────────────────────────────────────────────────
    agent_cfg = habitat_sim.agent.AgentConfiguration()

    def _make_camera(uuid: str, stype) -> "habitat_sim.CameraSensorSpec":
        spec = habitat_sim.CameraSensorSpec()
        spec.uuid = uuid
        spec.sensor_type = stype
        spec.resolution = [settings["height"], settings["width"]]
        spec.position = habitat_sim.geo.UP * settings["sensor_height"]
        spec.orientation = [settings["camera_tilt"], 0.0, 0.0]
        spec.hfov = settings["hfov"]
        return spec

    agent_cfg.sensor_specifications = [
        _make_camera("color_sensor", habitat_sim.SensorType.COLOR),
        _make_camera("depth_sensor", habitat_sim.SensorType.DEPTH),
        _make_camera("semantic_sensor", habitat_sim.SensorType.SEMANTIC),
    ]

    return habitat_sim.Configuration(sim_cfg, [agent_cfg])


# ─────────────────────────────────────────────────────────────────────────
# Custom semantic-object registry (replaces sim.semantic_scene.objects)
# ─────────────────────────────────────────────────────────────────────────


def _parse_hm3d_semantic_txt(path: str) -> dict[int, dict]:
    """
    Parse HM3D-Semantics-v0.2 .semantic.txt → {object_id: {category, hex_color, region_id}}.

    File format (after the 'HM3D Semantic Annotations' header):
        object_id,hex_color,class_name,region_id
    All rows starting with non-digit (e.g. the header) are skipped.

    Returns empty dict if the file is missing or unparsable.
    """
    if not os.path.exists(path):
        return {}

    out: dict[int, dict] = {}
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                # First column must be an integer
                parts = [p.strip() for p in line.split(",")]
                if not parts or not parts[0].lstrip("-").isdigit():
                    continue  # header or comment line
                try:
                    obj_id = int(parts[0])
                    hex_color = parts[1] if len(parts) > 1 else ""
                    category = parts[2].strip('"') if len(parts) > 2 else f"obj_{obj_id}"
                    region_id = int(parts[3]) if len(parts) > 3 and parts[3].lstrip("-").isdigit() else -1
                    out[obj_id] = {
                        "category": category,
                        "hex_color": hex_color,
                        "region_id": region_id,
                    }
                except (ValueError, IndexError):
                    continue
    except Exception as e:
        log.warning("Failed to parse %s: %s", path, e)
        return {}
    return out


def _backproject_pixels_to_world(
    pixel_uv: np.ndarray,         # (N, 2) array of (u=col, v=row)
    depth_values: np.ndarray,     # (N,) depth at those pixels
    cam_pose: np.ndarray,         # (4, 4) camera-to-world transform
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> np.ndarray:
    """
    Convert pixel coordinates + depth to 3-D points in world frame.

    Camera convention: +X right, +Y down, +Z forward (camera looks down +Z).
    Habitat's sensor uses OpenGL-like convention (+Y up, -Z forward), so we
    adopt that and the depth_sensor returns Z-distance from the camera plane.
    Returns (N, 3) array in habitat world coordinates.
    """
    u = pixel_uv[:, 0].astype(np.float32)
    v = pixel_uv[:, 1].astype(np.float32)
    z = depth_values.astype(np.float32)

    # Habitat depth_sensor convention: depth is positive along -Z (camera forward).
    # Pixel → camera coords (OpenGL convention used by habitat-sim):
    x_cam = (u - cx) * z / fx
    y_cam = -(v - cy) * z / fy  # flip Y because image y grows downward, camera Y grows upward
    z_cam = -z                  # camera looks along -Z

    pts_cam = np.stack([x_cam, y_cam, z_cam, np.ones_like(z)], axis=1)  # (N, 4)
    pts_world = (cam_pose @ pts_cam.T).T  # (N, 4)
    return pts_world[:, :3]


# ─────────────────────────────────────────────────────────────────────────


class SimEnv:
    """
    Lightweight Habitat-sim wrapper for Exp-A probing.

    Features (only what Exp-A needs):
      • multi-view RGB + semantic + depth observations
      • agent state save / restore (rollback)
      • geodesic distance queries
      • navigable point sampling
      • path-following step_toward()
      • custom semantic-object registry (does not need scene_instance.json)
    """

    def __init__(self, scene_id: str, cfg: dict) -> None:
        """
        Parameters
        ----------
        scene_id : str
            HM3D scene identifier, e.g. "00009-vLpv2VX547B".
        cfg : dict
            Loaded expA.yaml as a plain dict (keys: scene_data_path,
            camera_height, hfov, img_width, img_height, camera_tilt_deg,
            data_dir).
        """
        _require_habitat()

        self.cfg = cfg
        self.scene_id = scene_id

        # ── Resolve paths ─────────────────────────────────────────────────
        prefix = int(scene_id.split("-")[0])
        split = "train" if prefix < 800 else "val"
        split_path = os.path.join(cfg["scene_data_path"], split)
        scene_name = scene_id.split("-")[1]

        self.scene_mesh_path = os.path.join(split_path, scene_id, scene_name + ".basis.glb")
        self.navmesh_path = os.path.join(split_path, scene_id, scene_name + ".basis.navmesh")
        self.semantic_glb_path = os.path.join(split_path, scene_id, scene_name + ".semantic.glb")
        self.semantic_txt_path = os.path.join(split_path, scene_id, scene_name + ".semantic.txt")

        for required in [
            self.scene_mesh_path,
            self.navmesh_path,
            self.semantic_glb_path,
            self.semantic_txt_path,
        ]:
            if not os.path.exists(required):
                raise FileNotFoundError(f"Required scene asset not found: {required}")

        # ── Build per-scene dataset config and initialize simulator ───────
        dataset_cfg_path, scene_handle = _ensure_scene_dataset_metadata(
            scene_id=self.scene_id,
            scene_mesh_path=self.scene_mesh_path,
            semantic_glb_path=self.semantic_glb_path,
            semantic_txt_path=self.semantic_txt_path,
            navmesh_path=self.navmesh_path,
            data_dir=cfg.get("data_dir", "data/expA"),
        )
        sim_settings = {
            "scene": scene_handle,
            "scene_dataset_config_file": dataset_cfg_path,
            "default_agent": 0,
            "sensor_height": cfg["camera_height"],
            "width": cfg["img_width"],
            "height": cfg["img_height"],
            "hfov": cfg["hfov"],
            "camera_tilt": cfg["camera_tilt_deg"] * np.pi / 180,
        }
        sim_cfg = _build_sim_cfg_with_dataset(sim_settings)

        self.simulator = habitat_sim.Simulator(sim_cfg)
        self.pathfinder = self.simulator.pathfinder
        self.agent = self.simulator.initialize_agent(0)

        if os.path.exists(self.navmesh_path):
            self.pathfinder.load_nav_mesh(self.navmesh_path)
        else:
            log.warning("navmesh not found at %s; using default.", self.navmesh_path)

        # Estimate floor height from a random navigable point
        nav_pt = self.pathfinder.get_random_navigable_point()
        self.floor_height: float = float(nav_pt[1])

        # Cache for semantic-object registry (lazy)
        self._semantic_objects: Optional[dict] = None

        # Cache camera intrinsics for back-projection
        self.img_w = int(cfg["img_width"])
        self.img_h = int(cfg["img_height"])
        hfov_rad = float(cfg["hfov"]) * np.pi / 180.0
        self.fx = (self.img_w / 2.0) / np.tan(hfov_rad / 2.0)
        # vfov derived from aspect ratio: tan(vfov/2) = tan(hfov/2) * (H/W)
        self.fy = self.fx  # square pixels in habitat sensors with equal H/W setup
        self.cx = self.img_w / 2.0
        self.cy = self.img_h / 2.0

    # ── lifecycle ────────────────────────────────────────────────────────

    def close(self) -> None:
        try:
            self.simulator.close()
        except Exception:
            pass

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "SimEnv":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    # ── observation ──────────────────────────────────────────────────────

    def get_observation(self, pos: np.ndarray, angle: float) -> dict:
        """
        Render RGB + semantic + depth at (pos, yaw=angle).

        angle : yaw in radians (habitat convention: 0 → faces −Z; π/2 → faces −X).

        Returns dict with 'rgb' (H×W×3 uint8), 'semantic' (H×W int32),
        'depth' (H×W float32), plus 'cam_pose' (4×4 float64).
        """
        agent_state = habitat_sim.AgentState()
        agent_state.position = pos.astype(np.float32)
        agent_state.rotation = get_quaternion(angle, 0)
        self.agent.set_state(agent_state)

        obs = self.simulator.get_sensor_observations()

        # Compute camera pose for back-projection
        try:
            sensor_state = self.agent.get_state().sensor_states["depth_sensor"]
            cam_pose = np.eye(4)
            cam_pose[:3, :3] = np_quaternion.as_rotation_matrix(sensor_state.rotation)
            cam_pose[:3, 3] = sensor_state.position
        except Exception:
            cam_pose = np.eye(4)

        return {
            "rgb": obs["color_sensor"][..., :3].copy(),
            "semantic": obs["semantic_sensor"].copy(),
            "depth": obs["depth_sensor"].copy(),
            "cam_pose": cam_pose,
        }

    def get_multiview_observations(
        self,
        pos: np.ndarray,
        base_angle: float,
        n_views: int = 3,
        view_angle_deg: float = 60.0,
    ) -> list[dict]:
        """Render n_views evenly-spaced views centred on base_angle."""
        if n_views == 1:
            return [self.get_observation(pos, base_angle)]
        half = (n_views - 1) / 2
        offsets = [(i - half) * np.deg2rad(view_angle_deg) for i in range(n_views)]
        return [self.get_observation(pos, base_angle + off) for off in offsets]

    # ── state save / restore ────────────────────────────────────────────

    def get_agent_state(self):
        return self.agent.get_state()

    def set_agent_state(self, state) -> None:
        self.agent.set_state(state)

    # ── geodesic / pathfinder ────────────────────────────────────────────

    def geodesic_distance(self, pos_a: np.ndarray, pos_b: np.ndarray) -> float:
        path = habitat_sim.ShortestPath()
        path.requested_start = pos_a.astype(np.float32)
        path.requested_end = pos_b.astype(np.float32)
        found = self.pathfinder.find_path(path)
        return float(path.geodesic_distance) if found else float("inf")

    def get_path_points(self, pos_a: np.ndarray, pos_b: np.ndarray) -> Optional[list]:
        path = habitat_sim.ShortestPath()
        path.requested_start = pos_a.astype(np.float32)
        path.requested_end = pos_b.astype(np.float32)
        found = self.pathfinder.find_path(path)
        return list(path.points) if found else None

    def snap_point(self, pos: np.ndarray) -> np.ndarray:
        return np.array(self.pathfinder.snap_point(pos.astype(np.float32)))

    # ── navigable point sampling ─────────────────────────────────────────

    def sample_navigable_point(self) -> np.ndarray:
        for _ in range(200):
            pt = self.pathfinder.get_random_navigable_point()
            if abs(float(pt[1]) - self.floor_height) < 0.5:
                return np.array(pt)
        return np.array(self.pathfinder.get_random_navigable_point())

    def sample_navigable_point_near(
        self,
        pos: np.ndarray,
        min_dist: float,
        max_dist: float,
        max_tries: int = 300,
    ) -> Optional[np.ndarray]:
        for _ in range(max_tries):
            pt = self.pathfinder.get_random_navigable_point()
            if abs(float(pt[1]) - self.floor_height) > 0.5:
                continue
            d = self.geodesic_distance(pos, np.array(pt))
            if min_dist <= d <= max_dist:
                return np.array(pt)
        return None

    # ── movement ─────────────────────────────────────────────────────────

    def step_toward(
        self,
        current_pos: np.ndarray,
        current_angle: float,
        waypoint: np.ndarray,
        step_len: float,
    ) -> tuple[np.ndarray, float, bool]:
        path = habitat_sim.ShortestPath()
        path.requested_start = current_pos.astype(np.float32)
        path.requested_end = waypoint.astype(np.float32)
        found = self.pathfinder.find_path(path)

        if not found or path.geodesic_distance < 1e-3:
            return current_pos.copy(), current_angle, True

        pts = path.points
        dist_remaining = step_len
        new_pos = current_pos.copy()

        for i in range(len(pts) - 1):
            seg = np.array(pts[i + 1]) - np.array(pts[i])
            seg_len = float(np.linalg.norm(seg))
            if seg_len < 1e-6:
                continue
            if dist_remaining <= seg_len:
                new_pos = np.array(pts[i]) + seg * (dist_remaining / seg_len)
                break
            dist_remaining -= seg_len
            new_pos = np.array(pts[i + 1])

        new_pos = self.snap_point(new_pos)
        delta = new_pos - current_pos
        if np.linalg.norm(delta[[0, 2]]) > 1e-6:
            new_angle = float(np.arctan2(-delta[0], -delta[2]))
        else:
            new_angle = current_angle

        reached = float(path.geodesic_distance) <= step_len
        return new_pos, new_angle, reached

    # ── semantic-object registry (replaces sim.semantic_scene.objects) ──

    def get_semantic_objects(self) -> dict:
        """
        Return semantic objects in the scene.

        Strategy:
          1. Check on-disk cache (data_dir/semantic_cache/<scene_id>.json).
          2. Try habitat's native `sim.semantic_scene.objects` (works only if
             the dataset config registered the scene; usually empty here).
          3. Build registry from .semantic.txt + observation-based scan:
              • parse .semantic.txt for object_id → category
              • render at N random navigable positions, back-project semantic
                + depth → world points, take centroid per object_id
              • require at least min_pts_per_object samples per object
          4. Write the registry to the on-disk cache for re-use.

        Returns
        -------
        dict mapping object_id (int) → {
            'category': str,
            'center'  : np.ndarray (3,),
            'n_points': int,
        }
        """
        if self._semantic_objects is not None:
            return self._semantic_objects

        # ── 1. Disk cache ────────────────────────────────────────────────
        cache_dir = os.path.join(
            _PROJECT_ROOT, self.cfg.get("data_dir", "data/expA"), "semantic_cache"
        )
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, f"{self.scene_id}.json")

        if os.path.exists(cache_path):
            try:
                with open(cache_path) as f:
                    raw = json.load(f)
                objects = {
                    int(k): {
                        "category": v["category"],
                        "center": np.array(v["center"], dtype=np.float32),
                        "n_points": int(v.get("n_points", 0)),
                    }
                    for k, v in raw.items()
                }
                if objects:
                    log.debug("Loaded semantic cache: %s (%d objects)",
                              self.scene_id, len(objects))
                    self._semantic_objects = objects
                    return objects
            except Exception as e:
                log.warning("Failed to load cache %s: %s", cache_path, e)

        # ── 2. Try habitat's native registry (usually empty here) ────────
        objects: dict[int, dict] = {}
        try:
            sem_scene = self.simulator.semantic_scene
            for obj in sem_scene.objects:
                if obj is None or obj.category is None:
                    continue
                try:
                    center = np.array([
                        obj.aabb.center[0], obj.aabb.center[1], obj.aabb.center[2]
                    ], dtype=np.float32)
                    objects[int(obj.id)] = {
                        "category": obj.category.name(),
                        "center": center,
                        "n_points": int(getattr(obj, "num_vertices", 0)),
                    }
                except Exception:
                    continue
        except Exception:
            pass

        # ── 3. Fallback: scan-based registry ─────────────────────────────
        if not objects:
            log.info(
                "Building semantic registry from observation scan: %s", self.scene_id
            )
            txt_meta = _parse_hm3d_semantic_txt(self.semantic_txt_path)
            objects = self._scan_scene_for_objects(
                txt_meta=txt_meta,
                n_samples=int(self.cfg.get("semantic_scan_samples", 40)),
                min_pts_per_object=int(self.cfg.get("semantic_min_pts", 200)),
            )
            log.info("  → registry built: %d objects", len(objects))

        # ── 4. Save cache ────────────────────────────────────────────────
        try:
            serializable = {
                str(k): {
                    "category": v["category"],
                    "center": v["center"].tolist() if isinstance(v["center"], np.ndarray) else list(v["center"]),
                    "n_points": int(v.get("n_points", 0)),
                }
                for k, v in objects.items()
            }
            with open(cache_path, "w") as f:
                json.dump(serializable, f)
            log.debug("Cached semantic registry → %s", cache_path)
        except Exception as e:
            log.warning("Failed to write cache %s: %s", cache_path, e)

        self._semantic_objects = objects
        return objects

    def _scan_scene_for_objects(
        self,
        txt_meta: dict[int, dict],
        n_samples: int = 40,
        min_pts_per_object: int = 200,
    ) -> dict[int, dict]:
        """
        Render at n_samples random navigable positions; for each unique
        semantic ID, accumulate back-projected 3-D points (sub-sampled per view)
        and use the centroid as the object centre.  Filter out objects with
        fewer than min_pts_per_object accumulated samples (noise / tiny objects).
        """
        rng = np.random.default_rng(self.cfg.get("seed", 42) + 7919)
        # Object_id → list of 3-D points (world frame)
        agg: dict[int, list[np.ndarray]] = {}

        for _ in range(n_samples):
            pos = self.sample_navigable_point()
            angle = float(rng.uniform(0, 2 * np.pi))
            try:
                obs = self.get_observation(pos, angle)
            except Exception:
                continue

            sem = obs["semantic"]
            depth = obs["depth"]
            pose = obs["cam_pose"]

            for obj_id in np.unique(sem):
                obj_id = int(obj_id)
                if obj_id <= 0:
                    continue

                mask = (sem == obj_id) & (depth > 0.2) & (depth < 8.0)
                n_valid = int(mask.sum())
                if n_valid < 30:  # too few pixels in this view
                    continue

                # Sub-sample at most 200 pixels for efficiency
                vs, us = np.where(mask)
                if n_valid > 200:
                    idx = rng.choice(n_valid, size=200, replace=False)
                    vs = vs[idx]
                    us = us[idx]
                pix = np.stack([us, vs], axis=1)
                d_vals = depth[vs, us]

                try:
                    world_pts = _backproject_pixels_to_world(
                        pix, d_vals, pose, self.fx, self.fy, self.cx, self.cy,
                    )
                except Exception:
                    continue

                agg.setdefault(obj_id, []).append(world_pts)

        # Build registry
        registry: dict[int, dict] = {}
        for obj_id, point_lists in agg.items():
            all_pts = np.concatenate(point_lists, axis=0)
            if len(all_pts) < min_pts_per_object:
                continue
            center = all_pts.mean(axis=0).astype(np.float32)
            category = txt_meta.get(obj_id, {}).get("category", f"obj_{obj_id}")
            registry[obj_id] = {
                "category": category,
                "center": center,
                "n_points": int(len(all_pts)),
            }
        return registry

    def sample_target_object(
        self,
        from_pos: np.ndarray,
        rng: np.random.Generator,
        min_dist: float = 3.0,
        max_dist: float = 12.0,
        max_tries: int = 500,
    ) -> Optional[dict]:
        """
        Sample a random semantic object as navigation target.

        Returns dict with 'object_id', 'category', 'center', 'nav_point', 'geo_dist',
        or None if no suitable object found.
        """
        objects = self.get_semantic_objects()
        if not objects:
            return None

        obj_ids = list(objects.keys())
        rng.shuffle(obj_ids)

        for obj_id in obj_ids[:max_tries]:
            obj = objects[obj_id]
            center = obj["center"]
            try:
                nav_pt = self.pathfinder.snap_point(center.astype(np.float32))
            except Exception:
                continue
            nav_pt = np.array(nav_pt)
            if not np.all(np.isfinite(nav_pt)):
                continue
            d = self.geodesic_distance(from_pos, nav_pt)
            if min_dist <= d <= max_dist:
                return {
                    "object_id": obj_id,
                    "category": obj["category"],
                    "center": center,
                    "nav_point": nav_pt,
                    "geo_dist": d,
                }
        return None
