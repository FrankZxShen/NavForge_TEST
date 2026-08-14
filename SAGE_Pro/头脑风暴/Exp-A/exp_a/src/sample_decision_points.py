"""
sample_decision_points.py — Step 1

Sample N scenes × M navigable decision points per scene.
Each decision point must have:
  • ≥ K navigable waypoints in [min_dist, max_dist] geodesic distance
  • a reachable target object at [target_min_dist, target_max_dist] geodesic distance

Output: data/expA/decision_points.json
  {
    "scene_id": [
      {
        "dp_id": int,
        "pos": [x, y, z],
        "angle": float,
        "target": {object_id, category, center, nav_point, geo_dist},
        "n_candidates": int,
      },
      ...
    ],
    ...
  }
"""

from __future__ import annotations

import json
import logging
import os
import random
from typing import Optional

import numpy as np
from tqdm import tqdm

log = logging.getLogger(__name__)


# ── scene discovery ────────────────────────────────────────────────────────


#: All four assets are required for an Exp-A-eligible scene:
#:   .basis.glb       — scene mesh
#:   .basis.navmesh   — navmesh (used by the pathfinder)
#:   .semantic.glb    — HM3D-Semantics-v0.2 colour-coded semantic mesh
#:   .semantic.txt    — object_id → category mapping (parsed by sage_bridge)
REQUIRED_SUFFIXES = (
    ".basis.glb",
    ".basis.navmesh",
    ".semantic.glb",
    ".semantic.txt",
)


def discover_scenes(cfg: dict) -> list[str]:
    """
    Return a sorted list of HM3D scene IDs in the requested split that have
    ALL FOUR required assets.

    Scenes that are missing the semantic mesh or annotation file are skipped
    and the omissions are logged so the user can see which scenes were filtered
    out and why.
    """
    split = cfg.get("scene_split", "val")
    data_root = os.path.join(cfg["scene_data_path"], split)

    if not os.path.isdir(data_root):
        raise FileNotFoundError(
            f"HM3D split directory not found: {data_root}. "
            "Set scene_data_path and scene_split in expA.yaml."
        )

    scene_ids: list[str] = []
    skipped: dict[str, list[str]] = {}  # scene_id → list of missing suffixes

    for entry in sorted(os.listdir(data_root)):
        scene_dir = os.path.join(data_root, entry)
        if not os.path.isdir(scene_dir):
            continue
        # HM3D scene dirs are named like "00009-vLpv2VX547B"; the asset files
        # use the trailing part as their stem.
        name = entry.split("-")[1] if "-" in entry else entry

        missing = [
            suf for suf in REQUIRED_SUFFIXES
            if not os.path.exists(os.path.join(scene_dir, name + suf))
        ]

        if not missing:
            scene_ids.append(entry)
        else:
            skipped[entry] = missing

    # ── Logging ──────────────────────────────────────────────────────────
    log.info(
        "Scene discovery in %s: %d eligible, %d skipped (missing assets)",
        data_root, len(scene_ids), len(skipped),
    )
    if skipped:
        # Show a small sample so the user can sanity-check the filter
        sample = list(skipped.items())[:10]
        for sid, miss in sample:
            log.info("  skip  %s  missing: %s", sid, ", ".join(miss))
        if len(skipped) > len(sample):
            log.info("  ... (%d more skipped scenes not shown)", len(skipped) - len(sample))

    if not scene_ids:
        raise RuntimeError(
            f"No HM3D scenes with complete semantic assets found in {data_root}. "
            "Exp-A requires both .semantic.glb and .semantic.txt for every scene. "
            "Verify that you downloaded HM3D-Semantics-v0.2 (not just the base HM3D meshes)."
        )

    return scene_ids


# ── decision point sampling ────────────────────────────────────────────────


def _count_reachable_waypoints(
    sim_env,
    pos: np.ndarray,
    min_dist: float,
    max_dist: float,
    n_sample: int = 50,
) -> int:
    """Estimate the number of navigable waypoints in [min_dist, max_dist] from pos."""
    count = 0
    for _ in range(n_sample):
        pt = sim_env.pathfinder.get_random_navigable_point()
        if abs(float(pt[1]) - sim_env.floor_height) > 0.5:
            continue
        d = sim_env.geodesic_distance(pos, np.array(pt))
        if min_dist <= d <= max_dist:
            count += 1
    # Scale to full estimate: if n_sample=50 and count=12, that means ~24% of
    # random navmesh points are in range — sufficient for K=4 waypoints.
    return count


def sample_decision_points_for_scene(
    sim_env,
    scene_id: str,
    cfg: dict,
    rng: np.random.Generator,
    dp_id_offset: int = 0,
) -> list[dict]:
    """
    Sample up to decision_points_per_scene valid decision points in scene_id.

    A valid point has:
      - At least K navigable waypoints in [waypoint_min_dist, waypoint_max_dist]
      - A reachable target object in [target_min_dist, target_max_dist]
    """
    n_target = cfg["decision_points_per_scene"]
    K = cfg["K"]
    wpt_min = cfg["waypoint_min_dist"]
    wpt_max = cfg["waypoint_max_dist"]

    dps = []
    max_attempts = n_target * 20  # try up to 20× to get n_target points
    attempts = 0

    while len(dps) < n_target and attempts < max_attempts:
        attempts += 1

        # Sample a random navigable point
        pos = sim_env.sample_navigable_point()
        angle = float(rng.uniform(0, 2 * np.pi))

        # Check reachable waypoints count (fast heuristic: 40 probes)
        n_reachable = _count_reachable_waypoints(sim_env, pos, wpt_min, wpt_max, n_sample=40)
        if n_reachable < K:
            continue

        # Sample a target object
        target = sim_env.sample_target_object(
            pos,
            rng,
            min_dist=cfg["target_min_dist"],
            max_dist=cfg["target_max_dist"],
            max_tries=cfg["target_max_tries"],
        )
        if target is None:
            continue

        dp_id = dp_id_offset + len(dps)
        dps.append(
            {
                "dp_id": dp_id,
                "pos": pos.tolist(),
                "angle": angle,
                "target": {
                    "object_id": int(target["object_id"]),
                    "category": target["category"],
                    "center": target["center"].tolist(),
                    "nav_point": target["nav_point"].tolist(),
                    "geo_dist": float(target["geo_dist"]),
                },
                "n_waypoint_candidates": n_reachable,
            }
        )

    if len(dps) < n_target:
        log.warning(
            "Scene %s: only found %d/%d decision points after %d attempts.",
            scene_id,
            len(dps),
            n_target,
            attempts,
        )

    return dps


# ── main entry ─────────────────────────────────────────────────────────────


def run(cfg: dict, project_root: str) -> str:
    """
    Sample decision points for all scenes.

    Returns path to the saved decision_points.json.
    """
    from exp_a.src.sage_bridge import SimEnv  # avoid circular on import

    out_path = os.path.join(project_root, cfg["data_dir"], "decision_points.json")

    if os.path.exists(out_path):
        log.info("decision_points.json already exists — skipping. (Use --force to re-run.)")
        return out_path

    rng = np.random.default_rng(cfg["seed"])
    random.seed(cfg["seed"])

    # Discover scenes
    all_scene_ids = discover_scenes(cfg)
    n_scenes = cfg["n_scenes"]
    if len(all_scene_ids) < n_scenes:
        log.warning(
            "Only %d scenes found; requested %d.", len(all_scene_ids), n_scenes
        )
        n_scenes = len(all_scene_ids)

    # Shuffle and take n_scenes
    rng.shuffle(all_scene_ids)
    selected_scenes = all_scene_ids[:n_scenes]

    log.info("Sampling decision points: %d scenes × %d DPs",
             n_scenes, cfg["decision_points_per_scene"])

    result: dict[str, list] = {}
    dp_id_offset = 0

    for scene_id in tqdm(selected_scenes, desc="scenes"):
        try:
            with SimEnv(scene_id, cfg) as sim_env:
                dps = sample_decision_points_for_scene(
                    sim_env, scene_id, cfg, rng, dp_id_offset=dp_id_offset
                )
            result[scene_id] = dps
            dp_id_offset += len(dps)
            log.info("  %s: %d decision points", scene_id, len(dps))
        except Exception as e:
            log.error("Error processing scene %s: %s", scene_id, e, exc_info=True)
            result[scene_id] = []

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    total = sum(len(v) for v in result.values())
    log.info("Saved %d decision points to %s", total, out_path)
    return out_path
