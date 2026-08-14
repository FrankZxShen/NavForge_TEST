"""
sample_branches.py — Step 2

For each decision point, generate K waypoints (branches):
  • (K-2) frontier-biased: random nearby navigable points
  • 1 target-biased: navigable point on the path toward the target
  • 1 random: farther-range navigable point (≥ 2m)

Output: data/expA/branches_raw.json
  {
    "scene_id": [
      {
        "dp_id": int,
        "branch_id": int,  # global unique ID
        "branch_idx": int, # 0..K-1 within this decision point
        "branch_type": str,
        "waypoint": [x, y, z],
        "dp_pos": [x, y, z],
        "dp_angle": float,
        "target": {...},
        "geo_dp_to_waypoint": float,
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
from typing import Optional

import numpy as np
from tqdm import tqdm

log = logging.getLogger(__name__)


def _sample_target_biased_waypoint(
    sim_env,
    dp_pos: np.ndarray,
    target_nav_point: np.ndarray,
    rng: np.random.Generator,
    min_dist: float,
    max_dist: float,
    max_tries: int = 200,
) -> Optional[np.ndarray]:
    """
    Sample a waypoint biased toward the target: pick the navigable point
    within [min_dist, max_dist] that is closest to the direction of the target.
    Falls back to random if nothing in range.
    """
    direction = target_nav_point - dp_pos
    dir_len = float(np.linalg.norm(direction))
    if dir_len < 1e-6:
        return None
    direction_unit = direction / dir_len

    best_pt = None
    best_score = -np.inf

    for _ in range(max_tries):
        pt = sim_env.pathfinder.get_random_navigable_point()
        if abs(float(pt[1]) - sim_env.floor_height) > 0.5:
            continue
        pt_arr = np.array(pt)
        d = sim_env.geodesic_distance(dp_pos, pt_arr)
        if not (min_dist <= d <= max_dist):
            continue
        # Score by cosine alignment with target direction
        delta = pt_arr - dp_pos
        delta_len = float(np.linalg.norm(delta))
        if delta_len < 1e-6:
            continue
        cos_sim = float(np.dot(delta / delta_len, direction_unit))
        if cos_sim > best_score:
            best_score = cos_sim
            best_pt = pt_arr

    return best_pt


def sample_branches_for_dp(
    sim_env,
    dp: dict,
    cfg: dict,
    rng: np.random.Generator,
    branch_id_offset: int,
) -> list[dict]:
    """
    Generate K branch waypoints for a single decision point.
    """
    K = cfg["K"]
    wpt_min = cfg["waypoint_min_dist"]
    wpt_max = cfg["waypoint_max_dist"]
    dp_pos = np.array(dp["pos"])
    target_nav = np.array(dp["target"]["nav_point"])

    branches = []
    branch_types = (
        ["target_biased"]
        + ["random_far"]
        + ["frontier"] * (K - 2)
    )

    branch_idx = 0
    for btype in branch_types:
        waypoint = None

        if btype == "target_biased":
            waypoint = _sample_target_biased_waypoint(
                sim_env, dp_pos, target_nav, rng,
                min_dist=wpt_min, max_dist=wpt_max,
                max_tries=cfg["waypoint_max_tries"],
            )

        elif btype == "random_far":
            # Slightly farther random: [1.5×min, max]
            far_min = min(wpt_min * 1.5, wpt_max * 0.5)
            waypoint = sim_env.sample_navigable_point_near(
                dp_pos, min_dist=far_min, max_dist=wpt_max,
                max_tries=cfg["waypoint_max_tries"],
            )

        else:  # frontier
            waypoint = sim_env.sample_navigable_point_near(
                dp_pos, min_dist=wpt_min, max_dist=wpt_max,
                max_tries=cfg["waypoint_max_tries"],
            )

        if waypoint is None:
            # Fall back to any reachable point
            waypoint = sim_env.sample_navigable_point_near(
                dp_pos, min_dist=wpt_min, max_dist=wpt_max,
                max_tries=50,
            )

        if waypoint is None:
            log.warning(
                "dp_id=%d branch_idx=%d: could not find %s waypoint — skipping",
                dp["dp_id"], branch_idx, btype,
            )
            branch_idx += 1
            continue

        geo_dp_wpt = sim_env.geodesic_distance(dp_pos, waypoint)
        bid = branch_id_offset + len(branches)

        branches.append(
            {
                "dp_id": dp["dp_id"],
                "branch_id": bid,
                "branch_idx": branch_idx,
                "branch_type": btype,
                "waypoint": waypoint.tolist(),
                "dp_pos": dp["pos"],
                "dp_angle": dp["angle"],
                "target": dp["target"],
                "geo_dp_to_waypoint": float(geo_dp_wpt),
            }
        )
        branch_idx += 1

    return branches


# ── main entry ─────────────────────────────────────────────────────────────


def run(cfg: dict, project_root: str) -> str:
    """
    Sample branches for all decision points.

    Returns path to the saved branches_raw.json.
    """
    from exp_a.src.sage_bridge import SimEnv

    dp_path = os.path.join(project_root, cfg["data_dir"], "decision_points.json")
    out_path = os.path.join(project_root, cfg["data_dir"], "branches_raw.json")

    if not os.path.exists(dp_path):
        raise FileNotFoundError(
            f"decision_points.json not found at {dp_path}. "
            "Run sample_decision_points first."
        )
    if os.path.exists(out_path):
        log.info("branches_raw.json already exists — skipping.")
        return out_path

    with open(dp_path) as f:
        dp_data: dict = json.load(f)

    rng = np.random.default_rng(cfg["seed"] + 1)
    result: dict[str, list] = {}
    branch_id_offset = 0

    for scene_id, dps in tqdm(dp_data.items(), desc="scenes"):
        if not dps:
            result[scene_id] = []
            continue

        try:
            with SimEnv(scene_id, cfg) as sim_env:
                scene_branches = []
                for dp in dps:
                    branches = sample_branches_for_dp(
                        sim_env, dp, cfg, rng, branch_id_offset
                    )
                    scene_branches.extend(branches)
                    branch_id_offset += len(branches)
            result[scene_id] = scene_branches
            log.info(
                "  %s: %d branches across %d DPs",
                scene_id, len(scene_branches), len(dps),
            )
        except Exception as e:
            log.error("Error processing scene %s: %s", scene_id, e, exc_info=True)
            result[scene_id] = []

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    total = sum(len(v) for v in result.values())
    log.info("Saved %d branches to %s", total, out_path)
    return out_path
