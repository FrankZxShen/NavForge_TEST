"""
probe_with_rollback.py — Step 3

For each branch, execute k steps toward the waypoint via the SAGE follower
(sim_env.step_toward), record start and end observations, then rollback
the agent state.

For each branch, saves:
  data/expA/rgb/{scene_id}/{branch_id}_start.npy   — (store_rgb_size, store_rgb_size, 3) uint8
  data/expA/rgb/{scene_id}/{branch_id}_end.npy     — same
  data/expA/rgb/{scene_id}/{branch_id}_semantic_start.npy  — (H, W) int32
  data/expA/rgb/{scene_id}/{branch_id}_semantic_end.npy    — same

Also writes data/expA/probe_metadata.json with per-branch trajectory info:
  { branch_id: {geo_start, geo_end, n_steps_taken, end_pos, semantic_ids_start,
                semantic_ids_end, is_dead_end_raw, ...}, ... }
"""

from __future__ import annotations

import json
import logging
import os
from typing import Optional

import cv2
import numpy as np
from tqdm import tqdm

log = logging.getLogger(__name__)


# ── probe execution ────────────────────────────────────────────────────────


def _resize_rgb(rgb: np.ndarray, size: int) -> np.ndarray:
    """Resize H×W×3 uint8 image to size×size."""
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)


def probe_branch(
    sim_env,
    branch: dict,
    cfg: dict,
    rgb_dir: str,
) -> Optional[dict]:
    """
    Execute one branch probe with state rollback.

    Returns metadata dict or None on failure.
    """
    branch_id = branch["branch_id"]
    k = cfg["k"]
    step_len = cfg["step_len"]
    store_size = cfg["store_rgb_size"]
    n_views = cfg["n_views"]
    view_angle_deg = cfg["view_angle_deg"]

    dp_pos = np.array(branch["dp_pos"])
    dp_angle = float(branch["dp_angle"])
    waypoint = np.array(branch["waypoint"])
    target_nav = np.array(branch["target"]["nav_point"])

    # ── Save state (rollback anchor) ─────────────────────────────────────
    saved_state = sim_env.get_agent_state()

    try:
        # ── Start observation ─────────────────────────────────────────────
        start_obs_list = sim_env.get_multiview_observations(
            dp_pos, dp_angle, n_views=n_views, view_angle_deg=view_angle_deg
        )
        # Use forward view for storage (index n_views//2)
        forward_idx = n_views // 2
        start_rgb = start_obs_list[forward_idx]["rgb"]
        start_semantic = start_obs_list[forward_idx]["semantic"]

        geo_start = sim_env.geodesic_distance(dp_pos, target_nav)

        # ── Walk k steps ─────────────────────────────────────────────────
        cur_pos = dp_pos.copy()
        cur_angle = dp_angle
        pos_history = [cur_pos.copy()]
        geo_per_step: list[float] = []

        for _step in range(k):
            new_pos, new_angle, reached = sim_env.step_toward(
                cur_pos, cur_angle, waypoint, step_len
            )
            cur_pos = new_pos
            cur_angle = new_angle
            pos_history.append(cur_pos.copy())
            geo_per_step.append(
                sim_env.geodesic_distance(cur_pos, target_nav)
            )
            if reached:
                break

        n_steps_taken = len(pos_history) - 1
        end_pos = cur_pos.copy()
        geo_end = sim_env.geodesic_distance(end_pos, target_nav)

        # ── End observation ───────────────────────────────────────────────
        end_obs_list = sim_env.get_multiview_observations(
            end_pos, cur_angle, n_views=n_views, view_angle_deg=view_angle_deg
        )
        end_rgb = end_obs_list[forward_idx]["rgb"]
        end_semantic = end_obs_list[forward_idx]["semantic"]

        # ── Dead-end detection ────────────────────────────────────────────
        dead_end_thr = cfg["dead_end_threshold"] * step_len
        dead_end_k = cfg["dead_end_consecutive"]
        consecutive_stall = 0
        is_dead_end = False
        for i in range(len(pos_history) - 1):
            moved = float(np.linalg.norm(pos_history[i + 1] - pos_history[i]))
            if moved < dead_end_thr:
                consecutive_stall += 1
                if consecutive_stall >= dead_end_k:
                    is_dead_end = True
                    break
            else:
                consecutive_stall = 0

        # ── Save RGB and semantic arrays ──────────────────────────────────
        os.makedirs(rgb_dir, exist_ok=True)

        start_rgb_small = _resize_rgb(start_rgb, store_size)
        end_rgb_small = _resize_rgb(end_rgb, store_size)

        np.save(os.path.join(rgb_dir, f"{branch_id}_start.npy"), start_rgb_small)
        np.save(os.path.join(rgb_dir, f"{branch_id}_end.npy"), end_rgb_small)
        np.save(os.path.join(rgb_dir, f"{branch_id}_sem_start.npy"), start_semantic)
        np.save(os.path.join(rgb_dir, f"{branch_id}_sem_end.npy"), end_semantic)

        # Collect unique semantic object IDs seen (for U_cov)
        sem_ids_start = [int(x) for x in np.unique(start_semantic) if x > 0]
        sem_ids_end = [int(x) for x in np.unique(end_semantic) if x > 0]

        return {
            "branch_id": branch_id,
            "geo_start": float(geo_start),
            "geo_end": float(geo_end),
            "geo_per_step": [float(g) for g in geo_per_step],
            "n_steps_taken": n_steps_taken,
            "end_pos": end_pos.tolist(),
            "sem_ids_start": sem_ids_start,
            "sem_ids_end": sem_ids_end,
            "is_dead_end_raw": bool(is_dead_end),
        }

    finally:
        # ── Rollback ─────────────────────────────────────────────────────
        sim_env.set_agent_state(saved_state)


# ── main entry ─────────────────────────────────────────────────────────────


def run(cfg: dict, project_root: str) -> str:
    """
    Probe all branches and save observations + metadata.

    Returns path to probe_metadata.json.
    """
    from exp_a.src.sage_bridge import SimEnv

    branches_path = os.path.join(project_root, cfg["data_dir"], "branches_raw.json")
    out_meta_path = os.path.join(project_root, cfg["data_dir"], "probe_metadata.json")
    rgb_base = os.path.join(project_root, cfg["data_dir"], "rgb")

    if not os.path.exists(branches_path):
        raise FileNotFoundError(f"branches_raw.json not found: {branches_path}")
    if os.path.exists(out_meta_path):
        log.info("probe_metadata.json already exists — skipping.")
        return out_meta_path

    with open(branches_path) as f:
        branches_data: dict = json.load(f)

    metadata: dict[int, dict] = {}
    scene_ids = list(branches_data.keys())

    for scene_id in tqdm(scene_ids, desc="scenes"):
        branches = branches_data[scene_id]
        if not branches:
            continue

        rgb_dir = os.path.join(rgb_base, scene_id)

        try:
            with SimEnv(scene_id, cfg) as sim_env:
                for branch in tqdm(branches, desc=f"  {scene_id}", leave=False):
                    try:
                        meta = probe_branch(sim_env, branch, cfg, rgb_dir)
                        if meta is not None:
                            metadata[branch["branch_id"]] = meta
                    except Exception as e:
                        log.warning(
                            "Branch %d probe failed: %s",
                            branch["branch_id"], e,
                        )
        except Exception as e:
            log.error("Scene %s failed: %s", scene_id, e, exc_info=True)

    os.makedirs(os.path.dirname(out_meta_path), exist_ok=True)
    with open(out_meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    log.info("Probe metadata saved: %d branches → %s", len(metadata), out_meta_path)
    return out_meta_path
