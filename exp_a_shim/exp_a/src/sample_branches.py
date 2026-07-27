"""
Shim: exp_a.src.sample_branches — minimal reconstruction for NavForge Phase 1.

Provides the original (reachability-filtered) branch sampler as a fallback.
Phase 1 uses the built-in euclid sampler (build_branches.sample_branches_euclid) by default.
"""
import numpy as np


def sample_branches_for_dp(env, dp, cfg, rng, branch_id_offset):
    """Original Exp-A branch sampler with geodesic reachability filtering.

    NOTE: Phase 1 uses --wpmode euclid which calls build_branches.sample_branches_euclid
    instead. This function is kept for backward compatibility only.
    """
    K = cfg.get("K", 4)
    wmin = cfg.get("waypoint_min_dist", 0.8)
    wmax = cfg.get("waypoint_max_dist", 4.0)
    max_tries = cfg.get("waypoint_max_tries", 25)

    dp_pos = np.array(dp["pos"])
    target_nav = np.array(dp["target"]["nav_point"])

    branches = []
    for bi in range(K):
        # Try to find a reachable waypoint within [wmin, wmax]
        wp = None
        for _ in range(max_tries):
            candidate = env.sample_navigable_point_near(dp_pos, wmin, wmax)
            if candidate is None:
                continue
            geo = env.geodesic_distance(dp_pos, candidate)
            if np.isfinite(geo) and wmin <= geo <= wmax:
                wp = candidate
                break
        if wp is None:
            continue

        btype = "target_biased" if bi == 0 else ("random_far" if bi == 1 else "frontier")
        branches.append({
            "dp_id": dp["dp_id"],
            "branch_id": branch_id_offset + len(branches),
            "branch_idx": bi,
            "branch_type": btype,
            "waypoint": np.asarray(wp).tolist(),
            "dp_pos": dp["pos"],
            "dp_angle": dp["angle"],
            "target": dp["target"],
            "geo_dp_to_waypoint": float(env.geodesic_distance(dp_pos, wp)),
        })

    return branches
