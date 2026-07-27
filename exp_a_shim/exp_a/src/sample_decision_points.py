"""
Shim: exp_a.src.sample_decision_points — minimal reconstruction for NavForge Phase 1.
"""
import numpy as np


def sample_decision_points_for_scene(env, tag, cfg, rng, dp_id_offset=0):
    """Sample random decision points from the navmesh.

    Each DP has a random position + orientation + a sampled target object.
    """
    n = cfg.get("decision_points_per_scene", 3)
    dps = []
    for i in range(n):
        raw = env.pathfinder.get_random_navigable_point()
        pos = np.array(raw, dtype=np.float64)
        angle = float(rng.uniform(0, 2 * np.pi))
        target = env.sample_target_object(pos, rng,
                                          min_dist=cfg.get("target_min_dist", 1.5),
                                          max_dist=cfg.get("target_max_dist", 8.0),
                                          max_tries=cfg.get("target_max_tries", 40))
        # Fallback: synthetic target if no real one found
        if target is None:
            target = {"object_id": -1, "category": "none", "center": pos.tolist(),
                      "nav_point": pos.tolist(), "geo_dist": 0.0}
        dps.append({
            "dp_id": dp_id_offset + i,
            "pos": pos.tolist(),
            "angle": angle,
            "target": {
                "object_id": int(target["object_id"]),
                "category": target["category"],
                "center": np.asarray(target["center"]).tolist(),
                "nav_point": np.asarray(target["nav_point"]).tolist(),
                "geo_dist": float(target["geo_dist"]),
            },
            "n_waypoint_candidates": -1,
            "structural": False,
        })
    return dps
