"""
Shim: exp_a.src.probe_with_rollback — minimal reconstruction for NavForge Phase 1.

Replaces the original Exp-A function. Probes a single branch by stepping
the agent from the DP toward the waypoint and recording grounded outcomes.
"""
import numpy as np
import math
import os


def probe_branch(env, branch, cfg, rgb_dir):
    """Probe one branch: step from dp_pos toward waypoint, record outcomes.

    Returns dict with:
      geo_start/geo_end  — geodesic distance to TARGET at start/end of probe (meters, inf=unreachable)
      n_steps_taken      — actual steps taken before stall/premature stop
      is_dead_end_raw    — True if consecutive steps moved less than dead_end_threshold
      sem_ids_start/end  — set of semantic object IDs visible at start/end
    """
    k = cfg.get("k", 3)
    step_len = cfg.get("step_len", 0.5)
    dead_end_threshold = cfg.get("dead_end_threshold", 0.15)
    dead_end_consecutive = cfg.get("dead_end_consecutive", 2)

    dp_pos = np.array(branch["dp_pos"], dtype=np.float64)
    dp_angle = float(branch.get("dp_angle", 0.0))
    waypoint = np.array(branch["waypoint"], dtype=np.float64)
    target_nav = np.array(branch["target"]["nav_point"], dtype=np.float64)

    # Start observation
    start_obs = env.get_observation(dp_pos, dp_angle)
    geo_start = float(env.geodesic_distance(dp_pos, target_nav))
    sem_ids_start = set(int(sid) for sid in np.unique(start_obs["semantic"]) if sid > 0)

    # Step toward waypoint (step_len per step, up to k steps)
    pos = dp_pos.copy()
    angle = dp_angle
    n_steps = 0
    stall_count = 0
    is_dead_end = False

    for step_i in range(k):
        prev_pos = pos.copy()
        pos, angle, reached = env.step_toward(pos, angle, waypoint, step_len)

        moved = float(np.linalg.norm(pos - prev_pos))
        n_steps += 1

        if moved < dead_end_threshold:
            stall_count += 1
        else:
            stall_count = 0

        if stall_count >= dead_end_consecutive:
            is_dead_end = True
            break

    # End observation
    end_angle = float(math.atan2(waypoint[2] - pos[2], waypoint[0] - pos[0]))
    end_obs = env.get_observation(pos, end_angle)
    geo_end = float(env.geodesic_distance(pos, target_nav))
    sem_ids_end = set(int(sid) for sid in np.unique(end_obs["semantic"]) if sid > 0)

    return {
        "geo_start": geo_start,
        "geo_end": geo_end,
        "n_steps_taken": n_steps,
        "is_dead_end_raw": is_dead_end,
        "sem_ids_start": sorted(sem_ids_start),
        "sem_ids_end": sorted(sem_ids_end),
    }
