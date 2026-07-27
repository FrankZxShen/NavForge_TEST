"""
Shim: exp_a.src.compute_U — minimal reconstruction for NavForge Phase 1.
"""
import math


def compute_u_geo(geo_start, geo_end, n_steps_taken, step_len):
    """Grounded utility from geodesic progress toward target.

    U_geo = (geo_start - geo_end) / (step_len * n_steps_taken)
    Positive = approached target; negative = moved away; inf/-inf → 0.
    """
    denom = step_len * max(n_steps_taken, 1)
    if not (math.isfinite(geo_start) and math.isfinite(geo_end)):
        return 0.0
    return (geo_start - geo_end) / denom


def compute_u_cov(sem_ids_start, sem_ids_end, total_objs):
    """Novelty bonus: fraction of total scene objects first seen during this branch.

    Higher = more new objects discovered.
    """
    if total_objs <= 0:
        return 0.0
    nov = len(set(sem_ids_end) - set(sem_ids_start))
    return nov / max(total_objs, 1)
