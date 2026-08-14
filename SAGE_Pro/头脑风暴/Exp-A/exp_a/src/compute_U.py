"""
compute_U.py — Step 6

Compute utility U for each branch:

  U_geo  = (geo_start - geo_end) / (n_steps_taken * step_len)
           normalised geodesic improvement toward the target object.
           Positive = got closer; negative = moved away.

  U_cov  = |new_semantic_ids_at_end - semantic_ids_at_start| / total_obj_count
           fraction of new semantic object instances first seen at branch end.
           Uses GT semantic sensor, independent of any learned model.

  is_dead_end  — already computed in probe_with_rollback; imported from metadata.

  U      = U_geo + alpha * U_cov + dead_end_penalty * is_dead_end

Saves data/expA/branches_u.pkl  (all previous columns plus U, U_geo, U_cov, is_dead_end).
Also writes data/expA/branches.parquet — the final analysis-ready table.
"""

from __future__ import annotations

import json
import logging
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

log = logging.getLogger(__name__)


# ── U_geo ─────────────────────────────────────────────────────────────────


def compute_u_geo(
    geo_start: float,
    geo_end: float,
    n_steps: int,
    step_len: float,
) -> float:
    """Normalised geodesic improvement; clipped to [-3, 3] to avoid outliers."""
    denom = max(n_steps * step_len, 1e-6)
    raw = (geo_start - geo_end) / denom
    return float(np.clip(raw, -3.0, 3.0))


# ── U_cov ─────────────────────────────────────────────────────────────────


def compute_u_cov(
    sem_ids_start: list[int],
    sem_ids_end: list[int],
    total_obj_count: int,
) -> float:
    """
    Fraction of NEW semantic object instances seen at branch end.
    new_ids = set(sem_ids_end) - set(sem_ids_start)
    """
    if total_obj_count == 0:
        return 0.0
    new_ids = set(sem_ids_end) - set(sem_ids_start)
    return float(len(new_ids)) / float(total_obj_count)


# ── main entry ─────────────────────────────────────────────────────────────


def run(cfg: dict, project_root: str) -> str:
    """
    Compute U_geo, U_cov, is_dead_end, and U for all branches.
    Saves branches_u.pkl and the final branches.parquet.

    Returns path to branches.parquet.
    """
    vc_path = os.path.join(project_root, cfg["data_dir"], "branches_vc.pkl")
    meta_path = os.path.join(project_root, cfg["data_dir"], "probe_metadata.json")
    branches_path = os.path.join(project_root, cfg["data_dir"], "branches_raw.json")
    out_pkl = os.path.join(project_root, cfg["data_dir"], "branches_u.pkl")
    out_parquet = os.path.join(project_root, cfg["data_dir"], "branches.parquet")

    for p in [vc_path, meta_path, branches_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Required file not found: {p}")

    if os.path.exists(out_parquet):
        log.info("branches.parquet already exists — skipping.")
        return out_parquet

    df = pd.read_pickle(vc_path)

    with open(meta_path) as f:
        metadata: dict = json.load(f)

    with open(branches_path) as f:
        branches_raw: dict = json.load(f)

    # Count total semantic objects per scene (for U_cov normalisation)
    # We use the union of all semantic IDs observed at any start obs per scene
    scene_total_objs: dict[str, int] = {}
    for scene_id, branches in branches_raw.items():
        all_ids: set[int] = set()
        for b in branches:
            bid_str = str(b["branch_id"])
            if bid_str in metadata:
                all_ids.update(metadata[bid_str].get("sem_ids_start", []))
                all_ids.update(metadata[bid_str].get("sem_ids_end", []))
        scene_total_objs[scene_id] = max(len(all_ids), 1)

    alpha = cfg["alpha"]
    dead_penalty = cfg["dead_end_penalty"]
    step_len = cfg["step_len"]

    # ── Compute per-branch U ──────────────────────────────────────────────
    rows_u_geo: list[float] = []
    rows_u_cov: list[float] = []
    rows_is_dead_end: list[bool] = []
    rows_u: list[float] = []
    rows_geo_start: list[float] = []
    rows_geo_end: list[float] = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="compute U"):
        bid_str = str(int(row["branch_id"]))
        scene_id = row["scene_id"]
        meta = metadata.get(bid_str)

        if meta is None:
            # No probe data — fill with NaN
            rows_u_geo.append(float("nan"))
            rows_u_cov.append(float("nan"))
            rows_is_dead_end.append(False)
            rows_u.append(float("nan"))
            rows_geo_start.append(float("nan"))
            rows_geo_end.append(float("nan"))
            continue

        geo_start = float(meta.get("geo_start", float("inf")))
        geo_end = float(meta.get("geo_end", float("inf")))
        n_steps = int(meta.get("n_steps_taken", cfg["k"]))
        sem_ids_start = meta.get("sem_ids_start", [])
        sem_ids_end = meta.get("sem_ids_end", [])
        is_dead_end = bool(meta.get("is_dead_end_raw", False))
        total_objs = scene_total_objs.get(scene_id, 1)

        # Handle inf geodesic (target unreachable from branch end)
        if not np.isfinite(geo_start) or not np.isfinite(geo_end):
            u_geo = float("nan")
            u_cov = 0.0
            u = float("nan")
        else:
            u_geo = compute_u_geo(geo_start, geo_end, n_steps, step_len)
            u_cov = compute_u_cov(sem_ids_start, sem_ids_end, total_objs)
            u = u_geo + alpha * u_cov + (dead_penalty if is_dead_end else 0.0)

        rows_u_geo.append(u_geo)
        rows_u_cov.append(u_cov)
        rows_is_dead_end.append(is_dead_end)
        rows_u.append(u)
        rows_geo_start.append(geo_start)
        rows_geo_end.append(geo_end)

    df["U_geo"] = rows_u_geo
    df["U_cov"] = rows_u_cov
    df["is_dead_end"] = rows_is_dead_end
    df["U"] = rows_u
    df["geo_start"] = rows_geo_start
    df["geo_end"] = rows_geo_end

    # ── Save intermediate pkl ─────────────────────────────────────────────
    df.to_pickle(out_pkl)
    log.info("Saved branches_u.pkl: %d rows", len(df))

    # ── Build final parquet: select and rename columns ────────────────────
    parquet_cols = [
        "scene_id", "dp_id", "branch_id", "branch_idx", "branch_type",
        "PE", "VC_enc", "VC_flow",
        "U", "U_geo", "U_cov",
        "is_dead_end",
        "geo_start", "geo_end",
        "split",
        "geo_dp_to_waypoint",
    ]
    # Only keep columns that exist
    parquet_cols = [c for c in parquet_cols if c in df.columns]
    parquet_df = df[parquet_cols].copy()

    try:
        parquet_df.to_parquet(out_parquet, index=False)
        saved_fmt = "parquet"
    except ImportError as e:
        log.warning(
            "Parquet engine not available (%s). Saving pickle fallback to %s",
            e,
            out_parquet,
        )
        parquet_df.to_pickle(out_parquet)
        saved_fmt = "pickle"
    log.info(
        "Saved branches.parquet (%s): %d rows, %d cols",
        saved_fmt,
        len(parquet_df),
        len(parquet_cols),
    )

    # Summary
    clean = parquet_df.dropna(subset=["PE", "U", "VC_enc", "VC_flow"])
    log.info(
        "Clean rows (no NaN in PE/U/VC): %d / %d",
        len(clean), len(parquet_df),
    )
    log.info(
        "U  : mean=%.3f  std=%.3f", clean["U"].mean(), clean["U"].std()
    )
    log.info(
        "U_geo: mean=%.3f  std=%.3f", clean["U_geo"].mean(), clean["U_geo"].std()
    )
    log.info(
        "PE   : mean=%.3f  std=%.3f", clean["PE"].mean(), clean["PE"].std()
    )

    return out_parquet
