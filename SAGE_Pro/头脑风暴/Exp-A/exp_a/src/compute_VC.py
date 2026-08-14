"""
compute_VC.py — Step 5

Compute two VC proxies that are INDEPENDENT of the world model M:

  VC_enc  = ||z_start - z_end||_2
            (DINOv2 feature distance using raw frozen features, NOT via M's head)
            Loaded from the pre-saved features.npz written by compute_PE.py.

  VC_flow = mean(|optical_flow|) between start and end RGB images.
            Computed via cv2.calcOpticalFlowFarneback on grayscale images.
            Completely model-free.

Adds VC_enc and VC_flow columns to the DataFrame and saves
data/expA/branches_vc.pkl.
"""

from __future__ import annotations

import logging
import os

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

log = logging.getLogger(__name__)


# ── VC_enc ────────────────────────────────────────────────────────────────


def compute_vc_enc(z_starts: np.ndarray, z_ends: np.ndarray) -> np.ndarray:
    """
    VC_enc = L2 distance between raw DINOv2 features (no prediction head).
    Vectorised over all branches.
    """
    diff = z_starts - z_ends
    return np.linalg.norm(diff, axis=-1).astype(np.float32)


# ── VC_flow ───────────────────────────────────────────────────────────────


def _dense_optical_flow_magnitude(rgb1: np.ndarray, rgb2: np.ndarray) -> float:
    """
    Compute mean Farneback optical flow magnitude between two H×W×3 uint8 images.
    Returns scalar float.
    """
    gray1 = cv2.cvtColor(rgb1, cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(rgb2, cv2.COLOR_RGB2GRAY)

    flow = cv2.calcOpticalFlowFarneback(
        gray1, gray2,
        flow=None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )
    magnitude = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    return float(magnitude.mean())


def compute_vc_flow_batch(
    branch_ids: list[int],
    rgb_base: str,
    branches_data: dict,
) -> dict[int, float]:
    """
    Compute VC_flow for each branch in branch_ids.
    Returns {branch_id: vc_flow}.
    """
    # Build a quick lookup: branch_id → scene_id
    bid_to_scene: dict[int, str] = {}
    for scene_id, branches in branches_data.items():
        for b in branches:
            bid_to_scene[b["branch_id"]] = scene_id

    result: dict[int, float] = {}
    for bid in tqdm(branch_ids, desc="VC_flow"):
        scene_id = bid_to_scene.get(bid)
        if scene_id is None:
            result[bid] = float("nan")
            continue

        rgb_dir = os.path.join(rgb_base, scene_id)
        start_path = os.path.join(rgb_dir, f"{bid}_start.npy")
        end_path = os.path.join(rgb_dir, f"{bid}_end.npy")

        if not os.path.exists(start_path) or not os.path.exists(end_path):
            result[bid] = float("nan")
            continue

        try:
            rgb_start = np.load(start_path)
            rgb_end = np.load(end_path)
            result[bid] = _dense_optical_flow_magnitude(rgb_start, rgb_end)
        except Exception as e:
            log.warning("VC_flow failed for branch %d: %s", bid, e)
            result[bid] = float("nan")

    return result


# ── main entry ─────────────────────────────────────────────────────────────


def run(cfg: dict, project_root: str) -> str:
    """
    Compute VC_enc and VC_flow, add to DataFrame, save branches_vc.pkl.

    Returns path to branches_vc.pkl.
    """
    import json

    df_path = os.path.join(project_root, cfg["data_dir"], "branches_features.pkl")
    feat_path = os.path.join(project_root, cfg["data_dir"], "features", "features.npz")
    branches_path = os.path.join(project_root, cfg["data_dir"], "branches_raw.json")
    rgb_base = os.path.join(project_root, cfg["data_dir"], "rgb")
    out_path = os.path.join(project_root, cfg["data_dir"], "branches_vc.pkl")

    for p in [df_path, feat_path, branches_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Required file not found: {p}")

    if os.path.exists(out_path):
        log.info("branches_vc.pkl already exists — skipping.")
        return out_path

    df = pd.read_pickle(df_path)

    # ── VC_enc ────────────────────────────────────────────────────────────
    log.info("Loading features for VC_enc...")
    npz = np.load(feat_path, allow_pickle=True)
    feat_bids = [int(x) for x in npz["branch_ids"]]
    z_starts = npz["z_starts"]   # (N, 768)
    z_ends = npz["z_ends"]       # (N, 768)

    vc_enc_arr = compute_vc_enc(z_starts, z_ends)
    bid_to_vc_enc = {feat_bids[i]: float(vc_enc_arr[i]) for i in range(len(feat_bids))}
    df["VC_enc"] = df["branch_id"].map(bid_to_vc_enc)
    log.info(
        "VC_enc: mean=%.4f, std=%.4f", df["VC_enc"].mean(), df["VC_enc"].std()
    )

    # ── VC_flow ───────────────────────────────────────────────────────────
    log.info("Computing VC_flow via optical flow...")
    with open(branches_path) as f:
        branches_data: dict = json.load(f)

    branch_ids_all = df["branch_id"].tolist()
    vc_flow_map = compute_vc_flow_batch(branch_ids_all, rgb_base, branches_data)
    df["VC_flow"] = df["branch_id"].map(vc_flow_map)
    log.info(
        "VC_flow: mean=%.4f, std=%.4f (nan: %d)",
        df["VC_flow"].mean(), df["VC_flow"].std(), df["VC_flow"].isna().sum(),
    )

    df.to_pickle(out_path)
    log.info("Saved branches_vc.pkl: %d rows", len(df))
    return out_path
