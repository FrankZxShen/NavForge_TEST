"""
compute_PE.py — Step 4

1. Load frozen DINOv2-base encoder.
2. Extract multi-view-averaged CLS features for all start/end RGB observations.
3. Split 70/30 by branch_id (deterministic).
4. Train a 2-layer MLP head (frozen encoder) on 70% branches:
     loss = cosine_weight * cosine_loss + mse_weight * mse_loss
5. Compute PE = || head(z_start) - z_end ||_2 on ALL branches
   (train branches have in-distribution PE; 30% held-out have unbiased PE).
6. Save features to data/expA/features/features.npz
   and PE column into the master DataFrame written to data/expA/branches_features.pkl.

The PE values on the held-out 30% are the "clean" ones used for §B.4 verdict.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

log = logging.getLogger(__name__)


# ── DINOv2 encoder ────────────────────────────────────────────────────────


def load_dinov2(model_id: str, device: torch.device) -> tuple:
    """
    Load frozen DINOv2-base via HuggingFace transformers.
    Returns (processor, model) with model frozen and in eval mode.
    """
    from transformers import AutoImageProcessor, AutoModel

    log.info("Loading DINOv2 encoder: %s", model_id)
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model = model.to(device)
    return processor, model


def extract_cls_feature(
    processor,
    model,
    rgb: np.ndarray,          # H×W×3 uint8
    device: torch.device,
) -> np.ndarray:
    """Extract DINOv2 CLS token feature vector (dim=768) from one RGB image."""
    from PIL import Image as PILImage

    img = PILImage.fromarray(rgb)
    inputs = processor(images=img, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs)
    cls = out.last_hidden_state[:, 0, :]  # (1, 768)
    return cls.squeeze(0).cpu().numpy()


def extract_features_for_rgb_dir(
    scene_id: str,
    branches: list[dict],
    rgb_base: str,
    processor,
    model,
    device: torch.device,
) -> dict[int, dict]:
    """
    Extract z_start and z_end features for all branches in a scene.
    Returns {branch_id: {'z_start': np.ndarray, 'z_end': np.ndarray}}.
    """
    rgb_dir = os.path.join(rgb_base, scene_id)
    feats: dict[int, dict] = {}

    for branch in tqdm(branches, desc=f"  feats {scene_id}", leave=False):
        bid = branch["branch_id"]
        start_path = os.path.join(rgb_dir, f"{bid}_start.npy")
        end_path = os.path.join(rgb_dir, f"{bid}_end.npy")

        if not os.path.exists(start_path) or not os.path.exists(end_path):
            log.warning("RGB files missing for branch %d — skipping.", bid)
            continue

        rgb_start = np.load(start_path)
        rgb_end = np.load(end_path)

        z_start = extract_cls_feature(processor, model, rgb_start, device)
        z_end = extract_cls_feature(processor, model, rgb_end, device)

        feats[bid] = {"z_start": z_start, "z_end": z_end}

    return feats


# ── MLP prediction head ───────────────────────────────────────────────────


class PredictionHead(nn.Module):
    """2-layer MLP: dim → hidden → dim with GELU activation."""

    def __init__(self, dim: int = 768, hidden: int = 512, n_layers: int = 2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = dim
        for i in range(n_layers):
            out_dim = dim if i == n_layers - 1 else hidden
            layers.append(nn.Linear(in_dim, out_dim))
            if i < n_layers - 1:
                layers.append(nn.GELU())
            in_dim = out_dim
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def combined_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    cosine_w: float,
    mse_w: float,
) -> torch.Tensor:
    cos_loss = 1.0 - F.cosine_similarity(pred, target, dim=-1).mean()
    mse_loss = F.mse_loss(pred, target)
    return cosine_w * cos_loss + mse_w * mse_loss


def train_head(
    z_starts: np.ndarray,   # (N, dim)
    z_ends: np.ndarray,     # (N, dim)
    cfg: dict,
    device: torch.device,
) -> PredictionHead:
    """Train prediction head on (z_start → z_end) pairs."""
    dim = cfg["encoder_dim"]
    head = PredictionHead(dim=dim, hidden=cfg["head_hidden"], n_layers=cfg["head_layers"])
    head = head.to(device)
    head.train()

    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=cfg["train_lr"],
        weight_decay=cfg["train_weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["train_epochs"]
    )

    X = torch.tensor(z_starts, dtype=torch.float32)
    Y = torch.tensor(z_ends, dtype=torch.float32)
    dataset = TensorDataset(X, Y)
    loader = DataLoader(
        dataset,
        batch_size=cfg["train_batch_size"],
        shuffle=True,
        drop_last=False,
    )

    cosine_w = cfg["loss_cosine_weight"]
    mse_w = cfg["loss_mse_weight"]

    for epoch in range(cfg["train_epochs"]):
        epoch_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = head(xb)
            loss = combined_loss(pred, yb, cosine_w, mse_w)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(xb)
        scheduler.step()
        avg_loss = epoch_loss / len(X)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            log.info("  Epoch %d/%d — loss: %.4f", epoch + 1, cfg["train_epochs"], avg_loss)

    return head


# ── main entry ─────────────────────────────────────────────────────────────


def run(cfg: dict, project_root: str) -> str:
    """
    Extract features, train head, compute PE for all branches.

    Returns path to branches_features.pkl (DataFrame checkpoint).
    """
    import pandas as pd

    branches_path = os.path.join(project_root, cfg["data_dir"], "branches_raw.json")
    feat_path = os.path.join(project_root, cfg["data_dir"], "features", "features.npz")
    out_path = os.path.join(project_root, cfg["data_dir"], "branches_features.pkl")
    rgb_base = os.path.join(project_root, cfg["data_dir"], "rgb")

    if not os.path.exists(branches_path):
        raise FileNotFoundError(branches_path)
    if os.path.exists(out_path):
        log.info("branches_features.pkl already exists — skipping.")
        return out_path

    with open(branches_path) as f:
        branches_data: dict = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Using device: %s", device)

    # ── Step 1: Extract features ─────────────────────────────────────────
    if os.path.exists(feat_path):
        log.info("Loading cached features from %s", feat_path)
        npz = np.load(feat_path, allow_pickle=True)
        all_branch_ids = list(npz["branch_ids"])
        z_starts = npz["z_starts"]
        z_ends = npz["z_ends"]
    else:
        processor, dino_model = load_dinov2(cfg["encoder"], device)
        all_z_starts: list[np.ndarray] = []
        all_z_ends: list[np.ndarray] = []
        all_branch_ids: list[int] = []

        for scene_id, branches in tqdm(branches_data.items(), desc="feature extraction"):
            if not branches:
                continue
            feats = extract_features_for_rgb_dir(
                scene_id, branches, rgb_base, processor, dino_model, device
            )
            for bid, fdict in feats.items():
                all_branch_ids.append(bid)
                all_z_starts.append(fdict["z_start"])
                all_z_ends.append(fdict["z_end"])

        z_starts = np.stack(all_z_starts, axis=0)  # (N, 768)
        z_ends = np.stack(all_z_ends, axis=0)

        os.makedirs(os.path.dirname(feat_path), exist_ok=True)
        np.savez(
            feat_path,
            branch_ids=np.array(all_branch_ids),
            z_starts=z_starts,
            z_ends=z_ends,
        )
        log.info("Features saved: %d branches → %s", len(all_branch_ids), feat_path)

        # Release encoder memory before training
        del dino_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    N = len(all_branch_ids)
    log.info("Total branches with features: %d", N)

    # ── Step 2: Train/val split (70/30 by branch_id) ─────────────────────
    rng = np.random.default_rng(cfg["seed"] + 42)
    shuffled_idx = rng.permutation(N)
    n_train = int(N * cfg["train_split"])
    train_idx = shuffled_idx[:n_train]
    val_idx = shuffled_idx[n_train:]

    train_bids = set(int(all_branch_ids[i]) for i in train_idx)
    val_bids = set(int(all_branch_ids[i]) for i in val_idx)

    log.info("Train: %d branches  |  Val (held-out): %d branches", len(train_bids), len(val_bids))

    # ── Step 3: Train head ────────────────────────────────────────────────
    log.info("Training prediction head...")
    head = train_head(
        z_starts[train_idx],
        z_ends[train_idx],
        cfg,
        device,
    )
    head.eval()

    # Save head weights
    head_path = os.path.join(project_root, cfg["data_dir"], "features", "head.pt")
    torch.save(head.state_dict(), head_path)
    log.info("Head saved to %s", head_path)

    # ── Step 4: Compute PE for all branches ───────────────────────────────
    log.info("Computing PE for all branches...")
    z_starts_t = torch.tensor(z_starts, dtype=torch.float32).to(device)
    pe_all = np.zeros(N, dtype=np.float32)

    with torch.no_grad():
        batch_size = 256
        for start in range(0, N, batch_size):
            end_b = min(start + batch_size, N)
            z_pred = head(z_starts_t[start:end_b])
            z_real = torch.tensor(z_ends[start:end_b], dtype=torch.float32).to(device)
            pe = torch.norm(z_pred - z_real, dim=-1)
            pe_all[start:end_b] = pe.cpu().numpy()

    # ── Step 5: Build DataFrame ───────────────────────────────────────────
    # Flat list of all branches for merging
    flat_branches = []
    for scene_id, branches in branches_data.items():
        for b in branches:
            b_copy = dict(b)
            b_copy["scene_id"] = scene_id
            flat_branches.append(b_copy)

    df = pd.DataFrame(flat_branches)
    # Rename branch_id column used as index
    bid_to_pe = {int(all_branch_ids[i]): float(pe_all[i]) for i in range(N)}
    bid_to_split = {bid: "train" for bid in train_bids}
    bid_to_split.update({bid: "val" for bid in val_bids})

    df["PE"] = df["branch_id"].map(bid_to_pe)
    df["split"] = df["branch_id"].map(bid_to_split).fillna("missing")

    df.to_pickle(out_path)
    log.info("Saved branches_features.pkl: %d rows", len(df))

    # Summary stats
    val_df = df[df["split"] == "val"]
    log.info(
        "Val PE: mean=%.4f, std=%.4f, min=%.4f, max=%.4f",
        val_df["PE"].mean(), val_df["PE"].std(), val_df["PE"].min(), val_df["PE"].max(),
    )

    return out_path
