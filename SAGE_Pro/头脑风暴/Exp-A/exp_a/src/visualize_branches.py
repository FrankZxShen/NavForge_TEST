"""
visualize_branches.py - Branch-level visualization for Exp-A.

Consumes step-2 / step-3 outputs and renders, for every branch:
  1. a local top-down map (true Habitat occupancy map when available)
  2. start / end scene views (RGB + semantic overlays)

Outputs:
  results/expA/branch_viz/
    index.html
    <scene_id>/
      index.html
      branch_0000.png
      ...
"""

from __future__ import annotations

import html
import json
import logging
import math
import os
from typing import Iterable, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

log = logging.getLogger(__name__)


def _load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _colorize_semantic(semantic: np.ndarray) -> np.ndarray:
    """Turn an int semantic map into a deterministic pseudo-colour RGB image."""
    sem = semantic.astype(np.int64, copy=False)
    rgb = np.zeros(sem.shape + (3,), dtype=np.uint8)
    mask = sem > 0
    vals = sem[mask]
    rgb[..., 0][mask] = ((vals * 53) + 37) % 255
    rgb[..., 1][mask] = ((vals * 97) + 17) % 255
    rgb[..., 2][mask] = ((vals * 193) + 91) % 255
    return rgb


def _safe_load_npy(path: str) -> Optional[np.ndarray]:
    if not os.path.exists(path):
        return None
    return np.load(path)


def _build_topdown_map(sim_env, meters_per_pixel: float = 0.05) -> dict:
    """
    Build a true Habitat top-down occupancy map.

    Returns a dict with:
      image  : HxW uint8 occupancy image (255 navigable, 30 blocked)
      extent : matplotlib world extent [xmin, xmax, zmax, zmin]
      bounds : (bounds_min, bounds_max)
      mpp    : meters-per-pixel
    """
    bounds_min, bounds_max = sim_env.pathfinder.get_bounds()
    bounds_min = np.array(bounds_min, dtype=np.float32)
    bounds_max = np.array(bounds_max, dtype=np.float32)
    occ = sim_env.pathfinder.get_topdown_view(
        float(meters_per_pixel),
        float(sim_env.floor_height),
        0.5,
    )
    occ_img = np.where(occ, 255, 30).astype(np.uint8)
    extent = [
        float(bounds_min[0]),
        float(bounds_max[0]),
        float(bounds_max[2]),
        float(bounds_min[2]),
    ]
    return {
        "image": occ_img,
        "extent": extent,
        "bounds": (bounds_min, bounds_max),
        "mpp": float(meters_per_pixel),
    }


def _fallback_floor_points(branches: list[dict], metadata: dict) -> np.ndarray:
    """Create a sparse schematic cloud from known branch anchors."""
    pts: list[np.ndarray] = []
    for branch in branches:
        pts.append(np.array(branch["dp_pos"], dtype=np.float32))
        pts.append(np.array(branch["waypoint"], dtype=np.float32))
        pts.append(np.array(branch["target"]["nav_point"], dtype=np.float32))
        end_pos = metadata.get(str(branch["branch_id"]), {}).get("end_pos")
        if end_pos is not None:
            pts.append(np.array(end_pos, dtype=np.float32))
    if not pts:
        return np.zeros((1, 3), dtype=np.float32)
    return np.stack(pts, axis=0)


def _replay_branch(sim_env, branch: dict, cfg: dict) -> tuple[np.ndarray, list[float], bool]:
    """Replay the same short rollout used in step 3 to recover intermediate poses."""
    cur_pos = np.array(branch["dp_pos"], dtype=np.float32)
    cur_angle = float(branch["dp_angle"])
    waypoint = np.array(branch["waypoint"], dtype=np.float32)
    step_len = float(cfg["step_len"])
    max_steps = int(cfg["k"])

    pos_history = [cur_pos.copy()]
    angle_history = [cur_angle]
    reached = False

    for _ in range(max_steps):
        new_pos, new_angle, reached = sim_env.step_toward(cur_pos, cur_angle, waypoint, step_len)
        pos_history.append(np.array(new_pos, dtype=np.float32))
        angle_history.append(float(new_angle))
        cur_pos = np.array(new_pos, dtype=np.float32)
        cur_angle = float(new_angle)
        if reached:
            break

    return np.stack(pos_history, axis=0), angle_history, reached


def _fallback_replay_branch(branch: dict, metadata: dict) -> tuple[np.ndarray, list[float], bool]:
    """Approximate the rollout using only saved endpoints when Habitat is unavailable."""
    dp_pos = np.array(branch["dp_pos"], dtype=np.float32)
    end_pos = np.array(metadata.get("end_pos", branch["waypoint"]), dtype=np.float32)
    delta = end_pos - dp_pos
    if np.linalg.norm(delta[[0, 2]]) > 1e-6:
        end_angle = float(math.atan2(-delta[0], -delta[2]))
    else:
        end_angle = float(branch["dp_angle"])
    return np.stack([dp_pos, end_pos], axis=0), [float(branch["dp_angle"]), end_angle], False


def _branch_metrics(metadata: dict, cfg: dict) -> dict:
    geo_start = float(metadata.get("geo_start", float("nan")))
    geo_end = float(metadata.get("geo_end", float("nan")))
    n_steps = int(metadata.get("n_steps_taken", 0))
    delta_geo = geo_start - geo_end if np.isfinite(geo_start) and np.isfinite(geo_end) else float("nan")
    denom = max(n_steps * float(cfg["step_len"]), 1e-6)
    norm_geo = delta_geo / denom if np.isfinite(delta_geo) else float("nan")
    new_sem_ids = sorted(set(metadata.get("sem_ids_end", [])) - set(metadata.get("sem_ids_start", [])))
    return {
        "geo_start": geo_start,
        "geo_end": geo_end,
        "delta_geo": delta_geo,
        "u_geo_like": norm_geo,
        "n_steps": n_steps,
        "is_dead_end": bool(metadata.get("is_dead_end_raw", False)),
        "new_sem_count": len(new_sem_ids),
        "new_sem_preview": new_sem_ids[:8],
    }


def _local_bounds(
    nav_pts: Optional[np.ndarray],
    branch: dict,
    actual_path: np.ndarray,
    siblings: Iterable[dict],
    metadata: dict,
) -> tuple[float, float, float, float]:
    anchors = [actual_path[:, [0, 2]]]
    if nav_pts is not None and len(nav_pts) > 0:
        anchors.insert(0, nav_pts[:, [0, 2]])
    anchors.append(np.array(branch["dp_pos"], dtype=np.float32)[None, [0, 2]])
    anchors.append(np.array(branch["waypoint"], dtype=np.float32)[None, [0, 2]])
    anchors.append(np.array(branch["target"]["nav_point"], dtype=np.float32)[None, [0, 2]])

    end_pos = metadata.get("end_pos")
    if end_pos is not None:
        anchors.append(np.array(end_pos, dtype=np.float32)[None, [0, 2]])

    for sibling in siblings:
        anchors.append(np.array(sibling["waypoint"], dtype=np.float32)[None, [0, 2]])

    merged = np.concatenate(anchors, axis=0)
    xmin, zmin = merged.min(axis=0)
    xmax, zmax = merged.max(axis=0)
    span = max(xmax - xmin, zmax - zmin, 4.0)
    cx = 0.5 * (xmin + xmax)
    cz = 0.5 * (zmin + zmax)
    half = span * 0.65
    return cx - half, cx + half, cz - half, cz + half


def _draw_heading_arrow(ax, pos: np.ndarray, angle: float, color: str, label: str) -> None:
    dx = -np.sin(angle)
    dz = -np.cos(angle)
    ax.arrow(
        pos[0],
        pos[2],
        dx * 0.6,
        dz * 0.6,
        width=0.03,
        head_width=0.18,
        head_length=0.18,
        length_includes_head=True,
        color=color,
        alpha=0.95,
        label=label,
    )


def _draw_topdown(
    ax,
    nav_pts: Optional[np.ndarray],
    map_data: Optional[dict],
    branch: dict,
    siblings: list[dict],
    actual_path: np.ndarray,
    actual_angles: list[float],
    planned_path: Optional[list],
    metadata: dict,
    map_mode: str,
) -> None:
    dp_pos = np.array(branch["dp_pos"], dtype=np.float32)
    waypoint = np.array(branch["waypoint"], dtype=np.float32)
    target_nav = np.array(branch["target"]["nav_point"], dtype=np.float32)
    end_pos = np.array(metadata.get("end_pos", actual_path[-1].tolist()), dtype=np.float32)

    if map_data is not None:
        ax.imshow(
            map_data["image"],
            cmap="gray",
            interpolation="nearest",
            extent=map_data["extent"],
            alpha=0.95,
        )
    elif nav_pts is not None and len(nav_pts) > 0:
        nav_label = "navigable" if map_mode == "habitat" else "anchor cloud"
        ax.scatter(nav_pts[:, 0], nav_pts[:, 2], s=4, c="#d9d9d9", alpha=0.25, linewidths=0, label=nav_label)

    for sibling in siblings:
        sib_waypoint = np.array(sibling["waypoint"], dtype=np.float32)
        ax.plot(
            [dp_pos[0], sib_waypoint[0]],
            [dp_pos[2], sib_waypoint[2]],
            color="#bcbcbc",
            lw=1.0,
            ls=":",
            alpha=0.9,
        )

    if planned_path:
        planned = np.asarray(planned_path, dtype=np.float32)
        ax.plot(planned[:, 0], planned[:, 2], color="#f28e2b", lw=2.0, ls="--", label="planned path")

    ax.plot(actual_path[:, 0], actual_path[:, 2], color="#1f77b4", lw=2.8, marker="o", ms=4, label="executed")
    ax.scatter(dp_pos[0], dp_pos[2], s=90, marker="s", color="#2ca02c", edgecolors="black", linewidths=0.8, label="decision point")
    ax.scatter(waypoint[0], waypoint[2], s=90, marker="o", color="#f28e2b", edgecolors="black", linewidths=0.8, label="waypoint")
    ax.scatter(target_nav[0], target_nav[2], s=140, marker="*", color="#d62728", edgecolors="black", linewidths=0.8, label="target")
    ax.scatter(end_pos[0], end_pos[2], s=90, marker="X", color="#9467bd", edgecolors="black", linewidths=0.8, label="end")
    _draw_heading_arrow(ax, dp_pos, float(branch["dp_angle"]), "#2ca02c", "start heading")
    _draw_heading_arrow(ax, actual_path[-1], float(actual_angles[-1]), "#1f77b4", "end heading")

    xmin, xmax, zmin, zmax = _local_bounds(nav_pts, branch, actual_path, siblings, metadata)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(zmin, zmax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("z")
    ax.set_title("Top-Down Occupancy Map" if map_mode == "habitat" else "Top-Down Branch Schematic")
    ax.grid(alpha=0.15, linestyle="--")
    ax.legend(loc="upper right", fontsize=8, frameon=True)


def _render_branch_figure(
    out_path: str,
    branch: dict,
    metadata: dict,
    cfg: dict,
    nav_pts: Optional[np.ndarray],
    map_data: Optional[dict],
    siblings: list[dict],
    actual_path: np.ndarray,
    actual_angles: list[float],
    planned_path: Optional[list],
    start_rgb: Optional[np.ndarray],
    end_rgb: Optional[np.ndarray],
    start_sem: Optional[np.ndarray],
    end_sem: Optional[np.ndarray],
    map_mode: str,
) -> None:
    metrics = _branch_metrics(metadata, cfg)

    fig = plt.figure(figsize=(16, 9), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, width_ratios=[1.6, 1.6, 1.1, 1.1])

    ax_map = fig.add_subplot(gs[:, :2])
    _draw_topdown(
        ax_map,
        nav_pts,
        map_data,
        branch,
        siblings,
        actual_path,
        actual_angles,
        planned_path,
        metadata,
        map_mode,
    )

    panels = [
        ("Start RGB", start_rgb),
        ("Start Semantic", _colorize_semantic(start_sem) if start_sem is not None else None),
        ("End RGB", end_rgb),
        ("End Semantic", _colorize_semantic(end_sem) if end_sem is not None else None),
    ]
    positions = [gs[0, 2], gs[0, 3], gs[1, 2], gs[1, 3]]
    for (title, image), slot in zip(panels, positions):
        ax = fig.add_subplot(slot)
        if image is None:
            ax.text(0.5, 0.5, "missing", ha="center", va="center", fontsize=12)
            ax.set_facecolor("#f5f5f5")
        else:
            ax.imshow(image)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])

    title = (
        f"{branch['scene_id']} | branch {branch['branch_id']} | dp {branch['dp_id']} "
        f"| {branch['branch_type']}"
    )
    fig.suptitle(title, fontsize=15, fontweight="bold")

    stats_text = (
        f"map_mode={map_mode}\n"
        f"target={branch['target']['category']}\n"
        f"geo_start={metrics['geo_start']:.3f}\n"
        f"geo_end={metrics['geo_end']:.3f}\n"
        f"delta_geo={metrics['delta_geo']:.3f}\n"
        f"u_geo_like={metrics['u_geo_like']:.3f}\n"
        f"steps={metrics['n_steps']}\n"
        f"dead_end={metrics['is_dead_end']}\n"
        f"new_semantics={metrics['new_sem_count']}\n"
        f"new_ids={metrics['new_sem_preview']}"
    )
    fig.text(
        0.62,
        0.035,
        stats_text,
        fontsize=10,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.95, "edgecolor": "#cccccc"},
    )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _render_dp_overview(
    out_path: str,
    scene_id: str,
    dp_id: int,
    branches: list[dict],
    nav_pts: Optional[np.ndarray],
    map_data: Optional[dict],
    path_lookup: dict[int, np.ndarray],
) -> None:
    fig, ax = plt.subplots(figsize=(8, 8), constrained_layout=True)
    if map_data is not None:
        ax.imshow(
            map_data["image"],
            cmap="gray",
            interpolation="nearest",
            extent=map_data["extent"],
            alpha=0.95,
        )
    elif nav_pts is not None and len(nav_pts) > 0:
        ax.scatter(nav_pts[:, 0], nav_pts[:, 2], s=4, c="#e0e0e0", alpha=0.25, linewidths=0)

    dp_pos = np.array(branches[0]["dp_pos"], dtype=np.float32)
    target_nav = np.array(branches[0]["target"]["nav_point"], dtype=np.float32)
    colors = {
        "target_biased": "#d62728",
        "random_far": "#9467bd",
        "frontier": "#1f77b4",
    }

    for branch in branches:
        path = path_lookup.get(int(branch["branch_id"]))
        color = colors.get(branch["branch_type"], "#4c4c4c")
        if path is not None:
            ax.plot(path[:, 0], path[:, 2], color=color, lw=2.2, alpha=0.95, label=f"{branch['branch_id']}:{branch['branch_type']}")
        waypoint = np.array(branch["waypoint"], dtype=np.float32)
        ax.scatter(waypoint[0], waypoint[2], s=65, color=color, edgecolors="black", linewidths=0.6)

    ax.scatter(dp_pos[0], dp_pos[2], s=110, marker="s", color="#2ca02c", edgecolors="black", linewidths=0.8, label="decision point")
    ax.scatter(target_nav[0], target_nav[2], s=150, marker="*", color="#f28e2b", edgecolors="black", linewidths=0.8, label="target")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("z")
    ax.set_title(f"{scene_id} | dp {dp_id} overview")
    ax.grid(alpha=0.15, linestyle="--")
    handles, labels = ax.get_legend_handles_labels()
    dedup = dict(zip(labels, handles))
    ax.legend(dedup.values(), dedup.keys(), fontsize=8, loc="best", frameon=True)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_scene_gallery(scene_dir: str, scene_id: str, branch_rows: list[dict]) -> str:
    lines = [
        "<html><head><meta charset='utf-8'><title>Exp-A Branch Gallery</title>",
        "<style>body{font-family:Arial,sans-serif;margin:24px;} .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:18px;} .card{border:1px solid #ddd;border-radius:10px;padding:12px;} img{width:100%;height:auto;border-radius:6px;} code{background:#f4f4f4;padding:2px 4px;border-radius:4px;}</style>",
        "</head><body>",
        f"<h1>Scene {html.escape(scene_id)}</h1>",
        "<p><a href='../index.html'>Back to global index</a></p>",
        "<div class='grid'>",
    ]
    for row in branch_rows:
        rel_img = html.escape(os.path.basename(row["image"]))
        lines.extend(
            [
                "<div class='card'>",
                f"<h3>branch {row['branch_id']} | dp {row['dp_id']} | {html.escape(row['branch_type'])}</h3>",
                f"<p>target=<code>{html.escape(row['target'])}</code> | delta_geo=<code>{row['delta_geo']:.3f}</code> | steps=<code>{row['steps']}</code></p>",
                f"<img src='{rel_img}' alt='branch {row['branch_id']}'>",
                "</div>",
            ]
        )
    lines.extend(["</div>", "</body></html>"])

    out_path = os.path.join(scene_dir, "index.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return out_path


def _write_global_gallery(out_dir: str, scene_rows: dict[str, list[dict]]) -> str:
    lines = [
        "<html><head><meta charset='utf-8'><title>Exp-A Branch Visualization</title>",
        "<style>body{font-family:Arial,sans-serif;margin:24px;} .scene{border:1px solid #ddd;border-radius:10px;padding:16px;margin-bottom:18px;} code{background:#f4f4f4;padding:2px 4px;border-radius:4px;}</style>",
        "</head><body>",
        "<h1>Exp-A Branch Visualization</h1>",
        "<p>Per-branch overview figures combining local top-down geometry and start/end scene views.</p>",
    ]
    for scene_id, rows in scene_rows.items():
        scene_link = f"{html.escape(scene_id)}/index.html"
        lines.extend(
            [
                "<div class='scene'>",
                f"<h2>{html.escape(scene_id)}</h2>",
                f"<p>branches=<code>{len(rows)}</code> | <a href='{scene_link}'>open scene gallery</a></p>",
                "</div>",
            ]
        )
    lines.extend(["</body></html>"])

    out_path = os.path.join(out_dir, "index.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return out_path


def run(
    cfg: dict,
    project_root: str,
    scene_filter: Optional[set[str]] = None,
    branch_filter: Optional[set[int]] = None,
) -> str:
    """Render all requested branch visualizations and return the gallery index."""
    branches_path = os.path.join(project_root, cfg["data_dir"], "branches_raw.json")
    meta_path = os.path.join(project_root, cfg["data_dir"], "probe_metadata.json")
    rgb_root = os.path.join(project_root, cfg["data_dir"], "rgb")
    out_dir = os.path.join(project_root, cfg["results_dir"], "branch_viz")

    for required in [branches_path, meta_path]:
        if not os.path.exists(required):
            raise FileNotFoundError(
                f"Required file not found: {required}. Run steps 1 2 3 before visualization."
            )

    branches_data = _load_json(branches_path)
    metadata = _load_json(meta_path)
    os.makedirs(out_dir, exist_ok=True)

    scene_rows: dict[str, list[dict]] = {}

    for scene_id, scene_branches in branches_data.items():
        if scene_filter and scene_id not in scene_filter:
            continue

        filtered_branches = []
        for branch in scene_branches:
            bid = int(branch["branch_id"])
            if branch_filter and bid not in branch_filter:
                continue
            branch = dict(branch)
            branch["scene_id"] = scene_id
            filtered_branches.append(branch)

        if not filtered_branches:
            continue

        scene_dir = os.path.join(out_dir, scene_id)
        os.makedirs(scene_dir, exist_ok=True)
        scene_rows[scene_id] = []

        by_dp: dict[int, list[dict]] = {}
        for branch in filtered_branches:
            by_dp.setdefault(int(branch["dp_id"]), []).append(branch)

        sim_env = None
        map_mode = "fallback"
        map_data = None
        try:
            from exp_a.src.sage_bridge import SimEnv

            sim_env = SimEnv(scene_id, cfg)
            map_mode = "habitat"
            map_data = _build_topdown_map(sim_env)
            nav_pts = None
        except Exception as exc:
            log.warning(
                "Falling back to schematic visualization for %s: %s",
                scene_id,
                exc,
            )
            nav_pts = _fallback_floor_points(filtered_branches, metadata)

        try:
            actual_path_lookup: dict[int, np.ndarray] = {}

            for dp_id, dp_branches in sorted(by_dp.items()):
                for branch in dp_branches:
                    bid = int(branch["branch_id"])
                    branch_meta = metadata.get(str(bid), {})

                    if sim_env is not None:
                        actual_path, actual_angles, _ = _replay_branch(sim_env, branch, cfg)
                        planned_path = sim_env.get_path_points(
                            np.array(branch["dp_pos"], dtype=np.float32),
                            np.array(branch["waypoint"], dtype=np.float32),
                        )
                    else:
                        actual_path, actual_angles, _ = _fallback_replay_branch(branch, branch_meta)
                        planned_path = [
                            np.array(branch["dp_pos"], dtype=np.float32),
                            np.array(branch["waypoint"], dtype=np.float32),
                        ]

                    actual_path_lookup[bid] = actual_path

                    rgb_dir = os.path.join(rgb_root, scene_id)
                    start_rgb = _safe_load_npy(os.path.join(rgb_dir, f"{bid}_start.npy"))
                    end_rgb = _safe_load_npy(os.path.join(rgb_dir, f"{bid}_end.npy"))
                    start_sem = _safe_load_npy(os.path.join(rgb_dir, f"{bid}_sem_start.npy"))
                    end_sem = _safe_load_npy(os.path.join(rgb_dir, f"{bid}_sem_end.npy"))

                    out_path = os.path.join(scene_dir, f"branch_{bid:04d}.png")
                    _render_branch_figure(
                        out_path=out_path,
                        branch=branch,
                        metadata=branch_meta,
                        cfg=cfg,
                        nav_pts=nav_pts,
                        map_data=map_data,
                        siblings=dp_branches,
                        actual_path=actual_path,
                        actual_angles=actual_angles,
                        planned_path=planned_path,
                        start_rgb=start_rgb,
                        end_rgb=end_rgb,
                        start_sem=start_sem,
                        end_sem=end_sem,
                        map_mode=map_mode,
                    )

                    branch_stats = _branch_metrics(branch_meta, cfg)
                    scene_rows[scene_id].append(
                        {
                            "branch_id": bid,
                            "dp_id": int(branch["dp_id"]),
                            "branch_type": branch["branch_type"],
                            "target": branch["target"]["category"],
                            "delta_geo": branch_stats["delta_geo"],
                            "steps": branch_stats["n_steps"],
                            "image": out_path,
                        }
                    )

                overview_path = os.path.join(scene_dir, f"dp_{dp_id:04d}_overview.png")
                _render_dp_overview(
                    overview_path,
                    scene_id,
                    dp_id,
                    dp_branches,
                    nav_pts,
                    map_data,
                    actual_path_lookup,
                )
        finally:
            if sim_env is not None:
                sim_env.close()

        _write_scene_gallery(scene_dir, scene_id, scene_rows[scene_id])
        log.info("Rendered %d branches for scene %s", len(scene_rows[scene_id]), scene_id)

    index_path = _write_global_gallery(out_dir, scene_rows)
    log.info("Branch visualization index written to %s", index_path)
    return index_path
