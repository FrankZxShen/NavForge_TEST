#!/usr/bin/env python3
"""
Stage A · HM3D NavMesh Graph Analysis + Topological Criteria (sim-agnostic)

Replaces the UE wall_boxes approach with direct habitat-sim navmesh analysis.
Criteria computed:
  - deadend: degree-1 leaf nodes in the navmesh region graph
  - hub: degree >= 4 nodes with high betweenness centrality
  - narrow: minimum passage width between adjacent regions
  - shortcut: detour ratio when removing an edge

Usage (sagenav env):
  CUDA_VISIBLE_DEVICES=0 python stage_a_navmesh_qc.py \
    --scene 00800-TEEsavR23oF [--all-val] [--visualize]
"""
import os, sys, json, argparse
import numpy as np
from scipy import ndimage
import networkx as nx

# --- HM3D data root ---
HM3D_ROOT = "/workdir/szx/nav_data/data/scene_datasets/hm3d_v0.2"
VAL_GLB_DIR = os.path.join(HM3D_ROOT, "val_glb")
VAL_DIR = os.path.join(HM3D_ROOT, "val")

# --- Criterion parameters (same as Phase 1, sim-agnostic) ---
CELL = 0.05          # m/cell (5cm grid for navmesh analysis)
MIN_ROOM_M2 = 0.6    # m², min region area
AGENT_RADIUS = 0.17  # m
NARROW_BAND = (0.34, 0.49)  # m, narrow passage width band
MIN_LEAF_M2 = 0.5    # m², minimum leaf region to count as dead-end
HUB_MIN_DEGREE = 4


def _find_glb(scene_name):
    """Find the .basis.glb file for a scene (file may not include numeric prefix)."""
    scene_dir = os.path.join(VAL_DIR, scene_name)
    if os.path.isdir(scene_dir):
        matches = [f for f in os.listdir(scene_dir) if f.endswith(".basis.glb")]
        if matches:
            return os.path.join(scene_dir, matches[0])
    scene_dir = os.path.join(VAL_GLB_DIR, scene_name)
    if os.path.isdir(scene_dir):
        matches = [f for f in os.listdir(scene_dir) if f.endswith(".glb")]
        if matches:
            return os.path.join(scene_dir, matches[0])
    return None


def load_scene(scene_name):
    """Load an HM3D val scene and return (sim, nav, nav_points)."""
    import habitat_sim
    glb_path = _find_glb(scene_name)
    if glb_path is None:
        raise FileNotFoundError(f"No GLB found for scene {scene_name}")

def load_scene(scene_name, n_samples=5000):
    """Load an HM3D val scene and return (sim, nav, nav_points)."""
    import habitat_sim
    glb_path = _find_glb(scene_name)
    if glb_path is None:
        raise FileNotFoundError(f"No GLB found for scene {scene_name}")

    cfg = habitat_sim.SimulatorConfiguration()
    cfg.scene_id = glb_path
    cfg.enable_physics = False
    cfg.gpu_device_id = 0
    cfg.scene_dataset_config_file = os.path.join(VAL_DIR, "hm3d_stage_a.scene_dataset_config.json")

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    sim_cfg = habitat_sim.Configuration(cfg, [agent_cfg])
    sim = habitat_sim.Simulator(sim_cfg)
    nav = sim.pathfinder

    # Densely sample navmesh points (more reliable than build_navmesh_vertices)
    pts_list = []
    for _ in range(n_samples):
        pt = nav.get_random_navigable_point()
        if nav.is_navigable(pt):
            pts_list.append(pt)
    pts = np.array(pts_list)

    # Filter to floor-level points
    if len(pts) > 0:
        floor_h = np.median(pts[:, 1])
        pts = pts[np.abs(pts[:, 1] - floor_h) < 0.5]

    return sim, nav, pts, floor_h


def build_navmesh_graph(pts):
    """Build a region adjacency graph from navmesh points using grid-based analysis.

    Returns G (networkx graph with nodes=regions, edges=narrow passages between them)
    and a dict of region metadata.
    """
    if len(pts) == 0:
        return nx.Graph(), {}

    # 1. Rasterize nav points to occupancy grid (top-down: X-Z plane)
    xy = pts[:, [0, 2]]
    lo = xy.min(axis=0) - 0.5
    hi = xy.max(axis=0) + 0.5
    nx_cells = int((hi[0] - lo[0]) / CELL) + 1
    ny_cells = int((hi[1] - lo[1]) / CELL) + 1

    grid = np.zeros((nx_cells, ny_cells), dtype=bool)
    ix = np.clip(((xy[:, 0] - lo[0]) / CELL).astype(int), 0, nx_cells - 1)
    iy = np.clip(((xy[:, 1] - lo[1]) / CELL).astype(int), 0, ny_cells - 1)
    grid[ix, iy] = True

    # 2. Closing to connect nearby nav points, then label connected components
    grid = ndimage.binary_closing(grid, iterations=2)
    lbl, n_labels = ndimage.label(grid)

    # Filter: only regions >= MIN_ROOM_M2
    sizes = ndimage.sum(np.ones_like(lbl), lbl, index=range(1, n_labels + 1))
    min_cells = MIN_ROOM_M2 / (CELL ** 2)
    valid_labels = [k for k in range(1, n_labels + 1) if sizes[k - 1] >= min_cells]

    # 3. Build graph: each valid region is a node
    G = nx.Graph()
    region_meta = {}
    for k in valid_labels:
        mask = (lbl == k)
        area = sizes[k - 1] * CELL * CELL
        # Centroid (using distance transform for inner point)
        dt = ndimage.distance_transform_edt(mask)
        inner_idx = np.unravel_index(np.argmax(dt), dt.shape)
        cx = lo[0] + (inner_idx[0] + 0.5) * CELL
        cy = lo[1] + (inner_idx[1] + 0.5) * CELL
        # Also compute centroid
        ys, xs = np.where(mask)
        centroid_x = lo[0] + (ys.mean() + 0.5) * CELL
        centroid_y = lo[1] + (xs.mean() + 0.5) * CELL
        G.add_node(k, area_m2=float(area),
                   cx=float(cx), cy=float(cy),
                   centroid_x=float(centroid_x), centroid_y=float(centroid_y))
        region_meta[k] = {"area_m2": float(area), "cx": float(cx), "cy": float(cy),
                          "grid_cells": int(sizes[k - 1]), "n_pixels": int(mask.sum())}

    if len(valid_labels) <= 1:
        return G, region_meta

    # 4. Find edges: narrow passages between regions
    # Use distance transform to find the minimum width between each pair
    # For each pair of adjacent regions, compute the minimum passage width
    for i, ki in enumerate(valid_labels):
        mask_i = (lbl == ki)
        # Dilate and find overlaps with other regions
        dilated = ndimage.binary_dilation(mask_i, iterations=4)
        for kj in valid_labels[i + 1:]:
            mask_j = (lbl == kj)
            overlap = dilated & mask_j
            if overlap.sum() > 0:
                # Compute passage width: minimum distance across the boundary
                boundary_i = ndimage.binary_dilation(mask_i) & mask_j
                boundary_j = ndimage.binary_dilation(mask_j) & mask_i
                boundary = boundary_i | boundary_j

                if boundary.sum() > 0:
                    # Width ≈ shortest line through the boundary
                    bdt = ndimage.distance_transform_edt(~boundary)
                    passage_width = bdt[boundary].min() * 2 * CELL
                else:
                    passage_width = 1.0  # default wide passage

                # Edge weight = passage width (narrower = more important)
                if not G.has_edge(ki, kj):
                    G.add_edge(ki, kj,
                               weight=float(passage_width),
                               passage_width=float(passage_width))

    return G, region_meta


def compute_deadend_criterion(G, region_meta):
    """Dead-end criterion: degree-1 leaf nodes that are small rooms (< threshold area)."""
    leaves = []
    for n in G.nodes():
        if G.degree(n) == 1 and region_meta.get(n, {}).get("area_m2", 0) <= MIN_LEAF_M2 * 5:
            leaves.append({
                "node": n,
                "area_m2": region_meta[n]["area_m2"],
                "degree": 1,
                "neighbor": list(G.neighbors(n))[0],
                "cx": region_meta[n]["cx"],
                "cy": region_meta[n]["cy"],
            })
    return leaves


def compute_hub_criterion(G, region_meta):
    """Hub criterion: nodes with high degree (>=4) and high betweenness centrality."""
    if len(G.nodes()) < 3:
        return []
    bc = nx.betweenness_centrality(G, weight="weight")
    hubs = []
    for n in G.nodes():
        if G.degree(n) >= HUB_MIN_DEGREE:
            hubs.append({
                "node": n,
                "degree": G.degree(n),
                "betweenness": float(bc.get(n, 0)),
                "area_m2": region_meta[n]["area_m2"],
                "cx": region_meta[n]["cx"],
                "cy": region_meta[n]["cy"],
            })
    return sorted(hubs, key=lambda x: -x["betweenness"])


def compute_narrow_criterion(G, region_meta):
    """Narrow criterion: edges with passage width within NARROW_BAND."""
    narrows = []
    for u, v, d in G.edges(data=True):
        w = d.get("passage_width", 1.0)
        if NARROW_BAND[0] <= w <= NARROW_BAND[1]:
            narrows.append({
                "edge": (u, v),
                "passage_width": float(w),
                "region_a_area": region_meta[u]["area_m2"],
                "region_b_area": region_meta[v]["area_m2"],
            })
    return sorted(narrows, key=lambda x: x["passage_width"])


def compute_shortcut_criterion(G, region_meta):
    """Shortcut criterion: edges whose removal increases shortest path > SHORTCUT_GAIN."""
    shortcuts = []
    for u, v, d in list(G.edges(data=True)):
        orig = d.get("weight", 1.0)
        G_temp = G.copy()
        G_temp.remove_edge(u, v)
        try:
            detour = nx.shortest_path_length(G_temp, u, v, weight="weight")
            gain = detour / max(orig, 0.01)
            if gain >= 1.8:
                shortcuts.append({
                    "edge": (u, v),
                    "original_path": float(orig),
                    "detour_path": float(detour),
                    "gain": float(gain),
                })
        except nx.NetworkXNoPath:
            pass
    return sorted(shortcuts, key=lambda x: -x["gain"])


def analyze_scene(scene_name, visualize=False):
    """Run all criteria on one HM3D scene."""
    sim, nav, pts, floor_h = load_scene(scene_name)
    G, region_meta = build_navmesh_graph(pts)

    result = {
        "scene": scene_name,
        "n_regions": len(G.nodes()),
        "n_edges": len(G.edges()),
        "n_nav_points": len(pts),
        "navigable_area": float(nav.navigable_area),
        "deadends": compute_deadend_criterion(G, region_meta),
        "hubs": compute_hub_criterion(G, region_meta),
        "narrows": compute_narrow_criterion(G, region_meta),
        "shortcuts": compute_shortcut_criterion(G, region_meta),
    }

    print(f"[{scene_name}] regions={len(G.nodes())} edges={len(G.edges())} "
          f"nav_pts={len(pts)} area={nav.navigable_area:.1f}m² "
          f"deadends={len(result['deadends'])} hubs={len(result['hubs'])} "
          f"narrows={len(result['narrows'])} shortcuts={len(result['shortcuts'])}")

    if visualize and len(G.nodes()) > 1:
        _visualize(scene_name, pts, G, region_meta, result)

    sim.close()
    return result


def _visualize(scene_name, pts, G, region_meta, result):
    """Save a top-down visualization of the navmesh graph."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = "/workdir/szx/NavForge_TEST/results/stage_a"
    os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Left: navmesh points + region graph
    ax = axes[0]
    xy = pts[:, [0, 2]]
    ax.scatter(xy[:, 0], xy[:, 1], s=0.5, c="lightgray", alpha=0.5)

    # Draw nodes
    pos = {n: (region_meta[n]["cx"], region_meta[n]["cy"]) for n in G.nodes()}
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=80, node_color="steelblue", alpha=0.8)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="gray", alpha=0.5, width=1)

    # Highlight deadends
    for d in result["deadends"]:
        n = d["node"]
        ax.scatter(pos[n][0], pos[n][1], s=200, c="red", marker="o",
                   edgecolors="darkred", linewidths=2, zorder=5)

    # Highlight hubs
    for h in result["hubs"][:3]:
        n = h["node"]
        ax.scatter(pos[n][0], pos[n][1], s=200, c="orange", marker="s",
                   edgecolors="darkorange", linewidths=2, zorder=5)

    ax.set_title(f"{scene_name}: {len(G.nodes())} regions, {len(G.edges())} edges\n"
                 f"{len(result['deadends'])} deadends, {len(result['hubs'])} hubs")
    ax.set_aspect("equal")

    # Right: degree distribution
    ax = axes[1]
    degrees = [G.degree(n) for n in G.nodes()]
    ax.hist(degrees, bins=range(0, max(degrees) + 2), align="left", color="steelblue", edgecolor="black")
    ax.axvline(x=1, color="red", linestyle="--", label="deadend (deg=1)")
    ax.axvline(x=4, color="orange", linestyle="--", label="hub (deg>=4)")
    ax.set_xlabel("Node degree")
    ax.set_ylabel("Count")
    ax.set_title(f"Degree distribution ({scene_name})")
    ax.legend()

    plt.tight_layout()
    out_path = os.path.join(out_dir, f"navmesh_graph_{scene_name}.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  → saved {out_path}")


def run_val_set(n_scenes=20):
    """Run analysis on multiple val scenes."""
    val_scenes = sorted(os.listdir(VAL_GLB_DIR))[:n_scenes]
    results = {}
    for sn in val_scenes:
        try:
            results[sn] = analyze_scene(sn, visualize=(len(results) < 3))
        except Exception as e:
            print(f"  [{sn}] FAILED: {e}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="00800-TEEsavR23oF")
    ap.add_argument("--all-val", action="store_true")
    ap.add_argument("--n-scenes", type=int, default=10)
    ap.add_argument("--visualize", action="store_true")
    ap.add_argument("--out", default="/workdir/szx/NavForge_TEST/results/stage_a/navmesh_qc_results.json")
    args = ap.parse_args()

    if args.all_val:
        results = run_val_set(n_scenes=args.n_scenes)
        summary = {}
        for sn, r in results.items():
            summary[sn] = {k: r[k] for k in ["n_regions", "n_edges", "navigable_area"]}
            summary[sn]["deadends"] = len(r["deadends"])
            summary[sn]["hubs"] = len(r["hubs"])
            summary[sn]["narrows"] = len(r["narrows"])
            summary[sn]["shortcuts"] = len(r["shortcuts"])
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump({"scenes": summary}, open(args.out, "w"), indent=2)
        print(f"\nSummary saved to {args.out}")
    else:
        r = analyze_scene(args.scene, visualize=args.visualize or True)
        json.dump(r, open(args.out, "w"), indent=2, default=str)
        print(f"\nResult saved to {args.out}")
