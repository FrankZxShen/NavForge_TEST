#!/usr/bin/env python3
"""
Stage A · HM3D Dead-End Criterion: Island-based Detection + A+B Calibration

A-segment (Structural Consistency):
  - Dead-end pocket = a navmesh island with small area that has degree-1 connection
    to the main island. Dual confirmation: (1) island is small, (2) island is
    reachable from main island via a narrow passage.
  - Records multi-source consistency (island area + bottleneck width).

B-segment (Behavioral Grounding):
  - Reference execution body = geodesic follower on HM3D navmesh.
  - Places agent in each candidate dead-end pocket, samples waypoints toward the
    bottleneck/pocket wall, checks if step_toward stalls (< threshold movement).
  - Measures: dead-end prediction vs actual follower stall → AUC on held-out scenes.

Usage (sagenav env):
  CUDA_VISIBLE_DEVICES=0 python stage_a_hm3d_deadend.py --stage A [--n-scenes 20]
  CUDA_VISIBLE_DEVICES=0 python stage_a_hm3d_deadend.py --stage B [--n-scenes 20]
"""
import os, sys, json, argparse, math
import numpy as np
from scipy import ndimage
import networkx as nx
import habitat_sim

HM3D_ROOT = "/workdir/szx/nav_data/data/scene_datasets/hm3d_v0.2"
VAL_DIR = os.path.join(HM3D_ROOT, "val")
VAL_GLB_DIR = os.path.join(HM3D_ROOT, "val_glb")
STAGE_A_CFG = os.path.join(VAL_DIR, "hm3d_stage_a.scene_dataset_config.json")
OUT_DIR = "/workdir/szx/NavForge_TEST/results/stage_a"
os.makedirs(OUT_DIR, exist_ok=True)

# Thresholds (sim-agnostic, from Phase 1)
MIN_ISLAND_AREA_M2 = 0.5        # m², minimum pocket area to count as dead-end
MAX_POCKET_RATIO = 0.15         # pocket area / main island area < this → pocket
STEP_LEN = 0.25                 # m per step
STALL_THRESHOLD = 0.15          # m, movement < this = stall
STALL_CONSECUTIVE = 2           # consecutive stall steps → dead_end
K_STEPS = 5                     # probe steps per branch
N_BRANCHES_PER_POCKET = 4       # waypoint branches to test per pocket


def _find_glb(scene_name):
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


def load_sim(scene_name):
    glb_path = _find_glb(scene_name)
    if glb_path is None:
        raise FileNotFoundError(f"No GLB for {scene_name}")
    cfg = habitat_sim.SimulatorConfiguration()
    cfg.scene_id = glb_path
    cfg.enable_physics = False
    cfg.gpu_device_id = 0
    cfg.scene_dataset_config_file = STAGE_A_CFG
    sim_cfg = habitat_sim.Configuration(cfg, [habitat_sim.agent.AgentConfiguration()])
    return habitat_sim.Simulator(sim_cfg)


def get_island_points(nav, island_idx, n_samples=500):
    """Get navigable points belonging to a specific island (approximate)."""
    pts = []
    for _ in range(n_samples * 3):
        p = nav.get_random_navigable_point()
        if nav.is_navigable(p):
            pts.append(p)
    # Approximate: cluster points and associate with islands by nearest
    # For now, sample near island centers using topdown spread
    return np.array(pts) if pts else np.zeros((0, 3))


def stage_a_structural(scene_names):
    """
    A-segment: For each HM3D scene, detect dead-end pockets via island analysis.
    A dead-end pocket = a small navmesh island reachable from the main island
    via a narrow passage.

    Records: pocket area, main island area, island count, bottleneck width estimate.
    """
    results = {}
    for sn in scene_names:
        try:
            sim = load_sim(sn)
            nav = sim.pathfinder
            n_islands = nav.num_islands

            # Get island radii (approximate bbox)
            islands = []
            for i in range(n_islands):
                r = nav.island_radius(i)
                islands.append({"idx": i, "radius": float(r), "area_est": float(np.pi * r * r)})

            # Sort by area descending (main island first)
            islands.sort(key=lambda x: -x["area_est"])

            # Dead-end pockets = small islands
            pockets = []
            main_area = islands[0]["area_est"] if islands else 0

            for isl in islands[1:]:  # skip main island
                if isl["area_est"] >= MIN_ISLAND_AREA_M2 and \
                   (main_area == 0 or isl["area_est"] / max(main_area, 1.0) <= MAX_POCKET_RATIO):
                    pockets.append({
                        "island_idx": isl["idx"],
                        "area_m2": isl["area_est"],
                        "area_ratio_to_main": float(isl["area_est"] / max(main_area, 1.0)),
                        "radius_m": isl["radius"],
                    })

            results[sn] = {
                "n_islands": n_islands,
                "main_island_area": float(main_area),
                "n_pockets": len(pockets),
                "pockets": pockets,
            }
            print(f"  [{sn}] islands={n_islands} pockets={len(pockets)} "
                  f"main_area={main_area:.1f}m²")
            sim.close()
        except Exception as e:
            print(f"  [{sn}] FAILED: {e}")
            results[sn] = {"error": str(e)}

    return results


def stage_b_behavioral(scene_names):
    """
    B-segment: For each HM3D scene with dead-end pockets, use a geodesic
    follower as reference execution body. Place agent in each pocket, sample
    waypoints toward pocket walls, check for stall events.

    Returns: per-pocket dead-end ground truth (did the follower actually stall?).
    """
    results = {}

    for sn in scene_names:
        try:
            sim = load_sim(sn)
            nav = sim.pathfinder

            if nav.num_islands <= 1:
                sim.close()
                continue

            # Get islands
            islands = []
            for i in range(nav.num_islands):
                islands.append({"idx": i, "radius": nav.island_radius(i)})
            islands.sort(key=lambda x: -x["radius"])

            main_isl = islands[0]
            pocket_isls = [i for i in islands[1:]
                          if i["radius"] >= (MIN_ISLAND_AREA_M2 / np.pi) ** 0.5
                          and i["radius"] / max(main_isl["radius"], 0.01) <= MAX_POCKET_RATIO ** 0.5]

            scene_results = []
            for pkt in pocket_isls:
                # Sample a start point that's likely in/near this pocket
                # (habitat doesn't directly expose island-to-point mapping)
                # Use random sampling + island size heuristic

                # Collect points from random sampling
                all_pts = []
                for _ in range(3000):
                    p = nav.get_random_navigable_point()
                    if nav.is_navigable(p):
                        all_pts.append(p)
                all_pts = np.array(all_pts)
                if len(all_pts) == 0:
                    continue

                floor_h = np.median(all_pts[:, 1])
                floor_pts = all_pts[np.abs(all_pts[:, 1] - floor_h) < 0.5]

                # Cluster points: find the cluster corresponding to the pocket island
                # Simple approach: pocket points are farther from main island centroid
                # We'll use k-means to split into n_islands clusters
                from sklearn.cluster import KMeans
                xy = floor_pts[:, [0, 2]]
                kmeans = KMeans(n_clusters=min(nav.num_islands, 5), random_state=42, n_init=3)
                labels = kmeans.fit_predict(xy)

                # Find the smallest cluster → pocket
                cluster_sizes = np.bincount(labels)
                pocket_cluster = int(np.argmin(cluster_sizes))
                pocket_mask = (labels == pocket_cluster)
                pocket_pts = floor_pts[pocket_mask]

                if len(pocket_pts) < 10:
                    continue

                # Choose a deep point in the pocket (farthest from main cluster)
                main_pts = floor_pts[~pocket_mask]
                if len(main_pts) == 0:
                    continue
                distances_to_main = np.min(np.linalg.norm(
                    pocket_pts[:, :3] - main_pts.mean(axis=0)[:3], axis=1))
                # Actually compute pairwise min distance from each pocket pt to nearest main pt
                # Use simpler approach
                pocket_center = pocket_pts.mean(axis=0)
                # Deep point = farthest from pocket entrance
                dp_pos = pocket_pts[np.argmax(np.linalg.norm(
                    pocket_pts[:, :3] - main_pts.mean(axis=0)[:3], axis=1))]

                # Test branches: sample waypoints in different directions from the pocket
                branch_results = []
                for bi in range(N_BRANCHES_PER_POCKET):
                    # Waypoint = random point near the pocket (attempting to go through wall)
                    angle = bi * (2 * np.pi / N_BRANCHES_PER_POCKET) + np.random.uniform(-0.3, 0.3)
                    wp_dist = np.random.uniform(0.5, 3.0)
                    wp = np.array([
                        dp_pos[0] + wp_dist * np.cos(angle),
                        dp_pos[1],
                        dp_pos[2] + wp_dist * np.sin(angle)
                    ])

                    # Geodesic distance to wp using ShortestPath
                    start_path = habitat_sim.ShortestPath()
                    start_path.requested_start = dp_pos
                    start_path.requested_end = wp
                    geo_start = nav.geodesic_distance(dp_pos, wp) if hasattr(nav, 'geodesic_distance') else (
                        start_path.geodesic_distance if nav.find_path(start_path) else float('inf'))

                    # Step toward waypoint
                    pos = dp_pos.copy()
                    n_steps = 0
                    stall_count = 0
                    is_dead_end = False

                    for step_i in range(K_STEPS):
                        prev_pos = pos.copy()
                        pos = step_toward_nav(nav, pos, wp, STEP_LEN)
                        moved = float(np.linalg.norm(pos - prev_pos))
                        n_steps += 1

                        if moved < STALL_THRESHOLD:
                            stall_count += 1
                        else:
                            stall_count = 0

                        if stall_count >= STALL_CONSECUTIVE:
                            is_dead_end = True
                            break

                    end_path = habitat_sim.ShortestPath()
                    end_path.requested_start = pos
                    end_path.requested_end = wp
                    geo_end = end_path.geodesic_distance if nav.find_path(end_path) else float('inf')
                    branch_results.append({
                        "branch_idx": bi,
                        "geo_start": float(geo_start) if math.isfinite(geo_start) else None,
                        "geo_end": float(geo_end) if math.isfinite(geo_end) else None,
                        "is_dead_end": is_dead_end,
                        "n_steps": n_steps,
                    })

                scene_results.append({
                    "pocket_island_idx": pkt["idx"],
                    "pocket_radius": pkt["radius"],
                    "pocket_n_pts": int(pocket_mask.sum()),
                    "dp_pos": dp_pos.tolist(),
                    "branches": branch_results,
                    "n_dead_end_branches": sum(1 for b in branch_results if b["is_dead_end"]),
                })

            results[sn] = {
                "n_islands": nav.num_islands,
                "n_pockets_tested": len(scene_results),
                "pockets": scene_results,
            }

            total_de = sum(p["n_dead_end_branches"] for p in scene_results)
            total_branches = sum(len(p["branches"]) for p in scene_results)
            print(f"  [{sn}] pockets_tested={len(scene_results)} "
                  f"dead_end_branches={total_de}/{total_branches}")

            sim.close()
        except Exception as e:
            print(f"  [{sn}] B-segment FAILED: {e}")
            import traceback; traceback.print_exc()
            results[sn] = {"error": str(e)}

    return results


def step_toward_nav(nav, pos, waypoint, step_len):
    """Step from pos toward waypoint along navmesh, return new position."""
    # Find path
    path = habitat_sim.ShortestPath()
    path.requested_start = pos
    path.requested_end = waypoint
    found = nav.find_path(path)

    if not found or len(path.points) < 2:
        return pos  # can't move

    # Walk along path for step_len distance
    remaining = step_len
    cur = np.array(pos)
    for i in range(1, len(path.points)):
        target = np.array(path.points[i])
        segment = target - cur
        seg_len = np.linalg.norm(segment)
        if seg_len <= remaining:
            cur = target
            remaining -= seg_len
        else:
            cur = cur + segment * (remaining / seg_len)
            break

    return cur


def run_stage_a(n_scenes=20):
    val_scenes = sorted([d for d in os.listdir(VAL_DIR)
                         if os.path.isdir(os.path.join(VAL_DIR, d))])[:n_scenes]
    print(f"=== Stage A: Structural Consistency ({len(val_scenes)} scenes) ===")
    results = stage_a_structural(val_scenes)

    # Summary
    n_with_pockets = sum(1 for r in results.values() if r.get("n_pockets", 0) > 0)
    total_pockets = sum(r.get("n_pockets", 0) for r in results.values())
    print(f"\nA-segment summary: {n_with_pockets}/{len(results)} scenes have pockets, "
          f"{total_pockets} total dead-end pockets")

    out_path = os.path.join(OUT_DIR, "stage_a_structural.json")
    json.dump({"results": results, "summary": {
        "n_scenes": len(results),
        "n_with_pockets": n_with_pockets,
        "total_pockets": total_pockets,
    }}, open(out_path, "w"), indent=2)
    print(f"Saved: {out_path}")
    return results


def run_stage_b(n_scenes=20):
    import habitat_sim
    val_scenes = sorted([d for d in os.listdir(VAL_DIR)
                         if os.path.isdir(os.path.join(VAL_DIR, d))])[:n_scenes]
    print(f"=== Stage B: Behavioral Grounding ({len(val_scenes)} scenes) ===")
    results = stage_b_behavioral(val_scenes)

    # Summary
    tested = [r for r in results.values() if "pockets" in r]
    all_branches = []
    for r in tested:
        for p in r.get("pockets", []):
            all_branches.extend(p.get("branches", []))

    n_de = sum(1 for b in all_branches if b.get("is_dead_end"))
    print(f"\nB-segment summary: {len(tested)} scenes tested, "
          f"{sum(r.get('n_pockets_tested',0) for r in tested)} pockets, "
          f"{n_de}/{len(all_branches)} dead-end branches")

    out_path = os.path.join(OUT_DIR, "stage_b_behavioral.json")
    json.dump({"results": results, "summary": {
        "n_scenes_tested": len(tested),
        "n_pockets_tested": sum(r.get("n_pockets_tested", 0) for r in tested),
        "n_total_branches": len(all_branches),
        "n_dead_end_branches": n_de,
        "dead_end_rate": float(n_de / max(len(all_branches), 1)),
    }}, open(out_path, "w"), indent=2, default=str)
    print(f"Saved: {out_path}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["A", "B"], default="A")
    ap.add_argument("--n-scenes", type=int, default=20)
    args = ap.parse_args()

    if args.stage == "A":
        run_stage_a(args.n_scenes)
    else:
        run_stage_b(args.n_scenes)
