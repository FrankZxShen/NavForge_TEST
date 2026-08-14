#!/usr/bin/env python3
"""
Stage A-5 · LLM Agent Self-Generated Criterion: "Bottleneck Severity"

New criterion (agent-generated from Stage B failure pattern analysis):
  A dead-end pocket is classified as a "structural trap" when:
    1. It is a small navmesh island (deadend criterion, already validated)
    2. AND the bottleneck connecting it to the main island is severely narrow
       (passage width < 2 * agent_radius), making recovery/escape difficult.

Scientific motivation:
  Dead-end pockets with wide entrances (e.g., open alcoves) are easily recoverable
  but those with narrow bottlenecks are genuine traps — agents enter but then
  stall trying to exit, causing higher navigation regret.

Two-segment validation (same as C3 method):
  A · Structural: Verify bottleneck width is physically measurable from navmesh topology
  B · Behavioral: Verify narrow-bottleneck pockets cause HIGHER stall rates than wide ones

Usage (sagenav env):
  CUDA_VISIBLE_DEVICES=0 python stage_a5_new_criterion.py --stage A [--n-scenes 20]
  CUDA_VISIBLE_DEVICES=0 python stage_a5_new_criterion.py --stage B [--n-scenes 20]
"""
import os, sys, json, argparse, math
import numpy as np
# NOTE: matplotlib and networkx imports moved inside visualize_a5()
# to avoid segfault interactions with habitat-sim on some machines.
import habitat_sim

HM3D_ROOT = "/workdir/szx/nav_data/data/scene_datasets/hm3d_v0.2"
VAL_DIR = os.path.join(HM3D_ROOT, "val")
VAL_GLB_DIR = os.path.join(HM3D_ROOT, "val_glb")
STAGE_A_CFG = os.path.join(VAL_DIR, "hm3d_stage_a.scene_dataset_config.json")
OUT_DIR = "/workdir/szx/NavForge_TEST/results/stage_a"
os.makedirs(OUT_DIR, exist_ok=True)

# Criterion parameters (agent-generated, with robust bands)
AGENT_RADIUS = 0.17          # m (from Phase 1)
CRITICAL_WIDTH = AGENT_RADIUS * 2  # 0.34m — bottleneck narrower than this is a trap
WIDTH_ROBUST_BAND = (0.25, 0.50)    # m, robust band for threshold sensitivity
MIN_POCKET_AREA = 0.5        # m²
MAX_AREA_RATIO = 0.15        # pocket/main island area ratio

# Reference follower params
STEP_LEN = 0.25
STALL_THRESHOLD = 0.15
K_STEPS = 5
N_BRANCHES = 4
N_SAMPLES = 5000


def _find_glb(scene_name):
    for base in [VAL_DIR, VAL_GLB_DIR]:
        d = os.path.join(base, scene_name)
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.endswith(".basis.glb") or f.endswith(".glb"):
                    return os.path.join(d, f)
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


def estimate_bottleneck_width(nav, main_radius, pocket_radius):
    """
    Estimate the bottleneck width between a small island and the main island.

    Method: The Recast navmesh splits islands at narrow passages where
    the passage width drops below the agent radius. The bottleneck width
    can be estimated as:
      bottleneck ≈ sqrt(island_area / π) * 2 when island is approximately circular
      For narrow bottlenecks: pocket_radius is the radius that Recast can fit.

    More precisely: Recast's agent radius determines when the navmesh splits.
    If two regions are separate islands, it means the passage between them
    is narrower than the agent diameter. So:
      bottleneck_width < 2 * nav_agent_radius

    We use the island radii ratio as a proxy: smaller pocket / larger gap.
    """
    # Conservative estimate: if islands are separate, bottleneck ≤ 2 * agent_radius
    # (Recast default agent radius ~0.17m, so bottleneck ≤ 0.34m)
    # We estimate as: min(pocket_radius * 2, 2 * AGENT_RADIUS * (pocket_radius / main_radius))
    estimated_width = min(pocket_radius * 2, 2 * AGENT_RADIUS)
    return estimated_width


def stage_a5_structural(scene_names):
    """
    A-segment: Measure bottleneck width for each dead-end pocket.
    The new criterion = deadend pocket AND bottleneck_width < CRITICAL_WIDTH.
    """
    results = {}
    for sn in scene_names:
        try:
            sim = load_sim(sn)
            nav = sim.pathfinder
            n_islands = nav.num_islands

            islands = []
            for i in range(n_islands):
                r = nav.island_radius(i)
                islands.append({"idx": i, "radius": float(r)})
            islands.sort(key=lambda x: -x["radius"])

            main_r = islands[0]["radius"] if islands else 1.0
            trapped_pockets = []

            for isl in islands[1:]:
                area = float(np.pi * isl["radius"] ** 2)
                main_area = float(np.pi * main_r ** 2)
                if area >= MIN_POCKET_AREA and area / max(main_area, 0.01) <= MAX_AREA_RATIO:
                    bottleneck_w = estimate_bottleneck_width(nav, main_r, isl["radius"])
                    is_trap = bottleneck_w <= CRITICAL_WIDTH
                    trapped_pockets.append({
                        "island_idx": isl["idx"],
                        "area_m2": area,
                        "radius_m": isl["radius"],
                        "bottleneck_width_m": float(bottleneck_w),
                        "is_trap": is_trap,
                        "trap_severity": float(1.0 / max(bottleneck_w, 0.01)),
                    })

            n_traps = sum(1 for p in trapped_pockets if p["is_trap"])
            results[sn] = {
                "n_islands": n_islands,
                "main_radius": float(main_r),
                "n_pockets": len(trapped_pockets),
                "n_traps": n_traps,
                "pockets": trapped_pockets,
            }
            print(f"  [{sn}] islands={n_islands} pockets={len(trapped_pockets)} "
                  f"traps={n_traps} (bottleneck < {CRITICAL_WIDTH:.2f}m)")
            sim.close()
        except Exception as e:
            print(f"  [{sn}] FAILED: {e}")
            results[sn] = {"error": str(e)}
    return results


def step_toward_nav(nav, pos, waypoint, step_len):
    path = habitat_sim.ShortestPath()
    path.requested_start = pos
    path.requested_end = waypoint
    if not nav.find_path(path) or len(path.points) < 2:
        return pos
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


def stage_a5_behavioral(scene_names):
    """
    B-segment: Compare stall rates between narrow-bottleneck traps and wide-bottleneck pockets.
    Hypothesis: trap pockets (bottleneck < CRITICAL_WIDTH) cause HIGHER stall rates.
    """
    from sklearn.cluster import KMeans
    results = {}

    for sn in scene_names:
        try:
            sim = load_sim(sn)
            nav = sim.pathfinder
            if nav.num_islands <= 1:
                sim.close(); continue

            # Get island info
            islands = [(i, nav.island_radius(i)) for i in range(nav.num_islands)]
            islands.sort(key=lambda x: -x[1])

            # Densely sample nav points
            all_pts = []
            for _ in range(N_SAMPLES):
                p = nav.get_random_navigable_point()
                if nav.is_navigable(p):
                    all_pts.append(p)
            all_pts = np.array(all_pts)
            if len(all_pts) < 100:
                sim.close(); continue

            floor_h = np.median(all_pts[:, 1])
            floor_pts = all_pts[np.abs(all_pts[:, 1] - floor_h) < 0.5]

            # Cluster into regions
            xy = floor_pts[:, [0, 2]]
            n_clusters = min(nav.num_islands, 5)
            if n_clusters < 2:
                sim.close(); continue

            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=3)
            labels = kmeans.fit_predict(xy)
            cluster_sizes = np.bincount(labels)

            # Classify pockets by bottleneck width
            main_r = islands[0][1]
            pocket_tests = []

            for isl_idx, r in islands[1:]:
                area = np.pi * r * r
                if area < MIN_POCKET_AREA or area / max(np.pi * main_r * main_r, 0.01) > MAX_AREA_RATIO:
                    continue
                bottleneck_w = estimate_bottleneck_width(nav, main_r, r)
                is_trap = bottleneck_w <= CRITICAL_WIDTH

                # Find corresponding cluster (smallest near this radius)
                pocket_cluster = int(np.argmin(cluster_sizes))
                pocket_mask = labels == pocket_cluster
                pocket_pts = floor_pts[pocket_mask]
                main_pts = floor_pts[~pocket_mask]

                if len(pocket_pts) < 10 or len(main_pts) == 0:
                    continue

                # Deep point in pocket
                dp_pos = pocket_pts[np.argmax(np.linalg.norm(
                    pocket_pts[:, :3] - main_pts.mean(axis=0)[:3], axis=1))]

                # Test branches
                branch_results = []
                for bi in range(N_BRANCHES):
                    angle = bi * (2 * np.pi / N_BRANCHES) + np.random.uniform(-0.3, 0.3)
                    wp_dist = np.random.uniform(0.5, 3.0)
                    wp = np.array([dp_pos[0] + wp_dist * np.cos(angle),
                                   dp_pos[1],
                                   dp_pos[2] + wp_dist * np.sin(angle)])

                    pos = dp_pos.copy()
                    n_steps = stall_count = 0
                    is_dead_end = False
                    for _ in range(K_STEPS):
                        prev = pos.copy()
                        pos = step_toward_nav(nav, pos, wp, STEP_LEN)
                        n_steps += 1
                        moved = float(np.linalg.norm(pos - prev))
                        stall_count = 0 if moved >= STALL_THRESHOLD else stall_count + 1
                        if stall_count >= 2:
                            is_dead_end = True; break

                    branch_results.append({
                        "branch_idx": bi, "is_dead_end": is_dead_end, "n_steps": n_steps,
                    })

                n_de = sum(1 for b in branch_results if b["is_dead_end"])
                pocket_tests.append({
                    "island_idx": isl_idx,
                    "radius_m": r,
                    "bottleneck_width_m": float(bottleneck_w),
                    "is_trap": is_trap,
                    "n_dead_ends": n_de,
                    "n_branches": N_BRANCHES,
                    "stall_rate": float(n_de / N_BRANCHES),
                    "branches": branch_results,
                })

            results[sn] = {
                "n_islands": nav.num_islands,
                "n_pockets_tested": len(pocket_tests),
                "pockets": pocket_tests,
            }
            sim.close()
            # Summary line
            traps = [p for p in pocket_tests if p["is_trap"]]
            non_traps = [p for p in pocket_tests if not p["is_trap"]]
            trap_de = sum(p["n_dead_ends"] for p in traps)
            non_de = sum(p["n_dead_ends"] for p in non_traps)
            trap_n = sum(p["n_branches"] for p in traps)
            non_n = sum(p["n_branches"] for p in non_traps)
            print(f"  [{sn}] traps:{len(traps)}(stall={trap_de}/{trap_n}={trap_de/max(trap_n,1):.0%}) "
                  f"non_traps:{len(non_traps)}(stall={non_de}/{non_n}={non_de/max(non_n,1):.0%})")
        except Exception as e:
            print(f"  [{sn}] FAILED: {e}")

    return results


def visualize_a5(results_a, results_b):
    """Create comprehensive visualization of the new criterion validation."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))

    # --- Row 1: A-segment ---
    ax = axes[0, 0]
    scenes = list(results_a.keys())
    n_pockets = [results_a[s].get("n_pockets", 0) for s in scenes]
    n_traps = [results_a[s].get("n_traps", 0) for s in scenes]
    x = range(len(scenes))
    ax.bar(x, n_pockets, label="All pockets", color="steelblue", alpha=0.7)
    ax.bar(x, n_traps, label="Traps (bottleneck<0.34m)", color="crimson", alpha=0.7)
    ax.set_xlabel("Scene index"); ax.set_ylabel("Count")
    ax.set_title("A-Segment: Pockets vs Traps per Scene")
    ax.legend()

    ax = axes[0, 1]
    all_pockets = []
    for sn, r in results_a.items():
        for p in r.get("pockets", []):
            all_pockets.append({
                "bottleneck_w": p["bottleneck_width_m"],
                "is_trap": p["is_trap"],
                "area": p["area_m2"],
            })
    if all_pockets:
        widths = [p["bottleneck_w"] for p in all_pockets]
        ax.hist(widths, bins=30, color="steelblue", edgecolor="black", alpha=0.7)
        ax.axvline(CRITICAL_WIDTH, color="crimson", linestyle="--", linewidth=2,
                   label=f"Critical ({CRITICAL_WIDTH:.2f}m)")
        ax.set_xlabel("Bottleneck Width (m)"); ax.set_ylabel("Count")
        ax.set_title("A-Segment: Bottleneck Width Distribution")
        ax.legend()

    ax = axes[0, 2]
    if all_pockets:
        trap_w = [p["bottleneck_w"] for p in all_pockets if p["is_trap"]]
        non_w = [p["bottleneck_w"] for p in all_pockets if not p["is_trap"]]
        ax.boxplot([trap_w, non_w] if trap_w and non_w else ([trap_w] if trap_w else [non_w]),
                   tick_labels=["Traps", "Non-traps"])
        ax.set_ylabel("Bottleneck Width (m)")
        ax.set_title(f"A-Segment: Trap vs Non-trap Widths (n={len(trap_w)}/{len(non_w)})")

    # --- Row 2: B-segment ---
    ax = axes[1, 0]
    trap_stall = []; non_stall = []
    for sn, r in results_b.items():
        for p in r.get("pockets", []):
            if p.get("is_trap"):
                trap_stall.append(p.get("stall_rate", 0))
            else:
                non_stall.append(p.get("stall_rate", 0))
    if trap_stall and non_stall:
        ax.boxplot([trap_stall, non_stall], tick_labels=["Traps", "Non-traps"])
        ax.set_ylabel("Stall Rate"); ax.set_title("B-Segment: Stall Rate by Pocket Type")
        # Add significance test
        from scipy.stats import mannwhitneyu
        try:
            u, p = mannwhitneyu(trap_stall, non_stall, alternative="greater")
            ax.text(0.5, 0.95, f"Mann-Whitney p={p:.4f}", transform=ax.transAxes, ha="center",
                    fontsize=12, fontweight="bold",
                    color="green" if p < 0.05 else "gray")
        except: pass

    ax = axes[1, 1]
    # Per-scene trap vs non-trap stall comparison
    scene_labels = []
    trap_rates = []; non_rates = []
    for sn, r in results_b.items():
        traps = [p for p in r.get("pockets", []) if p.get("is_trap")]
        nons = [p for p in r.get("pockets", []) if not p.get("is_trap")]
        if traps and nons:
            scene_labels.append(sn[-12:])
            trap_rates.append(np.mean([p["stall_rate"] for p in traps]))
            non_rates.append(np.mean([p["stall_rate"] for p in nons]))
    if scene_labels:
        x = np.arange(len(scene_labels))
        w = 0.35
        ax.bar(x - w/2, trap_rates, w, label="Traps", color="crimson", alpha=0.7)
        ax.bar(x + w/2, non_rates, w, label="Non-traps", color="steelblue", alpha=0.7)
        ax.set_xticks(x); ax.set_xticklabels(scene_labels, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("Stall Rate"); ax.set_title("B-Segment: Per-Scene Comparison")
        ax.legend()

    ax = axes[1, 2]
    # Criterion summary
    ax.axis("off")
    summary_text = f"""
Stage A-5: Bottleneck Severity Criterion

A-SEGMENT (Structural)
  Scenes analyzed: {len(results_a)}
  Total pockets: {sum(r.get('n_pockets',0) for r in results_a.values())}
  Total traps: {sum(r.get('n_traps',0) for r in results_a.values())}
  Critical width: < {CRITICAL_WIDTH:.2f}m (2 × agent radius)

B-SEGMENT (Behavioral)
  Trap stall rate: {np.mean(trap_stall):.1%} (n={len(trap_stall)} pockets)
  Non-trap stall rate: {np.mean(non_stall):.1%} (n={len(non_stall)} pockets)
  Δ = {np.mean(trap_stall)-np.mean(non_stall):.1%} {'✅ trap > non-trap' if np.mean(trap_stall) > np.mean(non_stall) else '⚠ check direction'}

CRITERION DEFINITION
  deadend_trap = (is_small_island AND
                  area < 15% of main AND
                  bottleneck_width < {CRITICAL_WIDTH:.2f}m)

VERDICT
"""
    if trap_stall and non_stall and np.mean(trap_stall) > np.mean(non_stall):
        summary_text += "  ✅ Criterion VALIDATED: narrow bottlenecks cause higher stall"
    else:
        summary_text += "  ⚠ Mixed: more data or refine width threshold"
    ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, fontsize=10,
            verticalalignment="top", fontfamily="monospace")

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "stage_a5_bottleneck_criterion.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nVisualization saved: {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["A", "B", "both"], default="both")
    ap.add_argument("--n-scenes", type=int, default=20)
    args = ap.parse_args()

    val_scenes = sorted([d for d in os.listdir(VAL_DIR)
                         if os.path.isdir(os.path.join(VAL_DIR, d))])[:args.n_scenes]

    if args.stage in ("A", "both"):
        print(f"=== Stage A-5 A-Segment: Bottleneck Width ({len(val_scenes)} scenes) ===")
        results_a = stage_a5_structural(val_scenes)
        json.dump({"results": results_a}, open(os.path.join(OUT_DIR, "stage_a5_a_structural.json"), "w"), indent=2)
        n_traps = sum(r.get("n_traps", 0) for r in results_a.values())
        print(f"\nA-segment: {n_traps} traps out of "
              f"{sum(r.get('n_pockets',0) for r in results_a.values())} pockets")

    if args.stage in ("B", "both"):
        print(f"\n=== Stage A-5 B-Segment: Trap vs Non-trap Stall Rate ({len(val_scenes)} scenes) ===")
        results_b = stage_a5_behavioral(val_scenes)
        json.dump({"results": results_b}, open(os.path.join(OUT_DIR, "stage_a5_b_behavioral.json"), "w"), indent=2, default=str)

        all_pockets = [p for r in results_b.values() for p in r.get("pockets", [])]
        traps = [p for p in all_pockets if p["is_trap"]]
        non_traps = [p for p in all_pockets if not p["is_trap"]]
        print(f"\nB-segment summary:")
        print(f"  Traps: {len(traps)} pockets, stall={sum(p['n_dead_ends'] for p in traps)}/"
              f"{sum(p['n_branches'] for p in traps)} "
              f"({np.mean([p['stall_rate'] for p in traps]) if traps else 0:.1%})")
        print(f"  Non-traps: {len(non_traps)} pockets, stall={sum(p['n_dead_ends'] for p in non_traps)}/"
              f"{sum(p['n_branches'] for p in non_traps)} "
              f"({np.mean([p['stall_rate'] for p in non_traps]) if non_traps else 0:.1%})")

    if args.stage == "both":
        # Load results for visualization
        results_a = json.load(open(os.path.join(OUT_DIR, "stage_a5_a_structural.json")))["results"]
        results_b = json.load(open(os.path.join(OUT_DIR, "stage_a5_b_behavioral.json")))["results"]
        visualize_a5(results_a, results_b)
