#
# build_branches.py — NavForge branch GROUNDED-TRUTH pipeline (direction ②).
#
# Drives the Exp-A analysis stack's PURE functions (zero change to them) with our UE `SimEnv`:
#   sample_decision_points.sample_decision_points_for_scene  -> decision_points.json
#   sample_branches.sample_branches_for_dp                   -> branches_raw.json
#   probe_with_rollback.probe_branch                         -> probe_metadata.json + rgb/*.npy
#   compute_U.compute_u_geo / compute_u_cov                  -> grounded utility U
# and assembles the analysis-ready `branches.parquet` (grounded columns; PE/VC are the next layer).
#
# usage (spear-env, VK_ICD set, a built Infinigen level loaded via user_config_editor.yaml):
#   python build_branches.py --tag Multi [--dps 3]
#
import os, sys, json, math
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)                                              # for ue_bridge
EXPA = os.environ.get("EXPA_ROOT", "/mnt/data/joey_tr/zhixuan/SAGE_Pro/头脑风暴/Exp-A")
sys.path.insert(0, EXPA)                                             # for exp_a.src.*

from exp_a.src.sample_decision_points import sample_decision_points_for_scene
from exp_a.src.sample_branches import sample_branches_for_dp
from exp_a.src.probe_with_rollback import probe_branch
from exp_a.src.compute_U import compute_u_geo, compute_u_cov
from ue_bridge import SimEnv

_DEF_OUT = os.environ.get("NAVFORGE_OUT",
                          "/mnt/data/joey_tr/zhixuan/spear/examples/lane_b_validate/out")


def _arg(f, d):
    return sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d


def sample_branches_euclid(env, dp, cfg, rng, branch_id_offset):
    # NavForge branch definition v2 (EXP-009): waypoint = decision-time INTENT — a navigable point
    # EUCLIDEAN-near the DP, NOT reachability-filtered (exp_a's sampler filters by geodesic, which
    # rejects every infeasible intent and so can never produce a structural failure). A blocked
    # intent (closed door / wall between DP and waypoint) makes step_toward stall -> is_dead_end
    # grounded label. Branch types mirror exp_a.sample_branches (target_biased / random_far / frontier).
    K = cfg["K"]; wmin, wmax = cfg["waypoint_min_dist"], cfg["waypoint_max_dist"]
    dp_pos = np.array(dp["pos"]); target_nav = np.array(dp["target"]["nav_point"])
    P = np.asarray([env._ext_m(p) for p in env._nav_pool])           # external m, y-up
    P = P[np.abs(P[:, 1] - env.floor_height) < 0.5]
    d = np.linalg.norm(P - dp_pos, axis=1)
    C = P[(d >= wmin) & (d <= wmax)]
    if len(C) == 0:
        return []
    branches = []
    tdir = target_nav - dp_pos
    tdir = tdir / (np.linalg.norm(tdir) + 1e-9)
    for bi, btype in enumerate(["target_biased"] + ["random_far"] + ["frontier"] * (K - 2)):
        if btype == "target_biased":
            delta = C - dp_pos
            cos = (delta @ tdir) / (np.linalg.norm(delta, axis=1) + 1e-9)
            wp = C[int(np.argmax(cos))]
        elif btype == "random_far":
            dC = np.linalg.norm(C - dp_pos, axis=1)
            far = C[dC >= min(wmin * 1.5, wmax * 0.5)]
            wp = (far if len(far) else C)[int(rng.integers(len(far) if len(far) else len(C)))]
        else:
            wp = C[int(rng.integers(len(C)))]
        branches.append({
            "dp_id": dp["dp_id"], "branch_id": branch_id_offset + len(branches), "branch_idx": bi,
            "branch_type": btype, "waypoint": wp.tolist(), "dp_pos": dp["pos"], "dp_angle": dp["angle"],
            "target": dp["target"],
            "geo_dp_to_waypoint": float(env.geodesic_distance(dp_pos, wp)),   # inf allowed = blocked intent
        })
    return branches


def build(tag, out_dir, cfg):
    bdir = os.path.join(out_dir, "branches")
    rgb_dir = os.path.join(bdir, "rgb", tag)
    os.makedirs(rgb_dir, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])

    with SimEnv(tag, cfg) as env:
        print(f"[BUILD] {tag}: sampling decision points...", flush=True)
        dps = sample_decision_points_for_scene(env, tag, cfg, rng, dp_id_offset=0)
        print(f"[BUILD] decision points: {len(dps)}", flush=True)

        sampler = sample_branches_euclid if cfg.get("wpmode") == "euclid" else sample_branches_for_dp
        branches, off = [], 0
        for dp in dps:
            bs = sampler(env, dp, cfg, rng, off)
            branches.extend(bs); off += len(bs)
        print(f"[BUILD] branches: {len(branches)}", flush=True)

        metas = {}
        for i, b in enumerate(branches):
            try:
                m = probe_branch(env, b, cfg, rgb_dir)
            except Exception as e:
                # a single branch's capture exhausting its retries (heavy scene, transient RPC
                # hitch) shouldn't lose every branch already probed -> skip it, recover, continue.
                print(f"[BUILD] probe FAILED branch {b['branch_id']}: {type(e).__name__}: {e}", flush=True)
                env._recover_frame()
                m = None
            if m is not None:
                metas[str(b["branch_id"])] = m
            print(f"[BUILD] probed {i+1}/{len(branches)} (branch {b['branch_id']}, {b['branch_type']})", flush=True)

    # scene-tagged copies (so a second scene's build doesn't clobber the first, needed for LOSO)
    # AND untagged "current scene" copies (kept for backward compat with single-scene scripts).
    for fname, payload in [("decision_points.json", {tag: dps}),
                          ("branches_raw.json", {tag: branches}),
                          ("probe_metadata.json", metas)]:
        json.dump(payload, open(os.path.join(bdir, fname), "w"), indent=2)
        stem, ext = os.path.splitext(fname)
        json.dump(payload, open(os.path.join(bdir, f"{stem}_{tag}{ext}"), "w"), indent=2)

    # ---- assemble analysis-ready parquet (grounded columns + U) ----
    all_ids = set()
    for m in metas.values():
        all_ids.update(m["sem_ids_start"]); all_ids.update(m["sem_ids_end"])
    total_objs = max(len(all_ids), 1)

    rows = []
    for b in branches:
        m = metas.get(str(b["branch_id"]))
        row = {"scene_id": tag, "dp_id": b["dp_id"], "branch_id": b["branch_id"],
               "branch_idx": b["branch_idx"], "branch_type": b["branch_type"],
               "geo_dp_to_waypoint": b["geo_dp_to_waypoint"],
               "target_category": b["target"]["category"], "target_geo_dist": b["target"]["geo_dist"]}
        if m is not None:
            gs, ge, ns = m["geo_start"], m["geo_end"], m["n_steps_taken"]
            fin = math.isfinite(gs) and math.isfinite(ge)
            ug = compute_u_geo(gs, ge, ns, cfg["step_len"]) if fin else float("nan")
            uc = compute_u_cov(m["sem_ids_start"], m["sem_ids_end"], total_objs) if fin else 0.0
            dead = bool(m["is_dead_end_raw"])
            u = (ug + cfg["alpha"] * uc + (cfg["dead_end_penalty"] if dead else 0.0)) if fin else float("nan")
            row.update({"geo_start": gs, "geo_end": ge, "n_steps_taken": ns, "is_dead_end": dead,
                        "U_geo": ug, "U_cov": uc, "U": u,
                        "n_sem_start": len(m["sem_ids_start"]), "n_sem_end": len(m["sem_ids_end"])})
        rows.append(row)

    df = pd.DataFrame(rows)
    pq = os.path.join(bdir, "branches.parquet")
    df.to_parquet(pq)
    df.to_csv(os.path.join(bdir, "branches.csv"), index=False)
    df.to_parquet(os.path.join(bdir, f"branches_{tag}.parquet"))       # scene-tagged (LOSO-safe)
    df.to_csv(os.path.join(bdir, f"branches_{tag}.csv"), index=False)

    finite = df["U"].notna().sum() if "U" in df else 0
    print("================ BUILD BRANCHES RESULTS ================", flush=True)
    print(f"[SCENE]   {tag}", flush=True)
    print(f"[COUNTS]  dps={len(dps)} branches={len(branches)} probed={len(metas)} "
          f"total_sem_objs={total_objs}", flush=True)
    if "U" in df:
        print(f"[U]       finite={finite}/{len(df)}  U[min/med/max]="
              f"{df['U'].min():.3f}/{df['U'].median():.3f}/{df['U'].max():.3f}  "
              f"dead_ends={int(df['is_dead_end'].sum())}", flush=True)
        print(f"[TYPES]   {df['branch_type'].value_counts().to_dict()}", flush=True)
    print(f"[SAVED]   {pq}  (+ branches.csv, branches_raw.json, probe_metadata.json, rgb/)", flush=True)
    print("BUILD BRANCHES DONE", flush=True)
    return df


if __name__ == "__main__":
    tag = _arg("--tag", "Multi")
    cfg = dict(
        seed=42, K=4, k=3, step_len=0.5,
        decision_points_per_scene=int(_arg("--dps", "3")),
        waypoint_min_dist=0.8, waypoint_max_dist=4.0, waypoint_max_tries=25,
        target_min_dist=1.5, target_max_dist=8.0, target_max_tries=40,
        n_views=3, view_angle_deg=60, store_rgb_size=128,
        dead_end_threshold=0.15, dead_end_consecutive=2, dead_end_penalty=-1.0, alpha=0.3,
        img_wh=256, nav_pool=2500,
        wpmode=_arg("--wpmode", "geo"),                    # euclid -> intent waypoints (blocked allowed)
    )
    blk = _arg("--blockers", "")
    if blk:
        cfg["blockers"] = json.load(open(blk))
    build(tag, _DEF_OUT, cfg)
