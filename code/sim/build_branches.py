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


def detect_pockets_from_pool(P, floor_height, cell=None, erode_m=None,
                             min_pocket_m2=None, verbose=False):
    """Phase 1 · 选项A:从 navmesh 点云(external m, (N,3))检测「死胡同口袋」(帧无关)。
       口袋 = 通过窄门连到主区的小连通块。nav点栅格化→闭运算补洞→腐蚀切门颈→连通块;
       非最大块且面积≥min_pocket 即口袋。返回每个口袋「离墙最远的那个真实 nav 点」(external m)。
       参数可用环境变量覆盖(离线调参用):P1_CELL / P1_ERODE_M / P1_MINPOCKET_M2。
    """
    from scipy import ndimage
    cell = cell if cell is not None else float(os.environ.get("P1_CELL", "0.10"))
    erode_m = erode_m if erode_m is not None else float(os.environ.get("P1_ERODE_M", "0.45"))
    min_pocket_m2 = min_pocket_m2 if min_pocket_m2 is not None else float(os.environ.get("P1_MINPOCKET_M2", "0.3"))
    P = P[np.abs(P[:, 1] - floor_height) < 0.5]
    xy = P[:, [0, 2]]
    lo = xy.min(0) - 0.5; hi = xy.max(0) + 0.5
    nx = int((hi[0] - lo[0]) / cell) + 1; ny = int((hi[1] - lo[1]) / cell) + 1
    grid = np.zeros((nx, ny), bool)
    ix = np.clip(((xy[:, 0] - lo[0]) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((xy[:, 1] - lo[1]) / cell).astype(int), 0, ny - 1)
    grid[ix, iy] = True
    grid = ndimage.binary_closing(grid, iterations=2)
    er = ndimage.binary_erosion(grid, iterations=max(int(round(erode_m / cell)), 1))
    lbl, n = ndimage.label(er)
    if verbose:
        sz = ndimage.sum(np.ones_like(lbl), lbl, index=range(1, n + 1)) if n else []
        print(f"[pocket] grid {grid.sum()} cells, erode {erode_m}m -> {n} comps, "
              f"areas(m2)={[round(s*cell*cell,2) for s in sorted(sz,reverse=True)[:6]]}")
    if n == 0:
        return []
    sizes = ndimage.sum(np.ones_like(lbl), lbl, index=range(1, n + 1))
    main = int(np.argmax(sizes)) + 1
    pockets = []
    for k in range(1, n + 1):
        if k == main or sizes[k - 1] * cell * cell < min_pocket_m2:
            continue
        comp = (lbl == k)
        dt = ndimage.distance_transform_edt(comp)
        ci = np.unravel_index(int(np.argmax(dt)), dt.shape)
        cx = lo[0] + (ci[0] + 0.5) * cell; cy = lo[1] + (ci[1] + 0.5) * cell
        j = int(np.argmin((xy[:, 0] - cx) ** 2 + (xy[:, 1] - cy) ** 2))
        pockets.append((P[j], float(sizes[k - 1] * cell * cell)))
    pockets.sort(key=lambda t: -t[1])
    return [p for p, _ in pockets]


def find_deadend_pockets(env, cfg):
    P = np.asarray([env._ext_m(p) for p in env._nav_pool])
    return detect_pockets_from_pool(P, env.floor_height, verbose=True)


def pockets_from_regions(env, regions):
    """给定已知的死胡同口袋区域(户型米制 bbox [x0,y0,x1,y1]),在每个区域内取「最靠中心
       的真实 nav 点」当决策点。帧:nav external (x, y_up, z) -> 户型俯视 (x, -z)。
       比腐蚀检测可靠——直接用生成时就知道的结构,不受客厅家具洞干扰。"""
    P = np.asarray([env._ext_m(p) for p in env._nav_pool])
    P = P[np.abs(P[:, 1] - env.floor_height) < 0.5]
    fx = P[:, 0]; fy = -P[:, 2]
    pts = []
    for reg in regions:
        x0, y0, x1, y1 = reg["bbox_xy"]
        m = (fx >= x0) & (fx <= x1) & (fy >= y0) & (fy <= y1)
        if m.sum() == 0:
            print(f"[BUILD] structural: region {reg.get('name','?')} has NO nav points (unreachable?) — skip", flush=True)
            continue
        sub = P[m]; sfx = fx[m]; sfy = fy[m]
        # 取离该区域四边最远的点(最深处),避开门口
        depth = np.minimum.reduce([sfx - x0, x1 - sfx, sfy - y0, y1 - sfy])
        pts.append(sub[int(np.argmax(depth))])
    return pts


def make_structural_dps(env, cfg, rng, dp_id_offset=0):
    """把死胡同口袋各造 1 个决策点(pos=口袋深处)。目标物照常采可达物;
       结构性失败来自 euclid waypoint 落在口袋墙另一侧 -> 直线 step_toward 撞墙 stall。
       优先用已知口袋区域(cfg['structural_regions']);无区域则退回 navmesh 腐蚀检测。"""
    if cfg.get("structural_regions"):
        pockets = pockets_from_regions(env, cfg["structural_regions"])
        src = f"{len(cfg['structural_regions'])} known region(s)"
    else:
        pockets = find_deadend_pockets(env, cfg)
        src = "erosion"
    dps = []
    for pos in pockets:
        pos = np.asarray(pos, dtype=np.float64)
        # 目标物仅用于 target_biased 分支方向;找不到*不能*丢弃口袋DP(结构性失败来自 frontier/random_far
        # 分支的 euclid waypoint 撞口袋墙)。故:标准约束→放宽→合成兜底,保证每个口袋都出 1 个 DP。
        target = env.sample_target_object(pos, rng, min_dist=cfg["target_min_dist"],
                                          max_dist=cfg["target_max_dist"], max_tries=cfg["target_max_tries"])
        if target is None:
            target = env.sample_target_object(pos, rng, min_dist=0.4, max_dist=15.0, max_tries=80)
        if target is None:                                          # 合成目标:指向自身(target_biased 退化,不影响失败判定)
            target = {"object_id": -1, "category": "none", "center": pos, "nav_point": pos, "geo_dist": 0.0}
        dps.append({"dp_id": dp_id_offset + len(dps), "pos": pos.tolist(),
                    "angle": float(rng.uniform(0, 2 * np.pi)),
                    "target": {"object_id": int(target["object_id"]), "category": target["category"],
                               "center": np.asarray(target["center"]).tolist(),
                               "nav_point": np.asarray(target["nav_point"]).tolist(),
                               "geo_dist": float(target["geo_dist"])},
                    "n_waypoint_candidates": -1, "structural": True})
    print(f"[BUILD] structural: {len(dps)} pocket DP(s) created from {src} "
          f"({sum(1 for d in dps if d['target']['object_id']==-1)} used synthetic target)", flush=True)
    return dps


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
        # 早期落盘 nav 点云(external m),供离线调试口袋检测,不必每次重跑 UE
        try:
            _npool = np.asarray([env._ext_m(p) for p in env._nav_pool])
            np.save(os.path.join(out_dir, f"navpool_{tag}.npy"), _npool)
            print(f"[BUILD] dumped navpool ({len(_npool)}) -> navpool_{tag}.npy", flush=True)
        except Exception as _e:
            print(f"[BUILD] navpool dump skipped: {_e}", flush=True)
        print(f"[BUILD] {tag}: sampling decision points...", flush=True)
        dps = []
        if cfg.get("structural"):                                    # Phase 1 · 选项A:先塞口袋DP
            dps = make_structural_dps(env, cfg, rng, dp_id_offset=0)
        n_rand = max(cfg["decision_points_per_scene"] - len(dps), 0)  # 剩余名额用随机DP兜底
        if n_rand > 0:
            cfg_rand = dict(cfg); cfg_rand["decision_points_per_scene"] = n_rand
            dps += sample_decision_points_for_scene(env, tag, cfg_rand, rng, dp_id_offset=len(dps))
        n_struct = sum(1 for d in dps if d.get("structural"))
        print(f"[BUILD] decision points: {len(dps)} ({n_struct} structural/pocket + {len(dps)-n_struct} random)", flush=True)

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
        structural=("--structural" in sys.argv),           # Phase 1 选项A:强制每个死胡同口袋≥1决策点
    )
    sreg = _arg("--structural-regions", "")                 # 已知口袋区域 json(户型米制 bbox),优先于腐蚀检测
    if sreg:
        cfg["structural"] = True
        cfg["structural_regions"] = json.load(open(sreg))
    blk = _arg("--blockers", "")
    if blk:
        cfg["blockers"] = json.load(open(blk))
    build(tag, _DEF_OUT, cfg)
