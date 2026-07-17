#
# capture_lookahead.py — branch-CONDITIONED decision-time observation for the outcome-M.
#
# EXP-2026W29-006 found the shared decision-point view is ill-posed for predicting U (all K branches
# of a DP share it). Here we render, per branch, a LOOK-AHEAD view: standing at the decision point,
# facing the branch's waypoint direction (available at decision time — no walking). This is the
# branch-specific o_b the world-model M should see.
#
# usage (spear-env, VK_ICD set, built Infinigen level): python capture_lookahead.py --tag Multi
#
import os, sys, json, math
import numpy as np
import spear

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
from ue_bridge import SimEnv

TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "Multi"
O = os.environ.get("NAVFORGE_OUT", "/mnt/data/joey_tr/zhixuan/spear/examples/lane_b_validate/out")
B = os.path.join(O, "branches")
RGB = os.path.join(B, "rgb", TAG)


def main():
    raw = json.load(open(os.path.join(B, "branches_raw.json")))[TAG]
    os.makedirs(RGB, exist_ok=True)
    cfg = dict(img_wh=256, nav_pool=2500)
    blk = sys.argv[sys.argv.index("--blockers") + 1] if "--blockers" in sys.argv else ""
    if blk:
        cfg["blockers"] = json.load(open(blk))              # same closed doors as the branch build
    with SimEnv(TAG, cfg) as env:
        angs = {}
        for i, b in enumerate(raw):
            dp = np.asarray(b["dp_pos"], dtype=np.float64)
            wp = np.asarray(b["waypoint"], dtype=np.float64)
            d = wp - dp
            ang = float(math.atan2(d[2], d[0])) if math.hypot(d[0], d[2]) > 1e-6 else 0.0  # ext horiz=(x,z)
            try:
                obs = env.get_observation(dp.tolist(), ang)
            except Exception as e:
                print(f"[LOOKAHEAD] {i+1}/{len(raw)} branch {b['branch_id']} FAILED: {type(e).__name__}: {e}", flush=True)
                env._recover_frame()
                continue
            np.save(os.path.join(RGB, f"{b['branch_id']}_lookahead.npy"), obs["rgb"])
            angs[b["branch_id"]] = ang
            print(f"[LOOKAHEAD] {i+1}/{len(raw)} branch {b['branch_id']} ({b['branch_type']}) yaw={math.degrees(ang):.0f}", flush=True)
    json.dump(angs, open(os.path.join(B, f"lookahead_angles_{TAG}.json"), "w"))
    print(f"[SAVED] {len(raw)} look-ahead views -> {RGB}/*_lookahead.npy", flush=True)
    print("LOOKAHEAD DONE", flush=True)


if __name__ == "__main__":
    main()
