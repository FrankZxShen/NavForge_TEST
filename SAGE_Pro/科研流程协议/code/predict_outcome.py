#
# predict_outcome.py — outcome-M feasibility + blindspot (direction ②, method.md M=outcome predictor).
#
#   obs-M:  DINOv2( branch-conditioned observation o_b ) --ridge LOO--> predict grounded utility U.
#   --obs start     : shared decision-point view (ILL-POSED baseline, EXP-006).
#   --obs lookahead : view at the DP facing the branch's waypoint (branch-conditioned; the real o_b).
#
# Gates:
#   (i)  U learnable from o_b?  -> LOO Spearman/R2 of obs-M (vs the geometry oracle baseline).
#   (ii) blindspot non-trivial? -> does obs-M's HIGH-CONFIDENCE error (BS_b = err * 1/uncertainty,
#        per method.md §d) concentrate on STRUCTURAL SURPRISES — branches the geometry oracle over-
#        rates (target-ward but blocked) or dead-ends? corr(BS, surprise) & corr(err, dead-end).
#
# usage (spear-env, torch+transformers): python predict_outcome.py --tag Multi --obs lookahead
#
import os, sys, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "Multi"
OBS = sys.argv[sys.argv.index("--obs") + 1] if "--obs" in sys.argv else "lookahead"
O = os.environ.get("NAVFORGE_OUT", "/mnt/data/joey_tr/zhixuan/spear/examples/lane_b_validate/out")
B = os.path.join(O, "branches")
RGB = os.path.join(B, "rgb", TAG)
ENC = os.environ.get("OUTCOME_ENCODER", "facebook/dinov2-base")


def dinov2_features(rgbs):
    import torch
    from transformers import AutoImageProcessor, AutoModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(ENC)
    model = AutoModel.from_pretrained(ENC).to(dev).eval()
    feats = []
    with torch.no_grad():
        for im in rgbs:
            inp = proc(images=im, return_tensors="pt").to(dev)
            feats.append(model(**inp).last_hidden_state[:, 0].cpu().numpy()[0])
    return np.asarray(feats, dtype=np.float64)


def pca_reduce(X, k):
    # standardize + PCA to k components (DINOv2 is 768-d; with few branches, reduce to avoid overfit).
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xs = (X - mu) / sd
    U, S, Vt = np.linalg.svd(Xs, full_matrices=False)
    return Xs @ Vt[:k].T


def _ridge_fit(Xs, y, lam):
    d = Xs.shape[1]
    return np.linalg.inv(Xs.T @ Xs + lam * np.eye(d)) @ Xs.T @ y


def ridge_loo(X, y, lam=10.0):
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xs = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    A = Xs.T @ Xs + lam * np.eye(Xs.shape[1])
    Ainv = np.linalg.inv(A)
    H = Xs @ Ainv @ Xs.T
    beta = Ainv @ Xs.T @ y
    yin = Xs @ beta
    h = np.clip(np.diag(H), 0, 1 - 1e-6)
    return y - (y - yin) / (1 - h)


def ensemble_std(X, y, lam=10.0, n=40, seed=0):
    # bootstrap ridge -> per-point predictive std (uncertainty proxy for BS_b = err * 1/std)
    rng = np.random.default_rng(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xs = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    preds = np.zeros((n, len(X)))
    for k in range(n):
        idx = rng.integers(0, len(X), len(X))
        beta = _ridge_fit(Xs[idx], y[idx], lam)
        preds[k] = Xs @ beta
    return preds.std(0)


def geom_feats(df, raw_by_id):
    F = []
    for bid in df["branch_id"]:
        b = raw_by_id[bid]
        dp = np.array(b["dp_pos"]); wp = np.array(b["waypoint"]); tg = np.array(b["target"]["nav_point"])
        dw, dt = wp - dp, tg - dp
        dwl, dtl = np.linalg.norm(dw) + 1e-9, np.linalg.norm(dt) + 1e-9
        F.append([float(np.dot(dw / dwl, dt / dtl)), dwl, b["geo_dp_to_waypoint"], b["target"]["geo_dist"]])
    return np.asarray(F, dtype=np.float64)


def main():
    df = pd.read_csv(os.path.join(B, "branches.csv"))
    df = df[df["U"].notna()].reset_index(drop=True)
    raw_by_id = {b["branch_id"]: b for b in json.load(open(os.path.join(B, "branches_raw.json")))[TAG]}

    rgbs, keep = [], []
    for i, r in df.iterrows():
        p = os.path.join(RGB, f"{int(r['branch_id'])}_{OBS}.npy")
        if os.path.exists(p):
            rgbs.append(np.load(p)); keep.append(i)
    df = df.iloc[keep].reset_index(drop=True)
    print(f"[OUTCOME-M] {TAG} obs={OBS}: {len(df)} branches; encoding {ENC} ...", flush=True)

    y = df["U"].values.astype(np.float64)
    # obs-M (world-model from observation); PCA-reduce the 768-d DINOv2 features (few branches)
    Xobs = pca_reduce(dinov2_features(rgbs), k=min(15, len(df) // 2))
    yhat_obs = ridge_loo(Xobs, y, lam=5.0)
    std_obs = ensemble_std(Xobs, y, lam=5.0)
    # geometry oracle baseline (privileged; upper reference)
    Xgeo = geom_feats(df, raw_by_id)
    yhat_geo = ridge_loo(Xgeo, y)

    def stats(yhat):
        sr, sp = spearmanr(yhat, y)
        r2 = 1 - np.sum((y - yhat) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-9)
        return float(sr), float(sp), float(r2)

    sr_o, sp_o, r2_o = stats(yhat_obs)
    sr_g, sp_g, r2_g = stats(yhat_geo)

    # blindspot: high-confidence obs error;  structural surprise = geometry over-rates the branch
    err_obs = np.abs(y - yhat_obs)
    BS = err_obs / (std_obs + 1e-6)                        # method.md §d: OPE * 1/uncertainty
    surprise = yhat_geo - y                                # geo predicts good but U worse -> blocked
    dead = df["is_dead_end"].values.astype(float)
    geo_swing = (df["geo_end"] - df["geo_start"]).abs().values

    bs_surprise = spearmanr(BS, surprise)[0]
    err_dead = spearmanr(err_obs, dead)[0] if dead.sum() > 0 else float("nan")
    err_swing = spearmanr(err_obs, geo_swing)[0]

    df["U_pred_obs"], df["U_pred_geo"] = yhat_obs, yhat_geo
    df["err_obs"], df["conf"], df["BS"], df["surprise"] = err_obs, 1 / (std_obs + 1e-6), BS, surprise
    df.to_csv(os.path.join(B, f"outcome_pred_{TAG}_{OBS}.csv"), index=False)

    top = df.sort_values("BS", ascending=False).head(6)
    report = {
        "scene": TAG, "obs": OBS, "n": int(len(df)), "encoder": ENC,
        "obs_M": {"spearman": round(sr_o, 3), "p": round(sp_o, 4), "R2": round(r2_o, 3)},
        "geom_oracle": {"spearman": round(sr_g, 3), "R2": round(r2_g, 3)},
        "gate_i_U_learnable_from_obs": bool(sr_o > 0.3 and sp_o < 0.05),
        "blindspot": {"BS_vs_structural_surprise_spearman": round(float(bs_surprise), 3),
                      "err_vs_deadend_spearman": round(float(err_dead), 3),
                      "err_vs_geoswing_spearman": round(float(err_swing), 3)},
        "gate_ii_blindspot_structural": bool(bs_surprise > 0.25),
        "top_blindspot": top[["branch_id", "branch_type", "U", "U_pred_obs", "U_pred_geo",
                              "BS", "surprise", "is_dead_end"]].round(3).to_dict("records"),
    }
    json.dump(report, open(os.path.join(B, f"outcome_report_{TAG}_{OBS}.json"), "w"), indent=2)
    print("================ OUTCOME-M + BLINDSPOT ================", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "top_blindspot"}, indent=2), flush=True)
    print(f"[obs-M]  spearman={sr_o:.3f} R2={r2_o:.3f}  | [geom oracle] spearman={sr_g:.3f} R2={r2_g:.3f}", flush=True)
    print(f"[GATE i]  U learnable from {OBS} obs: {report['gate_i_U_learnable_from_obs']}", flush=True)
    print(f"[GATE ii] blindspot ~ structural surprise: {report['gate_ii_blindspot_structural']} "
          f"(spearman={bs_surprise:.3f}); err~deadend={err_dead:.3f}", flush=True)
    print("OUTCOME-M DONE", flush=True)


if __name__ == "__main__":
    main()
