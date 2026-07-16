#
# predict_outcome.py — outcome-M FEASIBILITY (direction ②, method.md M = navigation-outcome predictor).
#
# Tests the two放量-gate criteria on the branch data:
#   (i)  is grounded utility U learnable FROM THE OBSERVATION o_b?  -> DINOv2(start rgb) -> ridge,
#        leave-one-out CV, report Spearman/Pearson(pred,true) + R2.
#   (ii) is blindspot non-trivial?  -> rank branches by CV |residual| (M confident-but-wrong), and
#        check whether the largest residuals are the structurally-hard branches (big geodesic swing /
#        recede-despite-target-ward direction), i.e. where the observation misleads the predictor.
#
# This is the OUTCOME analogue of Exp-A's compute_PE (which predicted a latent) — here M predicts the
# grounded navigation utility, per the 2026-06-26 pivot.
#
# usage (spear-env, torch+transformers installed): python predict_outcome.py --tag Multi
#
import os, sys, json
import numpy as np
import pandas as pd

TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "Multi"
O = os.environ.get("NAVFORGE_OUT", "/PATH/TO/NAVFORGE_OUT")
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
            out = model(**inp)
            feats.append(out.last_hidden_state[:, 0].cpu().numpy()[0])   # CLS token
    return np.asarray(feats, dtype=np.float64)


def ridge_loo(X, y, lam=10.0):
    # standardize features, closed-form ridge, leave-one-out via hat matrix
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xs = (X - mu) / sd
    Xs = np.hstack([Xs, np.ones((len(Xs), 1))])            # bias
    n, d = Xs.shape
    A = Xs.T @ Xs + lam * np.eye(d)
    Ainv = np.linalg.inv(A)
    H = Xs @ Ainv @ Xs.T                                   # hat matrix
    beta = Ainv @ Xs.T @ y
    yhat_in = Xs @ beta
    h = np.clip(np.diag(H), 0, 1 - 1e-6)
    yhat_loo = y - (y - yhat_in) / (1 - h)                 # LOO closed form
    return yhat_loo


def main():
    df = pd.read_csv(os.path.join(B, "branches.csv"))
    df = df[df["U"].notna()].reset_index(drop=True)
    # load each branch's START observation (probe saved {branch_id}_start.npy)
    rgbs, keep = [], []
    for i, r in df.iterrows():
        p = os.path.join(RGB, f"{int(r['branch_id'])}_start.npy")
        if os.path.exists(p):
            rgbs.append(np.load(p)); keep.append(i)
    df = df.iloc[keep].reset_index(drop=True)
    print(f"[OUTCOME-M] {TAG}: {len(df)} branches with observations; encoding with {ENC} ...", flush=True)

    X = dinov2_features(rgbs)
    y = df["U"].values.astype(np.float64)
    yhat = ridge_loo(X, y)

    from scipy.stats import spearmanr, pearsonr
    sr, sp = spearmanr(yhat, y)
    pr, pp = pearsonr(yhat, y)
    ss_res = float(np.sum((y - yhat) ** 2)); ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / max(ss_tot, 1e-9)
    resid = np.abs(y - yhat)

    df["U_pred"] = yhat
    df["resid"] = resid
    # structural-difficulty proxy: geodesic swing magnitude (|geo_end-geo_start|) and recede flag
    df["geo_swing"] = (df["geo_end"] - df["geo_start"]).abs()
    df["recedes"] = (df["geo_end"] > df["geo_start"])
    df.to_csv(os.path.join(B, f"outcome_pred_{TAG}.csv"), index=False)

    # gate (ii): do the largest residuals coincide with structural difficulty?
    top = df.sort_values("resid", ascending=False).head(max(3, len(df) // 4))
    corr_rs, _ = spearmanr(df["resid"], df["geo_swing"]) if len(df) > 3 else (float("nan"), 1)

    report = {
        "scene": TAG, "n_branches": int(len(df)), "encoder": ENC,
        "spearman_pred_true": round(float(sr), 3), "spearman_p": round(float(sp), 4),
        "pearson_pred_true": round(float(pr), 3), "loo_R2": round(float(r2), 3),
        "gate_i_U_learnable": bool(sr > 0.3 and sp < 0.05),
        "resid_vs_geoswing_spearman": round(float(corr_rs), 3),
        "gate_ii_blindspot_structural": bool(corr_rs > 0.2),
        "top_resid_branches": top[["branch_id", "branch_type", "U", "U_pred", "resid",
                                    "geo_swing", "recedes"]].round(3).to_dict("records"),
    }
    json.dump(report, open(os.path.join(B, f"outcome_report_{TAG}.json"), "w"), indent=2)
    print("================ OUTCOME-M FEASIBILITY ================", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "top_resid_branches"}, indent=2), flush=True)
    print("[GATE i]  U learnable from observation:", report["gate_i_U_learnable"],
          f"(spearman={sr:.3f}, p={sp:.4f}, LOO R2={r2:.3f})", flush=True)
    print("[GATE ii] blindspot on structural difficulty:", report["gate_ii_blindspot_structural"],
          f"(resid~geo_swing spearman={corr_rs:.3f})", flush=True)
    print("[SAVED]", os.path.join(B, f"outcome_pred_{TAG}.csv"), "+ outcome_report.json", flush=True)
    print("OUTCOME-M DONE", flush=True)


if __name__ == "__main__":
    main()
