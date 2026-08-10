#
# loso_outcome.py — cross-scene LOSO for the look-ahead outcome-M (direction ③: does the
# blindspot / U-predictability generalize, or is obs-M just memorizing one scene's geometry?).
#
# Train on scene A's look-ahead DINOv2 features (PCA fit on A only, so B never leaks into the
# projection), test on scene B (features projected through A's fixed PCA/ridge). Repeat swapped.
# Reports (A) U-regression Spearman/R2 cross-scene, (B) structural-failure AUC cross-scene if the
# test scene has failures, (C) harmful-branch (U<0) AUC cross-scene — mirrors analyze_outcome.py's
# in-domain metrics so LOSO numbers are directly comparable to the single-scene Gate(i)/Gate(ii).
#
# usage (spear-env, DINOv2 local via OUTCOME_ENCODER): python loso_outcome.py --a Multi --b M1
#
import os, sys, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

A = sys.argv[sys.argv.index("--a") + 1] if "--a" in sys.argv else "Multi"
Bn = sys.argv[sys.argv.index("--b") + 1] if "--b" in sys.argv else "M1"
O = os.environ.get("NAVFORGE_OUT", "/mnt/data/joey_tr/zhixuan/spear/examples/lane_b_validate/out")
BR = os.path.join(O, "branches")
ENC = os.environ.get("OUTCOME_ENCODER", "facebook/dinov2-base")


def dinov2(rgbs):
    import torch
    from transformers import AutoImageProcessor, AutoModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(ENC); model = AutoModel.from_pretrained(ENC).to(dev).eval()
    out = []
    with torch.no_grad():
        for im in rgbs:
            out.append(model(**proc(images=im, return_tensors="pt").to(dev)).last_hidden_state[:, 0].cpu().numpy()[0])
    return np.asarray(out, float)


def _load(tag):
    # per-scene branches.csv is scene-tagged when >1 scene coexists; fall back to the untagged file
    p = os.path.join(BR, f"branches_{tag}.csv")
    df = pd.read_csv(p if os.path.exists(p) else os.path.join(BR, "branches.csv"))
    df = df[df["scene_id"] == tag].reset_index(drop=True) if "scene_id" in df.columns else df
    rgb_dir = os.path.join(BR, "rgb", tag)
    rgbs, keep = [], []
    for i, r in df.iterrows():
        p2 = os.path.join(rgb_dir, f"{int(r['branch_id'])}_lookahead.npy")
        if os.path.exists(p2):
            rgbs.append(np.load(p2)); keep.append(i)
    df = df.iloc[keep].reset_index(drop=True)
    return df, rgbs


def fit_pca(X, k):
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xs = (X - mu) / sd
    _, _, Vt = np.linalg.svd(Xs, full_matrices=False)
    return mu, sd, Vt[:k].T


def apply_pca(X, mu, sd, V):
    return ((X - mu) / sd) @ V


def fit_ridge(X, y, lam=5.0):
    Xs = np.hstack([X, np.ones((len(X), 1))])
    beta = np.linalg.inv(Xs.T @ Xs + lam * np.eye(Xs.shape[1])) @ Xs.T @ y
    return beta


def apply_ridge(X, beta):
    Xs = np.hstack([X, np.ones((len(X), 1))])
    return Xs @ beta


def _auc(score, lab):
    pos, neg = score[lab == 1], score[lab == 0]
    if not (len(pos) and len(neg)):
        return float("nan")
    return float(np.mean([1.0 if a > b else 0.5 if a == b else 0.0 for a in pos for b in neg]))


def direction(train_tag, test_tag, feat_cache):
    dtr, ftr = feat_cache[train_tag]
    dte, fte = feat_cache[test_tag]
    fin_tr = dtr["U"].notna().values
    mu, sd, V = fit_pca(ftr[fin_tr], k=min(15, int(fin_tr.sum()) // 2))
    Ptr = apply_pca(ftr[fin_tr], mu, sd, V)
    Pte = apply_pca(fte, mu, sd, V)                                  # test scene through TRAIN's PCA

    # (A) U regression: fit ridge on train scene, evaluate on test scene's finite-U branches
    beta = fit_ridge(Ptr, dtr.loc[fin_tr, "U"].values.astype(float))
    fin_te = dte["U"].notna().values
    yhat = apply_ridge(Pte[fin_te], beta)
    y = dte.loc[fin_te, "U"].values.astype(float)
    srU, spU = spearmanr(yhat, y)
    r2U = 1 - np.sum((y - yhat) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-9)

    rep = {"train": train_tag, "test": test_tag, "n_train": int(fin_tr.sum()), "n_test": int(fin_te.sum()),
           "A_regression": {"spearman": round(float(srU), 3), "p": round(float(spU), 4), "R2": round(float(r2U), 3)}}

    # (B) structural-failure classification, cross-scene (only meaningful if BOTH have failures)
    fail_tr = ((~fin_tr) | dtr["is_dead_end"].fillna(False).values).astype(float)
    fail_te = ((~fin_te) | dte["is_dead_end"].fillna(False).values).astype(float)
    Ptr_all = apply_pca(ftr, mu, sd, V)                               # need ALL train rows (incl. U=nan)
    if fail_tr.sum() and fail_te.sum():
        betaf = fit_ridge(Ptr_all, fail_tr, lam=5.0)
        Pte_all = apply_pca(fte, mu, sd, V)
        phat = np.clip(apply_ridge(Pte_all, betaf), 0, 1)
        rep["B_failure_classification"] = {"AUC": round(_auc(phat, fail_te), 3),
                                           "n_fail": int(fail_te.sum()), "n_ok": int((fail_te == 0).sum())}
    else:
        rep["B_failure_classification"] = "UNTESTABLE: train or test scene has no structural failures"

    # (C) harmful-branch (U<0) classification, cross-scene
    harm_tr = (dtr.loc[fin_tr, "U"].values.astype(float) < 0).astype(float)
    betah = fit_ridge(Ptr, harm_tr, lam=5.0)
    harm_te = (y < 0).astype(float)
    hhat = np.clip(apply_ridge(Pte[fin_te], betah), 0, 1)
    rep["C_harmful_classification"] = {"AUC": round(_auc(hhat, harm_te), 3),
                                       "n_harm": int(harm_te.sum()), "n_good": int((harm_te == 0).sum())}
    return rep


def main():
    feat_cache = {}
    for tag in (A, Bn):
        df, rgbs = _load(tag)
        print(f"[LOSO] {tag}: {len(df)} branches with look-ahead; encoding ...", flush=True)
        feats = dinov2(rgbs)
        feat_cache[tag] = (df, feats)

    rep_ab = direction(A, Bn, feat_cache)
    rep_ba = direction(Bn, A, feat_cache)
    out = {"encoder": ENC, f"train_{A}_test_{Bn}": rep_ab, f"train_{Bn}_test_{A}": rep_ba}
    json.dump(out, open(os.path.join(BR, f"loso_report_{A}_{Bn}.json"), "w"), indent=2)
    print("================ LOSO CROSS-SCENE OUTCOME-M ================", flush=True)
    print(json.dumps(out, indent=2), flush=True)
    print("LOSO DONE", flush=True)


if __name__ == "__main__":
    main()
