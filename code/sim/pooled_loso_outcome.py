#
# pooled_loso_outcome.py — EXP-012 (放量门 B): does a obs-M trained on MANY scenes' pooled
# look-ahead observations generalize to a held-out scene, vs. the single-scene zero-shot
# transfer in loso_outcome.py (which failed: AUC ~0.46-0.65, inconclusive with n_pos=4)?
#
# For each scene S in the pool: fit PCA + ridge on ALL OTHER scenes' branches (pooled), evaluate
# on S (frozen transform, no leakage). Aggregate across the K=10 leave-one-scene-out folds.
#
# usage (spear-env, local DINOv2 via OUTCOME_ENCODER): python pooled_loso_outcome.py
#
import os, sys, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

O = os.environ.get("NAVFORGE_OUT", "/mnt/data/joey_tr/zhixuan/spear/examples/lane_b_validate/out")
BR = os.path.join(O, "branches")
ENC = os.environ.get("OUTCOME_ENCODER", "facebook/dinov2-base")
SCENES = ["Multi", "M1", "Trap1", "Trap2", "Trap3", "Trap4", "Trap5", "Trap6", "Trap8", "Trap9"]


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
    return np.hstack([X, np.ones((len(X), 1))]) @ beta


def _auc(score, lab):
    pos, neg = score[lab == 1], score[lab == 0]
    if not (len(pos) and len(neg)):
        return float("nan")
    return float(np.mean([1.0 if a > b else 0.5 if a == b else 0.0 for a in pos for b in neg]))


def load_all():
    dfs, feats = [], []
    for tag in SCENES:
        df = pd.read_csv(os.path.join(BR, f"branches_{tag}.csv"))
        rgb_dir = os.path.join(BR, "rgb", tag)
        rgbs, keep = [], []
        for i, r in df.iterrows():
            p = os.path.join(rgb_dir, f"{int(r['branch_id'])}_lookahead.npy")
            if os.path.exists(p):
                rgbs.append(np.load(p)); keep.append(i)
        df = df.iloc[keep].reset_index(drop=True)
        df["scene_id"] = tag
        print(f"[POOLED-LOSO] {tag}: {len(df)} branches; encoding {ENC} ...", flush=True)
        feats.append(dinov2(rgbs))
        dfs.append(df)
    full = pd.concat(dfs, ignore_index=True)
    F = np.concatenate(feats, axis=0)
    assert len(full) == len(F)
    return full, F


def main():
    full, F = load_all()
    fin_all = full["U"].notna().values
    fail_all = ((~fin_all) | full["is_dead_end"].fillna(False).values).astype(float)
    harm_all = np.where(fin_all, (full["U"].fillna(0).values < 0).astype(float), np.nan)

    per_scene = {}
    # pooled OOF (out-of-fold) predictions across ALL folds, for a single dataset-wide AUC/Spearman
    oof_Uhat = np.full(len(full), np.nan)
    oof_fail_hat = np.full(len(full), np.nan)
    oof_harm_hat = np.full(len(full), np.nan)

    for held in SCENES:
        te_idx = np.where(full["scene_id"].values == held)[0]
        tr_idx = np.where(full["scene_id"].values != held)[0]

        fin_tr = fin_all[tr_idx]
        k = min(20, int(fin_tr.sum()) // 3)               # more pooled data -> allow a few more PCA dims
        mu, sd, V = fit_pca(F[tr_idx][fin_tr], k=max(k, 2))
        Ptr = apply_pca(F[tr_idx][fin_tr], mu, sd, V)
        Pte = apply_pca(F[te_idx], mu, sd, V)

        # (A) U regression
        beta = fit_ridge(Ptr, full["U"].values[tr_idx][fin_tr].astype(float))
        fin_te = fin_all[te_idx]
        yhat = apply_ridge(Pte[fin_te], beta)
        y = full["U"].values[te_idx][fin_te].astype(float)
        srU, spU = (spearmanr(yhat, y) if len(y) > 2 else (float("nan"), float("nan")))
        r2U = 1 - np.sum((y - yhat) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-9) if len(y) > 1 else float("nan")
        oof_Uhat[te_idx[fin_te]] = yhat

        # (B) structural-failure classification (all rows, incl. U=nan)
        Ptr_all = apply_pca(F[tr_idx], mu, sd, V)
        Pte_all = apply_pca(F[te_idx], mu, sd, V)
        betaf = fit_ridge(Ptr_all, fail_all[tr_idx], lam=5.0)
        phat = np.clip(apply_ridge(Pte_all, betaf), 0, 1)
        oof_fail_hat[te_idx] = phat
        aucB = _auc(phat, fail_all[te_idx])

        # (C) harmful-branch (U<0) classification
        harm_tr = harm_all[tr_idx][fin_tr]
        betah = fit_ridge(Ptr, harm_tr, lam=5.0)
        hhat = np.clip(apply_ridge(Pte[fin_te], betah), 0, 1)
        oof_harm_hat[te_idx[fin_te]] = hhat
        aucC = _auc(hhat, harm_all[te_idx][fin_te])

        per_scene[held] = {
            "n_test": int(len(te_idx)), "n_train_pooled": int(len(tr_idx)),
            "A_regression": {"spearman": round(float(srU), 3), "R2": round(float(r2U), 3), "n": int(fin_te.sum())},
            "B_failure_AUC": round(aucB, 3) if not np.isnan(aucB) else None,
            "n_fail_test": int(fail_all[te_idx].sum()),
            "C_harmful_AUC": round(aucC, 3) if not np.isnan(aucC) else None,
        }
        print(f"[FOLD held={held:6s}] n_test={len(te_idx):3d} n_fail={int(fail_all[te_idx].sum())}  "
              f"A: sr={srU:.3f} R2={r2U:.3f}  B: AUC={aucB:.3f}  C: AUC={aucC:.3f}", flush=True)

    # dataset-wide pooled metrics from the out-of-fold predictions (every row scored by a model
    # that never saw its own scene) -> the single most honest "does this generalize" number
    m = ~np.isnan(oof_Uhat)
    pooled_srU, pooled_spU = spearmanr(oof_Uhat[m], full["U"].values[m].astype(float))
    pooled_aucB = _auc(oof_fail_hat, fail_all)
    mh = ~np.isnan(oof_harm_hat)
    pooled_aucC = _auc(oof_harm_hat[mh], harm_all[mh])

    n_fail_total = int(fail_all.sum())
    report = {
        "scenes": SCENES, "n_total": int(len(full)), "n_fail_total": n_fail_total,
        "per_scene": per_scene,
        "pooled_oof": {
            "A_regression_spearman": round(float(pooled_srU), 3), "A_p": round(float(pooled_spU), 4),
            "B_failure_AUC": round(pooled_aucB, 3),
            "C_harmful_AUC": round(pooled_aucC, 3),
        },
        "gate_B_verdict": bool(pooled_aucB > 0.6),
    }
    full["U_pred_oof"] = oof_Uhat; full["fail_score_oof"] = oof_fail_hat; full["harm_score_oof"] = oof_harm_hat
    full.to_csv(os.path.join(BR, "pooled_loso_predictions.csv"), index=False)
    json.dump(report, open(os.path.join(BR, "pooled_loso_report.json"), "w"), indent=2)

    print("================ POOLED MULTI-SCENE LOSO (EXP-012) ================", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "per_scene"}, indent=2), flush=True)
    print(f"[GATE B] pooled training generalizes (dataset-wide OOF failure AUC > 0.6): {report['gate_B_verdict']}", flush=True)
    print("POOLED LOSO DONE", flush=True)


if __name__ == "__main__":
    main()
