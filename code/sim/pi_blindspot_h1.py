#
# pi_blindspot_h1.py — Phase 0 本体: H1' 本体检验 (method.md §3 H1' / §2d BS_b).
#
# π_M ("minimal falsifiable policy"): at each decision point, greedily pick the branch M is most
# confident is NOT a structural failure (argmin predicted fail-probability). This is the simplest
# policy a system would deploy if it trusted this obs-M for real navigation decisions — uses ONLY
# M's predictions (fail_score, no ground truth) to act, exactly like a real π would at inference.
#
# H1' (method.md §3): does M's blindspot BS_b = OPE_b * (1/uncertainty_b) — computed post-hoc from
# grounded ground truth, the way a training-time diagnostic would — predict how much π_M's greedy
# choice regrets against the oracle-best branch at that decision point?
#   regret_pi(d)  = U_true(b*) - U_true(pi_M(d))          b* = argmax_b U_true(b) at d
#   fail_pi(d)    = is_dead_end(pi_M(d))                    binary failure label
#   BS_d          = OPE_{pi_M(d)} * (1 / std_{pi_M(d)})     blindspot score AT the branch pi chose
# Test A: Spearman(BS_d, regret_pi) > 0 significant.
# Test B: AUC(BS_d -> fail_pi) > 0.5 significant.
# Baselines: pi_random (expected regret = mean regret over the K branches at d) and pi_oracle
# (always 0 regret by definition) contextualize whether trusting M is even worth it.
#
# --uncertainty {ridge_boot, deep_ensemble} (default deep_ensemble):
#   ridge_boot    = bootstrap-resampled ridge regression ensemble (the ORIGINAL EXP-013 estimator;
#                   on PCA-reduced, highly-correlated features a family of LINEAR models tends to
#                   agree with itself across resamples even when wrong -> collapses to near-zero
#                   spread -> a weak uncertainty proxy; kept only for side-by-side comparison).
#   deep_ensemble = N independently-initialized small MLPs (Lakshminarayanan et al. 2017 "deep
#                   ensembles"), each ALSO trained on its own bootstrap resample (combines weight-
#                   init diversity with data diversity). Nonlinear + independent init genuinely
#                   disagrees more in under-determined/OOD corners of feature space -> the standard,
#                   simple, well-regarded alternative to a single model's calibrated confidence.
#
# usage (spear-env, local DINOv2 via OUTCOME_ENCODER): python pi_blindspot_h1.py --uncertainty deep_ensemble
#
import os, sys, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

O = os.environ.get("NAVFORGE_OUT", "/mnt/data/joey_tr/zhixuan/spear/examples/lane_b_validate/out")
BR = os.path.join(O, "branches")
ENC = os.environ.get("OUTCOME_ENCODER", "facebook/dinov2-base")
SCENES = ["Multi", "M1", "Trap1", "Trap2", "Trap3", "Trap4", "Trap5", "Trap6", "Trap8", "Trap9"]
N_BOOT = 30
N_ENSEMBLE = 15
UNCERTAINTY = sys.argv[sys.argv.index("--uncertainty") + 1] if "--uncertainty" in sys.argv else "deep_ensemble"
CACHE = os.path.join(BR, "dinov2_feat_cache")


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


def _ridge_fit(Xs, y, lam):
    d = Xs.shape[1]
    return np.linalg.inv(Xs.T @ Xs + lam * np.eye(d)) @ Xs.T @ y


def fit_ridge(X, y, lam=5.0):
    return _ridge_fit(np.hstack([X, np.ones((len(X), 1))]), y, lam)


def apply_ridge(X, beta):
    return np.hstack([X, np.ones((len(X), 1))]) @ beta


def _auc(score, lab):
    pos, neg = score[lab == 1], score[lab == 0]
    if not (len(pos) and len(neg)):
        return float("nan")
    return float(np.mean([1.0 if a > b else 0.5 if a == b else 0.0 for a in pos for b in neg]))


def deep_ensemble_fit_predict(Xtr, ytr, Xte, n=N_ENSEMBLE, seed=0):
    # Lakshminarayanan-style deep ensemble: N independently-initialized small MLPs, each ALSO on
    # its own bootstrap resample. Mean = point estimate, std across the N members = uncertainty.
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.float32).unsqueeze(1)
    Xte_t = torch.tensor(Xte, dtype=torch.float32)
    preds = np.zeros((n, len(Xte)))
    for m in range(n):
        bi = rng.integers(0, len(Xtr), len(Xtr))
        xb, yb = Xtr_t[bi], ytr_t[bi]
        net = torch.nn.Sequential(
            torch.nn.Linear(Xtr.shape[1], 32), torch.nn.ReLU(),
            torch.nn.Linear(32, 16), torch.nn.ReLU(),
            torch.nn.Linear(16, 1))
        opt = torch.optim.Adam(net.parameters(), lr=5e-3, weight_decay=1e-3)
        lossf = torch.nn.BCEWithLogitsLoss()
        net.train()
        for _ in range(300):
            opt.zero_grad(); loss = lossf(net(xb), yb); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            preds[m] = torch.sigmoid(net(Xte_t)).squeeze(1).numpy()
    return preds.mean(0), preds.std(0)


def load_all():
    os.makedirs(CACHE, exist_ok=True)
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
        cache_f = os.path.join(CACHE, f"{tag}.npz")
        bids = df["branch_id"].values
        if os.path.exists(cache_f):
            z = np.load(cache_f)
            if np.array_equal(z["branch_id"], bids):
                print(f"[H1] {tag}: {len(df)} branches; using cached DINOv2 features", flush=True)
                feats.append(z["F"]); dfs.append(df); continue
        print(f"[H1] {tag}: {len(df)} branches; encoding {ENC} ...", flush=True)
        Fi = dinov2(rgbs)
        np.savez(cache_f, F=Fi, branch_id=bids)
        feats.append(Fi); dfs.append(df)
    full = pd.concat(dfs, ignore_index=True)
    F = np.concatenate(feats, axis=0)
    assert len(full) == len(F)
    return full, F


def main():
    full, F = load_all()
    fail_all = full["is_dead_end"].fillna(False).values.astype(float)

    fail_hat = np.full(len(full), np.nan)
    fail_std = np.full(len(full), np.nan)

    for held in SCENES:
        te_idx = np.where(full["scene_id"].values == held)[0]
        tr_idx = np.where(full["scene_id"].values != held)[0]
        k = max(min(20, len(tr_idx) // 30), 2)
        mu, sd, V = fit_pca(F[tr_idx], k=k)
        Ptr, Pte = apply_pca(F[tr_idx], mu, sd, V), apply_pca(F[te_idx], mu, sd, V)
        y_tr = fail_all[tr_idx]

        if UNCERTAINTY == "deep_ensemble":
            mean_p, std_p = deep_ensemble_fit_predict(Ptr, y_tr, Pte, n=N_ENSEMBLE, seed=0)
            fail_hat[te_idx] = mean_p
            fail_std[te_idx] = std_p
        else:  # ridge_boot (EXP-013 original estimator, kept for comparison)
            beta = fit_ridge(Ptr, y_tr, lam=5.0)
            fail_hat[te_idx] = np.clip(apply_ridge(Pte, beta), 0, 1)
            rng = np.random.default_rng(0)
            Xs_tr = np.hstack([Ptr, np.ones((len(Ptr), 1))])
            Xs_te = np.hstack([Pte, np.ones((len(Pte), 1))])
            preds = np.zeros((N_BOOT, len(te_idx)))
            for b in range(N_BOOT):
                bi = rng.integers(0, len(Ptr), len(Ptr))
                beta_b = _ridge_fit(Xs_tr[bi], y_tr[bi], 5.0)
                preds[b] = np.clip(Xs_te @ beta_b, 0, 1)
            fail_std[te_idx] = preds.std(0)
        print(f"[H1 FOLD held={held:6s}] n={len(te_idx)} uncertainty={UNCERTAINTY}", flush=True)

    full["fail_hat"] = fail_hat
    full["fail_std"] = fail_std
    full["OPE"] = np.abs(full["fail_hat"] - fail_all)                    # post-hoc error (needs ground truth)
    full["conf"] = 1.0 / (full["fail_std"] + 1e-3)
    full["BS"] = full["OPE"] * full["conf"]                              # method.md §2d: OPE * (1/u_b)

    # --- per-decision-point policy analysis ---
    rows = []
    for (scene, dp), g in full.groupby(["scene_id", "dp_id"]):
        if len(g) < 2:
            continue
        g = g.reset_index(drop=True)
        i_star = g["U"].values.argmax()                    # oracle: best TRUE utility
        i_pi = g["fail_hat"].values.argmin()                # pi_M: lowest PREDICTED fail-prob (deploy-time)
        U = g["U"].values
        regret_pi = float(U[i_star] - U[i_pi])
        regret_rand = float(U[i_star] - U.mean())           # expected regret of a uniform-random policy
        rows.append({
            "scene_id": scene, "dp_id": dp, "K": len(g),
            "regret_pi": regret_pi, "regret_random": regret_rand,
            "fail_pi": bool(g["is_dead_end"].values[i_pi]),
            "fail_star": bool(g["is_dead_end"].values[i_star]),
            "BS_pi": float(g["BS"].values[i_pi]),
            "OPE_pi": float(g["OPE"].values[i_pi]),
            "conf_pi": float(g["conf"].values[i_pi]),
            "fail_hat_pi": float(g["fail_hat"].values[i_pi]),
        })
    dp_df = pd.DataFrame(rows)

    srA, spA = spearmanr(dp_df["BS_pi"], dp_df["regret_pi"])
    fail_lab = dp_df["fail_pi"].values.astype(float)
    aucB = _auc(dp_df["BS_pi"].values, fail_lab)

    # honest decomposition: is Test B's separation coming from OPE (near-tautological given pi_M's
    # selection rule pushes fail_hat_pi near a constant) or genuinely from the confidence term?
    from scipy.stats import mannwhitneyu
    auc_ope = _auc(dp_df["OPE_pi"].values, fail_lab)
    auc_conf = _auc(dp_df["conf_pi"].values, fail_lab)
    _, p_mw = mannwhitneyu(dp_df.loc[dp_df.fail_pi, "conf_pi"], dp_df.loc[~dp_df.fail_pi, "conf_pi"])
    sr_conf, sp_conf = spearmanr(dp_df["conf_pi"], dp_df["regret_pi"])
    sr_ope, sp_ope = spearmanr(dp_df["OPE_pi"], dp_df["regret_pi"])

    n_dp = len(dp_df)
    pi_fail_rate = float(dp_df["fail_pi"].mean())
    star_fail_rate = float(dp_df["fail_star"].mean())        # can the oracle-best branch itself be a dead end?
    pi_mean_regret = float(dp_df["regret_pi"].mean())
    rand_mean_regret = float(dp_df["regret_random"].mean())
    base_fail_rate = float(full["is_dead_end"].mean())        # random-branch-pick failure base rate

    report = {
        "uncertainty_estimator": UNCERTAINTY,
        "n_decision_points": int(n_dp), "n_branches": int(len(full)), "n_scenes": len(SCENES),
        "H1_test_A_spearman_BS_vs_regret": {"r": round(float(srA), 3), "p": round(float(spA), 5)},
        "H1_test_B_AUC_BS_vs_pi_failure": round(aucB, 3) if not np.isnan(aucB) else None,
        "n_pi_failures": int(dp_df["fail_pi"].sum()),
        "policy_comparison": {
            "pi_M_failure_rate": round(pi_fail_rate, 3),
            "random_branch_failure_base_rate": round(base_fail_rate, 3),
            "oracle_best_branch_is_itself_deadend_rate": round(star_fail_rate, 3),
            "pi_M_mean_regret": round(pi_mean_regret, 3),
            "random_policy_mean_regret": round(rand_mean_regret, 3),
        },
        "decomposition_honest_check": {
            "note": "isolates whether Test B's separation is genuinely from the CONFIDENCE term "
                    "(the strong-form H1' claim) rather than just OPE (raw error, which can be "
                    "near-tautological if pi_M's own selection rule keeps fail_hat_pi near-constant).",
            "AUC_OPE_alone_vs_fail_pi": round(auc_ope, 3) if not np.isnan(auc_ope) else None,
            "AUC_conf_alone_vs_fail_pi": round(auc_conf, 3) if not np.isnan(auc_conf) else None,
            "mannwhitney_conf_fail_vs_ok_p": round(float(p_mw), 4),
            "spearman_conf_alone_vs_regret": {"r": round(float(sr_conf), 3), "p": round(float(sp_conf), 4)},
            "spearman_OPE_alone_vs_regret": {"r": round(float(sr_ope), 3), "p": round(float(sp_ope), 4)},
        },
        "H1_verdict_weak_form_OPE": bool(sr_ope > 0 and sp_ope < 0.05),
        "H1_verdict_strong_form_confidence": bool(sr_conf > 0 and sp_conf < 0.05 and auc_conf > 0.6),
    }
    # ridge_boot's default output name matches the original EXP-013 files (already committed as the
    # historical baseline) so re-running with --uncertainty ridge_boot reproduces them exactly;
    # deep_ensemble writes to its own suffixed files so both results coexist for comparison.
    suffix = "_deepens" if UNCERTAINTY == "deep_ensemble" else ""
    dp_df.to_csv(os.path.join(BR, f"h1_decision_points{suffix}.csv"), index=False)
    full.to_csv(os.path.join(BR, f"h1_branch_predictions{suffix}.csv"), index=False)
    json.dump(report, open(os.path.join(BR, f"h1_report{suffix}.json"), "w"), indent=2)

    # --- viz ---
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    a = ax[0]
    cols = np.where(dp_df["fail_pi"], "#E45756", "#54A24B")
    a.scatter(dp_df["BS_pi"], dp_df["regret_pi"], c=cols, s=35, edgecolors="w", linewidths=0.6, alpha=0.85)
    a.set_xlabel("BS_pi (blindspot score of pi_M's chosen branch)"); a.set_ylabel("regret_pi (U_oracle - U_pi)")
    a.set_title(f"H1' Test A: Spearman r={srA:.2f} (p={spA:.4f})", fontsize=11)
    a.scatter([], [], c="#E45756", label="pi_M walked into dead-end")
    a.scatter([], [], c="#54A24B", label="pi_M OK")
    a.legend(fontsize=8)
    a = ax[1]
    for lab, name in [(0, "pi_M OK"), (1, "pi_M dead-end")]:
        v = dp_df.loc[dp_df["fail_pi"] == bool(lab), "BS_pi"]
        xj = lab + (np.random.default_rng(0).random(len(v)) - 0.5) * 0.2
        a.scatter(xj, v, s=35, color=("#54A24B" if lab == 0 else "#E45756"), edgecolors="w", linewidths=0.6, label=name)
    a.set_xticks([0, 1]); a.set_xticklabels(["pi_M OK", "pi_M dead-end"])
    a.set_ylabel("BS_pi"); a.set_title(f"H1' Test B: AUC={aucB:.2f}", fontsize=11)
    fig.suptitle(f"Phase 0 body: H1' [{UNCERTAINTY}] (blindspot predicts pi_M regret/failure), n={n_dp} decision points across {len(SCENES)} scenes")
    fig.tight_layout()
    out = os.path.join(BR, f"h1_viz{suffix}.png")
    fig.savefig(out, dpi=120, bbox_inches="tight", facecolor="white")

    print(f"================ PHASE 0 BODY: H1' TEST (pi_M, uncertainty={UNCERTAINTY}) ================", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    print(f"[VIZ] {out}", flush=True)
    print("H1 DONE", flush=True)


if __name__ == "__main__":
    main()
