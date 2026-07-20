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
# usage (spear-env, local DINOv2 via OUTCOME_ENCODER): python pi_blindspot_h1.py
#
import os, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

O = os.environ.get("NAVFORGE_OUT", "/mnt/data/joey_tr/zhixuan/spear/examples/lane_b_validate/out")
BR = os.path.join(O, "branches")
ENC = os.environ.get("OUTCOME_ENCODER", "facebook/dinov2-base")
SCENES = ["Multi", "M1", "Trap1", "Trap2", "Trap3", "Trap4", "Trap5", "Trap6", "Trap8", "Trap9"]
N_BOOT = 30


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
        print(f"[H1] {tag}: {len(df)} branches; encoding {ENC} ...", flush=True)
        feats.append(dinov2(rgbs))
        dfs.append(df)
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

        beta = fit_ridge(Ptr, y_tr, lam=5.0)
        fail_hat[te_idx] = np.clip(apply_ridge(Pte, beta), 0, 1)

        # bootstrap ensemble for per-branch predictive std (confidence proxy 1/u_b)
        rng = np.random.default_rng(0)
        Xs_tr = np.hstack([Ptr, np.ones((len(Ptr), 1))])
        Xs_te = np.hstack([Pte, np.ones((len(Pte), 1))])
        preds = np.zeros((N_BOOT, len(te_idx)))
        for b in range(N_BOOT):
            bi = rng.integers(0, len(Ptr), len(Ptr))
            beta_b = _ridge_fit(Xs_tr[bi], y_tr[bi], 5.0)
            preds[b] = np.clip(Xs_te @ beta_b, 0, 1)
        fail_std[te_idx] = preds.std(0)
        print(f"[H1 FOLD held={held:6s}] n={len(te_idx)}", flush=True)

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

    n_dp = len(dp_df)
    pi_fail_rate = float(dp_df["fail_pi"].mean())
    star_fail_rate = float(dp_df["fail_star"].mean())        # can the oracle-best branch itself be a dead end?
    pi_mean_regret = float(dp_df["regret_pi"].mean())
    rand_mean_regret = float(dp_df["regret_random"].mean())
    base_fail_rate = float(full["is_dead_end"].mean())        # random-branch-pick failure base rate

    report = {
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
        "H1_verdict": bool(srA > 0 and spA < 0.05),
    }
    dp_df.to_csv(os.path.join(BR, "h1_decision_points.csv"), index=False)
    full.to_csv(os.path.join(BR, "h1_branch_predictions.csv"), index=False)
    json.dump(report, open(os.path.join(BR, "h1_report.json"), "w"), indent=2)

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
    fig.suptitle(f"Phase 0 body: H1' (blindspot predicts pi_M regret/failure), n={n_dp} decision points across {len(SCENES)} scenes")
    fig.tight_layout()
    out = os.path.join(BR, "h1_viz.png")
    fig.savefig(out, dpi=120, bbox_inches="tight", facecolor="white")

    print("================ PHASE 0 BODY: H1' TEST (pi_M) ================", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    print(f"[VIZ] {out}", flush=True)
    print("H1 DONE", flush=True)


if __name__ == "__main__":
    main()
