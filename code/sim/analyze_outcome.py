#
# analyze_outcome.py — consolidate the look-ahead outcome-M result + reframed blindspot.
#
# The U-regression only covers finite-U branches; the STRUCTURAL-FAILURE branches (dead-end or target
# unreachable from the branch end -> U=inf/NaN) are exactly the surprises the blindspot cares about.
# So we test TWO things from the branch-conditioned look-ahead observation:
#   (A) regression: DINOv2(lookahead) -> U on finite-U branches (headline: is the outcome predictable?)
#   (B) failure classification: DINOv2(lookahead) -> P(structural failure) on ALL branches; blindspot =
#       branches the obs-M is CONFIDENT are fine but that actually fail (confident-success-but-fails).
#
# usage (spear-env): python analyze_outcome.py --tag Multi
#
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr

TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "Multi"
O = os.environ.get("NAVFORGE_OUT", "/PATH/TO/NAVFORGE_OUT")
B = os.path.join(O, "branches"); RGB = os.path.join(B, "rgb", TAG)
ENC = "facebook/dinov2-base"
TCOL = {"target_biased": "#4C78A8", "random_far": "#F58518", "frontier": "#54A24B"}
INK, GRID = "#22252a", "#e5e7eb"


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


def pca(X, k):
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-8)
    _, _, Vt = np.linalg.svd(Xs, full_matrices=False)
    return Xs @ Vt[:k].T


def ridge_loo(X, y, lam=5.0):
    Xs = np.hstack([X, np.ones((len(X), 1))])
    Ainv = np.linalg.inv(Xs.T @ Xs + lam * np.eye(Xs.shape[1]))
    H = Xs @ Ainv @ Xs.T; yin = Xs @ (Ainv @ Xs.T @ y)
    h = np.clip(np.diag(H), 0, 1 - 1e-6)
    return y - (y - yin) / (1 - h)


def main():
    full = pd.read_csv(os.path.join(B, "branches.csv"))
    ids = [int(i) for i in full["branch_id"]]
    rgbs, keep = [], []
    for bid in ids:
        p = os.path.join(RGB, f"{bid}_lookahead.npy")
        if os.path.exists(p):
            rgbs.append(np.load(p)); keep.append(bid)
    full = full[full["branch_id"].isin(keep)].reset_index(drop=True)
    print(f"[ANALYZE] {TAG}: {len(full)} branches with look-ahead views; encoding ...", flush=True)
    F = pca(dinov2(rgbs), k=min(15, len(full) // 2))

    # (A) regression on finite-U
    fin = full["U"].notna().values
    yU = full.loc[fin, "U"].values.astype(float)
    yhatU = ridge_loo(F[fin], yU)
    srU, spU = spearmanr(yhatU, yU)
    r2U = 1 - np.sum((yU - yhatU) ** 2) / max(np.sum((yU - yU.mean()) ** 2), 1e-9)

    # (B) structural-failure classification on ALL branches
    fail = ((~fin) | full["is_dead_end"].fillna(False).values).astype(float)
    phat = np.clip(ridge_loo(F, fail, lam=5.0), 0, 1)          # LOO "failure score"
    # AUC (rank-based)
    pos, neg = phat[fail == 1], phat[fail == 0]
    auc = float(np.mean([1.0 if a > b else 0.5 if a == b else 0.0 for a in pos for b in neg])) if len(pos) and len(neg) else float("nan")
    # blindspot = actual failures the obs-M scored LOW (confident it's fine)
    order = np.argsort(phat)
    full["fail"] = fail; full["fail_score"] = phat
    blind = full[(full["fail"] == 1)].sort_values("fail_score").head(5)

    rep = {"scene": TAG, "n": int(len(full)), "n_fail": int(fail.sum()),
           "A_regression_finiteU": {"spearman": round(float(srU), 3), "p": round(float(spU), 4), "R2": round(float(r2U), 3), "n": int(fin.sum())},
           "B_failure_classification": {"AUC": round(auc, 3), "n_fail": int(fail.sum()), "n_ok": int((fail == 0).sum())},
           "blindspot_missed_failures": blind[["branch_id", "branch_type", "fail_score", "is_dead_end"]].round(3).to_dict("records")}
    json.dump(rep, open(os.path.join(B, f"analyze_report_{TAG}.json"), "w"), indent=2)

    # ---- viz: (1) U regression pred-vs-true  (2) failure score by class ----
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    a = ax[0]
    cols = [TCOL[t] for t in full.loc[fin, "branch_type"]]
    a.scatter(yU, yhatU, c=cols, s=70, edgecolors="w", linewidths=1, zorder=3)
    lo, hi = min(yU.min(), yhatU.min()) - 0.2, max(yU.max(), yhatU.max()) + 0.2
    a.plot([lo, hi], [lo, hi], "--", color="#999", lw=1.2)
    a.set_xlabel("grounded U (true)", color=INK); a.set_ylabel("obs-M predicted U", color=INK)
    a.set_title(f"(A) look-ahead obs-M → U\nSpearman={srU:.2f}  R²={r2U:.2f}  (n={fin.sum()})", color=INK, fontsize=11)
    for t, c in TCOL.items():
        a.scatter([], [], c=c, label=t)
    a.legend(fontsize=8, frameon=False)
    a.grid(True, color=GRID, lw=0.7); a.set_axisbelow(True)
    for s in a.spines.values():
        s.set_color(GRID)

    a = ax[1]
    for lab, name, off in [(0, "reachable / good", -0.12), (1, "structural failure", 0.12)]:
        v = phat[fail == lab]
        xj = (0 if lab == 0 else 1) + (np.random.default_rng(0).random(len(v)) - 0.5) * 0.2
        a.scatter(xj, v, s=70, color=("#54A24B" if lab == 0 else "#E45756"), edgecolors="w", linewidths=1, zorder=3, label=name)
    a.set_xticks([0, 1]); a.set_xticklabels(["reachable/good", "structural failure"], color=INK)
    a.set_ylabel("obs-M failure score", color=INK)
    a.set_title(f"(B) predict structural failure from look-ahead\nAUC={auc:.2f}  (fail={int(fail.sum())}/{len(full)})", color=INK, fontsize=11)
    a.grid(True, axis="y", color=GRID, lw=0.7); a.set_axisbelow(True)
    for s in a.spines.values():
        s.set_color(GRID)
    fig.suptitle(f"NavForge outcome-M — {TAG}: branch-conditioned look-ahead observation predicts the grounded outcome", color=INK, fontsize=13)
    fig.tight_layout()
    out = os.path.join(B, f"analyze_viz_{TAG}.png"); fig.savefig(out, dpi=120, bbox_inches="tight", facecolor="white")

    print("================ ANALYZE OUTCOME ================", flush=True)
    print(json.dumps({k: v for k, v in rep.items() if k != "blindspot_missed_failures"}, indent=2), flush=True)
    print("[VIZ]", out, flush=True)
    print("ANALYZE DONE", flush=True)


if __name__ == "__main__":
    main()
