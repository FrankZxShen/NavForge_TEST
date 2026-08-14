"""
analyze.py — Step 7

Statistical analysis of the PE-VC-U relationship.

Analyses:
  1. Spearman full correlations: corr(PE,U), corr(PE,VC_enc), corr(PE,VC_flow),
     corr(U,VC_enc), corr(U,VC_flow)
  2. Partial correlations (primary):
       partial_corr(PE, U | VC_enc)  — main test
       partial_corr(PE, U | VC_flow) — robustness check
  3. Leave-one-scene-out (LOSO): partial_corr(PE, U | VC_enc) per fold,
     check direction consistency
  4. Four-quadrant confusion matrix (median-split PE × U)
  5. Conditional correlation by VC_enc quartile

Figures (→ results/expA/figs/):
  scatter_PE_U_VC.png     — PE vs U, colour = VC_enc
  residual_scatter.png    — residuals of PE|VC vs U|VC (both VC versions)
  heatmap_quadrants.png   — four-quadrant heatmap
  histogram_PE_U.png      — marginal distributions

Output: results/expA/report.md  (human-readable summary)
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

log = logging.getLogger(__name__)

try:
    import pingouin as pg
    PINGOUIN_AVAILABLE = True
except ImportError:
    PINGOUIN_AVAILABLE = False
    log.warning("pingouin not installed; will fall back to scipy for partial correlation.")


# ── partial correlation utilities ─────────────────────────────────────────


def partial_corr_scipy(
    x: np.ndarray, y: np.ndarray, z: np.ndarray
) -> tuple[float, float]:
    """
    Compute partial correlation r(x,y|z) using residual method.
    Returns (r, p_value).
    """
    def _residuals(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        slope, intercept, *_ = stats.linregress(b, a)
        return a - (slope * b + intercept)

    rx = _residuals(x, z)
    ry = _residuals(y, z)
    r, p = stats.pearsonr(rx, ry)
    return float(r), float(p)


def partial_corr(
    df: pd.DataFrame, x: str, y: str, covar: str
) -> tuple[float, float]:
    """
    Partial correlation r(x, y | covar).
    Uses pingouin if available, else scipy residual method.
    Returns (r, p).
    """
    sub = df[[x, y, covar]].dropna()
    if len(sub) < 10:
        return float("nan"), float("nan")

    if PINGOUIN_AVAILABLE:
        res = pg.partial_corr(data=sub, x=x, y=y, covar=covar, method="pearson")
        r = float(res["r"].iloc[0])
        p = float(res["p-val"].iloc[0])
    else:
        r, p = partial_corr_scipy(
            sub[x].values, sub[y].values, sub[covar].values
        )
    return r, p


# ── four-quadrant analysis ────────────────────────────────────────────────


def four_quadrant_table(
    df: pd.DataFrame, pe_col: str = "PE", u_col: str = "U"
) -> dict:
    """
    Median-split PE and U, count fractions in each quadrant.
    Returns dict with 'counts', 'fractions', 'labels', 'total'.
    """
    sub = df[[pe_col, u_col]].dropna()
    pe_med = sub[pe_col].median()
    u_med = sub[u_col].median()

    lo_pe = sub[pe_col] <= pe_med
    hi_pe = sub[pe_col] > pe_med
    lo_u = sub[u_col] <= u_med
    hi_u = sub[u_col] > u_med

    quadrants = {
        "low_PE_low_U": int((lo_pe & lo_u).sum()),   # familiar+useless
        "low_PE_high_U": int((lo_pe & hi_u).sum()),  # familiar+useful (ideal)
        "high_PE_low_U": int((hi_pe & lo_u).sum()),  # surprise+useless
        "high_PE_high_U": int((hi_pe & hi_u).sum()), # surprise+useful
    }
    total = len(sub)
    fracs = {k: v / total for k, v in quadrants.items()}
    return {"counts": quadrants, "fractions": fracs, "total": total,
            "pe_median": float(pe_med), "u_median": float(u_med)}


# ── LOSO check ────────────────────────────────────────────────────────────


def leave_one_scene_out(
    df: pd.DataFrame, x: str, y: str, covar: str
) -> dict:
    """
    For each scene, hold it out and compute partial_corr(x,y|covar)
    on the remaining scenes.  Report direction consistency (sign).
    """
    scenes = df["scene_id"].unique()
    results: list[dict] = []
    for held_out in scenes:
        sub = df[df["scene_id"] != held_out].copy()
        r, p = partial_corr(sub, x, y, covar)
        results.append({"held_out": held_out, "r": r, "p": p})

    r_values = [d["r"] for d in results if not np.isnan(d["r"])]
    if not r_values:
        return {"results": results, "direction_consistent": False,
                "n_positive": 0, "n_negative": 0}
    n_pos = sum(1 for r in r_values if r > 0)
    n_neg = sum(1 for r in r_values if r < 0)
    # Consistent if at least 80% have the same sign
    majority = max(n_pos, n_neg)
    direction_consistent = majority / len(r_values) >= 0.8
    return {
        "results": results,
        "r_values": r_values,
        "mean_r": float(np.mean(r_values)),
        "std_r": float(np.std(r_values)),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "direction_consistent": direction_consistent,
    }


# ── conditional correlation by VC quartile ────────────────────────────────


def conditional_corr_by_vc(
    df: pd.DataFrame, vc_col: str, n_bins: int = 4
) -> list[dict]:
    """Split data into n_bins VC quantile buckets, compute Spearman(PE, U) in each."""
    sub = df[["PE", "U", vc_col]].dropna()
    labels = [f"Q{i+1}" for i in range(n_bins)]
    sub["vc_bin"] = pd.qcut(sub[vc_col], q=n_bins, labels=labels)
    results = []
    for label in labels:
        bucket = sub[sub["vc_bin"] == label]
        if len(bucket) < 5:
            results.append({"bin": label, "n": len(bucket), "r": float("nan"), "p": float("nan")})
            continue
        r, p = stats.spearmanr(bucket["PE"], bucket["U"])
        results.append({"bin": label, "n": len(bucket), "r": float(r), "p": float(p)})
    return results


# ── figures ───────────────────────────────────────────────────────────────


def make_scatter_PE_U_VC(df: pd.DataFrame, figs_dir: str) -> None:
    clean = df[["PE", "U", "VC_enc"]].dropna()
    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(clean["PE"], clean["U"], c=clean["VC_enc"],
                    cmap="viridis", alpha=0.4, s=10)
    plt.colorbar(sc, ax=ax, label="VC_enc")
    ax.set_xlabel("PE (prediction error)")
    ax.set_ylabel("U (utility)")
    ax.set_title("PE vs U (coloured by VC_enc)")
    fig.tight_layout()
    fig.savefig(os.path.join(figs_dir, "scatter_PE_U_VC.png"), dpi=150)
    plt.close(fig)


def make_residual_scatter(df: pd.DataFrame, figs_dir: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, vc_col, title in zip(
        axes,
        ["VC_enc", "VC_flow"],
        ["Residuals | VC_enc", "Residuals | VC_flow"],
    ):
        sub = df[["PE", "U", vc_col]].dropna()
        if len(sub) < 10:
            ax.set_title(f"{title}\n(insufficient data)")
            continue
        # Compute residuals via OLS
        def resid(a, b):
            slope, intercept, *_ = stats.linregress(b, a)
            return a - (slope * b + intercept)

        pe_vals = sub["PE"].values
        u_vals = sub["U"].values
        vc_vals = sub[vc_col].values
        res_pe = resid(pe_vals, vc_vals)
        res_u = resid(u_vals, vc_vals)
        r, p = stats.pearsonr(res_pe, res_u)
        ax.scatter(res_pe, res_u, alpha=0.3, s=8, color="steelblue")
        ax.set_xlabel("PE residuals")
        ax.set_ylabel("U residuals")
        ax.set_title(f"{title}\nr={r:.3f}, p={p:.3e}")
        # Add OLS line
        m, b_int, *_ = stats.linregress(res_pe, res_u)
        x_range = np.linspace(res_pe.min(), res_pe.max(), 50)
        ax.plot(x_range, m * x_range + b_int, "r-", lw=1.5)
    fig.tight_layout()
    fig.savefig(os.path.join(figs_dir, "residual_scatter.png"), dpi=150)
    plt.close(fig)


def make_heatmap_quadrants(quads: dict, figs_dir: str) -> None:
    labels = ["Low PE\nLow U", "Low PE\nHigh U", "High PE\nLow U", "High PE\nHigh U"]
    fracs = [
        quads["fractions"]["low_PE_low_U"],
        quads["fractions"]["low_PE_high_U"],
        quads["fractions"]["high_PE_low_U"],
        quads["fractions"]["high_PE_high_U"],
    ]
    matrix = np.array([[fracs[0], fracs[1]], [fracs[2], fracs[3]]])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=0.5)
    plt.colorbar(im, ax=ax, label="Fraction of branches")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Low U", "High U"])
    ax.set_yticklabels(["Low PE", "High PE"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i,j]:.2%}", ha="center", va="center",
                    color="black", fontsize=12)
    ax.set_title("Four-quadrant distribution (median split)")
    fig.tight_layout()
    fig.savefig(os.path.join(figs_dir, "heatmap_quadrants.png"), dpi=150)
    plt.close(fig)


def make_histograms(df: pd.DataFrame, figs_dir: str) -> None:
    clean = df[["PE", "U", "VC_enc", "VC_flow"]].dropna()
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, col, color in zip(
        axes.flat,
        ["PE", "U", "VC_enc", "VC_flow"],
        ["coral", "steelblue", "seagreen", "orchid"],
    ):
        ax.hist(clean[col], bins=40, color=color, alpha=0.75, edgecolor="white")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.set_title(f"Distribution of {col}")
    fig.tight_layout()
    fig.savefig(os.path.join(figs_dir, "histogram_PE_U.png"), dpi=150)
    plt.close(fig)


# ── report writing ────────────────────────────────────────────────────────


def write_report(
    out_path: str,
    full_corrs: dict,
    partial_enc: tuple[float, float],
    partial_flow: tuple[float, float],
    quads: dict,
    loso: dict,
    cond_corr_enc: list[dict],
    cond_corr_flow: list[dict],
    u_geo_std: float,
    df_n: int,
    df_clean_n: int,
) -> None:
    r_enc, p_enc = partial_enc
    r_flow, p_flow = partial_flow

    lines = [
        "# Exp-A Report — PE vs U (controlling for VC)",
        "",
        f"**Total branches:** {df_n}  |  **Clean (no NaN):** {df_clean_n}",
        "",
        "---",
        "",
        "## 1. Full Spearman Correlations",
        "",
        "| Pair | r | p |",
        "|------|---|---|",
    ]
    for key, (r, p) in full_corrs.items():
        lines.append(f"| {key} | {r:.4f} | {p:.3e} |")

    lines += [
        "",
        "---",
        "",
        "## 2. Partial Correlations (Primary Metric)",
        "",
        f"| Control variable | r(PE, U \\| VC) | p-value |",
        f"|-----------------|-----------------|---------|",
        f"| VC_enc | {r_enc:.4f} | {p_enc:.3e} |",
        f"| VC_flow | {r_flow:.4f} | {p_flow:.3e} |",
        "",
        "**Interpretation:**",
    ]
    if not np.isnan(r_enc):
        if abs(r_enc) >= 0.15 and p_enc < 0.01:
            lines.append(f"- VC_enc control: **SIGNIFICANT** (|r|={abs(r_enc):.3f} ≥ 0.15, p={p_enc:.3e} < 0.01)")
        else:
            lines.append(f"- VC_enc control: NOT significant (|r|={abs(r_enc):.3f}, p={p_enc:.3e})")
        sign_enc = "positive" if r_enc > 0 else "negative"
        sign_flow = "positive" if r_flow > 0 else "negative" if not np.isnan(r_flow) else "unknown"
        same_dir = (r_enc > 0) == (r_flow > 0) if not np.isnan(r_flow) else False
        lines.append(f"- Direction: VC_enc control gives {sign_enc}, VC_flow gives {sign_flow} — {'**CONSISTENT**' if same_dir else '**INCONSISTENT**'}")

    lines += [
        "",
        "---",
        "",
        "## 3. Four-Quadrant Confusion Table (median-split PE × U)",
        "",
        f"Medians: PE={quads['pe_median']:.4f}, U={quads['u_median']:.4f}  |  Total: {quads['total']}",
        "",
        "| | Low U | High U |",
        "|---|---|---|",
        f"| **Low PE** | {quads['fractions']['low_PE_low_U']:.2%} | {quads['fractions']['low_PE_high_U']:.2%} |",
        f"| **High PE** | {quads['fractions']['high_PE_low_U']:.2%} | {quads['fractions']['high_PE_high_U']:.2%} |",
        "",
        "**'Bad' quadrants:**",
        f"- Low PE & Low U (familiar-but-useless): {quads['fractions']['low_PE_low_U']:.2%}  "
        f"{'≤ 30% ✓' if quads['fractions']['low_PE_low_U'] <= 0.30 else '> 30% ✗'}",
        f"- High PE & High U (surprise-but-useful): {quads['fractions']['high_PE_high_U']:.2%}  "
        f"{'≤ 30% ✓' if quads['fractions']['high_PE_high_U'] <= 0.30 else '> 30% ✗'}",
        "",
        "---",
        "",
        "## 4. Leave-One-Scene-Out Check",
        "",
        f"- Mean r(PE,U|VC_enc): {loso.get('mean_r', float('nan')):.4f}  ±  {loso.get('std_r', float('nan')):.4f}",
        f"- Positive: {loso.get('n_positive', '?')} / {len(loso.get('results', []))}  Negative: {loso.get('n_negative', '?')}",
        f"- Direction consistent (≥80% same sign): {'**YES ✓**' if loso.get('direction_consistent') else '**NO ✗**'}",
        "",
        "---",
        "",
        "## 5. Conditional Correlation by VC_enc Quartile",
        "",
        "| VC Quartile | n | Spearman(PE,U) | p |",
        "|------------|---|----------------|---|",
    ]
    for d in cond_corr_enc:
        lines.append(f"| {d['bin']} | {d['n']} | {d['r']:.4f} | {d['p']:.3e} |")

    lines += [
        "",
        "---",
        "",
        "## 6. U_geo Discriminability Check",
        "",
        f"std(U_geo) = {u_geo_std:.4f}  "
        f"{'(sufficient variance ✓)' if u_geo_std >= 0.01 else '(WARNING: near-zero variance — U definition may lack discriminability)'}",
        "",
        "---",
        "",
        "## 7. Figures",
        "",
        "- `figs/scatter_PE_U_VC.png` — PE vs U coloured by VC_enc",
        "- `figs/residual_scatter.png` — residual scatter after partialling out VC",
        "- `figs/heatmap_quadrants.png` — four-quadrant heatmap",
        "- `figs/histogram_PE_U.png` — marginal distributions",
        "",
    ]

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    log.info("Report written to %s", out_path)


# ── main entry ─────────────────────────────────────────────────────────────


def run(cfg: dict, project_root: str) -> str:
    """
    Run all analyses.  Returns path to report.md.
    """
    parquet_path = os.path.join(project_root, cfg["data_dir"], "branches.parquet")
    report_path = os.path.join(project_root, cfg["results_dir"], "report.md")
    figs_dir = os.path.join(project_root, cfg["results_dir"], "figs")

    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"branches.parquet not found: {parquet_path}")

    os.makedirs(figs_dir, exist_ok=True)

    try:
        df = pd.read_parquet(parquet_path)
        loaded_fmt = "parquet"
    except Exception as e:
        log.warning(
            "Failed to read %s as parquet (%s). Falling back to pickle.",
            parquet_path,
            e,
        )
        df = pd.read_pickle(parquet_path)
        loaded_fmt = "pickle"
    log.info("Loaded branches table (%s): %d rows", loaded_fmt, len(df))

    # Use only clean rows for statistics
    clean = df.dropna(subset=["PE", "U", "VC_enc", "VC_flow"])
    log.info("Clean rows: %d / %d", len(clean), len(df))

    if len(clean) < 30:
        log.error("Insufficient clean data (%d rows). Cannot run analysis.", len(clean))
        return report_path, {}

    # ── 1. Spearman full correlations ─────────────────────────────────────
    pairs = [
        ("PE", "U"),
        ("PE", "VC_enc"),
        ("PE", "VC_flow"),
        ("U", "VC_enc"),
        ("U", "VC_flow"),
    ]
    full_corrs: dict[str, tuple[float, float]] = {}
    for x, y in pairs:
        r, p = stats.spearmanr(clean[x], clean[y])
        full_corrs[f"{x} ~ {y}"] = (float(r), float(p))
        log.info("Spearman(%s, %s): r=%.4f, p=%.3e", x, y, r, p)

    # ── 2. Partial correlations ───────────────────────────────────────────
    r_enc, p_enc = partial_corr(clean, "PE", "U", "VC_enc")
    r_flow, p_flow = partial_corr(clean, "PE", "U", "VC_flow")
    log.info("partial_corr(PE, U | VC_enc):  r=%.4f, p=%.3e", r_enc, p_enc)
    log.info("partial_corr(PE, U | VC_flow): r=%.4f, p=%.3e", r_flow, p_flow)

    # ── 3. Four-quadrant ──────────────────────────────────────────────────
    quads = four_quadrant_table(clean)
    log.info("Quadrants: %s", quads["fractions"])

    # ── 4. LOSO ───────────────────────────────────────────────────────────
    loso = leave_one_scene_out(clean, "PE", "U", "VC_enc")
    log.info("LOSO: mean_r=%.4f, consistent=%s", loso.get("mean_r", float("nan")), loso.get("direction_consistent"))

    # ── 5. Conditional by VC quartile ────────────────────────────────────
    cond_enc = conditional_corr_by_vc(clean, "VC_enc")
    cond_flow = conditional_corr_by_vc(clean, "VC_flow")

    # ── 6. U discriminability ─────────────────────────────────────────────
    u_geo_std = float(clean["U_geo"].std()) if "U_geo" in clean.columns else float("nan")

    # ── Figures ───────────────────────────────────────────────────────────
    log.info("Generating figures...")
    try:
        make_scatter_PE_U_VC(clean, figs_dir)
        make_residual_scatter(clean, figs_dir)
        make_heatmap_quadrants(quads, figs_dir)
        make_histograms(clean, figs_dir)
    except Exception as e:
        log.warning("Figure generation failed: %s", e)

    # ── Write report ──────────────────────────────────────────────────────
    write_report(
        report_path,
        full_corrs,
        (r_enc, p_enc),
        (r_flow, p_flow),
        quads,
        loso,
        cond_enc,
        cond_flow,
        u_geo_std,
        df_n=len(df),
        df_clean_n=len(clean),
    )

    # Return analysis results for decide.py
    return report_path, {
        "r_enc": r_enc, "p_enc": p_enc,
        "r_flow": r_flow, "p_flow": p_flow,
        "quads": quads,
        "loso": loso,
        "u_geo_std": u_geo_std,
    }
