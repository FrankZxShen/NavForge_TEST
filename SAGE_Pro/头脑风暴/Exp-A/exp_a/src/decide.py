"""
decide.py — Step 8

Apply the §B.4 thresholds to the analysis results and write verdict.json.

Thresholds (§B.4):
  GO Layer 1  — all of the following:
    (a) |partial_corr(PE, U | VC_enc)| ≥ 0.15  AND  p < 0.01
    (b) VC_flow control gives the same sign as VC_enc control
    (c) four-quadrant: fraction(low PE & low U) ≤ 0.30
    (d) four-quadrant: fraction(high PE & high U) ≤ 0.30
    (e) LOSO direction_consistent = True

  PAUSE — if std(U_geo) < cfg.u_variance_min
    (U definition has no discriminative power; re-examine U before deciding)

  FALLBACK Layer 0  — if any of (a–e) fails and not PAUSE
"""

from __future__ import annotations

import json
import logging
import math
import os
from datetime import datetime

log = logging.getLogger(__name__)


def decide(analysis: dict, cfg: dict) -> dict:
    """
    Apply §B.4 thresholds and return verdict dict.
    """
    r_enc = analysis.get("r_enc", math.nan)
    p_enc = analysis.get("p_enc", math.nan)
    r_flow = analysis.get("r_flow", math.nan)
    quads = analysis.get("quads", {})
    loso = analysis.get("loso", {})
    u_geo_std = analysis.get("u_geo_std", math.nan)

    min_r = cfg["partial_corr_min_r"]
    max_p = cfg["partial_corr_max_p"]
    max_q = cfg["quadrant_max_frac"]
    u_var_min = cfg["u_variance_min"]

    fracs = quads.get("fractions", {})
    frac_lo_lo = fracs.get("low_PE_low_U", math.nan)
    frac_hi_hi = fracs.get("high_PE_high_U", math.nan)

    # ── PAUSE check (before GO/FALLBACK) ──────────────────────────────────
    if not math.isnan(u_geo_std) and u_geo_std < u_var_min:
        return {
            "decision": "PAUSE_REVIEW_U",
            "reason": (
                f"std(U_geo)={u_geo_std:.4f} < {u_var_min}: U definition lacks "
                "discriminative power. Re-examine U formula before deciding."
            ),
            "metrics": {
                "r_enc": r_enc, "p_enc": p_enc,
                "r_flow": r_flow,
                "frac_low_PE_low_U": frac_lo_lo,
                "frac_high_PE_high_U": frac_hi_hi,
                "loso_direction_consistent": loso.get("direction_consistent"),
                "u_geo_std": u_geo_std,
            },
        }

    # ── Individual criterion checks ───────────────────────────────────────
    crit_a = (
        not math.isnan(r_enc) and
        not math.isnan(p_enc) and
        abs(r_enc) >= min_r and
        p_enc < max_p
    )

    # Direction consistency: both VC controls give same sign of r
    crit_b = (
        not math.isnan(r_enc) and
        not math.isnan(r_flow) and
        ((r_enc > 0) == (r_flow > 0))
    )

    crit_c = (
        not math.isnan(frac_lo_lo) and
        frac_lo_lo <= max_q
    )

    crit_d = (
        not math.isnan(frac_hi_hi) and
        frac_hi_hi <= max_q
    )

    crit_e = bool(loso.get("direction_consistent", False))

    all_pass = crit_a and crit_b and crit_c and crit_d and crit_e

    criteria_detail = {
        "(a) |r_enc|>=0.15 and p<0.01": {
            "pass": crit_a,
            "|r_enc|": abs(r_enc) if not math.isnan(r_enc) else None,
            "p_enc": p_enc,
            "threshold_r": min_r,
            "threshold_p": max_p,
        },
        "(b) VC_flow same direction as VC_enc": {
            "pass": crit_b,
            "r_enc_sign": "+" if r_enc > 0 else "-" if r_enc < 0 else "0",
            "r_flow_sign": "+" if r_flow > 0 else "-" if r_flow < 0 else "0",
        },
        "(c) frac(low PE & low U) <= 0.30": {
            "pass": crit_c,
            "value": frac_lo_lo,
            "threshold": max_q,
        },
        "(d) frac(high PE & high U) <= 0.30": {
            "pass": crit_d,
            "value": frac_hi_hi,
            "threshold": max_q,
        },
        "(e) LOSO direction_consistent": {
            "pass": crit_e,
            "loso_mean_r": loso.get("mean_r"),
            "n_positive": loso.get("n_positive"),
            "n_negative": loso.get("n_negative"),
        },
    }

    return {
        "decision": "GO_LAYER1" if all_pass else "FALLBACK_LAYER0",
        "timestamp": datetime.now().isoformat(),
        "criteria": criteria_detail,
        "metrics": {
            "r_enc": r_enc,
            "p_enc": p_enc,
            "r_flow": r_flow,
            "frac_low_PE_low_U": frac_lo_lo,
            "frac_high_PE_high_U": frac_hi_hi,
            "loso_mean_r": loso.get("mean_r"),
            "loso_direction_consistent": crit_e,
            "u_geo_std": u_geo_std,
        },
        "thresholds_used": {
            "partial_corr_min_r": min_r,
            "partial_corr_max_p": max_p,
            "quadrant_max_frac": max_q,
            "u_variance_min": u_var_min,
        },
    }


def run(cfg: dict, project_root: str, analysis: dict) -> str:
    """
    Write verdict.json to results/expA/.
    Returns path to verdict.json.
    """
    out_path = os.path.join(project_root, cfg["results_dir"], "verdict.json")

    verdict = decide(analysis, cfg)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(verdict, f, indent=2)

    decision = verdict["decision"]
    log.info("=" * 60)
    log.info("VERDICT: %s", decision)
    if decision == "GO_LAYER1":
        log.info("All §B.4 criteria passed. Proceed with Layer 1 (world model).")
    elif decision == "FALLBACK_LAYER0":
        log.info("One or more §B.4 criteria FAILED. Fall back to Layer 0 (pure utility).")
        failed = [k for k, v in verdict["criteria"].items() if not v["pass"]]
        log.info("Failed criteria: %s", failed)
    else:
        log.info("U has insufficient variance. Review U definition first.")
    log.info("=" * 60)
    log.info("Saved to %s", out_path)

    return out_path
