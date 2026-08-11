#!/usr/bin/env python3
"""Card 42 success-only path-ratio/SoftSPL regression and Card 41 reanalysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .c41_procthor_bakeoff import ARMS, _arm_metrics, _safe_json


EXPECTED = {
    "random": 1.317307716560855,
    "diversity": 1.384954240749569,
    "regret": 1.2749542407495689,
    "diagnosed": 1.3770817369093231,
}


def early_failure_regression():
    successful = {
        "reached": True, "spl": 0.5, "soft_spl": 0.5,
        "path_ratio": 2.0, "backtrack_rate": 0.1,
    }
    early_failure = {
        "reached": False, "spl": 0.0, "soft_spl": 0.9,
        "path_ratio": 0.1, "backtrack_rate": 0.0,
    }
    before = _arm_metrics([successful])
    after = _arm_metrics([successful, early_failure])
    passed = (abs(before["path_ratio"] - after["path_ratio"]) < 1e-12
              and abs(before["SoftSPL"] - after["SoftSPL"]) < 1e-12
              and after["path_ratio_n"] == 1 and after["n_failure"] == 1)
    return {
        "passed": bool(passed),
        "successful_episode_path_ratio": successful["path_ratio"],
        "early_failure_raw_path_ratio": early_failure["path_ratio"],
        "mean_before_adding_failure": before["path_ratio"],
        "mean_after_adding_failure": after["path_ratio"],
        "eligible_path_ratio_count": after["path_ratio_n"],
        "failure_count": after["n_failure"],
    }


def reanalyze(c41_path):
    source = json.loads(Path(c41_path).read_text(encoding="utf-8"))
    arms = {}
    for arm in ARMS:
        rows = list(source["holdout_episodes"][arm])
        corrected = _arm_metrics(rows)
        reported = float(source["metrics"][arm]["path_ratio"])
        arms[arm] = {
            "reported_all_episode_path_ratio": reported,
            "corrected_path_ratio_success_only": corrected["path_ratio"],
            "corrected_soft_spl_success_only": corrected["SoftSPL"],
            "SPL_all": corrected["SPL"],
            "SR": corrected["SR"],
            "n_success": corrected["n_success"],
            "n_failure": corrected["n_failure"],
            "change_corrected_minus_reported": corrected["path_ratio"] - reported,
            "reference_value": EXPECTED[arm],
            "matches_reference": int(
                abs(corrected["path_ratio"] - EXPECTED[arm]) < 1e-12),
        }
    return arms


def run(c41_path, out):
    regression = early_failure_regression()
    arms = reanalyze(c41_path)
    result = {
        "schema": "navforge.c42.metric_fix.v1",
        "regression_early_failure_not_rewarded": int(regression["passed"]),
        "c41_reanalyzed": 1,
        "metric_policy": {
            "path_ratio": "mean over successful episodes only",
            "SoftSPL": "mean over successful episodes only",
            "SPL": "primary; mean over all episodes with failures scored zero",
            "failures": "counted separately",
        },
        "regression": regression,
        "c41_source": str(Path(c41_path)),
        "c41_arms": arms,
        "all_reference_values_match": int(
            all(row["matches_reference"] == 1 for row in arms.values())),
        "conclusion": (
            "Card 41's apparent diagnosed path-ratio advantage disappears: "
            "success-only diagnosed 1.3771 is worse than random 1.3173."),
    }
    Path(out).write_text(
        json.dumps(_safe_json(result), ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    print(json.dumps(_safe_json(result), ensure_ascii=False, indent=1))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--c41", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        result = early_failure_regression()
        print("[%s] early failure excluded from path_ratio and SoftSPL" %
              ("PASS" if result["passed"] else "FAIL"))
        return 0 if result["passed"] else 2
    if not args.c41 or not args.out:
        ap.error("--c41 and --out are required")
    run(args.c41, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
