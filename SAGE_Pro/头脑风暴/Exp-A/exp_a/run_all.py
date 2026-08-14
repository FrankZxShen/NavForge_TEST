"""
run_all.py — Exp-A full pipeline orchestrator.

Usage (from project root):
    python -m exp_a.run_all --config exp_a/configs/expA.yaml

Steps (skipped if output already exists unless --force or --steps is given):
  1  sample_decision_points  → data/expA/decision_points.json
  2  sample_branches         → data/expA/branches_raw.json
  3  probe_with_rollback     → data/expA/probe_metadata.json + data/expA/rgb/
  4  compute_PE              → data/expA/branches_features.pkl + features/
  5  compute_VC              → data/expA/branches_vc.pkl
  6  compute_U               → data/expA/branches_u.pkl + branches.parquet
  7  analyze                 → results/expA/report.md + figs/
  8  decide                  → results/expA/verdict.json
  9  visualize_branches      → results/expA/branch_viz/
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import yaml

# Ensure project root is on sys.path so `exp_a.*` imports work
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("exp_a.run_all")


def load_cfg(config_path: str) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    # scene_dataset_config_path is intentionally NOT used (see config comment).
    output_root = cfg.get("output_root")
    if output_root:
        base = output_root
        if not os.path.isabs(base):
            base = os.path.join(_PROJECT_ROOT, base)
        for k in ("data_dir", "results_dir"):
            v = cfg.get(k)
            if v and not os.path.isabs(v):
                cfg[k] = os.path.join(base, v)
    return cfg


def _banner(step_num: int, name: str) -> None:
    log.info("")
    log.info("=" * 60)
    log.info("  STEP %d — %s", step_num, name)
    log.info("=" * 60)


def run(cfg: dict, project_root: str, steps: list[int], force: bool) -> None:
    # Create output dirs
    os.makedirs(os.path.join(project_root, cfg["data_dir"]), exist_ok=True)
    os.makedirs(os.path.join(project_root, cfg["results_dir"], "figs"), exist_ok=True)
    os.makedirs(os.path.join(project_root, cfg["data_dir"], "features"), exist_ok=True)

    # ── Step 1 ─────────────────────────────────────────────────────────────
    if 1 in steps:
        _banner(1, "sample_decision_points")
        out = os.path.join(project_root, cfg["data_dir"], "decision_points.json")
        if force and os.path.exists(out):
            os.remove(out)
        from exp_a.src.sample_decision_points import run as step_run
        step_run(cfg, project_root)

    # ── Step 2 ─────────────────────────────────────────────────────────────
    if 2 in steps:
        _banner(2, "sample_branches")
        out = os.path.join(project_root, cfg["data_dir"], "branches_raw.json")
        if force and os.path.exists(out):
            os.remove(out)
        from exp_a.src.sample_branches import run as step_run
        step_run(cfg, project_root)

    # ── Step 3 ─────────────────────────────────────────────────────────────
    if 3 in steps:
        _banner(3, "probe_with_rollback")
        out = os.path.join(project_root, cfg["data_dir"], "probe_metadata.json")
        if force and os.path.exists(out):
            os.remove(out)
        from exp_a.src.probe_with_rollback import run as step_run
        step_run(cfg, project_root)

    # ── Step 4 ─────────────────────────────────────────────────────────────
    if 4 in steps:
        _banner(4, "compute_PE (DINOv2 + MLP head training)")
        out = os.path.join(project_root, cfg["data_dir"], "branches_features.pkl")
        if force and os.path.exists(out):
            os.remove(out)
        from exp_a.src.compute_PE import run as step_run
        step_run(cfg, project_root)

    # ── Step 5 ─────────────────────────────────────────────────────────────
    if 5 in steps:
        _banner(5, "compute_VC (VC_enc + VC_flow)")
        out = os.path.join(project_root, cfg["data_dir"], "branches_vc.pkl")
        if force and os.path.exists(out):
            os.remove(out)
        from exp_a.src.compute_VC import run as step_run
        step_run(cfg, project_root)

    # ── Step 6 ─────────────────────────────────────────────────────────────
    if 6 in steps:
        _banner(6, "compute_U (U_geo + U_cov + dead-end) → branches.parquet")
        out = os.path.join(project_root, cfg["data_dir"], "branches.parquet")
        if force and os.path.exists(out):
            os.remove(out)
        from exp_a.src.compute_U import run as step_run
        step_run(cfg, project_root)

    # ── Step 7 ─────────────────────────────────────────────────────────────
    if 7 in steps:
        _banner(7, "analyze (partial correlations + figures + report)")
        out = os.path.join(project_root, cfg["results_dir"], "report.md")
        if force and os.path.exists(out):
            os.remove(out)
        from exp_a.src.analyze import run as step_run
        result = step_run(cfg, project_root)
        # analyze returns (report_path, analysis_dict) when analysis is available
        if isinstance(result, tuple):
            _, analysis = result
        else:
            analysis = {}
        # Store analysis for step 8
        global _analysis_cache
        _analysis_cache = analysis

    # ── Step 8 ─────────────────────────────────────────────────────────────
    if 8 in steps:
        _banner(8, "decide → verdict.json")
        # Load analysis from step 7 if not in memory
        try:
            analysis = _analysis_cache
        except NameError:
            # Re-run analysis without figures to get the dict
            from exp_a.src.analyze import run as analyze_run
            result = analyze_run(cfg, project_root)
            analysis = result[1] if isinstance(result, tuple) else {}

        from exp_a.src.decide import run as step_run
        step_run(cfg, project_root, analysis)

    # ── Step 9 ─────────────────────────────────────────────────────────────
    if 9 in steps:
        _banner(9, "visualize_branches → branch_viz/")
        from exp_a.src.visualize_branches import run as step_run
        step_run(cfg, project_root)

    log.info("")
    log.info("Exp-A pipeline complete.")
    log.info(
        "  %s    — analysis data",
        os.path.join(project_root, cfg["data_dir"], "branches.parquet"),
    )
    log.info(
        "  %s        — full statistical report",
        os.path.join(project_root, cfg["results_dir"], "report.md"),
    )
    log.info(
        "  %s     — GO/FALLBACK decision",
        os.path.join(project_root, cfg["results_dir"], "verdict.json"),
    )
    log.info(
        "  %s      — branch visualization gallery",
        os.path.join(project_root, cfg["results_dir"], "branch_viz"),
    )


_analysis_cache: dict = {}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exp-A full pipeline: PE vs VC vs U sanity check."
    )
    parser.add_argument(
        "--config",
        default="configs/expA.yaml",
        help="Path to expA.yaml relative to project root (default: configs/expA.yaml).",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        type=int,
        default=list(range(1, 10)),
        help="Which steps to run, e.g. --steps 4 5 6 7 8 9",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run steps even if their output already exists.",
    )
    args = parser.parse_args()

    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(_PROJECT_ROOT, config_path)

    if not os.path.exists(config_path):
        log.error("Config not found: %s", config_path)
        sys.exit(1)

    cfg = load_cfg(config_path)

    # Validate HM3D path for steps 1–3
    if any(s in args.steps for s in [1, 2, 3]):
        if cfg.get("scene_data_path", "YOUR_HM3D_PATH") == "YOUR_HM3D_PATH":
            log.error(
                "scene_data_path is not set in %s. "
                "Edit the config and set the path to your HM3D data.",
                config_path,
            )
            sys.exit(1)

    run(cfg, _PROJECT_ROOT, steps=args.steps, force=args.force)


if __name__ == "__main__":
    main()
