"""
CLI entrypoint for branch visualization.

Usage:
    python -m exp_a.visualize_branches --config exp_a/configs/expA.yaml
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import yaml

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("exp_a.visualize_branches")


def load_cfg(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _parse_int_set(values: list[str] | None) -> set[int] | None:
    if not values:
        return None
    return {int(v) for v in values}


def _parse_str_set(values: list[str] | None) -> set[str] | None:
    if not values:
        return None
    return set(values)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render Exp-A branch visualizations (top-down + scene views)."
    )
    parser.add_argument(
        "--config",
        default="configs/expA.yaml",
        help="Path to expA.yaml relative to project root (default: configs/expA.yaml).",
    )
    parser.add_argument(
        "--scene-ids",
        nargs="+",
        help="Optional subset of scene IDs to visualize.",
    )
    parser.add_argument(
        "--branch-ids",
        nargs="+",
        help="Optional subset of branch IDs to visualize.",
    )
    args = parser.parse_args()

    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(_PROJECT_ROOT, config_path)

    if not os.path.exists(config_path):
        log.error("Config not found: %s", config_path)
        sys.exit(1)

    cfg = load_cfg(config_path)

    from exp_a.src.visualize_branches import run

    index_path = run(
        cfg,
        _PROJECT_ROOT,
        scene_filter=_parse_str_set(args.scene_ids),
        branch_filter=_parse_int_set(args.branch_ids),
    )
    log.info("Visualization ready: %s", index_path)


if __name__ == "__main__":
    main()
