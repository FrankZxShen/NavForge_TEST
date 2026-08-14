#!/usr/bin/env python3
"""Download ProcTHOR-10K with ``prior`` and export individual house JSON files.

This helper deliberately runs in the separate Holodeck environment.  It only
prepares data; the NavForge ``sagenav`` environment reads the exported JSON
files later and therefore does not need ``prior`` or ProcTHOR installed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping


# ProcTHOR-10K's own loader recommends this revision for pre-AI2-THOR-5.0
# consumers.  Holodeck pins an older AI2-THOR build, so this is the compatible
# and reproducible default for our W3-a schema validation.
LEGACY_REVISION = "ab3cacd0fc17754d4c080a3fd50b18395fae8647"


def _validate_house(house: Any, index: int) -> Mapping[str, Any]:
    if not isinstance(house, Mapping):
        raise TypeError(f"house {index} is {type(house).__name__}, expected a mapping")
    missing = [key for key in ("rooms", "doors", "objects") if key not in house]
    if missing:
        raise ValueError(f"house {index} is missing keys: {', '.join(missing)}")
    return house


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare standalone ProcTHOR house JSON files for NavForge W3-a."
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument(
        "--count",
        type=int,
        default=500,
        help="Export this many houses. 500 normally leaves >=300 connected houses.",
    )
    parser.add_argument(
        "--revision",
        default=LEGACY_REVISION,
        help="ProcTHOR-10K git revision used by prior.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing per-house JSON files instead of keeping them.",
    )
    args = parser.parse_args()

    if args.count <= 0:
        parser.error("--count must be positive")

    try:
        import prior
    except ImportError as exc:
        raise SystemExit(
            "Missing package 'prior'. Run this helper inside the separate "
            "Holodeck environment after `python -m pip install prior`."
        ) from exc

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Loading procthor-10k revision={args.revision} split={args.split}. "
        "The first run may download the dataset."
    )
    dataset = prior.load_dataset("procthor-10k", revision=args.revision)
    houses = dataset[args.split]
    available = len(houses)
    if args.count > available:
        raise SystemExit(
            f"Requested {args.count} houses but split {args.split!r} has {available}."
        )

    written = skipped = 0
    for index in range(args.count):
        destination = out_dir / f"{args.split}_{index:05d}.json"
        if destination.exists() and not args.overwrite:
            skipped += 1
            continue

        house = _validate_house(houses[index], index)
        temporary = destination.with_suffix(".json.tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(house, stream, ensure_ascii=False, separators=(",", ":"))
            stream.write("\n")
        os.replace(temporary, destination)
        written += 1

    manifest = {
        "dataset": "procthor-10k",
        "revision": args.revision,
        "split": args.split,
        "requested_count": args.count,
        "available_in_split": available,
    }
    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    total_json = len(
        [path for path in out_dir.glob("*.json") if path.name != "manifest.json"]
    )
    print(
        f"Ready: {total_json} house JSON files in {out_dir} "
        f"(written={written}, kept={skipped})."
    )
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
