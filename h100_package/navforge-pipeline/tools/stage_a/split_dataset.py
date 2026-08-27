#!/usr/bin/env python3
"""Card 40: preserve the authored RoboTHOR train/val split without editing SAGE.

The source CG-DATA tree is split into two lightweight directories of episode
symlinks.  SAGE then sees the train tree with ``val_ratio=0`` and the val tree
with ``val_ratio=1``.  Counts are checked against the authored split index at
both episode/seed and expanded NavDataset-sample levels.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile


def read_index(path):
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    if not rows:
        raise RuntimeError("empty split index: %s" % path)
    return rows


def episode_map(rows, source):
    source_real = os.path.realpath(source)
    episodes = {}
    for row in rows:
        split = str(row.get("split", ""))
        if split not in ("train", "val"):
            raise RuntimeError("invalid split %r in %s" % (split, row))
        seed_path = os.path.realpath(str(row.get("seed_path", "")))
        eps_path = os.path.dirname(seed_path)
        if os.path.commonpath((source_real, eps_path)) != source_real:
            raise RuntimeError("seed path escapes source tree: %s" % seed_path)
        old = episodes.setdefault(eps_path, split)
        if old != split:
            raise RuntimeError("one episode appears in both splits: %s" % eps_path)
    return episodes


def ensure_links(episodes, train_out, val_out):
    os.makedirs(train_out, exist_ok=True)
    os.makedirs(val_out, exist_ok=True)
    expected = {"train": set(), "val": set()}
    for src, split in sorted(episodes.items()):
        dst_root = train_out if split == "train" else val_out
        dst = os.path.join(dst_root, os.path.basename(src))
        expected[split].add(os.path.basename(src))
        if os.path.lexists(dst):
            if not os.path.islink(dst) or os.path.realpath(dst) != src:
                raise RuntimeError("refusing to replace unexpected target: %s" % dst)
            continue
        os.symlink(src, dst, target_is_directory=True)

    for split, root in (("train", train_out), ("val", val_out)):
        actual = set(os.listdir(root))
        extra = sorted(actual - expected[split])
        missing = sorted(expected[split] - actual)
        if extra or missing:
            raise RuntimeError("%s link mismatch: extra=%s missing=%s"
                               % (split, extra[:5], missing[:5]))


def load_counts(sage_root, train_out, val_out):
    evolution = os.path.join(os.path.realpath(sage_root), "Evolution")
    if evolution not in sys.path:
        sys.path.insert(0, evolution)
    from verl.utils.nav_dataset import NavDataset

    train = NavDataset(train_out, tokenizer=None, processor=None,
                       split="train", val_ratio=0.0)
    val = NavDataset(val_out, tokenizer=None, processor=None,
                     split="val", val_ratio=1.0)
    return len(train), len(val)


def run(source, index, sage_root, train_out, val_out):
    rows = read_index(index)
    episodes = episode_map(rows, source)
    ensure_links(episodes, train_out, val_out)
    nav_train, nav_val = load_counts(sage_root, train_out, val_out)
    by_split = {}
    for split in ("train", "val"):
        subset = [r for r in rows if r["split"] == split]
        by_split[split] = {
            "n_episodes": len({os.path.dirname(os.path.realpath(r["seed_path"]))
                               for r in subset}),
            "n_seeds": len(subset),
            "n_index_samples": sum(int(r.get("n_samples", 0)) for r in subset),
            "n_houses": len({str(r.get("house_id", "")) for r in subset}),
        }
    by_split["train"]["n_navdataset_samples"] = nav_train
    by_split["val"]["n_navdataset_samples"] = nav_val
    matches = (nav_train == by_split["train"]["n_index_samples"]
               and nav_val == by_split["val"]["n_index_samples"])
    return {
        "source": os.path.realpath(source),
        "train_dir": os.path.realpath(train_out),
        "val_dir": os.path.realpath(val_out),
        "link_strategy": "episode symlink; source images are not duplicated",
        "sage_settings": {
            "train": {"split": "train", "val_ratio": 0.0},
            "val": {"split": "val", "val_ratio": 1.0},
        },
        "train": by_split["train"],
        "val": by_split["val"],
        "matches_index": matches,
        "n_shared_houses": len(
            {r["house_id"] for r in rows if r["split"] == "train"}
            & {r["house_id"] for r in rows if r["split"] == "val"}),
    }


def selftest():
    tmp = tempfile.mkdtemp(prefix="c40_split_")
    source = os.path.join(tmp, "CG-DATA")
    train = os.path.join(tmp, "train")
    val = os.path.join(tmp, "val")
    os.makedirs(source)
    rows = []
    for name, split in (("eps_a", "train"), ("eps_b", "val")):
        eps = os.path.join(source, name)
        seed = os.path.join(eps, "seed_0")
        os.makedirs(seed)
        rows.append({"seed_path": seed, "split": split, "house_id": name,
                     "n_samples": 2})
    episodes = episode_map(rows, source)
    ensure_links(episodes, train, val)
    checks = [
        ("two authored episodes retained", len(episodes) == 2, len(episodes)),
        ("train gets only authored train", os.listdir(train) == ["eps_a"],
         os.listdir(train)),
        ("val gets only authored val", os.listdir(val) == ["eps_b"],
         os.listdir(val)),
        ("links point at original episodes",
         os.path.realpath(os.path.join(train, "eps_a"))
         == os.path.realpath(os.path.join(source, "eps_a")), "ok"),
    ]
    ok = True
    for label, good, got in checks:
        print("[%s] %-48s got=%s" % ("PASS" if good else "FAIL", label, got))
        ok &= bool(good)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", default="")
    ap.add_argument("--index", default="")
    ap.add_argument("--sage-root", default=os.environ.get("SAGE_ROOT", ""))
    ap.add_argument("--train-out", default="")
    ap.add_argument("--val-out", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    required = (args.source, args.index, args.sage_root, args.train_out,
                args.val_out, args.out)
    if not all(required):
        ap.error("--source/--index/--sage-root/--train-out/--val-out/--out are required")
    result = run(args.source, args.index, args.sage_root,
                 args.train_out, args.val_out)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0 if result["matches_index"] and result["n_shared_houses"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
