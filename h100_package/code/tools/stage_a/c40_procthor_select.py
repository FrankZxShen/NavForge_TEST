#!/usr/bin/env python3
"""Card 40 ProcTHOR-10K selection: inspect dicts, prefer repeated rooms, freeze in corpus."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os

from . import corpus
from .procthor_ingest import inspect, usable


def profile(index, house, min_rooms=3, min_categories=8, min_unique=3):
    pf = inspect(house)
    ok, why = usable(pf, min_rooms=min_rooms, min_categories=min_categories,
                     min_unique=min_unique)
    rooms = collections.Counter(pf["room_types"])
    return dict(pf, source_index=index, ok=ok, why=why,
                n_bedrooms=rooms.get("bedroom", 0),
                n_bathrooms=rooms.get("bathroom", 0),
                n_repeated_room_types=sum(n >= 2 for n in rooms.values()))


def selection_key(row):
    """Prefer both multi-bed/multi-bath, then either, then stronger repetition."""
    bed2 = row["n_bedrooms"] >= 2
    bath2 = row["n_bathrooms"] >= 2
    return (bed2 and bath2, bed2, bath2, row["n_repeated_room_types"],
            row["n_bedrooms"] + row["n_bathrooms"], row["n_rooms"],
            row["n_categories"], row["n_objects"], -row["source_index"])


def choose(rows, count):
    good = [row for row in rows if row["ok"]]
    return sorted(good, key=selection_key, reverse=True)[:count]


def frozen_payload(house):
    return (json.dumps(house, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":")) + "\n").encode("utf-8")


def freeze_selected(houses, selected, export_dir, corpus_root, tag):
    os.makedirs(export_dir, exist_ok=True)
    paths = []
    for row in selected:
        idx = row["source_index"]
        payload = frozen_payload(houses[idx])
        house_id = hashlib.sha256(payload).hexdigest()[:12]
        path = os.path.join(export_dir, "train_%05d.json" % idx)
        if os.path.exists(path):
            with open(path, "rb") as fh:
                if fh.read() != payload:
                    raise RuntimeError("refusing to overwrite changed house: %s" % path)
        else:
            with open(path, "wb") as fh:
                fh.write(payload)
        row["house_id"] = house_id
        row["export_path"] = path
        paths.append(path)

    added = corpus.add(corpus_root, paths, tag=tag,
                       meta={"dataset": "procthor-10k", "split": "train"})
    verify = corpus.verify(corpus_root)
    manifest_hashes = {r["hash"] for r in corpus.read_manifest(corpus_root)}
    missing = [row["house_id"] for row in selected
               if row["house_id"] not in manifest_hashes]
    if missing:
        raise RuntimeError("selected house hashes absent from corpus: %s" % missing[:5])
    return added, verify


def summary(rows, selected, added, verify, revision):
    good = [row for row in rows if row["ok"]]
    room_hist = collections.Counter()
    for row in good:
        room_hist.update(row["room_types"])
    reject = collections.Counter()
    for row in rows:
        for why in row["why"]:
            reject[why.split("（")[0]] += 1
    return {
        "dataset": "procthor-10k",
        "revision": revision,
        "selection_policy": (
            "usable first; prioritize >=2 bedrooms AND >=2 bathrooms, then either, "
            "then repeated room types; never substitute a different house as an intervention"),
        "n_scanned": len(rows),
        "n_usable": len(good),
        "usable_rate": round(len(good) / max(len(rows), 1), 4),
        "n_selected": len(selected),
        "n_selected_bedrooms_ge2": sum(r["n_bedrooms"] >= 2 for r in selected),
        "n_selected_bathrooms_ge2": sum(r["n_bathrooms"] >= 2 for r in selected),
        "n_selected_both_ge2": sum(r["n_bedrooms"] >= 2
                                    and r["n_bathrooms"] >= 2 for r in selected),
        "selected_room_count_hist": dict(collections.Counter(
            r["n_rooms"] for r in selected)),
        "usable_room_type_hist": dict(room_hist.most_common()),
        "reject_reasons": dict(reject.most_common(10)),
        "corpus_added": len(added["added"]),
        "corpus_duplicates": len(added["duplicates"]),
        "corpus_total": added["n_total"],
        "corpus_verify": verify,
    }


def selftest():
    def h(types, objects=20):
        return {"rooms": [{"roomType": t} for t in types],
                "objects": [{"id": "Cat%d|1|1" % i} for i in range(objects)],
                "walls": [{"id": "w"}], "doors": [{"id": "d"}]}
    houses = [
        h(["Bedroom", "Bathroom", "Kitchen"]),
        h(["Bedroom", "Bedroom", "Bathroom", "Kitchen"]),
        h(["Bedroom", "Bedroom", "Bathroom", "Bathroom", "Kitchen"]),
    ]
    rows = [profile(i, house) for i, house in enumerate(houses)]
    picked = choose(rows, 3)
    payload = frozen_payload(houses[0])
    checks = [
        ("all synthetic houses usable", sum(r["ok"] for r in rows) == 3,
         sum(r["ok"] for r in rows)),
        ("multi-bed and multi-bath ranks first", picked[0]["source_index"] == 2,
         picked[0]["source_index"]),
        ("multi-bed ranks ahead of singleton rooms", picked[1]["source_index"] == 1,
         picked[1]["source_index"]),
        ("content house_id is nonempty SHA-256 prefix",
         len(hashlib.sha256(payload).hexdigest()[:12]) == 12,
         hashlib.sha256(payload).hexdigest()[:12]),
    ]
    ok = True
    for label, good, got in checks:
        print("[%s] %-48s got=%s" % ("PASS" if good else "FAIL", label, got))
        ok &= bool(good)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--revision", default="439193522244720b86d8c81cde2e51e3a4d150cf")
    ap.add_argument("--scan", type=int, default=10000)
    ap.add_argument("--select", type=int, default=200)
    ap.add_argument("--export-dir", default="")
    ap.add_argument("--corpus", default="")
    ap.add_argument("--tag", default="pt_scenes")
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not (args.export_dir and args.corpus and args.out):
        ap.error("--export-dir/--corpus/--out are required")
    import prior
    dataset = prior.load_dataset("procthor-10k", revision=args.revision)
    houses = dataset["train"]
    n_scan = min(args.scan, len(houses))
    rows = [profile(i, houses[i]) for i in range(n_scan)]
    selected = choose(rows, args.select)
    if len(selected) < args.select:
        raise RuntimeError("only %d usable houses; requested %d"
                           % (len(selected), args.select))
    added, verify = freeze_selected(houses, selected, args.export_dir,
                                    args.corpus, args.tag)
    result = {"summary": summary(rows, selected, added, verify, args.revision),
              "selected": selected}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=1))
    return 0 if verify["ok"] and len(selected) >= 150 else 2


if __name__ == "__main__":
    raise SystemExit(main())
