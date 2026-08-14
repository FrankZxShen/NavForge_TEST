#!/usr/bin/env python3
"""Card 40 R1: apply C37 specs as control/treatment/placebo edits to the same corpus house."""

from __future__ import annotations

import argparse
import collections
import json
import math
import os

import numpy as np

from . import corpus
from .intervene_api import get_backend
from .knob_dsl_semantic import derive_placebo, spec_diff, validate_spec
from .procthor_ingest import inspect


def dsl_pair(spec_id):
    """Freeze a valid semantic DSL pair used to justify the placebo category swap."""
    treatment = validate_spec({
        "knob_id": "%s_proc_semantic" % spec_id,
        "target_object": "toilet",
        "correct_room": "bathroom",
        "distractor_room": "bedroom",
        "n_correct": 1,
        "n_distractor": 3,
        "filler_rooms": ["kitchen", "living room"],
        "geometry_arm": "record",
        "prediction_metric": "path_ratio",
        "expected_direction": "up",
        "notes": "compiled from card-37 mechanism %s" % spec_id,
    })
    placebo = derive_placebo(treatment, "chair", prior=None)
    return treatment, placebo


def corpus_houses(root, tag):
    """The only allowed house source: corpus.resolve/list, never a directory glob."""
    paths = corpus.resolve(root, tag)
    manifest = {r["file"]: r for r in corpus.read_manifest(root)
                if r.get("tag") == tag}
    out = []
    for path in paths:
        rec = manifest.get(os.path.basename(path))
        if not rec or not rec.get("hash"):
            raise RuntimeError("corpus path has no manifest hash: %s" % path)
        out.append((rec["hash"], path))
    return out


def snapshot(env, endpoints=None):
    reachable = np.asarray(env.reachable(), dtype=float)
    semantic = env.semantic_objects()
    categories = collections.Counter(str(v.get("category", ""))
                                     for v in semantic.values())
    if endpoints is None:
        if len(reachable) < 2:
            raise RuntimeError("reachable has fewer than two points")
        endpoints = (reachable[0].tolist(), reachable[len(reachable) // 2].tolist())
    geodesic_raw = env.geodesic(endpoints[0], endpoints[1])
    geodesic = float(geodesic_raw) if math.isfinite(geodesic_raw) else None
    return {"n_reachable": len(reachable), "n_semantic": len(semantic),
            "n_categories": len(categories), "category_hist": dict(categories),
            "geodesic_m": geodesic, "endpoints": endpoints}


def strength(rec):
    return {"n_spawn": len(rec.get("added", [])),
            "n_move": len(rec.get("moved", [])),
            "move_distance_m": round(sum(float(x.get("distance", 0.0))
                                          for x in rec.get("moved", [])), 4)}


def run_arm(house, house_id, arm, spec, dsl):
    env = get_backend("thor")
    try:
        if not env.load(house):
            raise RuntimeError("backend load returned false")
        before = snapshot(env)
        if arm == "control":
            rec = {"added": [], "moved": [], "ignored_keys": [],
                   "spawn_failures": [], "placebo": False,
                   "realized": {"n_added": 0, "n_moved": 0,
                                "n_spawn_failures": 0}}
        else:
            target = dsl["placebo" if arm == "placebo" else "treatment"]
            operational = dict(spec, _placebo=(arm == "placebo"),
                               _target_category=target["target_object"])
            rec = env.apply_spec(operational)
        after = snapshot(env, endpoints=before["endpoints"])
        return {"ok": True, "arm": arm, "house_id": house_id,
                "before": before, "after": after,
                "intervention": rec, "strength": strength(rec),
                "delta": {
                    "reachable": after["n_reachable"] - before["n_reachable"],
                    "semantic": after["n_semantic"] - before["n_semantic"],
                    "categories": after["n_categories"] - before["n_categories"],
                    "geodesic_m": (after["geodesic_m"] - before["geodesic_m"]
                                   if after["geodesic_m"] is not None
                                   and before["geodesic_m"] is not None else None),
                }}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "arm": arm, "house_id": house_id,
                "error": "%s: %s"
                % (type(exc).__name__, str(exc)[:500])}
    finally:
        env.close()


def group(house_id, path, spec, dsl):
    with open(path, encoding="utf-8") as fh:
        house = json.load(fh)
    pf = inspect(house)
    requested_rooms = [str(x).replace("livingroom", "living room")
                       for x in (spec.get("generation_params", {})
                                 .get("distinct_room_types") or [])]
    missing_rooms = sorted(set(requested_rooms) - set(pf["room_types"]))
    arms = [run_arm(house, house_id, arm, spec, dsl)
            for arm in ("control", "treatment", "placebo")]
    return {"house_id": house_id, "corpus_file": os.path.basename(path),
            "spec_id": spec.get("id"), "mechanism_id": spec.get("mechanism_id"),
            "room_types": pf["room_types"], "requested_room_types": requested_rooms,
            "missing_requested_room_types": missing_rooms, "arms": arms,
            "same_house_id_all_arms": {a["house_id"] for a in arms} == {house_id}}


def summarize(groups, specs):
    arm_rows = [arm for g in groups for arm in g["arms"]]
    treatment = [a for a in arm_rows if a["arm"] == "treatment" and a["ok"]]
    placebo = [a for a in arm_rows if a["arm"] == "placebo" and a["ok"]]
    paired = list(zip(treatment, placebo)) if len(treatment) == len(placebo) else []
    ignored = sorted({key for a in arm_rows if a.get("ok")
                      for key in a["intervention"].get("ignored_keys", [])})
    failures = [a for a in arm_rows if not a.get("ok")]
    spawn_failures = sum(len(a["intervention"].get("spawn_failures", []))
                         for a in arm_rows if a.get("ok"))
    comparable = sum(t["strength"] == p["strength"] for t, p in paired)
    return {
        "n_specs": len(specs), "n_groups": len(groups), "n_arms_per_group": 3,
        "n_arm_runs": len(arm_rows), "n_arm_success": len(arm_rows) - len(failures),
        "n_arm_failures": len(failures), "n_spawn_failures": spawn_failures,
        "all_same_house_id": all(g["same_house_id_all_arms"] for g in groups),
        "action_is_world_edit_not_house_selection": all(
            any(a.get("ok") and a["strength"]["n_spawn"] > 0
                for a in g["arms"] if a["arm"] == "treatment") for g in groups),
        "treatment_spawn_total": sum(a["strength"]["n_spawn"] for a in treatment),
        "placebo_spawn_total": sum(a["strength"]["n_spawn"] for a in placebo),
        "treatment_move_total": sum(a["strength"]["n_move"] for a in treatment),
        "placebo_move_total": sum(a["strength"]["n_move"] for a in placebo),
        "strength_comparable_groups": comparable,
        "strength_comparable_fraction": round(comparable / max(len(paired), 1), 4),
        "n_treatment_semantic_changes": sum(a["delta"]["semantic"] != 0
                                            for a in treatment),
        "n_treatment_reachable_changes": sum(a["delta"]["reachable"] != 0
                                             for a in treatment),
        "ignored_keys": ignored,
        "room_constraint_shortfalls": dict(collections.Counter(
            room for g in groups for room in g["missing_requested_room_types"])),
        "errors": failures[:20],
    }


def selftest():
    trt, plc = dsl_pair("S1")
    s0 = {"added": [{}, {}, {}], "moved": [{"distance": 2.5}]}
    checks = [
        ("derive_placebo used", plc["target_object"] == "chair",
         plc["target_object"]),
        ("placebo keeps room composition",
         trt["correct_room"] == plc["correct_room"]
         and trt["distractor_room"] == plc["distractor_room"], "same"),
        ("placebo diff is explicit",
         spec_diff(trt, plc) == {"knob_id", "target_object", "notes"},
         sorted(spec_diff(trt, plc))),
        ("strength counts spawn/move/distance",
         strength(s0) == {"n_spawn": 3, "n_move": 1,
                          "move_distance_m": 2.5}, strength(s0)),
    ]
    ok = True
    for label, good, got in checks:
        print("[%s] %-48s got=%s" % ("PASS" if good else "FAIL", label, got))
        ok &= bool(good)
    print("selftest %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", default="")
    ap.add_argument("--tag", default="pt_scenes")
    ap.add_argument("--specs", default="")
    ap.add_argument("--groups-per-spec", type=int, default=20)
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not (args.corpus and args.specs and args.out):
        ap.error("--corpus/--specs/--out are required")
    houses = corpus_houses(args.corpus, args.tag)
    with open(args.specs, encoding="utf-8") as fh:
        specs = json.load(fh)["specs"]
    needed = args.groups_per_spec * len(specs)
    if len(houses) < needed:
        raise RuntimeError("corpus tag %s has %d houses; need %d"
                           % (args.tag, len(houses), needed))
    groups = []
    dsl = {}
    for si, spec in enumerate(specs):
        trt, plc = dsl_pair(spec["id"])
        dsl[spec["id"]] = {"treatment": trt, "placebo": plc,
                           "diff_fields": sorted(spec_diff(trt, plc))}
        subset = houses[si * args.groups_per_spec:(si + 1) * args.groups_per_spec]
        for gi, (house_id, path) in enumerate(subset):
            row = group(house_id, path, spec, dsl[spec["id"]])
            groups.append(row)
            print("spec=%s group=%d/%d house=%s success=%d/3"
                  % (spec["id"], gi + 1, args.groups_per_spec, house_id,
                     sum(a.get("ok", False) for a in row["arms"])), flush=True)
    result = {"summary": summarize(groups, specs), "dsl_placebos": dsl,
              "source_specs": args.specs, "groups": groups}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1, allow_nan=False)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=1))
    s = result["summary"]
    return 0 if (s["all_same_house_id"]
                 and s["action_is_world_edit_not_house_selection"]
                 and s["n_arm_failures"] == 0
                 and s["strength_comparable_fraction"] == 1.0
                 and s["n_treatment_semantic_changes"] == s["n_groups"]
                 and s["n_treatment_reachable_changes"] == s["n_groups"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
