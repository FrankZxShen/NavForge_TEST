#!/usr/bin/env python3
"""Run the frozen semantic-v3 frontier policy on THOR reachability graphs.

The simulator boundary in this module is deliberately narrow: scene loading,
reachable points and semantic objects all come from :mod:`intervene_api`.
The frozen executor only receives local ``is_navigable``/``try_step`` queries;
the full graph is exposed to the post-hoc scorer for SPL and geometric frontier
regret.  No AI2-THOR controller or ``GetReachablePositions`` call appears here.

RoboTHOR scene stubs and ProcTHOR house dictionaries are resolved exclusively
through ``corpus/manifest.jsonl``.  The manifest content hash is the episode's
``house_id``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile

import numpy as np

from .category_names import canonical_category
from .corpus import read_manifest, verify
from .intervene_api import StubBackend, get_backend
from .reference_body import (FrontierBody, assert_executor_contract,
                             score_episode, summarize_regrets)
from .semantic_policy import Affinity, DEFAULT_TABLE, SemanticScorerV3
from .semantic_prior import group_of
from .semantic_task import make_semantic_sensor


OBJECTNAV_SUCCESS_M = 1.0


class InterveneGraphPathfinder(object):
    """Pathfinder facade built solely from ``InterveneBackend.reachable()``.

    The body is observation limited by ``ObservationGate`` and can call only
    ``is_navigable`` and ``try_step``.  ``geodesic`` is a full-map oracle used
    after rollout by :func:`score_episode` and :func:`decision_regrets`.
    """

    kind = "intervene-reachability-graph"

    def __init__(self, backend, cell=0.25, seed=0):
        self.backend = backend
        self.cell = float(cell)
        self.rng = np.random.RandomState(seed)
        points = np.asarray(backend.reachable(), dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points):
            raise ValueError("intervene_api reachable() returned no xyz points")
        self.points = points
        self._keys = [(int(round(float(p[0]) / self.cell)),
                       int(round(float(p[2]) / self.cell))) for p in points]
        self._by_key = {key: i for i, key in enumerate(self._keys)}
        self._csr = None
        self._dij_cache = {}

    def _nearest_index(self, point, max_distance=None):
        p = np.asarray(point, dtype=float)
        key = (int(round(float(p[0]) / self.cell)),
               int(round(float(p[2]) / self.cell)))
        idx = self._by_key.get(key)
        if idx is None:
            d2 = np.sum((self.points[:, [0, 2]] - p[[0, 2]]) ** 2, axis=1)
            idx = int(np.argmin(d2))
        if max_distance is not None:
            d = float(np.linalg.norm(self.points[idx, [0, 2]] - p[[0, 2]]))
            if d > float(max_distance):
                return None
        return idx

    def is_navigable(self, point):
        return self._nearest_index(point, max_distance=0.78 * self.cell) is not None

    def snap_point(self, point):
        return self.points[self._nearest_index(point)].copy()

    def try_step(self, start, end):
        """Take one collision-aware cardinal step towards ``end``.

        This emulates THOR's grid agent without leaking a route: only the four
        immediate neighbours of the current point are considered.
        """
        sidx = self._nearest_index(start, max_distance=0.80 * self.cell)
        if sidx is None:
            return np.asarray(start, dtype=np.float32)
        skey = self._keys[sidx]
        s = self.points[sidx]
        end = np.asarray(end, dtype=float)
        old = float(np.linalg.norm(s[[0, 2]] - end[[0, 2]]))
        candidates = [sidx]
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            j = self._by_key.get((skey[0] + dx, skey[1] + dz))
            if j is not None:
                candidates.append(j)
        best = min(candidates, key=lambda j: float(
            np.linalg.norm(self.points[j, [0, 2]] - end[[0, 2]])))
        new = float(np.linalg.norm(self.points[best, [0, 2]] - end[[0, 2]]))
        return self.points[best].copy() if new + 1e-9 < old else s.copy()

    def random_point(self):
        return self.points[int(self.rng.randint(len(self.points)))].copy()

    @property
    def navigable_area(self):
        return float(len(self.points)) * self.cell * self.cell

    def _build_graph(self):
        from scipy.sparse import coo_matrix

        rows, cols = [], []
        for i, (x, z) in enumerate(self._keys):
            for dx, dz in ((1, 0), (0, 1)):
                j = self._by_key.get((x + dx, z + dz))
                if j is not None:
                    rows.extend((i, j))
                    cols.extend((j, i))
        vals = np.full(len(rows), self.cell, dtype=float)
        self._csr = coo_matrix((vals, (rows, cols)),
                               shape=(len(self.points), len(self.points))).tocsr()

    def _distances(self, source_idx):
        if self._csr is None:
            self._build_graph()
        if source_idx not in self._dij_cache:
            from scipy.sparse.csgraph import dijkstra
            if len(self._dij_cache) > 256:
                self._dij_cache.clear()
            self._dij_cache[source_idx] = dijkstra(
                self._csr, directed=False, indices=int(source_idx))
        return self._dij_cache[source_idx]

    def geodesic(self, a, b, want_path=True):
        ia, ib = self._nearest_index(a), self._nearest_index(b)
        dist = float(self._distances(ia)[ib])
        # The frozen body never sees this method.  Current scorers discard the
        # polyline, so omitting it avoids an unnecessary predecessor traversal.
        return dist, []

    def goal_region_distance(self, start, targets, radius=OBJECTNAV_SUCCESS_M):
        """Oracle distance from ``start`` to any navigable success-region cell."""
        source = self._nearest_index(start)
        from_start = self._distances(source)
        best, best_target = float("inf"), -1
        for target_index, target in enumerate(np.asarray(targets, dtype=float)):
            target_node = self._nearest_index(target)
            within = self._distances(target_node) <= float(radius) + 1e-9
            if np.any(within):
                distance = float(np.min(from_start[within]))
                if distance < best:
                    best, best_target = distance, target_index
        return best, best_target


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def corpus_entries(root, tags):
    """Resolve eligible houses from the append-only corpus manifest."""
    check = verify(root)
    if not check.get("ok"):
        raise RuntimeError("corpus verify failed: %s" % check)
    wanted = set(tags or [])
    hdir = os.path.join(root, "houses")
    out = []
    for rec in read_manifest(root):
        if wanted and rec.get("tag") not in wanted:
            continue
        path = os.path.join(hdir, rec["file"])
        if _sha256(path)[:12] != rec.get("hash"):
            raise RuntimeError("corpus hash mismatch: %s" % path)
        with open(path, encoding="utf-8") as fh:
            house = json.load(fh)
        if isinstance(house, dict) and isinstance(house.get("scene"), str):
            scene_arg = house["scene"]
            scene_id = house["scene"]
        elif isinstance(house, dict) and house.get("rooms"):
            scene_arg = house
            scene_id = str(house.get("id") or house.get("metadata", {}).get("id")
                           or "corpus_%s" % rec["hash"])
        else:
            continue
        out.append({"house_id": rec["hash"], "scene_id": scene_id,
                    "scene_arg": scene_arg, "tag": rec.get("tag"),
                    "corpus_file": rec["file"]})
    return out


def _instances(backend, pf):
    rows = []
    for oid, rec in sorted(backend.semantic_objects().items()):
        category = canonical_category(rec.get("category") or "")
        center = rec.get("center")
        if not category or center is None or group_of(category) is None:
            continue
        raw = np.asarray(center, dtype=np.float32)
        snapped = pf.snap_point(raw)
        # Object centres can lie inside their collision bounds.  Reject only
        # pathological metadata, not the expected nearby navigation offset.
        offset = float(np.linalg.norm(raw[[0, 2]] - snapped[[0, 2]]))
        if offset > 1.50:
            continue
        rows.append({"id": str(oid), "category": category,
                     "center": snapped.tolist(), "raw_center": raw.tolist(),
                     "snap_offset_m": offset})
    return rows


def build_episodes(pf, instances, n, seed, min_geodesic=3.0):
    rng = np.random.RandomState(seed)
    by_category = {}
    for obj in instances:
        by_category.setdefault(obj["category"], []).append(
            np.asarray(obj["center"], dtype=np.float32))
    categories = sorted(by_category)
    if not categories:
        return []
    rows, attempts = [], 0
    while len(rows) < int(n) and attempts < max(100, 40 * int(n)):
        attempts += 1
        start = pf.random_point()
        category = categories[int(rng.randint(len(categories)))]
        targets = np.asarray(by_category[category], dtype=np.float32)
        best, idx = pf.goal_region_distance(start, targets)
        if not np.isfinite(best):
            continue
        # The objective is *any* instance of the category.  Reject the whole
        # start/category pair when its nearest instance is too close; otherwise
        # the detector could terminate on a closer instance than the oracle one.
        if best < float(min_geodesic):
            continue
        target_distance = pf.geodesic(start, targets[idx], want_path=False)[0]
        rows.append({"start": start.tolist(), "category": category,
                     "targets": targets.tolist(),
                     "nearest_target": targets[idx].tolist(),
                     "oracle_geodesic_m": float(best),
                     "oracle_target_geodesic_m": float(target_distance),
                     "n_instances_of_category": int(len(targets))})
    return rows


def make_graph_detector(pf, targets_xyz, detect_range=5.0,
                        success_dist=OBJECTNAV_SUCCESS_M):
    """Local target sensor with strict line of sight, including at close range."""
    targets = np.asarray(targets_xyz, dtype=float).reshape((-1, 3))

    def visible(a, b):
        distance = float(np.hypot(b[0] - a[0], b[2] - a[2]))
        count = max(3, int(math.ceil(distance / (0.45 * pf.cell))))
        # Both endpoints are navigable; every interior sample must be too.
        return all(pf.is_navigable(a + (b - a) * t)
                   for t in np.linspace(0.0, 1.0, count + 1))

    def detector(position):
        pos = np.asarray(position, dtype=float)
        order = np.argsort(np.hypot(targets[:, 0] - pos[0],
                                    targets[:, 2] - pos[2]))
        for index in order:
            distance = float(np.hypot(targets[index, 0] - pos[0],
                                      targets[index, 2] - pos[2]))
            if distance > detect_range:
                break
            if distance <= success_dist + 1e-9:
                # A Euclidean-near object can still be on the other side of a
                # wall in THOR.  Query only this local 1 m neighbourhood and
                # require membership in the same graph success region used by
                # the oracle denominator.
                local_cost = pf.geodesic(pos, targets[index], want_path=False)[0]
                if local_cost <= success_dist + 1e-9:
                    return {"found": True,
                            "seen_xz": (float(targets[index, 0]),
                                        float(targets[index, 2]))}
                continue
            if visible(pos, targets[index]):
                return {"found": False,
                        "seen_xz": (float(targets[index, 0]),
                                    float(targets[index, 2]))}
        return {"found": False, "seen_xz": None}

    return detector


def frontier_goal_regrets(result, pf, targets_xyz, max_candidates=64):
    """Card-40 geometric regret, computed only after execution.

    ``regret = cost(chosen frontier -> nearest target) - min(candidate costs)``.
    The policy never receives these values.  In particular, this intentionally
    does *not* add ``agent -> frontier`` to the candidate cost.
    """
    targets = np.asarray(targets_xyz, dtype=np.float32).reshape((-1, 3))
    out = []
    for decision in result.get("decisions", []):
        if decision.get("kind") != "frontier":
            continue
        candidates = list(decision.get("candidates") or [])[:max_candidates]
        if len(candidates) < 2:
            continue
        y = float(decision.get("agent_y", targets[0, 1]))
        rows, costs = [], []
        for candidate in candidates:
            frontier = pf.snap_point(np.asarray(
                [candidate["xz"][0], y, candidate["xz"][1]], dtype=np.float32))
            to_goals = [pf.geodesic(frontier, target, want_path=False)[0]
                        for target in targets]
            cost = float(np.min([x for x in to_goals if np.isfinite(x)])) \
                if any(np.isfinite(x) for x in to_goals) else float("inf")
            costs.append(cost)
            rows.append({
                "xz": candidate["xz"], "frontier_to_goal_m": cost,
                "partial_cost_m": candidate.get("partial_cost_m"),
                "selection_score": candidate.get("score"),
                "semantic_multiplier": candidate.get("semantic_multiplier", 1.0),
                "semantic_lift": candidate.get("semantic_lift", 1.0),
                "semantic_n_near": candidate.get("semantic_n_near", 0),
                "n_cells": candidate.get("n_cells"),
            })
        finite = [value for value in costs if np.isfinite(value)]
        if len(finite) < 2:
            continue
        chosen_xz = np.asarray(decision["chosen_xz"], dtype=float)
        chosen_index = int(np.argmin([
            float(np.linalg.norm(np.asarray(row["xz"], dtype=float) - chosen_xz))
            for row in rows]))
        chosen_cost = costs[chosen_index]
        if not np.isfinite(chosen_cost):
            continue
        best = float(np.min(finite))
        worst = float(np.max(finite))
        out.append({
            "step": decision.get("step"),
            "agent_xz": decision.get("agent_xz"),
            "n_candidates": len(decision.get("candidates") or []),
            "n_candidates_recorded": len(rows),
            "chosen_index": chosen_index,
            "chosen_frontier_to_goal_m": chosen_cost,
            "best_frontier_to_goal_m": best,
            "regret_m": float(chosen_cost - best),
            "regret_ratio": float(chosen_cost / best) if best > 1e-6 else None,
            "regret_fraction": (float((chosen_cost - best) / (worst - best))
                                if worst - best > 1e-6 else 0.0),
            "was_optimal": bool(abs(chosen_cost - best) < 1e-6),
            "spread_m": float(worst - best),
            "candidates": rows,
            "rule": decision.get("rule"),
            "outcome": decision.get("outcome"),
            "semantic_nontrivial_candidates": int(
                decision.get("semantic_nontrivial_candidates", 0)),
            "semantic_changed_vs_fbe": bool(
                decision.get("semantic_changed_vs_fbe", False)),
            "semantic_gating_applied": bool(
                decision.get("semantic_gating_applied", False)),
            "n_seen_semantic_objects": int(
                decision.get("n_seen_semantic_objects", 0)),
        })
    return out


def run_episode(pf, episode, instances, affinity, max_steps=400):
    target = episode["category"]
    scorer = SemanticScorerV3(affinity, target, aggregation="max")
    body = FrontierBody(pf, task="objectnav", selection="semantic_v3",
                        semantic_scorer=scorer, max_steps=max_steps)
    assert_executor_contract(body)
    detector = make_graph_detector(pf, episode["targets"])
    sensor = make_semantic_sensor(pf, instances, target)
    raw = body.rollout(np.asarray(episode["start"], dtype=np.float32),
                       np.asarray(episode["nearest_target"], dtype=np.float32),
                       detector=detector, semantic_sensor=sensor)
    regrets = frontier_goal_regrets(raw, pf, episode["targets"])
    row = score_episode(raw, episode["oracle_geodesic_m"])
    row.update(summarize_regrets(regrets))
    row["decision_regrets"] = regrets
    row["category"] = target
    row["n_instances_of_category"] = episode["n_instances_of_category"]
    row["oracle_target_geodesic_m"] = episode["oracle_target_geodesic_m"]
    row.pop("decisions", None)
    return row


def _mean(rows, key):
    values = [float(row[key]) for row in rows
              if row.get(key) is not None and math.isfinite(float(row[key]))]
    return float(np.mean(values)) if values else float("nan")


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    return value


def summarize(rows, meta):
    regrets = [float(d["regret_m"]) for row in rows
               for d in row.get("decision_regrets", [])
               if d.get("regret_m") is not None
               and math.isfinite(float(d["regret_m"]))]
    positive = [value for value in regrets if value > 1e-6]
    distinct = len(set(round(value, 6) for value in positive))
    metrics = {
        "SPL": _mean(rows, "spl"),
        "SoftSPL": _mean(rows, "soft_spl"),
        "path_ratio": _mean(rows, "path_ratio"),
        "backtrack_rate": _mean(rows, "backtrack_rate"),
        "wasted_steps": _mean(rows, "wasted_steps"),
        "SR": float(np.mean([bool(row.get("reached")) for row in rows])),
    }
    return {
        "schema": "navforge.c40_efficiency.v1",
        "n_episodes": len(rows),
        "n_houses": len(set(row["house_id"] for row in rows)),
        "selection": "semantic_v3",
        "semantic_aggregation": "max",
        "executor": {"name": FrontierBody.name, "version": FrontierBody.version,
                     "reference_body_sha256": meta["reference_body_sha256"]},
        "backend": meta["backend"],
        "execution_fidelity": (
            "Frozen FrontierBody over the cardinal reachability graph returned by "
            "intervene_api; local collision steps are graph-neighbour transitions. "
            "No direct simulator API or full-map oracle is available to the policy."),
        "metrics": metrics,
        **metrics,
        "regret_definition": (
            "posthoc full-map oracle: min_target geodesic(chosen_frontier, target) "
            "minus min_candidate min_target geodesic(candidate_frontier, target)"),
        "regret_oracle": "full intervene_api reachability graph, posthoc only",
        "regret_positive": len(positive),
        "regret_distinct_values": distinct,
        "regret_n": len(regrets),
        "regret_mean_m": float(np.mean(regrets)) if regrets else float("nan"),
        "regret_max_m": float(np.max(regrets)) if regrets else float("nan"),
        "corpus_verify": meta["corpus_verify"],
        "semantic_prior_sha256": meta["semantic_prior_sha256"],
        "episodes": rows,
    }


def selftest():
    backend = StubBackend(w=8.0, h=6.0, cell=0.25, seed=7)
    backend.load("selftest")
    pf = InterveneGraphPathfinder(backend, cell=0.25, seed=7)
    a, b = pf.random_point(), pf.random_point()
    checks = [
        ("reachable graph is non-empty", len(pf.points) > 100),
        ("snap returns a navigable point", pf.is_navigable(pf.snap_point(a))),
        ("full-map oracle is finite", np.isfinite(pf.geodesic(a, b)[0])),
        ("local step stays navigable", pf.is_navigable(pf.try_step(a, b))),
    ]
    # Exact Card-40 identity: no agent->frontier term is present.
    p0 = pf.snap_point([1.0, 0.0, 1.0])
    p1 = pf.snap_point([2.0, 0.0, 1.0])
    goal = pf.snap_point([6.0, 0.0, 1.0])
    fake = {"decisions": [{
        "kind": "frontier", "step": 0, "agent_y": 0.0,
        "agent_xz": [float(p0[0]), float(p0[2])],
        "chosen_xz": [float(p0[0]), float(p0[2])], "rule": "semantic_v3",
        "candidates": [
            {"xz": [float(p0[0]), float(p0[2])]},
            {"xz": [float(p1[0]), float(p1[2])]},
        ]}]}
    got = frontier_goal_regrets(fake, pf, [goal.tolist()])[0]
    expected = (pf.geodesic(p0, goal, want_path=False)[0]
                - pf.geodesic(p1, goal, want_path=False)[0])
    checks.append(("regret is frontier-to-goal minus best candidate",
                   abs(got["regret_m"] - expected) < 1e-9))
    with tempfile.TemporaryDirectory(prefix="c40_eff_") as tmp:
        os.makedirs(os.path.join(tmp, "houses"))
        house = os.path.join(tmp, "houses", "placeholder.json")
        with open(house, "w", encoding="utf-8") as fh:
            json.dump({"scene": "FloorPlan_Train1_1"}, fh)
        digest = _sha256(house)[:12]
        final = os.path.join(tmp, "houses", digest + ".json")
        os.rename(house, final)
        with open(os.path.join(tmp, "manifest.jsonl"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"hash": digest, "file": os.path.basename(final),
                                 "tag": "rt_scenes"}) + "\n")
        entries = corpus_entries(tmp, ["rt_scenes"])
        checks.append(("house_id comes from verified corpus hash",
                       len(entries) == 1 and entries[0]["house_id"] == digest))
    ok = True
    for label, good in checks:
        print("[%s] %s" % ("PASS" if good else "FAIL", label))
        ok &= bool(good)
    print("selftest %s (%d/%d)" % ("PASS" if ok else "FAIL",
                                    sum(bool(x[1]) for x in checks), len(checks)))
    return 0 if ok else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default=os.environ.get("CORPUS", ""))
    parser.add_argument("--tag", action="append", default=[])
    parser.add_argument("--backend", default="thor")
    parser.add_argument("--n-houses", type=int, default=6)
    parser.add_argument("--n-per-house", type=int, default=6)
    parser.add_argument("--min-geodesic", type=float, default=3.0)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=40)
    parser.add_argument("--out", default="")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if not args.corpus or not args.out:
        parser.error("--corpus and --out are required")

    entries = corpus_entries(args.corpus, args.tag)
    if not entries:
        raise SystemExit("no eligible houses in the verified corpus manifest")
    affinity = Affinity.load()
    rows, failures = [], []
    used_houses = 0
    for house_index, entry in enumerate(entries):
        if used_houses >= args.n_houses:
            break
        backend = get_backend(args.backend)
        try:
            if not backend.load(entry["scene_arg"]):
                raise RuntimeError("intervene_api load returned false")
            pf = InterveneGraphPathfinder(backend, seed=args.seed + house_index)
            instances = _instances(backend, pf)
            episodes = build_episodes(
                pf, instances, args.n_per_house, args.seed + house_index,
                min_geodesic=args.min_geodesic)
            if not episodes:
                raise RuntimeError("no eligible semantic ObjectNav episodes")
            used_houses += 1
            for episode_index, episode in enumerate(episodes):
                row = run_episode(pf, episode, instances, affinity,
                                  max_steps=args.max_steps)
                row.update({"episode_id": "%s:%03d" %
                            (entry["house_id"], episode_index),
                            "house_id": entry["house_id"],
                            "scene_id": entry["scene_id"],
                            "corpus_file": entry["corpus_file"],
                            "corpus_tag": entry["tag"]})
                rows.append(row)
                print("[%d] %s %s reached=%s path_ratio=%.3f regret_n=%d"
                      % (len(rows), entry["house_id"], episode["category"],
                         row["reached"], row["path_ratio"],
                         len(row["decision_regrets"])), flush=True)
        except Exception as exc:  # one bad house must not discard the line
            failures.append({"house_id": entry["house_id"],
                             "scene_id": entry["scene_id"],
                             "error": "%s: %s" % (type(exc).__name__, exc)})
            print("[SKIP] %s: %s" % (entry["house_id"], exc), flush=True)
        finally:
            backend.close()

    if not rows:
        raise SystemExit("no efficiency episodes completed")
    meta = {
        "backend": args.backend,
        "corpus_verify": verify(args.corpus),
        "reference_body_sha256": _sha256(
            os.path.join(os.path.dirname(__file__), "reference_body.py")),
        "semantic_prior_sha256": _sha256(DEFAULT_TABLE),
    }
    output = summarize(rows, meta)
    output["failures"] = failures
    output["run_config"] = {"tags": args.tag, "n_houses": args.n_houses,
                            "n_per_house": args.n_per_house,
                            "min_geodesic": args.min_geodesic,
                            "max_steps": args.max_steps, "seed": args.seed}
    output = _json_safe(output)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(output, fh, ensure_ascii=False, indent=1, allow_nan=False)
    print(json.dumps({k: output[k] for k in
                      ("n_episodes", "n_houses", "SPL", "SoftSPL",
                       "path_ratio", "backtrack_rate", "wasted_steps", "SR",
                       "regret_positive", "regret_distinct_values")}, indent=1))
    print("saved: %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
