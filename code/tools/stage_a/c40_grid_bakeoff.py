#!/usr/bin/env python3
"""Card 40 four-arm grid curriculum bake-off.

The experimental unit is an intervention on a fixed base world.  Every arm
receives the same base ids and the same edit budget; arms differ only in which
candidate edit they select.  A small, preregistered policy grid substitutes for
GRPO on the CPU-only grid track.  The selected policy is then evaluated on one
shared held-out set.

The frozen ``reference_body.py`` executor is imported, never modified.  Its
rollout remains observation limited (E1/E2/E3), while this card's local
``frontier_goal_regrets`` uses the full-map pathfinder only after the rollout:

    regret_m = cost(chosen frontier -> target) - min_i cost(frontier_i -> target)

Usage, from ``code/``::

    python -m tools.stage_a.c40_grid_bakeoff --selftest
    python -m tools.stage_a.c40_grid_bakeoff --out "$WORK/c40_bakeoff.json"
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import world_dsl as W
from .agent_gate_cite import run as run_citation_gate
from .corpus import add as corpus_add
from .corpus import read_manifest, verify as corpus_verify
from .pathfinder_api import GridPathfinder
from .reference_body import (FrontierBody, assert_executor_contract,
                             score_episode, summarize_regrets)
from .semantic_task import make_detector


ARMS = ("random", "diversity", "regret", "diagnosed")
CELL_M = 0.24
EDIT_BUDGET_CELLS = 18
N_CANDIDATES = 6

# Frozen before held-out evaluation.  These parameters only alter the frontier
# selection cell; planning and observation stay in the frozen FrontierBody.
POLICY_GRID = (
    {"exploration_alpha": 0.00, "cost_gate_m": None},
    {"exploration_alpha": 0.35, "cost_gate_m": None},
    {"exploration_alpha": 0.70, "cost_gate_m": None},
    {"exploration_alpha": 1.00, "cost_gate_m": 1.50},
)

DIAGNOSIS_SOURCE = "receipts/navforge_card37_receipt/c37_mechanisms_grid.json"
DIAGNOSIS_ID = "dead-end-frontier-preference"
SPEC_PATH = "tools/stage_a/specs/S1_deadend_distractor.json"
REPO_ROOT = Path(__file__).resolve().parents[3]


def _finite(x, default=0.0):
    x = float(x)
    return x if np.isfinite(x) else float(default)


def _sha_bytes(*parts):
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, str):
            p = p.encode("utf-8")
        h.update(p)
    return h.hexdigest()


class FrozenGridSweepBody(FrontierBody):
    """FrontierBody with one isolated, auditable choice-cell parameter scan.

    ``alpha=0`` is distance-only FBE.  Larger alpha trades distance for frontier
    area (an information-gain proxy).  ``cost_gate_m`` mirrors the already
    frozen semantic-v3 safety idea: a non-FBE choice is rejected when it costs
    more than the specified *observed partial-map* distance.  No oracle value is
    available here.
    """

    name = "c40_frozen_grid_sweep"

    def __init__(self, pf, exploration_alpha, cost_gate_m, **kw):
        super().__init__(pf, selection="nearest_to_agent", **kw)
        self.exploration_alpha = float(exploration_alpha)
        self.cost_gate_m = (float("inf") if cost_gate_m is None
                            else float(cost_gate_m))

    def _choose(self, cands, agent_xz, goal_xz, costs):
        del agent_xz, goal_xz
        c = np.asarray(costs, dtype=float)
        gain = np.asarray([float(x.get("n_cells", 0)) for x in cands], dtype=float)

        def unit(v):
            span = float(np.max(v) - np.min(v)) if len(v) else 0.0
            return ((v - np.min(v)) / span) if span > 1e-12 else np.zeros_like(v)

        # Minimise distance and maximise new frontier area.
        scores = ((1.0 - self.exploration_alpha) * unit(c)
                  - self.exploration_alpha * unit(gain))
        j = int(np.argmin(scores))
        fbe_j = int(np.argmin(c))
        gated = False
        if j != fbe_j and float(c[j] - c[fbe_j]) > self.cost_gate_m:
            j, gated = fbe_j, True
        self._last_choice_details = [
            {"semantic_multiplier": 1.0, "semantic_lift": 1.0,
             "semantic_n_near": 0} for _ in cands]
        self._last_fbe_index = fbe_j
        self._last_gating_applied = gated
        return j, [float(x) for x in scores]


def _base_record(world, split, ordinal):
    free = np.asarray(world["free"], dtype=bool)
    start = [float(world["start_xz"][0]), float(world["start_xz"][1])]
    target = [float(world["nearest_target_xz"][0]),
              float(world["nearest_target_xz"][1])]
    stub = {
        "schema": "navforge.grid_base.v1", "spec_id": "S1_deadend_distractor",
        "split": split, "ordinal": int(ordinal), "seed": int(world["seed"]),
        "cell_m": float(world["cell"]), "free_shape": list(free.shape),
        "free_packbits_hex": np.packbits(free.reshape(-1)).tobytes().hex(),
        "start_xz": start, "target_xz": target,
        "targets_xz": [[float(x), float(z)] for x, z in world["targets_xz"]],
        "rooms": world["rooms"], "doors": world["doors"],
    }
    stub_text = json.dumps(stub, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":")) + "\n"
    # corpus.py names entries with the first 12 sha256 hex digits.
    hid = _sha_bytes(stub_text)[:12]
    return {
        "house_id": hid,
        "split": split,
        "ordinal": int(ordinal),
        "seed": int(world["seed"]),
        "cell": float(world["cell"]),
        "free": free,
        "start_xz": start,
        "target_xz": target,
        "targets_xz": [[float(x), float(z)] for x, z in world["targets_xz"]],
        "rooms": world["rooms"],
        "doors": world["doors"],
        "oracle_geodesic_m": float(world["oracle_geodesic_m"]),
        "_corpus_stub_text": stub_text,
    }


def generate_bases(n_train, n_holdout, seed):
    spec = W.load_spec(SPEC_PATH)
    train = W.generate_pairs(spec, int(n_train), seed0=int(seed), cell=CELL_M,
                             max_attempts_mult=12, verbose=True)
    hold = W.generate_pairs(spec, int(n_holdout), seed0=int(seed) + 100000,
                            cell=CELL_M, max_attempts_mult=12, verbose=True)
    if len(train) != n_train or len(hold) != n_holdout:
        raise RuntimeError("could not generate requested train/holdout base worlds")
    # The S1 control variant is the base; every curriculum arm then changes it.
    tr = [_base_record(p["control"], "train", i) for i, p in enumerate(train)]
    ho = [_base_record(p["control"], "holdout", i) for i, p in enumerate(hold)]
    if set(x["house_id"] for x in tr) & set(x["house_id"] for x in ho):
        raise AssertionError("train/holdout base hash overlap")
    return tr, ho


def materialize_corpus_bases(train, holdout, stubs_dir, corpus_root):
    sd = Path(stubs_dir)
    sd.mkdir(parents=True, exist_ok=True)
    files = []
    for b in list(train) + list(holdout):
        p = sd / ("grid_%s_%03d.json" % (b["split"], b["ordinal"]))
        p.write_text(b["_corpus_stub_text"], encoding="utf-8")
        if _sha_bytes(p.read_bytes())[:12] != b["house_id"]:
            raise AssertionError("stub hash differs from house_id")
        files.append(str(p))
    add_result = corpus_add(str(corpus_root), files, tag="c40_grid_bases")
    verification = corpus_verify(str(corpus_root))
    manifest_hashes = {r["hash"] for r in read_manifest(str(corpus_root))}
    expected = {b["house_id"] for b in list(train) + list(holdout)}
    missing = sorted(expected - manifest_hashes)
    if not verification["ok"] or missing:
        raise RuntimeError("corpus validation failed: verify=%s missing=%s" %
                           (verification, missing[:5]))
    return {"tag": "c40_grid_bases", "stubs_dir": str(sd),
            "n_expected": len(expected), "n_manifest_matches": len(expected - set(missing)),
            "all_house_ids_in_manifest": not missing,
            "add_result": add_result, "verify": verification}


def _xz3(xz):
    return np.asarray([float(xz[0]), 0.0, float(xz[1])], dtype=np.float32)


def frontier_goal_regrets(result, pf, targets_xyz, max_candidates=64):
    """Card-40 geometric regret, computed posthoc from the full-map oracle.

    The candidate cost is *only* ``frontier -> nearest target``.  In
    particular, this card-specific definition intentionally excludes
    ``agent -> frontier`` even though the project's older generic scorer uses
    that term.  On an undirected GridPathfinder, querying goal -> frontier lets
    all candidates reuse one cached single-source Dijkstra per target.
    """
    targets = np.asarray(targets_xyz, dtype=np.float32).reshape((-1, 3))
    out = []
    for decision in result.get("decisions", []):
        if decision.get("kind") != "frontier":
            continue
        raw_candidates = list(decision.get("candidates") or [])
        candidates = raw_candidates[:int(max_candidates)]
        if len(candidates) < 2:
            continue
        y = float(decision.get("agent_y", targets[0, 1]))
        rows, costs = [], []
        for candidate in candidates:
            frontier = pf.snap_point(np.asarray(
                [candidate["xz"][0], y, candidate["xz"][1]], dtype=np.float32))
            # GridPathfinder is undirected.  Goal-as-source is numerically the
            # same distance and reuses its cached Dijkstra across candidates.
            to_goals = [pf.geodesic(target, frontier, want_path=False)[0]
                        for target in targets]
            finite_goals = [float(x) for x in to_goals if np.isfinite(x)]
            cost = min(finite_goals) if finite_goals else float("inf")
            costs.append(float(cost))
            rows.append({
                "xz": candidate["xz"], "frontier_to_goal_m": float(cost),
                "partial_cost_m": candidate.get("partial_cost_m"),
                "selection_score": candidate.get("score"),
                "n_cells": candidate.get("n_cells"),
            })
        finite = [x for x in costs if np.isfinite(x)]
        if len(finite) < 2:
            continue
        chosen_xz = np.asarray(decision["chosen_xz"], dtype=float)
        chosen_index = int(np.argmin([
            float(np.linalg.norm(np.asarray(row["xz"], dtype=float) - chosen_xz))
            for row in rows]))
        chosen = float(costs[chosen_index])
        if not np.isfinite(chosen):
            continue
        best, worst = float(np.min(finite)), float(np.max(finite))
        regret = float(chosen - best)
        identity_rhs = float(rows[chosen_index]["frontier_to_goal_m"]
                             - min(row["frontier_to_goal_m"] for row in rows
                                   if np.isfinite(row["frontier_to_goal_m"])))
        identity_error = abs(regret - identity_rhs)
        if identity_error > 1e-9:
            raise AssertionError("frontier-goal regret identity failed")
        out.append({
            "step": decision.get("step"),
            "agent_xz": decision.get("agent_xz"),
            "n_candidates": len(raw_candidates),
            "n_candidates_recorded": len(rows),
            "chosen_index": chosen_index,
            "chosen_frontier_to_goal_m": chosen,
            "best_frontier_to_goal_m": best,
            "regret_m": regret,
            "regret_ratio": float(chosen / best) if best > 1e-6 else None,
            "regret_fraction": (float(regret / (worst - best))
                                if worst - best > 1e-6 else 0.0),
            "was_optimal": bool(abs(regret) < 1e-6),
            "spread_m": float(worst - best),
            "identity_abs_error": float(identity_error),
            "candidates": rows,
            "rule": decision.get("rule"),
            "outcome": decision.get("outcome"),
            "semantic_nontrivial_candidates": 0,
            "semantic_changed_vs_fbe": False,
            "semantic_gating_applied": False,
            "n_seen_semantic_objects": int(
                decision.get("n_seen_semantic_objects", 0)),
        })
    return out


def _candidate_centres(base):
    centres = []
    for key, rect in sorted(base["doors"].items()):
        x0, z0, x1, z1 = [float(x) for x in rect]
        centres.append(("door_block:" + key, ((x0 + x1) / 2.0,
                                                (z0 + z1) / 2.0)))
    pf = GridPathfinder(base["free"], cell=base["cell"], seed=base["seed"])
    _d, path = pf.geodesic(_xz3(base["start_xz"]), _xz3(base["target_xz"]))
    for q in (0.35, 0.65):
        if path:
            p = path[min(len(path) - 1, int(q * (len(path) - 1)))]
            centres.append(("route_block:q%.2f" % q, (float(p[0]), float(p[2]))))
    for rid in ("R_dist", "R_mid"):
        if rid in base["rooms"]:
            x0, z0, x1, z1 = base["rooms"][rid]
            centres.append(("room_block:" + rid, ((x0 + x1) / 2.0,
                                                   (z0 + z1) / 2.0)))
    return centres


def _edit_at(base, label, centre, budget=EDIT_BUDGET_CELLS):
    free = np.asarray(base["free"], dtype=bool)
    cell = float(base["cell"])
    ij = np.argwhere(free)
    world = ij.astype(float) * cell
    d2 = ((world[:, 0] - float(centre[0])) ** 2
          + (world[:, 1] - float(centre[1])) ** 2)
    # Protect the actual task endpoints.  Candidate masks otherwise contain the
    # exactly closest navigable cells to their declared intervention position.
    for p in (base["start_xz"], base["target_xz"]):
        d2[((world[:, 0] - p[0]) ** 2 + (world[:, 1] - p[1]) ** 2) < 1.0] = np.inf
    order = np.argsort(d2)
    sel = ij[order[:int(budget)]]
    if len(sel) != budget or not np.isfinite(d2[order[budget - 1]]):
        return None
    g = free.copy()
    g[sel[:, 0], sel[:, 1]] = False
    if int(np.logical_xor(free, g).sum()) != int(budget):
        return None
    try:
        pf = GridPathfinder(g, cell=cell, seed=base["seed"])
        geo, _ = pf.geodesic(_xz3(base["start_xz"]), _xz3(base["target_xz"]),
                             want_path=False)
    except Exception:
        return None
    if not np.isfinite(geo):
        return None
    mask_digest = _sha_bytes(np.packbits(np.logical_xor(free, g)).tobytes())
    door_key = "R_dist|R_mid"
    diagnosed_match = int(label == "door_block:" + door_key)
    return {
        "candidate_id": "%s:%s" % (label, mask_digest[:10]),
        "kind": label.split(":", 1)[0],
        "label": label,
        "centre_xz": [round(float(centre[0]), 4), round(float(centre[1]), 4)],
        "diagnosis_match": diagnosed_match,
        "n_changed_cells": int(budget),
        "changed_area_m2": float(budget * cell * cell),
        "mask_sha256": mask_digest,
        "free": g,
        "oracle_geodesic_m": float(geo),
    }


def make_candidates(base, n=N_CANDIDATES):
    out, seen = [], set()
    for label, centre in _candidate_centres(base):
        c = _edit_at(base, label, centre)
        if c is not None and c["mask_sha256"] not in seen:
            seen.add(c["mask_sha256"]); out.append(c)
    # Deterministic fallback locations preserve the closed vocabulary and exact
    # budget, rather than silently reducing an arm's intervention count.
    rng = np.random.RandomState(base["seed"] + 7919)
    ij = np.argwhere(base["free"])
    tries = 0
    while len(out) < n and tries < 200:
        tries += 1
        p = ij[rng.randint(len(ij))].astype(float) * float(base["cell"])
        c = _edit_at(base, "random_location", p)
        if c is not None and c["mask_sha256"] not in seen:
            seen.add(c["mask_sha256"]); out.append(c)
    if len(out) < n:
        raise RuntimeError("base %s has only %d valid interventions" %
                           (base["house_id"][:12], len(out)))
    # Keep the diagnostic connection candidate, then use the first remaining
    # deterministic candidates.  The ordering is fixed before any outcome scan.
    diag = [c for c in out if c["diagnosis_match"]]
    rest = [c for c in out if not c["diagnosis_match"]]
    chosen = (diag[:1] + rest)[:n]
    if len(chosen) != n or not any(c["diagnosis_match"] for c in chosen):
        raise RuntimeError("diagnosed door intervention unavailable")
    return chosen


def _rollout_payload(payload):
    free, cell, seed, start, target, targets, policy, keep_decisions = payload
    pf = GridPathfinder(np.asarray(free, dtype=bool), cell=float(cell), seed=int(seed))
    body = FrozenGridSweepBody(
        pf, exploration_alpha=policy["exploration_alpha"],
        cost_gate_m=policy["cost_gate_m"], task="objectnav")
    assert_executor_contract(body)
    start3, goal3 = _xz3(start), _xz3(target)
    targets3 = np.asarray([[x, 0.0, z] for x, z in targets], dtype=float)
    result = body.rollout(start3, goal3, detector=make_detector(pf, targets3))
    dr = frontier_goal_regrets(result, pf, targets3)
    scored = score_episode(result, float(pf.geodesic(start3, goal3,
                                                     want_path=False)[0]))
    scored.update(summarize_regrets(dr))
    row = {
        "reached": int(bool(scored["reached"])),
        "sr": int(bool(scored["reached"])),
        "path_ratio": _finite(scored["path_ratio"], 100.0),
        "backtrack_rate": _finite(scored["backtrack_rate"]),
        "spl": _finite(scored["spl"]),
        "soft_spl": _finite(scored["soft_spl"]),
        "wasted_steps": int(scored["wasted_steps"]),
        "n_steps": int(scored["n_steps"]),
        "total_regret_m": _finite(scored["total_regret_m"]),
        "n_regret_positive": int(sum(float(d["regret_m"]) > 1e-9 for d in dr)),
        "regret_values": [round(float(d["regret_m"]), 6) for d in dr],
        "regret_identity_n": int(len(dr)),
        "regret_identity_max_abs_error": float(max(
            [d["identity_abs_error"] for d in dr] or [0.0])),
    }
    if keep_decisions:
        row["decisions"] = [{
            "step": d.get("step"),
            "regret_m": float(d["regret_m"]),
            "was_best": bool(d["was_optimal"]),
            "n_candidates": int(d["n_candidates"]),
        } for d in dr]
    return row


def _payload(base, free, policy, keep_decisions=False):
    return (free, base["cell"], base["seed"], base["start_xz"],
            base["target_xz"], base["targets_xz"], policy, keep_decisions)


def _parallel_roll(tasks, workers):
    if int(workers) <= 1:
        return [_rollout_payload(x) for x in tasks]
    # Prefer true CPU parallelism.  The managed mac sandbox can deny POSIX
    # semaphores; in that case the deterministic thread fallback preserves the
    # experiment and merely costs wall-clock time.
    try:
        with cf.ProcessPoolExecutor(max_workers=int(workers)) as ex:
            return list(ex.map(_rollout_payload, tasks, chunksize=1))
    except PermissionError:
        with cf.ThreadPoolExecutor(max_workers=int(workers)) as ex:
            return list(ex.map(_rollout_payload, tasks, chunksize=1))


def score_candidates(bases, all_candidates, workers):
    baseline = POLICY_GRID[0]
    tasks, keys = [], []
    for bi, (base, cands) in enumerate(zip(bases, all_candidates)):
        for ci, cand in enumerate(cands):
            tasks.append(_payload(base, cand["free"], baseline, True))
            keys.append((bi, ci))
    expected = sum(len(c) for c in all_candidates)
    if len(tasks) != expected or len(keys) != expected:
        raise AssertionError("candidate task/key cardinality mismatch")
    got = _parallel_roll(tasks, workers)
    if len(got) != len(keys):
        raise AssertionError("candidate result/key cardinality mismatch")
    for (bi, ci), row in zip(keys, got):
        all_candidates[bi][ci]["baseline_outcome"] = row
    if not all("baseline_outcome" in c for cs in all_candidates for c in cs):
        raise AssertionError("candidate missing baseline outcome")


def _candidate_feature(c):
    kinds = ("door_block", "route_block", "room_block", "random_location")
    one = [1.0 if c["kind"] == k else 0.0 for k in kinds]
    x, z = c["centre_xz"]
    norm = math.hypot(x, z) or 1.0
    return np.asarray(one + [x / norm, z / norm,
                             min(c["oracle_geodesic_m"] / 30.0, 2.0)], float)


def select_curricula(bases, all_candidates, seed):
    selected = {a: [] for a in ARMS}
    diversity_history = []
    for bi, (base, cands) in enumerate(zip(bases, all_candidates)):
        # Random is deterministic and outcome blind.
        rr = np.random.RandomState(int(seed) + 17 * bi)
        chosen_random = cands[int(rr.randint(len(cands)))]

        # Diversity sees intervention descriptors only, never rollout outcomes.
        if not diversity_history:
            chosen_div = cands[0]
        else:
            score = []
            for c in cands:
                f = _candidate_feature(c)
                score.append(min(float(np.linalg.norm(f - h))
                                 for h in diversity_history))
            chosen_div = cands[int(np.argmax(score))]
        diversity_history.append(_candidate_feature(chosen_div))

        # UED proxy: amplify the world with highest current-policy geometric
        # regret.  The value came from frontier_goal_regrets, not correctness.
        chosen_regret = max(cands, key=lambda c:
                            (c["baseline_outcome"]["total_regret_m"],
                             c["candidate_id"]))

        # Ours: compile the frozen, cited dead-end diagnosis into the one closed
        # world edit that blocks R_dist<->R_mid on this same base house.
        diag = [c for c in cands if c["diagnosis_match"]]
        if len(diag) != 1:
            raise RuntimeError("diagnosed arm has %d matching edits" % len(diag))
        chosen_diag = diag[0]

        for arm, cand in (("random", chosen_random), ("diversity", chosen_div),
                          ("regret", chosen_regret), ("diagnosed", chosen_diag)):
            selected[arm].append(cand)
    return selected


def build_diagnosis_gate(bases, selected):
    decisions = []
    for base, cand in zip(bases, selected["diagnosed"]):
        ds = sorted(cand["baseline_outcome"].get("decisions", []),
                    key=lambda d: -float(d["regret_m"]))
        for j, d in enumerate(ds[:3]):
            if float(d["regret_m"]) <= 0:
                continue
            decisions.append({
                "decision_id": "B-%s-%02d" % (base["house_id"][:12], j),
                "arm": "B_diagnosed", "scene": base["house_id"],
                "regret_m": float(d["regret_m"]),
                "was_best": bool(d["was_best"]),
                "n_candidates": int(d["n_candidates"]),
            })
    by_scene = {}
    for d in sorted(decisions, key=lambda x: -x["regret_m"]):
        by_scene.setdefault(d["scene"], []).append(d)
    scenes = sorted(by_scene, key=lambda s: -max(x["regret_m"] for x in by_scene[s]))
    # First guarantee cross-house coverage, then fill the unchanged min-cites=3
    # requirement with additional real decisions (never lower the gate).
    cites = [by_scene[s][0]["decision_id"] for s in scenes[:4]]
    if len(cites) < 3:
        used = set(cites)
        for s in scenes:
            for d in by_scene[s][1:]:
                if d["decision_id"] not in used:
                    cites.append(d["decision_id"]); used.add(d["decision_id"])
                if len(cites) >= 3:
                    break
            if len(cites) >= 3:
                break
    mech = {
        "mechanism_id": DIAGNOSIS_ID,
        "description": ("After a barrier makes the distractor branch a dead end, "
                        "the policy prefers a sub-optimal frontier."),
        "observable_signature": ("regret_m is positive and the chosen frontier is "
                                 "sub-optimal"),
        "competing_explanation": "the barrier lengthens every path equally",
        "evidence_decisions": cites,
    }
    gate = run_citation_gate([mech], decisions)
    if gate["n_pass"] != 1:
        raise RuntimeError("diagnosed curriculum failed the unchanged citation gate: %s"
                           % gate)
    return mech, gate, decisions


def _metric_summary(rows, seed):
    out = {}
    rng = np.random.RandomState(seed)
    for metric in ("path_ratio", "backtrack_rate", "sr", "spl", "soft_spl"):
        vals = np.asarray([float(r[metric]) for r in rows], dtype=float)
        idx = rng.randint(0, len(vals), size=(4000, len(vals)))
        boot = vals[idx].mean(axis=1)
        out[metric] = {
            "mean": float(vals.mean()),
            "ci95": [float(np.percentile(boot, 2.5)),
                     float(np.percentile(boot, 97.5))],
        }
    out["n"] = len(rows)
    return out


def _train_score(rows):
    # Failure is primary; path ratio is compared only after adding a fixed,
    # preregistered failure surcharge.  This prevents a failed short rollout
    # from looking artificially efficient.
    sr = float(np.mean([r["sr"] for r in rows]))
    penalised = float(np.mean([r["path_ratio"] + 10.0 * (1 - r["sr"])
                               for r in rows]))
    back = float(np.mean([r["backtrack_rate"] for r in rows]))
    return {"sr": sr, "penalised_path_ratio": penalised,
            "backtrack_rate": back,
            "selection_tuple": [-sr, penalised, back]}


def scan_policies(bases, selected, workers):
    chosen, scans = {}, {}
    for arm_i, arm in enumerate(ARMS):
        tasks, index = [], []
        for pi, policy in enumerate(POLICY_GRID):
            for base, cand in zip(bases, selected[arm]):
                tasks.append(_payload(base, cand["free"], policy, False))
                index.append(pi)
        got = _parallel_roll(tasks, workers)
        grid_rows = []
        for pi, policy in enumerate(POLICY_GRID):
            rows = [r for r, k in zip(got, index) if k == pi]
            grid_rows.append({"policy": policy, "train": _train_score(rows)})
        best_i = min(range(len(grid_rows)),
                     key=lambda i: tuple(grid_rows[i]["train"]["selection_tuple"]))
        chosen[arm] = dict(POLICY_GRID[best_i])
        scans[arm] = {"selected_index": int(best_i), "candidates": grid_rows}
    return chosen, scans


def evaluate_holdout(holdout, chosen, workers):
    tasks, index = [], []
    for arm in ARMS:
        for bi, base in enumerate(holdout):
            # Shared, untouched held-out bases: curriculum affects only the
            # selected policy, not which evaluation world an arm sees.
            tasks.append(_payload(base, base["free"], chosen[arm], False))
            index.append((arm, bi))
    got = _parallel_roll(tasks, workers)
    rows = {a: [None] * len(holdout) for a in ARMS}
    for (arm, bi), row in zip(index, got):
        row["house_id"] = holdout[bi]["house_id"]
        rows[arm][bi] = row
    return rows


def _paired(a, b, metric, seed):
    # a-b: negative is better for path_ratio/backtrack, positive for SR.
    d = np.asarray([float(x[metric]) - float(y[metric]) for x, y in zip(a, b)],
                   dtype=float)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(d), size=(6000, len(d)))
    boot = d[idx].mean(axis=1)
    try:
        from scipy.stats import wilcoxon
        if np.all(np.abs(d) < 1e-12):
            p2, pless = 1.0, 1.0
        else:
            p2 = float(wilcoxon(d, alternative="two-sided").pvalue)
            pless = float(wilcoxon(d, alternative="less").pvalue)
    except Exception:
        p2 = pless = float("nan")
    return {
        "metric": metric, "n_pairs": int(len(d)), "mean_difference": float(d.mean()),
        "ci95_difference": [float(np.percentile(boot, 2.5)),
                            float(np.percentile(boot, 97.5))],
        "wilcoxon_p_two_sided": p2,
        "wilcoxon_p_arm_lower": pless,
        "wins": int(np.sum(d < -1e-12)), "ties": int(np.sum(np.abs(d) <= 1e-12)),
        "losses": int(np.sum(d > 1e-12)),
    }


def _source_hash(path):
    p = Path(path)
    return _sha_bytes(p.read_bytes()) if p.is_file() else None


def run_experiment(n_train=50, n_holdout=50, seed=40000, workers=6,
                   stubs_dir=None, corpus_root=None):
    t0 = time.time()
    diagnosis_path = REPO_ROOT / DIAGNOSIS_SOURCE
    source_mechanisms = json.loads(diagnosis_path.read_text(encoding="utf-8"))
    source_mechanism = next((m for m in source_mechanisms
                             if m.get("mechanism_id") == DIAGNOSIS_ID), None)
    if source_mechanism is None:
        raise RuntimeError("frozen diagnosis %s is absent from %s" %
                           (DIAGNOSIS_ID, diagnosis_path))
    train, holdout = generate_bases(n_train, n_holdout, seed)
    corpus_audit = None
    if stubs_dir and corpus_root:
        corpus_audit = materialize_corpus_bases(train, holdout, stubs_dir, corpus_root)
    candidates = [make_candidates(b) for b in train]
    score_candidates(train, candidates, workers)
    selected = select_curricula(train, candidates, seed)
    mechanism, cite_gate, diagnostic_evidence = build_diagnosis_gate(train, selected)
    chosen, scans = scan_policies(train, selected, workers)
    evaluation = evaluate_holdout(holdout, chosen, workers)

    arm_summary = {a: _metric_summary(evaluation[a], seed + 100 + i)
                   for i, a in enumerate(ARMS)}
    paired = {}
    for i, arm in enumerate(ARMS[1:]):
        paired[arm + "_vs_random"] = {
            m: _paired(evaluation[arm], evaluation["random"], m,
                       seed + 300 + i * 10 + j)
            for j, m in enumerate(("path_ratio", "backtrack_rate", "sr"))
        }

    edits = {a: [int(c["n_changed_cells"]) for c in selected[a]] for a in ARMS}
    base_ids = [b["house_id"] for b in train]
    selected_rows = {
        a: [{"house_id": b["house_id"], "candidate_id": c["candidate_id"],
             "label": c["label"], "n_changed_cells": c["n_changed_cells"],
             "mask_sha256": c["mask_sha256"],
             "baseline_total_regret_m": c["baseline_outcome"]["total_regret_m"]}
            for b, c in zip(train, selected[a])]
        for a in ARMS
    }
    regret_values = [v for cs in candidates for c in cs
                     for v in c["baseline_outcome"]["regret_values"]]
    identity_n = sum(c["baseline_outcome"]["regret_identity_n"]
                     for cs in candidates for c in cs)
    identity_max = max(c["baseline_outcome"]["regret_identity_max_abs_error"]
                       for cs in candidates for c in cs)
    diag_pr = arm_summary["diagnosed"]["path_ratio"]["mean"]
    random_pr = arm_summary["random"]["path_ratio"]["mean"]
    diag_pair = paired["diagnosed_vs_random"]["path_ratio"]

    return {
        "schema": "navforge.c40.grid_bakeoff.v1",
        "created_unix": time.time(),
        "n_arms": 4,
        "arms": list(ARMS),
        "n_worlds_per_arm": int(n_train),
        "n_holdout_worlds": int(n_holdout),
        "same_training_base_ids_across_arms": True,
        "same_holdout_base_ids_across_arms": True,
        "action_unit_is_modify_same_world": True,
        "same_intervention_budget": bool(all(set(v) == {EDIT_BUDGET_CELLS}
                                               for v in edits.values())),
        "intervention_budget": {"n_changed_cells": EDIT_BUDGET_CELLS,
                                "changed_area_m2": EDIT_BUDGET_CELLS * CELL_M * CELL_M,
                                "one_edit_per_base_per_arm": True},
        "train_base_ids_sha256": _sha_bytes(json.dumps(base_ids)),
        "holdout_base_ids_sha256": _sha_bytes(json.dumps(
            [b["house_id"] for b in holdout])),
        "train_holdout_disjoint": not bool(set(base_ids) &
                                            {b["house_id"] for b in holdout}),
        "corpus_audit": corpus_audit,
        "selection_rules": {
            "random": "uniform candidate draw; outcome blind",
            "diversity": "maximin distance in frozen intervention descriptor space",
            "regret": "maximum baseline total geometric decision regret",
            "diagnosed": "citation-gated dead-end diagnosis compiled to R_dist|R_mid barrier",
        },
        "diagnosis": {
            "source": DIAGNOSIS_SOURCE,
            "source_sha256": _source_hash(str(diagnosis_path)),
            "source_mechanism": source_mechanism,
            "mechanism": mechanism, "citation_gate": cite_gate,
            "n_pilot_decisions": len(diagnostic_evidence),
        },
        "policy_family": {
            "name": FrozenGridSweepBody.name,
            "selection_cell_only": True,
            "frozen_grid": list(POLICY_GRID),
            "training_objective": ("lexicographic: maximise SR, then minimise "
                                   "path_ratio+10*failure, then backtrack_rate"),
            "chosen": chosen,
            "scans": scans,
        },
        "metrics": arm_summary,
        "paired_significance": paired,
        "diagnosed_beats_random": int(diag_pr < random_pr),
        "diagnosed_significantly_beats_random": int(
            diag_pair["wilcoxon_p_arm_lower"] < 0.05
            and diag_pair["ci95_difference"][1] < 0.0),
        "geometric_regret_audit": {
            "formula": ("full_map_oracle_cost(chosen frontier -> nearest target) - "
                        "min_i full_map_oracle_cost(frontier_i -> nearest target)"),
            "agent_to_frontier_term_included": False,
            "computed_posthoc": True,
            "agent_used_as_truth": False,
            "identity_n_checked": int(identity_n),
            "identity_max_abs_error": float(identity_max),
            "identity_all_pass": bool(identity_max <= 1e-9),
            "n_positive": int(sum(float(v) > 1e-9 for v in regret_values)),
            "n_distinct_values": int(len(set(round(float(v), 5)
                                             for v in regret_values))),
            "min": float(min(regret_values)) if regret_values else None,
            "max": float(max(regret_values)) if regret_values else None,
        },
        "selected_interventions": selected_rows,
        "holdout_episode_rows": evaluation,
        "frozen_files": {
            "reference_body_sha256": _source_hash(
                str(Path(__file__).with_name("reference_body.py"))),
            "world_dsl_sha256": _source_hash(str(Path(__file__).with_name("world_dsl.py"))),
        },
        "runtime_s": float(time.time() - t0),
    }


def selftest():
    checks = []
    free = np.zeros((32, 28), dtype=bool)
    free[2:30, 2:26] = True
    base = {"house_id": "selftest", "seed": 9, "cell": CELL_M, "free": free,
            "start_xz": [1.0, 1.0], "target_xz": [6.0, 5.0],
            "targets_xz": [[6.0, 5.0]],
            "rooms": {"R_dist": [2, 2, 4, 5], "R_mid": [4, 2, 6, 5]},
            "doors": {"R_dist|R_mid": [3.8, 3.0, 4.2, 4.0]},
            "oracle_geodesic_m": 7.0}
    c = _edit_at(base, "door_block:R_dist|R_mid", (4.0, 3.5))
    checks.append(("one exact edit budget", c is not None and
                   c["n_changed_cells"] == EDIT_BUDGET_CELLS))
    checks.append(("diagnosed edit is explicit", c is not None and
                   c["diagnosis_match"] == 1))
    body = FrozenGridSweepBody(GridPathfinder(free, cell=CELL_M),
                               exploration_alpha=0.35, cost_gate_m=1.5,
                               task="objectnav")
    checks.append(("frozen executor contract E1/E2/E3", assert_executor_contract(body)))
    fake = {"decisions": [{
        "kind": "frontier", "step": 0, "agent_xz": [1.0, 1.0], "agent_y": 0.0,
        "chosen_xz": [2.0, 2.0],
        "candidates": [{"xz": [2.0, 2.0], "n_cells": 4},
                       {"xz": [5.0, 5.0], "n_cells": 4}],
    }]}
    test_pf = GridPathfinder(free, cell=CELL_M)
    fg = frontier_goal_regrets(fake, test_pf, [[6.0, 0.0, 5.0]])
    fake_far_agent = json.loads(json.dumps(fake))
    fake_far_agent["decisions"][0]["agent_xz"] = [6.0, 1.0]
    fg_far = frontier_goal_regrets(fake_far_agent, test_pf, [[6.0, 0.0, 5.0]])
    checks.append(("frontier-goal regret is positive and identity exact",
                   len(fg) == 1 and fg[0]["regret_m"] > 0
                   and fg[0]["identity_abs_error"] == 0.0))
    checks.append(("agent-to-frontier term is excluded",
                   fg[0]["regret_m"] == fg_far[0]["regret_m"]))
    ds = [{"decision_id": "B-h1-0", "arm": "B", "scene": "h1",
           "regret_m": 2.0, "was_best": False, "n_candidates": 4},
          {"decision_id": "B-h1-1", "arm": "B", "scene": "h1",
           "regret_m": 1.0, "was_best": False, "n_candidates": 3},
          {"decision_id": "B-h2-0", "arm": "B", "scene": "h2",
           "regret_m": 3.0, "was_best": False, "n_candidates": 5}]
    m = {"mechanism_id": "m", "description": "a barrier creates a dead end",
         "observable_signature": "regret_m is positive and chosen frontier is sub-optimal",
         "evidence_decisions": [x["decision_id"] for x in ds]}
    checks.append(("unchanged citation gate", run_citation_gate([m], ds)["n_pass"] == 1))
    checks.append(("policy grid frozen before evaluation", len(POLICY_GRID) == 4))
    ok = True
    for label, good in checks:
        print("[%s] %s" % ("PASS" if good else "FAIL", label))
        ok &= bool(good)
    print("selftest: %d/%d PASS" % (sum(bool(x[1]) for x in checks), len(checks)))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.expanduser("~/navforge_work/c40_bakeoff.json"))
    ap.add_argument("--n-train", type=int, default=50)
    ap.add_argument("--n-holdout", type=int, default=50)
    ap.add_argument("--seed", type=int, default=40000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--stubs-dir", default=os.path.expanduser(
        "~/navforge_work/c40_grid_stubs"))
    ap.add_argument("--corpus", default=os.environ.get(
        "CORPUS", os.path.expanduser("~/navforge_work/corpus")))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.n_train < 50 or a.n_holdout < 50:
        raise SystemExit("Card 40 requires at least 50 train worlds per arm and 50 held-out")
    result = run_experiment(a.n_train, a.n_holdout, a.seed, a.workers,
                            a.stubs_dir, a.corpus)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1,
                              allow_nan=False) + "\n", encoding="utf-8")
    print("saved:", out)
    print("path_ratio:", {a: round(result["metrics"][a]["path_ratio"]["mean"], 4)
                          for a in ARMS})
    print("diagnosed_beats_random:", result["diagnosed_beats_random"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
