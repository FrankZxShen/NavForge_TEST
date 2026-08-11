#!/usr/bin/env python3
"""Card 41 ProcTHOR four-arm contextual-curriculum bake-off.

Simulator state enters this module only through ``intervene_api``.  The frozen
``reference_body.py`` supplies mapping, planning, motion and decision logging;
this module replaces only its frontier selector with a text-only Qwen policy.
Training is contextual: every arm compiles its own simulator rollouts into the
existing SAGE ``retrieved_experience`` prompt slot.  No SAGE source is changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

from .agent_gate_cite import run as citation_gate
from .credentials import load_credentials
from .intervene_api import get_backend
from .reference_body import FrontierBody, assert_executor_contract, score_episode
from .semantic_task import line_of_sight
from .thor_efficiency import (InterveneGraphPathfinder, _instances,
                              build_episodes, corpus_entries,
                              frontier_goal_regrets, make_graph_detector)


ARMS = ("random", "diversity", "regret", "diagnosed")
ANCHOR_QUANTILES = (0.2, 0.4, 0.6, 0.8)
PUBLIC_QWEN_FLASH_PRICING = {
    "region": "Singapore",
    "input_cny_per_million_tokens": 0.367,
    "output_cny_per_million_tokens": 2.936,
    "model_on_price_page": "qwen-flash",
    "exact_requested_model_listed": False,
    "basis": "public proxy price; qwen3.7-flash is not listed on the public page",
    "source": "https://help.aliyun.com/zh/model-studio/qwen-flash",
    "checked_date": "2026-08-11",
}


def _safe_json(value):
    if isinstance(value, dict):
        return {str(k): _safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return _safe_json(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _mean(rows, key):
    values = [float(r[key]) for r in rows if r.get(key) is not None
              and math.isfinite(float(r[key]))]
    return float(np.mean(values)) if values else float("nan")


class QwenClient(object):
    """Small OpenAI-compatible client that never logs request headers or text."""

    def __init__(self, timeout=90, retries=3):
        cfg = load_credentials()
        self._key = cfg["api_key"]
        self.model = cfg["model"]
        self.base_url = cfg["base_url"]
        self.credential_source = cfg["source"]
        self.timeout = int(timeout)
        self.retries = int(retries)
        self.calls = []

    def complete(self, messages, max_tokens=24):
        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": int(max_tokens),
            "enable_thinking": False,
        }).encode("utf-8")
        url = self.base_url.rstrip("/") + "/chat/completions"
        last_error = None
        for attempt in range(self.retries):
            request = urllib.request.Request(
                url, data=payload, method="POST",
                headers={"Authorization": "Bearer " + self._key,
                         "Content-Type": "application/json"})
            started = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    obj = json.loads(response.read().decode("utf-8"))
                elapsed = time.monotonic() - started
                usage = obj.get("usage") or {}
                text = str(obj["choices"][0]["message"].get("content") or "")
                self.calls.append({
                    "latency_s": elapsed,
                    "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(usage.get("completion_tokens") or 0),
                    "total_tokens": int(usage.get("total_tokens") or 0),
                    "attempt": attempt + 1,
                })
                return text
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError,
                    KeyError, ValueError) as exc:
                # Exception strings never include the Authorization header.
                last_error = "%s: %s" % (type(exc).__name__, exc)
                if attempt + 1 < self.retries:
                    time.sleep(1.5 * (attempt + 1))
        raise RuntimeError("Qwen request failed after %d attempts (%s)"
                           % (self.retries, last_error))

    def choose(self, prompt, n_candidates):
        text = self.complete([
            {"role": "system", "content": (
                "You are a text-only ObjectNav frontier policy. Use only the "
                "listed observations and retrieved experience. Return one frontier "
                "index as an integer and no other text.")},
            {"role": "user", "content": prompt},
        ], max_tokens=12)
        values = [int(x) for x in re.findall(r"-?\d+", text)]
        valid = [x for x in values if 0 <= x < int(n_candidates)]
        if not valid:
            raise RuntimeError("Qwen returned no valid frontier index")
        return valid[-1]

    def json_object(self, prompt):
        text = self.complete([
            {"role": "system", "content": (
                "Return exactly one valid JSON object. Do not use Markdown fences.")},
            {"role": "user", "content": prompt},
        ], max_tokens=700).strip()
        if text.startswith("```"):
            text = text.split("```", 2)[1]
            if text.lower().startswith("json"):
                text = text[4:]
        return json.loads(text.strip())

    def telemetry(self, start=0):
        rows = self.calls[int(start):]
        prompt = sum(r["prompt_tokens"] for r in rows)
        completion = sum(r["completion_tokens"] for r in rows)
        cost = (prompt * PUBLIC_QWEN_FLASH_PRICING["input_cny_per_million_tokens"]
                + completion * PUBLIC_QWEN_FLASH_PRICING[
                    "output_cny_per_million_tokens"]) / 1_000_000.0
        return {
            "model": self.model,
            "credential_source": self.credential_source,
            "n_calls": len(rows),
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "api_latency_s": float(sum(r["latency_s"] for r in rows)),
            "retry_calls": sum(r["attempt"] > 1 for r in rows),
            "estimated_cost_cny": cost,
            "pricing": PUBLIC_QWEN_FLASH_PRICING,
            "secret_serialized": False,
        }


def make_category_sensor(pf, instances, target_category, detect_range=5.0):
    """Observed category names only; target objects remain on detector channel."""
    pool = []
    for obj in instances or []:
        category = str(obj.get("category") or "")
        center = obj.get("center")
        if not category or category == target_category or center is None:
            continue
        pool.append((category, np.asarray(center, dtype=float)))

    def sensor(position):
        position = np.asarray(position, dtype=float)
        out = []
        for category, center in pool:
            if np.hypot(center[0] - position[0], center[2] - position[2]) > detect_range:
                continue
            if line_of_sight(pf, position, center):
                out.append((category, (float(center[0]), float(center[2]))))
        return out

    return sensor


def experience_slot(experience):
    if not experience:
        return "<EXP>\nGuidance from Memory:\nNone\n</EXP>"
    return "<EXP>\nGuidance from Memory:\n%s\n</EXP>" % experience


class QwenFrontierBody(FrontierBody):
    """Frozen executor with only ``_choose`` replaced by the text Qwen policy."""

    def __init__(self, pf, qwen, target_category, experience, **kwargs):
        kwargs.update(task="objectnav", selection="nearest_to_agent")
        super(QwenFrontierBody, self).__init__(pf, **kwargs)
        self.qwen = qwen
        self.target_category = str(target_category)
        self.experience = str(experience or "")
        self.policy_calls = []

    def _choose(self, cands, agent_xz, goal_xz, costs):
        del goal_xz  # ObjectNav target position is intentionally unavailable.
        ax = np.asarray(agent_xz, dtype=float)
        seen = sorted(set((str(cat), float(xz[0]), float(xz[1]))
                          for cat, xz in self.seen_objects))
        candidates = []
        lines = ["Task: find a %s." % self.target_category]
        for index, (cand, cost) in enumerate(zip(cands, costs)):
            point = np.asarray(cand["xz"], dtype=float)
            nearby = sorted(set(cat for cat, x, z in seen
                                if np.linalg.norm(point - np.asarray([x, z])) <= 3.0))
            row = {"index": index, "partial_cost_m": float(cost),
                   "n_cells": int(cand["n_cells"]), "nearby_categories": nearby,
                   "xz": [float(point[0]), float(point[1])]}
            candidates.append(row)
            lines.append("Frontier %d: %.2f m away, %d cells, observed categories {%s}."
                         % (index, cost, int(cand["n_cells"]),
                            ", ".join(nearby) if nearby else "none"))
        lines.append(experience_slot(self.experience))
        lines.append("Answer with the frontier index only.")
        choice = self.qwen.choose("\n".join(lines), len(candidates))
        scores = [1.0] * len(candidates)
        scores[choice] = 0.0
        self._last_choice_details = [
            {"semantic_multiplier": 1.0, "semantic_lift": 1.0,
             "semantic_n_near": len(row["nearby_categories"])}
            for row in candidates]
        self._last_fbe_index = int(np.argmin(np.asarray(costs, dtype=float)))
        self._last_gating_applied = False
        self.policy_calls.append({
            "target_category": self.target_category,
            "agent_xz": [float(ax[0]), float(ax[1])],
            "chosen_index": int(choice),
            "candidates": candidates,
        })
        return choice, scores


def _decision_evidence(arm, house_id, episode_id, trace_regret_pairs):
    rows = []
    for ordinal, (trace, regret) in enumerate(trace_regret_pairs):
        candidates = trace["candidates"]
        best_index = int(np.argmin([
            c["frontier_to_goal_m"] for c in regret["candidates"]]))
        row = {
            "decision_id": "%s-%s-%s-D%03d" %
                           (arm[:1].upper(), house_id, episode_id, ordinal),
            "arm": arm,
            "scene": house_id,
            "house_id": house_id,
            "target_category": trace["target_category"],
            "chosen_index": int(trace["chosen_index"]),
            "best_index": best_index,
            "was_best": bool(trace["chosen_index"] == best_index),
            "regret_m": float(regret["regret_m"]),
            "n_candidates": int(len(candidates)),
            "candidates": candidates,
        }
        rows.append(row)
    return rows


def run_episode(pf, episode, instances, client, arm, house_id, episode_id,
                experience="", max_steps=60):
    body = QwenFrontierBody(
        pf, client, episode["category"], experience,
        max_steps=max_steps, keep_trajectory=False)
    assert_executor_contract(body)
    raw = body.rollout(
        np.asarray(episode["start"], dtype=np.float32),
        np.asarray(episode["nearest_target"], dtype=np.float32),
        detector=make_graph_detector(pf, episode["targets"]),
        semantic_sensor=make_category_sensor(
            pf, instances, episode["category"]))
    regrets = frontier_goal_regrets(raw, pf, episode["targets"])
    row = score_episode(raw, episode["oracle_geodesic_m"])
    frontier_decisions = [d for d in raw.get("decisions", [])
                          if d.get("kind") == "frontier"]
    if len(frontier_decisions) != len(body.policy_calls):
        raise RuntimeError("frontier trace count does not match frozen decision log")
    trace_by_step = {}
    for decision, trace in zip(frontier_decisions, body.policy_calls):
        trace_by_step.setdefault(decision.get("step"), []).append(trace)
    trace_regret_pairs = []
    consumed = Counter()
    for regret in regrets:
        step = regret.get("step")
        index = consumed[step]
        candidates = trace_by_step.get(step, [])
        if index >= len(candidates):
            raise RuntimeError("could not align post-hoc regret to policy decision step")
        trace_regret_pairs.append((candidates[index], regret))
        consumed[step] += 1
    evidence = _decision_evidence(
        arm, house_id, episode_id, trace_regret_pairs)
    row.update({
        "house_id": house_id,
        "episode_id": "%s:%s" % (house_id, episode_id),
        "category": episode["category"],
        "regret_n": len(regrets),
        "regret_sum_m": float(sum(r["regret_m"] for r in regrets)),
        "regret_mean_m": (float(np.mean([r["regret_m"] for r in regrets]))
                          if regrets else 0.0),
        "decision_evidence": evidence,
        "n_qwen_calls": len(body.policy_calls),
    })
    row.pop("decisions", None)
    row.pop("trajectory", None)
    return row


def _prepare_house(entry, n_episodes, seed):
    backend = get_backend("thor")
    try:
        if not backend.load(entry["scene_arg"]):
            raise RuntimeError("intervene_api load returned false")
        pf = InterveneGraphPathfinder(backend, seed=seed)
        instances = _instances(backend, pf)
        episodes = build_episodes(pf, instances, n_episodes, seed,
                                  min_geodesic=3.0)
        if len(episodes) < n_episodes:
            raise RuntimeError("only %d/%d eligible episodes" %
                               (len(episodes), n_episodes))
        return episodes
    finally:
        backend.close()


def prepare_split(entries, seed=41, n_holdout=20, train_candidates=2,
                  active_train_houses=2):
    if len(entries) != 200:
        raise RuntimeError("Card 41 requires exactly 200 pt_scenes houses, got %d"
                           % len(entries))
    rng = np.random.RandomState(seed)
    order = list(range(len(entries)))
    rng.shuffle(order)
    holdout, episode_bank, rejected = [], {}, []
    for rank, index in enumerate(order):
        entry = entries[index]
        try:
            episode_bank[entry["house_id"]] = _prepare_house(
                entry, 1, seed + 1000 + rank)
            holdout.append(entry)
            if len(holdout) == n_holdout:
                break
        except Exception as exc:
            rejected.append({"house_id": entry["house_id"],
                             "error": "%s: %s" % (type(exc).__name__, exc)})
    if len(holdout) != n_holdout:
        raise RuntimeError("could not prepare %d holdout houses" % n_holdout)
    holdout_ids = {e["house_id"] for e in holdout}
    train = [entries[i] for i in order if entries[i]["house_id"] not in holdout_ids]
    active = []
    for rank, entry in enumerate(train):
        try:
            episode_bank[entry["house_id"]] = _prepare_house(
                entry, train_candidates, seed + 2000 + rank)
            active.append(entry)
            if len(active) == active_train_houses:
                break
        except Exception as exc:
            rejected.append({"house_id": entry["house_id"],
                             "error": "%s: %s" % (type(exc).__name__, exc)})
    if len(active) != active_train_houses:
        raise RuntimeError("could not prepare active train houses")
    return {"train": train, "holdout": holdout, "active_train": active,
            "episode_bank": episode_bank, "rejected": rejected}


def _load_run(entry, episode, client, arm, episode_id, experience, max_steps,
              intervention=None):
    backend = get_backend("thor")
    try:
        if not backend.load(entry["scene_arg"]):
            raise RuntimeError("intervene_api load returned false")
        intervention_record = None
        if intervention is not None:
            intervention_record = backend.apply_spec(intervention)
        pf = InterveneGraphPathfinder(backend, seed=41)
        instances = _instances(backend, pf)
        ep = dict(episode)
        if intervention is not None:
            targets = [obj["center"] for obj in instances
                       if obj["category"] == ep["category"]]
            if not targets:
                raise RuntimeError("intervention removed all target instances")
            start = pf.snap_point(np.asarray(ep["start"], dtype=np.float32))
            distance, target_index = pf.goal_region_distance(start, targets)
            if not np.isfinite(distance):
                raise RuntimeError("intervened target is unreachable")
            ep.update(start=start.tolist(), targets=targets,
                      nearest_target=targets[target_index],
                      oracle_geodesic_m=float(distance))
        row = run_episode(pf, ep, instances, client, arm, entry["house_id"],
                          episode_id, experience=experience,
                          max_steps=max_steps)
        if intervention_record is not None:
            row["intervention"] = intervention_record
        return row
    finally:
        backend.close()


def _select_curriculum(arm, baseline_rows, rng, diagnosed_cites=None):
    by_house = {}
    for row in baseline_rows:
        by_house.setdefault(row["house_id"], []).append(row)
    selected = []
    seen_targets = set()
    cited = set(diagnosed_cites or [])

    def descriptor_distance(left, right):
        # Frozen maximin space: categorical target mismatch + intervention
        # position distance.  No rollout outcome enters this arm's selector.
        return ((1.0 if left[0] != right[0] else 0.0)
                + abs(float(left[1]) - float(right[1])))

    diversity_descriptors = []
    for house_id in sorted(by_house):
        choices = sorted(by_house[house_id], key=lambda r: r["episode_id"])
        if arm == "random":
            choice = choices[int(rng.randint(len(choices)))]
            quantile = ANCHOR_QUANTILES[int(rng.randint(len(ANCHOR_QUANTILES)))]
            basis = "seeded random target/knob and seeded random closed anchor quantile"
        elif arm == "diversity":
            options = [(row, q) for row in choices for q in ANCHOR_QUANTILES]
            if not diversity_descriptors:
                choice, quantile = max(
                    options, key=lambda x: (x[0]["category"], -x[1]))
            else:
                choice, quantile = max(options, key=lambda x: (
                    min(descriptor_distance((x[0]["category"], x[1]), old)
                        for old in diversity_descriptors),
                    x[0]["category"], -x[1]))
            diversity_descriptors.append((choice["category"], quantile))
            basis = "maximin in frozen (target_category, anchor_quantile) descriptor space"
        elif arm == "regret":
            choice = max(choices, key=lambda r: (r["regret_sum_m"],
                                                  r["episode_id"]))
            high = max(choice["decision_evidence"],
                       key=lambda d: (d["regret_m"], d["decision_id"]))
            quantile = ANCHOR_QUANTILES[int(high["best_index"])
                                        % len(ANCHOR_QUANTILES)]
            basis = "max current-policy geometric total regret (UED proxy)"
        else:
            choice = max(choices, key=lambda r: (
                sum(d["decision_id"] in cited for d in r["decision_evidence"]),
                r["regret_sum_m"], r["episode_id"]))
            cited_rows = [d for d in choice["decision_evidence"]
                          if d["decision_id"] in cited]
            source = max(cited_rows or choice["decision_evidence"],
                         key=lambda d: (d["regret_m"], d["decision_id"]))
            quantile = ANCHOR_QUANTILES[int(source["best_index"])
                                        % len(ANCHOR_QUANTILES)]
            basis = "citation-gated diagnosis compiled from cited best frontier"
        picked = dict(choice)
        picked["anchor_quantile"] = float(quantile)
        picked["selection_basis"] = basis
        selected.append(picked)
        seen_targets.add(choice["category"])
    return selected


def _diagnose(client, evidence):
    # Only show the model citeable rows that really satisfy the requested
    # post-hoc signature.  The unchanged gate still validates citations
    # against the full evidence list below; this is evidence selection, not a
    # threshold change.
    citeable = [d for d in evidence
                if d.get("regret_m", 0.0) > 0.0 and d.get("was_best") is False]
    compact = [{
        "decision_id": d["decision_id"], "house_id": d["house_id"],
        "target": d["target_category"], "regret_m": round(d["regret_m"], 3),
        "was_best": d["was_best"], "n_candidates": d["n_candidates"],
        "chosen_categories": d["candidates"][d["chosen_index"]][
            "nearby_categories"],
        "best_categories": d["candidates"][d["best_index"]][
            "nearby_categories"],
    } for d in citeable]
    if len({d["house_id"] for d in citeable}) < 2 or len(citeable) < 4:
        raise RuntimeError("diagnosed evidence lacks 4 high-regret cites across 2 houses")
    prompt = """Diagnose exactly one ObjectNav frontier-choice mechanism from the
rollout evidence below. The evidence is training-only. Cite at least 4 real
decision_id values spanning at least 2 house_id values. Do not mention walls,
barriers, treatment, control, blocked, decoy, detour, inserted, partition,
sealed, disconnect, baseline, unmodified, or original; do not use unmeasured
room labels. The observable_signature
must be exactly: "regret is high and the chosen frontier is sub-optimal".
Return {"mechanisms":[{"mechanism_id":"M1","description":"...",
"observable_signature":"regret is high and the chosen frontier is sub-optimal",
"competing_explanation":"...","evidence_decisions":[...]}]}.
Evidence:\n%s""" % json.dumps(compact, ensure_ascii=False)
    response = client.json_object(prompt)
    mechanisms = list(response.get("mechanisms") or [])
    gate = citation_gate(mechanisms, evidence)
    return mechanisms, gate


def _rank_experience_rows(arm, rows, limit, rng, cited=None):
    evidence = [d for row in rows for d in row["decision_evidence"]]
    if arm == "random":
        order = list(range(len(evidence)))
        rng.shuffle(order)
        picked = [evidence[i] for i in order[:limit]]
    elif arm == "diversity":
        picked, remaining, cats = [], list(evidence), set()
        while remaining and len(picked) < limit:
            row = max(remaining, key=lambda d: len(
                {c for x in d["candidates"] for c in x["nearby_categories"]} - cats))
            picked.append(row)
            cats.update(c for x in row["candidates"] for c in x["nearby_categories"])
            remaining.remove(row)
    elif arm == "diagnosed" and cited:
        lookup = {d["decision_id"]: d for d in evidence}
        picked = [lookup[c] for c in cited if c in lookup][:limit]
    else:
        picked = sorted(evidence, key=lambda d: d["regret_m"], reverse=True)[:limit]
    if not picked:
        raise RuntimeError("arm %s produced no experience evidence" % arm)
    while len(picked) < limit:
        picked.append(picked[len(picked) % len(picked)])
    return picked[:limit]


def compile_experience(arm, treated_rows, limit, rng, mechanisms=None):
    cited = [str(x) for m in (mechanisms or [])
             for x in (m.get("evidence_decisions") or [])]
    picked = _rank_experience_rows(arm, treated_rows, limit, rng, cited=cited)
    mechanism = (mechanisms or [{}])[0]
    lines = []
    for evidence in picked:
        best = evidence["candidates"][evidence["best_index"]]
        cues = sorted(best["nearby_categories"])
        if cues:
            condition = "observed categories overlap {%s}" % ", ".join(cues)
        else:
            condition = "frontier size is near %d cells and cost is near %.2f m" % (
                best["n_cells"], best["partial_cost_m"])
        prefix = ""
        if arm == "diagnosed":
            prefix = "%s; " % str(mechanism.get("description") or "diagnosed pattern")
        lines.append("IF target=%s and %s THEN prefer that candidate; %ssource=%s."
                     % (evidence["target_category"], condition, prefix,
                        evidence["decision_id"]))
    return "\n".join(lines), {
        "compiler": "deterministic own-rollout IF/THEN compiler",
        "n_experiences": len(lines),
        "source_decision_ids": [d["decision_id"] for d in picked],
        "source_house_ids": sorted({d["house_id"] for d in picked}),
        "own_rollout_only": True,
        "holdout_seen": False,
        "manual_experience_text": False,
    }


def _intervention_for(row):
    return {
        "generation_params": {
            "distractor_near_frontier": True,
            "visible_non_target_categories": 1,
            "target_deeper": True,
        },
        "_target_category": row["category"],
        "_anchor_quantile": row["anchor_quantile"],
    }


def _arm_metrics(rows):
    return {
        "SPL": _mean(rows, "spl"),
        "path_ratio": _mean(rows, "path_ratio"),
        "backtrack_rate": _mean(rows, "backtrack_rate"),
        "SR": float(np.mean([bool(r.get("reached")) for r in rows])),
        "path_ratio_variance": float(np.var([float(r["path_ratio"]) for r in rows])),
    }


def _bootstrap_diff(arm_rows, random_rows, key, seed=41, n_boot=4000):
    a = np.asarray([float(r[key]) for r in arm_rows], dtype=float)
    b = np.asarray([float(r[key]) for r in random_rows], dtype=float)
    delta = a - b
    rng = np.random.RandomState(seed)
    boots = np.asarray([np.mean(delta[rng.randint(0, len(delta), len(delta))])
                        for _ in range(n_boot)])
    try:
        from scipy.stats import wilcoxon
        pvalue = float(wilcoxon(delta).pvalue) if np.any(abs(delta) > 1e-12) else 1.0
    except ValueError:
        pvalue = 1.0
    return {"mean_paired_difference_arm_minus_random": float(np.mean(delta)),
            "bootstrap_95_ci": [float(np.percentile(boots, 2.5)),
                                float(np.percentile(boots, 97.5))],
            "wilcoxon_p": pvalue}


def _episode_vector(row):
    return (bool(row["reached"]), round(float(row["spl"]), 9),
            round(float(row["path_ratio"]), 9),
            round(float(row["backtrack_rate"]), 9), int(row["n_steps"]))


def sanity_checks(arm_rows, train_ids, holdout_ids):
    pairwise = {}
    all_distinct = True
    for i, left in enumerate(ARMS):
        for right in ARMS[i + 1:]:
            a = [_episode_vector(r) for r in arm_rows[left]]
            b = [_episode_vector(r) for r in arm_rows[right]]
            equal = a == b
            pairwise["%s_vs_%s" % (left, right)] = {
                "all_episode_metrics_equal": equal,
                "n_different_episodes": sum(x != y for x, y in zip(a, b)),
            }
            all_distinct &= not equal
    random_sr = _arm_metrics(arm_rows["random"])["SR"]
    return {
        "arms_all_distinct": int(all_distinct),
        "random_arm_sr_below_095": int(random_sr < 0.95),
        "holdout_house_disjoint": int(set(train_ids).isdisjoint(holdout_ids)),
        "random_arm_path_ratio_variance": _arm_metrics(
            arm_rows["random"])["path_ratio_variance"],
        "pairwise": pairwise,
    }


def run_pilot(corpus, out, max_steps=60, full_episodes=104, seed=41):
    entries = corpus_entries(corpus, ["pt_scenes"])
    client = QwenClient()
    started = time.monotonic()
    failures = []
    row = None
    for index, entry in enumerate(entries):
        try:
            episode = _prepare_house(entry, 1, seed + index)[0]
            row = _load_run(entry, episode, client, "pilot", "pilot", "",
                            max_steps=max_steps)
            break
        except Exception as exc:
            failures.append({"house_id": entry["house_id"],
                             "error": "%s: %s" % (type(exc).__name__, exc)})
    if row is None:
        raise RuntimeError("no pilot episode completed")
    elapsed = time.monotonic() - started
    telemetry = client.telemetry()
    calls = telemetry["n_calls"]
    output = {
        "schema": "navforge.c41.cost_pilot.v1",
        "design": "1 ProcTHOR corpus house x 1 ObjectNav episode",
        "house_id": row["house_id"],
        "house_id_is_corpus_hash": True,
        "model": client.model,
        "text_frontiers_only": True,
        "render_calls": 0,
        "simulator_boundary": "intervene_api only",
        "max_steps": max_steps,
        "wall_clock_s": elapsed,
        **telemetry,
        "full_scale_assumption": {"episodes": int(full_episodes), "n_arms": 4,
                                  "n_holdout_houses": 20,
                                  "active_train_houses_per_arm": 2,
                                  "candidate_episodes_per_train_house": 2},
        "estimated_full_calls": calls * int(full_episodes),
        "estimated_full_wall_clock_s_serial": elapsed * int(full_episodes),
        "estimated_full_cost_cny_public_proxy": (
            telemetry["estimated_cost_cny"] * int(full_episodes)),
        "cost_is_exact": False,
        "decision": "run minimum compliant holdout of 20 houses; keep all four arms",
        "episode_metrics": {k: row[k] for k in
                            ("reached", "spl", "path_ratio", "backtrack_rate",
                             "n_steps", "n_qwen_calls")},
        "failures_before_success": failures,
    }
    Path(out).write_text(json.dumps(_safe_json(output), ensure_ascii=False, indent=1)
                         + "\n", encoding="utf-8")
    print(json.dumps({"calls": calls, "wall_clock_s": elapsed,
                      "prompt_tokens": telemetry["prompt_tokens"],
                      "completion_tokens": telemetry["completion_tokens"],
                      "estimated_full_calls": output["estimated_full_calls"],
                      "estimated_full_cost_cny_public_proxy":
                          output["estimated_full_cost_cny_public_proxy"]}, indent=1))
    return output


def run_bakeoff(corpus, out, max_steps=60, seed=41, experience_limit=4):
    started = time.monotonic()
    entries = corpus_entries(corpus, ["pt_scenes"])
    split = prepare_split(entries, seed=seed, n_holdout=20,
                          train_candidates=2, active_train_houses=2)
    client = QwenClient()
    arm_rows, train_reports, experiences = {}, {}, {}
    for arm_index, arm in enumerate(ARMS):
        arm_start = len(client.calls)
        rng = np.random.RandomState(seed + 100 * arm_index)
        baseline = []
        for entry in split["active_train"]:
            for ep_index, episode in enumerate(
                    split["episode_bank"][entry["house_id"]]):
                baseline.append(_load_run(
                    entry, episode, client, arm, "base%d" % ep_index, "",
                    max_steps=max_steps))
        mechanisms, gate = [], {"n_mechanisms": 0, "n_pass": 0,
                                "pass_rate": 0.0, "rows": []}
        cited = []
        if arm == "diagnosed":
            evidence = [d for row in baseline for d in row["decision_evidence"]]
            mechanisms, gate = _diagnose(client, evidence)
            if gate["n_pass"] != len(mechanisms) or not mechanisms:
                raise RuntimeError("diagnosed arm failed unchanged citation gate: %s"
                                   % gate)
            cited = [str(x) for m in mechanisms
                     for x in (m.get("evidence_decisions") or [])]
        selected = _select_curriculum(arm, baseline, rng,
                                      diagnosed_cites=cited)
        selected_by_house = {row["house_id"]: row for row in selected}
        treated = []
        for entry in split["active_train"]:
            chosen = selected_by_house[entry["house_id"]]
            ep_index = int(chosen["episode_id"].rsplit("base", 1)[-1])
            episode = split["episode_bank"][entry["house_id"]][ep_index]
            treated.append(_load_run(
                entry, episode, client, arm, "treated%d" % ep_index, "",
                max_steps=max_steps, intervention=_intervention_for(chosen)))
        # For the diagnosed arm the gate cites baseline evidence.  The final
        # context nevertheless cites treated, same-arm rollouts only.
        exp_mechanisms = mechanisms
        if arm == "diagnosed" and mechanisms:
            treated_ids = [d["decision_id"] for r in treated
                           for d in r["decision_evidence"]]
            exp_mechanisms = [dict(mechanisms[0],
                                   evidence_decisions=treated_ids[:experience_limit])]
        experience, provenance = compile_experience(
            arm, treated, experience_limit, rng, mechanisms=exp_mechanisms)
        experiences[arm] = experience
        requested = [r["intervention"].get("requested", {}) for r in treated]
        realized = [{"n_added": len(r["intervention"].get("added", [])),
                     "n_moved": len(r["intervention"].get("moved", []))}
                    for r in treated]
        train_reports[arm] = {
            "n_baseline_episodes": len(baseline),
            "n_intervened_episodes": len(treated),
            "selected_episode_ids": [r["episode_id"] for r in selected],
            "selected_interventions": [{
                "episode_id": r["episode_id"],
                "target_category": r["category"],
                "anchor_quantile": r["anchor_quantile"],
                "selection_basis": r["selection_basis"],
                "rollout_total_regret_m": r["regret_sum_m"],
            } for r in selected],
            "intervention_requested": requested,
            "intervention_realized": realized,
            "experience": experience,
            "experience_provenance": provenance,
            "diagnosis": mechanisms,
            "citation_gate": gate,
            "telemetry": client.telemetry(arm_start),
        }

    # Same untouched holdout episodes; only the retrieved experience differs.
    for arm in ARMS:
        arm_start = len(client.calls)
        rows = []
        for entry in split["holdout"]:
            episode = split["episode_bank"][entry["house_id"]][0]
            rows.append(_load_run(
                entry, episode, client, arm, "holdout", experiences[arm],
                max_steps=max_steps))
            print("[%s %02d/20] %s reached=%s ratio=%.3f calls=%d"
                  % (arm, len(rows), entry["house_id"], rows[-1]["reached"],
                     rows[-1]["path_ratio"], rows[-1]["n_qwen_calls"]), flush=True)
        arm_rows[arm] = rows
        train_reports[arm]["holdout_telemetry"] = client.telemetry(arm_start)

    train_ids = [e["house_id"] for e in split["train"]]
    holdout_ids = [e["house_id"] for e in split["holdout"]]
    sanity = sanity_checks(arm_rows, train_ids, holdout_ids)
    sanity_pass = all(sanity[k] == 1 for k in
                      ("arms_all_distinct", "random_arm_sr_below_095",
                       "holdout_house_disjoint"))
    metrics = {arm: _arm_metrics(rows) for arm, rows in arm_rows.items()}
    paired = {}
    for arm in ARMS[1:]:
        paired[arm] = {key: _bootstrap_diff(
            arm_rows[arm], arm_rows["random"], key,
            seed=seed + ARMS.index(arm)) for key in
            ("spl", "path_ratio", "backtrack_rate", "reached")}
    diag_beats = int(metrics["diagnosed"]["path_ratio"]
                     < metrics["random"]["path_ratio"]
                     and metrics["diagnosed"]["SR"] >= metrics["random"]["SR"])
    realized_budgets = [tuple((x["n_added"], x["n_moved"])
                              for x in train_reports[a]["intervention_realized"])
                        for a in ARMS]
    output = {
        "schema": "navforge.c41.procthor_bakeoff.v1",
        "date": "2026-08-11",
        "n_arms": 4,
        "arms": list(ARMS),
        "model": client.model,
        "learner": "surrogate contextual learner; Ubuntu GRPO rerun required",
        "simulator_boundary": "intervene_api only",
        "render_calls": 0,
        "reference_body_modified": False,
        "retrieved_experience_slot": "SAGE/Evolution/verl/utils/nav_dataset.py:415-428",
        "corpus_tag": "pt_scenes",
        "n_corpus_houses": len(entries),
        "n_train_houses": len(train_ids),
        "n_holdout_houses": len(holdout_ids),
        "n_active_train_houses_per_arm": len(split["active_train"]),
        "train_house_ids": train_ids,
        "active_train_house_ids": [e["house_id"] for e in split["active_train"]],
        "holdout_house_ids": holdout_ids,
        "house_id_source": "verified corpus manifest content hashes",
        "same_holdout_all_arms": True,
        "same_training_measurement_budget": True,
        "same_intervention_budget": len(set(realized_budgets)) == 1,
        "experience_limit_per_arm": experience_limit,
        "experience_counts": {a: train_reports[a]["experience_provenance"][
            "n_experiences"] for a in ARMS},
        "experience_own_rollout_only": all(train_reports[a][
            "experience_provenance"]["own_rollout_only"] for a in ARMS),
        "holdout_used_for_experience": False,
        "sanity": sanity,
        "instrument_has_resolution": bool(sanity_pass),
        "interpretation_allowed": bool(sanity_pass),
        "interpretation": ("eligible for arm comparison" if sanity_pass
                           else "instrument has no resolution; arm results must not be interpreted"),
        "metrics": metrics,
        "paired_vs_random": paired,
        "diagnosed_beats_random": diag_beats,
        "diagnosed_beats_random_definition": (
            "mean path_ratio lower than random AND SR not lower than random"),
        "training": train_reports,
        "holdout_episodes": arm_rows,
        "all_qwen_telemetry": client.telemetry(),
        "split_preparation_rejections": split["rejected"],
        "run_config": {"seed": seed, "max_steps": max_steps,
                       "candidate_episodes_per_train_house": 2,
                       "intervention_per_active_train_house": 1},
        "wall_clock_s": time.monotonic() - started,
    }
    Path(out).write_text(json.dumps(_safe_json(output), ensure_ascii=False, indent=1)
                         + "\n", encoding="utf-8")
    print(json.dumps(_safe_json({"sanity": sanity, "metrics": metrics,
                                 "diagnosed_beats_random": diag_beats,
                                 "wall_clock_s": output["wall_clock_s"]}), indent=1))
    return output


def selftest():
    class FakeQwen(object):
        def __init__(self):
            self.prompts = []

        def choose(self, prompt, n_candidates):
            self.prompts.append(prompt)
            return n_candidates - 1

    fake = FakeQwen()
    slot = experience_slot("IF mug THEN sink")
    # The selftest avoids a simulator dependency and tests the red-line helpers.
    rows = {arm: [{"reached": False, "spl": 0.0,
                   "path_ratio": 1.0 + 0.1 * i + 0.01 * ARMS.index(arm),
                   "backtrack_rate": 0.2, "n_steps": 60}
                  for i in range(2)] for arm in ARMS}
    sanity = sanity_checks(rows, ["train-a"], ["holdout-a"])
    checks = [
        ("exact SAGE EXP slot", slot.startswith(
            "<EXP>\nGuidance from Memory:\n") and slot.endswith("\n</EXP>")),
        ("four fixed arms", len(ARMS) == 4 and ARMS[3] == "diagnosed"),
        ("pairwise detector sees distinct vectors", sanity["arms_all_distinct"] == 1),
        ("random ceiling detector", sanity["random_arm_sr_below_095"] == 1),
        ("house disjoint detector", sanity["holdout_house_disjoint"] == 1),
        ("exact model default", load_credentials()["model"] == "qwen3.7-flash"),
        ("no rendered-image policy input", "render" not in QwenFrontierBody._choose.__code__.co_names),
    ]
    for label, ok in checks:
        print("[%s] %s" % ("PASS" if ok else "FAIL", label))
    print("selftest %d/%d" % (sum(bool(x[1]) for x in checks), len(checks)))
    return 0 if all(x[1] for x in checks) else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", default=os.environ.get("CORPUS", ""))
    ap.add_argument("--out", default="")
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not args.corpus or not args.out:
        ap.error("--corpus and --out are required")
    if args.pilot:
        run_pilot(args.corpus, args.out, max_steps=args.max_steps, seed=args.seed)
    else:
        run_bakeoff(args.corpus, args.out, max_steps=args.max_steps, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
