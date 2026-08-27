#!/usr/bin/env python3
"""Card 43: resumable Holodeck generation, ObjectNav and failure recipes.

Every generated house lives in its own process.  Holodeck object identity is
read exclusively from the saved scene JSON; AI2-THOR metadata is never used to
construct targets or observations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

from .holodeck_probe import QwenChatAdapter
from .procthor_bakeoff import QwenClient
from .category_names import canonical_category
from .corpus import add as corpus_add
from .credentials import load_credentials


INITIAL_QUERIES = (
    "a two-bedroom apartment with a living room, a hallway and a bathroom",
    "a studio with an open kitchen and a separate bathroom",
    "a three-room flat with two bedrooms and one bathroom",
    "a narrow one-bedroom apartment with a galley kitchen and a long hallway",
    "a family apartment with three bedrooms, two bathrooms and a shared living room",
    "an L-shaped loft with an open living kitchen and an enclosed bedroom",
    "a compact apartment with a bedroom, a study, a bathroom and a central corridor",
    "a two-bedroom flat with an ensuite bathroom and a separate guest bathroom",
    "an open-plan studio divided by furniture with a small enclosed bathroom",
    "a three-bedroom apartment with a kitchen, dining room and branching hallway",
)
SCHEMA = "navforge.c43.v1"
KEY_RE = re.compile(r"sk-[A-Za-z0-9_-]+")


class _PickleableQwenAdapter(QwenChatAdapter):
    """Holodeck parallelizes rooms and pickles its LLM adapter on macOS."""

    def __getstate__(self):
        # QwenClient's thread lock is deliberately not pickleable.  Workers
        # create a fresh private client and still read credentials only through
        # the audited loader.
        return {}

    def __setstate__(self, _state):
        self.client = QwenClient(timeout=180, retries=3)


def _append(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(_safe(row), ensure_ascii=False, separators=(",", ":")) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _safe(value):
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    return value


def _rows(path):
    if not Path(path).is_file():
        return []
    out = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            try:
                out.append(json.loads(line))
            except (ValueError, TypeError):
                continue
    return out


def _redact(value):
    return KEY_RE.sub("<redacted>", str(value))


def _sha12(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()[:12]


def _alarm(_signum, _frame):
    raise TimeoutError("Holodeck per-house timeout")


def generate_one(args):
    """Generate and corpus-add exactly one house, then exit."""
    out_path = Path(args.scene_dir) / (args.job_id + ".json")
    ledger = Path(args.ledger)
    if out_path.is_file():
        meta = {"query": args.query, "c43_job_id": args.job_id}
        if args.failure_reason:
            meta["failure_reason"] = args.failure_reason
        result = corpus_add(args.corpus, [str(out_path)], tag=args.tag, meta=meta)
        house_id = (result["added"] or result["duplicates"] or [_sha12(out_path)])[0]
        _append(ledger, {"schema": SCHEMA, "kind": "generation", "job_id": args.job_id,
                         "status": "existing", "tag": args.tag, "query": args.query,
                         "failure_reason": args.failure_reason or None,
                         "scene_path": str(out_path), "house_id": house_id})
        return 0

    cfg = load_credentials()
    adapter = None
    stage = "initialization"
    started_all = time.monotonic()
    asset_root = Path(args.asset_root).resolve()
    # scene_pack/THOR need the leaf ``.../2023_09_23/assets`` directory, while
    # Holodeck's constants append ``2023_09_23`` themselves.  Accept the card's
    # leaf path and derive the generation base without changing the CLI contract.
    holodeck_asset_base = (asset_root.parents[1]
                           if asset_root.name == "assets"
                           and asset_root.parent.name == "2023_09_23"
                           else asset_root)
    os.environ["OBJATHOR_ASSETS_BASE_DIR"] = str(holodeck_asset_base)
    os.environ["OPENAI_API_BASE"] = cfg["base_url"]
    sys.path.insert(0, str(Path(args.holodeck_repo).resolve()))
    try:
        import ai2holodeck.constants as constants
        constants.LLM_MODEL_NAME = cfg["model"]
        import ai2holodeck.generation.holodeck as hd_module
        hd_module.LLM_MODEL_NAME = cfg["model"]
        adapter = _PickleableQwenAdapter()
        hd_module.OpenAI = lambda **_kwargs: adapter
        import compress_json

        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(int(args.timeout_minutes * 60))
        model = hd_module.Holodeck(
            openai_api_key=cfg["api_key"], openai_org=None,
            objaverse_asset_dir=constants.OBJATHOR_ASSETS_DIR,
            single_room=False)
        scene = model.empty_house(model.get_empty_scene())
        scene["query"] = args.query
        stages = [
            ("floor_plan", lambda s: model.generate_rooms(
                s, model.additional_requirements_room, [])),
            ("walls", model.generate_walls),
            ("doors", lambda s: model.generate_doors(
                s, model.additional_requirements_door, [])),
            ("windows", lambda s: model.generate_windows(
                s, model.additional_requirements_window, [])),
            ("object_selection", lambda s: model.select_objects(
                s, model.additional_requirements_object, [])),
        ]
        timings = []
        for stage, fn in stages:
            tick = time.monotonic()
            scene = fn(scene)
            timings.append({"stage": stage, "seconds": time.monotonic() - tick})
        stage = "floor_object_placement"
        tick = time.monotonic()
        scene["floor_objects"] = model.floor_object_generator.generate_objects(
            scene, use_constraint=True)
        timings.append({"stage": stage, "seconds": time.monotonic() - tick})
        stage = "wall_object_placement"
        tick = time.monotonic()
        scene["wall_objects"] = model.wall_object_generator.generate_wall_objects(
            scene, use_constraint=True)
        scene["objects"] = scene["floor_objects"] + scene["wall_objects"]
        timings.append({"stage": stage, "seconds": time.monotonic() - tick})
        stage = "small_object_placement"
        tick = time.monotonic()
        scene = model.generate_small_objects(scene, used_assets=[])
        scene["objects"] += scene.get("small_objects", [])
        timings.append({"stage": stage, "seconds": time.monotonic() - tick})
        stage = "save_scene"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        compress_json.dump(scene, str(out_path), json_kwargs=dict(indent=2))
        meta = {"query": args.query, "c43_job_id": args.job_id}
        if args.failure_reason:
            meta["failure_reason"] = args.failure_reason
        added = corpus_add(args.corpus, [str(out_path)], tag=args.tag, meta=meta)
        house_id = (added["added"] or added["duplicates"] or [_sha12(out_path)])[0]
        _append(ledger, {
            "schema": SCHEMA, "kind": "generation", "job_id": args.job_id,
            "status": "generated", "tag": args.tag, "query": args.query,
            "failure_reason": args.failure_reason or None,
            "scene_path": str(out_path), "house_id": house_id,
            "n_rooms": len(scene.get("rooms") or []),
            "n_objects": len(scene.get("objects") or []), "timings": timings,
            "wall_clock_s": time.monotonic() - started_all,
            "api": adapter.client.telemetry(), "key_serialized": False,
        })
        return 0
    except Exception as exc:
        _append(ledger, {
            "schema": SCHEMA, "kind": "generation", "job_id": args.job_id,
            "status": "failed", "tag": args.tag, "query": args.query,
            "failure_reason": args.failure_reason or None,
            "failed_stage": stage, "exception_type": type(exc).__name__,
            "raw_error": _redact(exc), "traceback": _redact(traceback.format_exc()),
            "wall_clock_s": time.monotonic() - started_all,
            "api": adapter.client.telemetry() if adapter else None,
            "key_serialized": False,
        })
        return 2
    finally:
        signal.alarm(0)


def _completed_jobs(ledger):
    # Card 43 treats a failed house as an observed generation failure and moves
    # to the next planned query; it must not silently keep retrying the same job.
    return {r.get("job_id") for r in _rows(ledger)
            if r.get("kind") == "generation" and r.get("job_id")}


def _launch_jobs(args, jobs, tag, scene_dir):
    done = _completed_jobs(args.ledger)
    failures = 0
    for job in jobs:
        job_id, query = job[:2]
        failure_reason = job[2] if len(job) > 2 else ""
        if job_id in done:
            continue
        cmd = [sys.executable, "-m", "tools.stage_a.holodeck_generation_pipeline", "generate-one",
               "--job-id", job_id, "--query", query, "--tag", tag,
               "--scene-dir", scene_dir, "--ledger", args.ledger,
               "--corpus", args.corpus, "--asset-root", args.asset_root,
               "--holodeck-repo", args.holodeck_repo,
               "--timeout-minutes", str(args.timeout_minutes)]
        if failure_reason:
            cmd.extend(["--failure-reason", failure_reason])
        proc = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parents[2]),
                              check=False)
        failures += int(proc.returncode != 0)
    return 0 if failures == 0 else 2


def generate_initial(args):
    jobs = [("initial_q%02d_r%02d" % (qi + 1, ri + 1), query)
            for qi, query in enumerate(INITIAL_QUERIES) for ri in range(args.per_query)]
    return _launch_jobs(args, jobs, "c43_holodeck", args.scene_dir)


def _cluster_recipes(path):
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(obj, dict):
        return [r for r in (obj.get("clusters") or []) if r.get("scene_recipe")]
    return []


def generate_targeted(args):
    clusters = _cluster_recipes(args.clusters)
    jobs = []
    for ci, cluster in enumerate(clusters):
        for ri in range(args.per_recipe):
            jobs.append(("target_c%02d_r%02d" % (ci + 1, ri + 1),
                         str(cluster["scene_recipe"]),
                         str(cluster.get("failure_reason") or "")))
    return _launch_jobs(args, jobs, "c43_targeted", args.scene_dir)


def _scene_instances(scene, pf):
    """Identity comes only from scene JSON object_name and roomId."""
    found = {}
    for key in ("objects", "floor_objects", "wall_objects", "small_objects"):
        for obj in scene.get(key) or []:
            name = str(obj.get("object_name") or "").strip()
            room = str(obj.get("roomId") or "").strip()
            pos = obj.get("position")
            if not name or not room or not isinstance(pos, dict):
                continue
            oid = str(obj.get("id") or name)
            category = canonical_category(name)
            if not category or oid in found:
                continue
            raw = np.asarray([pos.get("x", 0), pos.get("y", 0), pos.get("z", 0)],
                             dtype=np.float32)
            snapped = pf.snap_point(raw)
            offset = float(np.linalg.norm(raw[[0, 2]] - snapped[[0, 2]]))
            if offset > 2.0:
                continue
            found[oid] = {"id": oid, "object_name": name, "category": category,
                          "room_id": room, "center": snapped.tolist(),
                          "raw_center": raw.tolist(), "snap_offset_m": offset,
                          "identity_source": "scene_json.object_name",
                          "room_source": "scene_json.roomId"}
    return list(found.values())


def _inside(x, z, polygon):
    hit, j = False, len(polygon) - 1
    for i in range(len(polygon)):
        xi, zi = float(polygon[i]["x"]), float(polygon[i]["z"])
        xj, zj = float(polygon[j]["x"]), float(polygon[j]["z"])
        if (zi > z) != (zj > z):
            if x < (xj - xi) * (z - zi) / (zj - zi) + xi:
                hit = not hit
        j = i
    return hit


def _agent_room(scene, xz):
    for room in scene.get("rooms") or []:
        polygon = room.get("floorPolygon") or []
        if len(polygon) >= 3 and _inside(float(xz[0]), float(xz[1]), polygon):
            return str(room.get("id") or room.get("roomId") or room.get("roomType") or "")
    return ""


def _seen_at(pf, instances, xz, radius=5.0):
    from .semantic_task import line_of_sight
    p = pf.snap_point(np.asarray([xz[0], pf.points[0][1], xz[1]], dtype=np.float32))
    seen = []
    for obj in instances:
        c = np.asarray(obj["center"], dtype=np.float32)
        if float(np.hypot(c[0] - p[0], c[2] - p[2])) > radius:
            continue
        if line_of_sight(pf, p, c):
            seen.append({k: obj[k] for k in
                         ("id", "object_name", "category", "room_id")})
    return seen


def _episode_trace(raw, scene, instances, pf):
    trace = []
    for decision in raw.get("decisions") or []:
        if decision.get("kind") != "frontier":
            continue
        seen = _seen_at(pf, instances, decision["agent_xz"])
        candidates = decision.get("candidates") or []
        chosen = decision.get("chosen_xz")
        chosen_index = None
        if chosen and candidates:
            chosen_index = int(np.argmin([
                np.linalg.norm(np.asarray(c["xz"], dtype=float) - np.asarray(chosen))
                for c in candidates]))
        trace.append({
            "step": decision.get("step"), "agent_xz": decision.get("agent_xz"),
            "agent_room": _agent_room(scene, decision.get("agent_xz") or [0, 0]),
            "seen_objects": seen,
            "seen_rooms": sorted({o["room_id"] for o in seen if o["room_id"]}),
            "candidate_directions": [c.get("xz") for c in candidates],
            "chosen_index": chosen_index, "chosen_direction": chosen,
            "outcome": decision.get("outcome"),
        })
    return trace


def run_objectnav(args):
    from .intervene_api import get_backend
    from .reference_body import FrontierBody, assert_executor_contract, score_episode
    from .semantic_policy import Affinity
    from .semantic_task import make_semantic_sensor
    from .thor_efficiency import (InterveneGraphPathfinder, build_episodes,
                                  make_graph_detector)
    from .corpus import read_manifest, verify

    Path(args.load_failures).parent.mkdir(parents=True, exist_ok=True)
    Path(args.load_failures).touch(exist_ok=True)
    checked = verify(args.corpus)
    if not checked.get("ok"):
        raise RuntimeError("corpus verify failed: %r" % checked)
    existing = {(r.get("house_id"), int(r.get("episode_index", -1)))
                for r in _rows(args.episodes)}
    existing_failures = {(r.get("house_id"), r.get("kind"))
                         for r in _rows(args.load_failures)}
    hdir = Path(args.corpus) / "houses"
    entries = [r for r in read_manifest(args.corpus) if r.get("tag") == args.tag]
    affinity = Affinity.load()
    loaded_houses = 0
    for entry in entries:
        house_id = entry["hash"]
        scene_path = hdir / entry["file"]
        scene = json.loads(scene_path.read_text(encoding="utf-8"))
        backend = get_backend("thor", asset_directory=args.asset_root,
                              server_timeout=90, server_start_timeout=90)
        try:
            if not backend.load(scene):
                raise RuntimeError("intervene_api load returned false")
            loaded_houses += 1
            pf = InterveneGraphPathfinder(backend, seed=args.seed)
            instances = _scene_instances(scene, pf)
            episodes = build_episodes(pf, instances, args.episodes_per_house,
                                      args.seed + int(house_id[:6], 16),
                                      min_geodesic=args.min_geodesic)
            if len(episodes) < args.episodes_per_house:
                key = (house_id, "episode_construction_failure")
                if key not in existing_failures:
                    _append(args.load_failures, {
                        "schema": SCHEMA, "kind": key[1], "house_id": house_id,
                        "scene_file": entry["file"], "loaded": True,
                        "n_reachable_positions": len(pf.points),
                        "n_json_instances": len(instances),
                        "episodes_built": len(episodes),
                        "episodes_requested": args.episodes_per_house,
                        "why": "insufficient navigable start/target pairs; no zero-distance episodes fabricated",
                    })
                    existing_failures.add(key)
            for epi, episode in enumerate(episodes):
                if (house_id, epi) in existing:
                    continue
                target = episode["category"]
                from .semantic_policy import SemanticScorerV3
                scorer = SemanticScorerV3(affinity, target, aggregation="max")
                body = FrontierBody(pf, task="objectnav", selection="semantic_v3",
                                    semantic_scorer=scorer, max_steps=args.max_steps,
                                    keep_trajectory=True)
                assert_executor_contract(body)
                raw = body.rollout(
                    np.asarray(episode["start"], dtype=np.float32),
                    np.asarray(episode["nearest_target"], dtype=np.float32),
                    detector=make_graph_detector(pf, episode["targets"]),
                    semantic_sensor=make_semantic_sensor(pf, instances, target))
                scored = score_episode(raw, episode["oracle_geodesic_m"])
                target_rows = [o for o in instances if o["category"] == target]
                row = {
                    "schema": SCHEMA, "kind": "objectnav_episode",
                    "episode_id": "%s:%d" % (house_id, epi),
                    "house_id": house_id, "scene_file": entry["file"],
                    "episode_index": epi, "policy": "reference_body.py+semantic_v3",
                    "reference_body_frozen": True,
                    "target_category": target,
                    "target_objects": [{k: o[k] for k in
                                        ("id", "object_name", "room_id")}
                                       for o in target_rows],
                    "target_source": "scene_json.object_name",
                    "room_source": "scene_json.roomId",
                    "thor_metadata_used_for_identity": False,
                    "start": episode["start"], "success": bool(raw["reached"]),
                    "terminal": {k: scored.get(k) for k in
                                 ("reached", "budget_exhausted", "exhausted_frontiers",
                                  "stuck", "path_len", "n_steps", "spl")},
                    "decisions": _episode_trace(raw, scene, instances, pf),
                    "trajectory": raw.get("trajectory") or [],
                }
                _append(args.episodes, row)
        except Exception as exc:
            key = (house_id, "load_or_rollout_failure")
            if key not in existing_failures:
                _append(args.load_failures, {
                    "schema": SCHEMA, "kind": key[1], "house_id": house_id,
                    "scene_file": entry["file"],
                    "exception_type": type(exc).__name__,
                    "raw_error": _redact(exc),
                    "traceback": _redact(traceback.format_exc())})
                existing_failures.add(key)
        finally:
            backend.close()
    summary = {"tag": args.tag, "houses_available": len(entries),
               "houses_loaded_this_run": loaded_houses,
               "episodes_total": len(_rows(args.episodes)),
               "load_failures_total": len(_rows(args.load_failures))}
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if loaded_houses else 3


def _extract_json(text):
    raw = str(text).strip()
    try:
        return json.loads(raw)
    except ValueError:
        return None


def attribute_failures(args):
    client = QwenClient(timeout=90, retries=3)
    done = {r.get("episode_id") for r in _rows(args.failures)
            if r.get("kind") == "episode_failure_reason"}
    spent = 0.0
    for ep in _rows(args.episodes):
        if ep.get("success") or ep.get("episode_id") in done:
            continue
        compact = [{"step": d.get("step"), "agent_room": d.get("agent_room"),
                    "seen_objects": [o.get("object_name") for o in d.get("seen_objects", [])],
                    "seen_rooms": d.get("seen_rooms"),
                    "candidate_directions": d.get("candidate_directions"),
                    "chosen_index": d.get("chosen_index"), "outcome": d.get("outcome")}
                   for d in ep.get("decisions", [])]
        prompt = (
            "Analyze this failed ObjectNav trajectory. Do not use a preset taxonomy. "
            "Infer the concrete failure from the observations, rooms, frontier choices, and terminal state. "
            "Return exactly one JSON object with two string fields: failure_reason (one sentence) "
            "and scene_recipe (one natural-language sentence describing a house designed to expose that failure).\n"
            + json.dumps({"target_category": ep.get("target_category"),
                          "target_objects": ep.get("target_objects"),
                          "terminal": ep.get("terminal"), "decisions": compact},
                         ensure_ascii=False))
        try:
            raw = client.complete([{"role": "user", "content": prompt}], max_tokens=320)
            parsed = _extract_json(raw)
            row = {"schema": SCHEMA, "kind": "episode_failure_reason",
                   "episode_id": ep["episode_id"], "house_id": ep["house_id"],
                   "valid_json": isinstance(parsed, dict),
                   "response": parsed if isinstance(parsed, dict) else None,
                   "raw_response": None if isinstance(parsed, dict) else raw,
                   "model": client.model, "key_serialized": False}
        except Exception as exc:
            row = {"schema": SCHEMA, "kind": "episode_failure_reason",
                   "episode_id": ep["episode_id"], "house_id": ep["house_id"],
                   "valid_json": False, "api_failed_after_retries": True,
                   "raw_error": _redact(exc), "model": client.model,
                   "key_serialized": False}
        _append(args.failures, row)
        telem = client.telemetry()
        spent = float((telem.get("estimated_cost_cny") or spent))
        if spent > args.cost_cap_cny:
            break

    valid = [r for r in _rows(args.failures)
             if r.get("kind") == "episode_failure_reason" and r.get("valid_json")]
    material = [{"episode_id": r["episode_id"], **r["response"]} for r in valid]
    if material:
        prompt = (
            "Cluster these independently written ObjectNav failure reasons into emergent groups. "
            "Do not impose a preset taxonomy. For each group, give a representative failure_reason "
            "and one representative scene_recipe copied or faithfully consolidated as a direct Holodeck query. "
            "Return JSON only: {\"clusters\":[{\"failure_reason\":\"...\","
            "\"scene_recipe\":\"...\",\"member_episode_ids\":[\"...\"]}]}.\n"
            + json.dumps(material, ensure_ascii=False))
        raw = client.complete([{"role": "user", "content": prompt}], max_tokens=1600)
        parsed = _extract_json(raw)
        out = parsed if isinstance(parsed, dict) else {
            "clusters": [], "valid_json": False, "raw_response": raw}
        out.update({"schema": SCHEMA, "kind": "failure_clusters",
                    "model": client.model, "source_failure_count": len(material),
                    "key_serialized": False})
        Path(args.clusters).write_text(json.dumps(_safe(out), ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    print(json.dumps(client.telemetry(), ensure_ascii=False))
    return 0


def selftest():
    from .thor_efficiency import InterveneGraphPathfinder
    class PF:
        points = np.asarray([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float32)
        def snap_point(self, p):
            return self.points[int(np.argmin(np.sum((self.points[:, [0, 2]] - np.asarray(p)[[0, 2]]) ** 2, axis=1)))]
    scene = {"objects": [{"id": "tv_stand-0 (living room)",
                           "object_name": "tv_stand-0", "roomId": "living room",
                           "position": {"x": 1, "y": 0, "z": 0}}]}
    rows = _scene_instances(scene, PF())
    checks = [
        ("identity from object_name", rows[0]["category"] == "tv stand"),
        ("room from roomId", rows[0]["room_id"] == "living room"),
        ("explicitly no metadata path", rows[0]["identity_source"] == "scene_json.object_name"),
        ("ten distinct initial queries", len(INITIAL_QUERIES) == len(set(INITIAL_QUERIES)) == 10),
    ]
    del InterveneGraphPathfinder
    for label, ok in checks:
        print("[%s] %s" % ("PASS" if ok else "FAIL", label))
    print("selftest: %d/%d" % (sum(bool(x[1]) for x in checks), len(checks)))
    return 0 if all(x[1] for x in checks) else 2


def _generation_args(parser):
    parser.add_argument("--scene-dir", required=True)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--asset-root", required=True)
    parser.add_argument("--holodeck-repo", required=True)
    parser.add_argument("--timeout-minutes", type=float, default=60)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    one = sub.add_parser("generate-one")
    _generation_args(one)
    one.add_argument("--job-id", required=True)
    one.add_argument("--query", required=True)
    one.add_argument("--tag", required=True)
    one.add_argument("--failure-reason", default="")
    initial = sub.add_parser("generate-initial")
    _generation_args(initial)
    initial.add_argument("--per-query", type=int, default=3)
    targeted = sub.add_parser("generate-targeted")
    _generation_args(targeted)
    targeted.add_argument("--clusters", required=True)
    targeted.add_argument("--per-recipe", type=int, default=5)
    nav = sub.add_parser("objectnav")
    nav.add_argument("--corpus", required=True)
    nav.add_argument("--tag", default="c43_holodeck")
    nav.add_argument("--asset-root", required=True)
    nav.add_argument("--episodes", required=True)
    nav.add_argument("--load-failures", required=True)
    nav.add_argument("--episodes-per-house", type=int, default=3)
    nav.add_argument("--seed", type=int, default=43)
    nav.add_argument("--min-geodesic", type=float, default=2.0)
    nav.add_argument("--max-steps", type=int, default=400)
    fail = sub.add_parser("attribute-failures")
    fail.add_argument("--episodes", required=True)
    fail.add_argument("--failures", required=True)
    fail.add_argument("--clusters", required=True)
    fail.add_argument("--cost-cap-cny", type=float, default=30.0)
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    return {"generate-one": generate_one, "generate-initial": generate_initial,
            "generate-targeted": generate_targeted, "objectnav": run_objectnav,
            "attribute-failures": attribute_failures}.get(args.cmd, lambda _a: ap.error("subcommand required"))(args)


if __name__ == "__main__":
    raise SystemExit(main())
