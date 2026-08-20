#!/usr/bin/env python3
"""Card 44: render recorded frontier views and attribute failures with images.

This module replays only saved poses from Card 43.  It never invokes the
navigation executor and it never uses THOR metadata for target identity.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

from .credentials import load_credentials
from .corpus import add as corpus_add, read_manifest, verify

SCHEMA = "navforge.c44.v1"
KEY_RE = re.compile(r"sk-[A-Za-z0-9_-]+")
DEGENERATE_HOUSES = ("1b973ba98375", "70653f399e96", "06509a064376")


def _safe(v):
    if isinstance(v, dict): return {str(k): _safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [_safe(x) for x in v]
    if isinstance(v, np.ndarray): return _safe(v.tolist())
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (float, np.floating)):
        x = float(v); return x if math.isfinite(x) else None
    return v


def _redact(text): return KEY_RE.sub("<redacted>", str(text))


def _rows(path):
    p = Path(path)
    if not p.is_file(): return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try: out.append(json.loads(line))
        except ValueError: pass
    return out


def _append(path, row):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(_safe(row), ensure_ascii=False, separators=(",", ":")) + "\n")
        fh.flush(); os.fsync(fh.fileno())


def _write_json(path, obj):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(_safe(obj), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)


def _frame_name(epid, step, cand):
    return Path(str(epid)) / ("step%04d_cand%02d.jpg" % (int(step), int(cand)))


def _yaw_toward(pos_xz, cand_xz):
    dx, dz = float(cand_xz[0]) - float(pos_xz[0]), float(cand_xz[1]) - float(pos_xz[1])
    return float(math.degrees(math.atan2(dx, dz)) % 360.0)


def _failed_episodes(path):
    return [e for e in _rows(path) if not bool(e.get("success"))]


def render_frames(args):
    """Render every saved decision/candidate view; no navigation is re-run."""
    from .intervene_api import get_backend
    if not verify(args.corpus).get("ok"):
        raise RuntimeError("corpus verify failed")
    by_hash = {r["hash"]: r for r in read_manifest(args.corpus)}
    episodes = _failed_episodes(args.episodes)
    frame_root = Path(args.frames)
    index = {"schema": SCHEMA, "kind": "candidate_frames", "width": 512,
             "height": 512, "fov": 120, "jpeg_quality": 85,
             "navigation_rerun": False, "episodes": {}, "errors": []}
    total = rendered = skipped = 0
    by_house = {}
    for ep in episodes: by_house.setdefault(ep["house_id"], []).append(ep)
    for house_id, house_eps in sorted(by_house.items()):
        rec = by_hash.get(house_id)
        if not rec:
            index["errors"].append({"house_id": house_id, "why": "not in corpus manifest"}); continue
        scene = json.loads((Path(args.corpus) / "houses" / rec["file"]).read_text(encoding="utf-8"))
        backend = get_backend("thor", width=512, height=512, hfov=120.0,
                              asset_directory=args.asset_root,
                              server_timeout=90, server_start_timeout=90)
        try:
            if not backend.load(scene): raise RuntimeError("intervene_api load returned false")
            reach = np.asarray(backend.reachable(), dtype=float)
            for ep in house_eps:
                ep_frames = []
                for d in ep.get("decisions") or []:
                    pos_xz = d.get("agent_xz") or []
                    candidates = d.get("candidate_directions") or []
                    if len(pos_xz) != 2: continue
                    nearest = int(np.argmin(np.sum((reach[:, [0, 2]] - np.asarray(pos_xz, dtype=float)) ** 2, axis=1)))
                    pos = reach[nearest].tolist()
                    decision = {"step": d.get("step"), "agent_xz": pos_xz,
                                "render_pos": pos, "chosen_index": d.get("chosen_index"),
                                "outcome": d.get("outcome"), "frames": []}
                    for cand_i, cand in enumerate(candidates):
                        total += 1
                        relative = _frame_name(ep["episode_id"], d.get("step", 0), cand_i)
                        path = frame_root / relative
                        yaw = _yaw_toward(pos_xz, cand)
                        item = {"candidate_index": cand_i, "candidate_xz": cand,
                                "yaw_deg": yaw, "file": str(relative)}
                        if path.is_file() and path.stat().st_size > 100:
                            skipped += 1
                        else:
                            path.parent.mkdir(parents=True, exist_ok=True)
                            rgb = backend.render(pos, yaw)["rgb"]
                            Image.fromarray(np.asarray(rgb, dtype=np.uint8), "RGB").save(
                                path, format="JPEG", quality=85, optimize=True)
                            rendered += 1
                        decision["frames"].append(item)
                    ep_frames.append(decision)
                index["episodes"][ep["episode_id"]] = {"house_id": house_id,
                    "target_category": ep.get("target_category"), "decisions": ep_frames}
                _write_json(args.index, index)
        except Exception as exc:
            index["errors"].append({"house_id": house_id, "exception_type": type(exc).__name__,
                                    "raw_error": _redact(exc), "traceback": _redact(traceback.format_exc())})
            _write_json(args.index, index)
        finally:
            backend.close()
    index.update({"n_episodes": len(index["episodes"]), "n_frames_expected": total,
                  "n_rendered_this_run": rendered, "n_existing_skipped": skipped})
    _write_json(args.index, index)
    print(json.dumps({k: index[k] for k in ("n_episodes", "n_frames_expected", "n_rendered_this_run", "n_existing_skipped")}, ensure_ascii=False))
    return 0


class VisionQwen:
    """OpenAI-compatible multimodal client; request payload always controls thinking."""
    def __init__(self, timeout=90, retries=3):
        cfg = load_credentials(); self.key = cfg["api_key"]; self.model = cfg["model"]
        self.base_url = cfg["base_url"]; self.source = cfg["source"]
        self.timeout, self.retries, self.calls, self.failed = int(timeout), int(retries), [], 0
        self.lock = threading.Lock()

    def complete(self, content, max_tokens=160, thinking=False):
        payload = json.dumps({"model": self.model, "messages": [{"role": "user", "content": content}],
                              "temperature": 0, "max_tokens": int(max_tokens),
                              "enable_thinking": bool(thinking)}).encode("utf-8")
        err = None
        for attempt in range(self.retries):
            req = urllib.request.Request(self.base_url.rstrip("/") + "/chat/completions", data=payload,
                method="POST", headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
            started = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as response:
                    obj = json.loads(response.read().decode("utf-8"))
                usage = obj.get("usage") or {}; text = str(obj["choices"][0]["message"].get("content") or "")
                with self.lock: self.calls.append({"latency_s": time.monotonic() - started,
                    "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(usage.get("completion_tokens") or 0),
                    "total_tokens": int(usage.get("total_tokens") or 0), "thinking": bool(thinking), "attempt": attempt + 1})
                return text
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, KeyError, ValueError) as exc:
                err = "%s: %s" % (type(exc).__name__, exc)
                with self.lock: self.failed += 1
                if attempt + 1 < self.retries: time.sleep(1.5 * (2 ** attempt))
        raise RuntimeError("qwen request failed after %d attempts (%s)" % (self.retries, err))

    def telemetry(self):
        with self.lock: calls, failed = list(self.calls), self.failed
        p = sum(r["prompt_tokens"] for r in calls); c = sum(r["completion_tokens"] for r in calls)
        cost = (p * 0.367 + c * 2.936) / 1000000.0
        return {"model": self.model, "credential_source": self.source, "n_calls": len(calls),
                "prompt_tokens": p, "completion_tokens": c, "total_tokens": p+c,
                "api_latency_s": sum(r["latency_s"] for r in calls), "failed_request_attempts": failed,
                "estimated_cost_cny": cost, "enable_thinking_false_default": True, "secret_serialized": False}


def _image_content(path):
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}}


def _extract_json(text):
    raw = str(text).strip()
    if raw.startswith("```"):
        raw = raw.split("```", 2)[1]
        if raw.lower().startswith("json"): raw = raw[4:]
    try: return json.loads(raw.strip())
    except ValueError: return None


def _episode_summary(ep, decision_answers):
    ds = []
    for d in ep.get("decisions") or []:
        key = (ep["episode_id"], int(d.get("step", -1)))
        ds.append({"step": d.get("step"), "room": d.get("agent_room"), "chosen_candidate": d.get("chosen_index"),
                   "outcome": d.get("outcome"), "visual_assessment": decision_answers.get(key, "")})
    return {"target": ep.get("target_category"), "terminal": ep.get("terminal"), "decisions": ds}


def _final_prompt(summary):
    return ("Analyze this failed ObjectNav episode using the per-decision visual assessments. Do not use a preset taxonomy. "
            "Return exactly JSON with failure_reason (one sentence) and scene_recipe (a house-level natural-language query of at most 20 words). "
            "The recipe must describe room layout, not policy behavior.\n" + json.dumps(summary, ensure_ascii=False))


def _word_count(s): return len(re.findall(r"\b[\w'-]+\b", str(s)))


def _short_json(client, prompt, thinking=False):
    raw = client.complete([{"type": "text", "text": prompt}], max_tokens=180, thinking=thinking)
    parsed = _extract_json(raw)
    if isinstance(parsed, dict) and isinstance(parsed.get("scene_recipe"), str) and _word_count(parsed["scene_recipe"]) <= 20:
        return parsed, raw, False
    repair = ("Return exactly JSON with failure_reason and scene_recipe. Keep scene_recipe to at most 20 words and describe only room layout.\n" + raw)
    raw2 = client.complete([{"type": "text", "text": repair}], max_tokens=120, thinking=False)
    parsed2 = _extract_json(raw2)
    return parsed2 if isinstance(parsed2, dict) else None, raw2, True


def _clusters_json(client, prompt):
    """Parse the clustering schema without applying the per-episode recipe filter."""
    raw = client.complete([{"type": "text", "text": prompt}], max_tokens=700, thinking=False)
    parsed = _extract_json(raw)
    if isinstance(parsed, dict) and isinstance(parsed.get("clusters"), list):
        return parsed, raw, False
    repair = ("Return valid JSON only, preserving the requested clusters array. " + prompt)
    raw2 = client.complete([{"type": "text", "text": repair}], max_tokens=700, thinking=False)
    parsed2 = _extract_json(raw2)
    return parsed2 if isinstance(parsed2, dict) and isinstance(parsed2.get("clusters"), list) else None, raw2, True


def attribute(args):
    index = json.loads(Path(args.index).read_text(encoding="utf-8")); episodes = {e["episode_id"]: e for e in _failed_episodes(args.episodes)}
    answers = {(r.get("episode_id"), int(r.get("step", -1))): r.get("response", "") for r in _rows(args.decision_log)
               if r.get("kind") == "decision_visual_assessment"}
    finished = {r.get("episode_id") for r in _rows(args.failures) if r.get("kind") == "visual_episode_failure_reason"}
    client = VisionQwen(timeout=90, retries=3); frame_root = Path(args.frames)
    tasks = []
    for epid, meta in index.get("episodes", {}).items():
        ep = episodes.get(epid)
        if not ep: continue
        for d in meta.get("decisions") or []:
            key = (epid, int(d.get("step", -1)))
            if key in answers: continue
            tasks.append((epid, ep, d, key))

    def ask_decision(task):
        epid, ep, d, key = task
        text = ("These are all candidate frontier views from the policy's exact pose, indexed 0 through %d. "
                "Target: %s. Decision step: %s. Policy chose image %s. After this decision: %s. "
                "In one concise sentence, state what room/object cues the views show and whether the chosen direction seems to miss a more relevant room." %
                (len(d.get("frames") or []) - 1, ep.get("target_category"), d.get("step"), d.get("chosen_index"), d.get("outcome")))
        content = [{"type": "text", "text": text}] + [_image_content(frame_root / f["file"]) for f in d.get("frames") or []]
        return task, client.complete(content, max_tokens=120, thinking=False)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_to_task = {pool.submit(ask_decision, task): task for task in tasks}
        for future in as_completed(future_to_task):
            task = future_to_task[future]
            try:
                (epid, ep, d, key), ans = future.result()
                _append(args.decision_log, {"schema": SCHEMA, "kind": "decision_visual_assessment", "episode_id": epid,
                    "step": d.get("step"), "chosen_index": d.get("chosen_index"), "response": ans,
                    "n_images": len(d.get("frames") or []), "enable_thinking": False, "key_serialized": False})
                answers[key] = ans
            except Exception as exc:
                epid, _ep, d, _key = task
                _append(args.decision_log, {"schema": SCHEMA, "kind": "decision_visual_assessment", "episode_id": epid,
                    "step": d.get("step"), "api_failed_after_retries": True, "raw_error": _redact(exc), "key_serialized": False})
            if client.telemetry()["estimated_cost_cny"] > args.cost_cap_cny: break

    ab_rows = _rows(args.thinking_ab)
    ab_done = {r.get("episode_id") for r in ab_rows if r.get("kind") == "thinking_ab"}
    for epid in sorted(episodes)[:3]:
        if epid in ab_done: continue
        summary = _episode_summary(episodes[epid], answers); prompt = _final_prompt(summary)
        item = {"schema": SCHEMA, "kind": "thinking_ab", "episode_id": epid, "input": "same text-only episode summary"}
        for mode in (True, False):
            try:
                out, raw, repaired = _short_json(client, prompt, thinking=mode)
                item["thinking_%s" % ("on" if mode else "off")] = {"valid_json": bool(out), "response": out,
                    "raw_response": raw if not out else None, "repair_used": repaired}
            except Exception as exc:
                item["thinking_%s" % ("on" if mode else "off")] = {"api_failed_after_retries": True, "raw_error": _redact(exc)}
        _append(args.thinking_ab, item)

    for epid, ep in sorted(episodes.items()):
        if epid in finished: continue
        summary = _episode_summary(ep, answers); prompt = _final_prompt(summary)
        try:
            out, raw, repaired = _short_json(client, prompt, thinking=False)
            row = {"schema": SCHEMA, "kind": "visual_episode_failure_reason", "episode_id": epid, "house_id": ep["house_id"],
                   "valid_json": bool(out), "response": out, "raw_response": None if out else raw,
                   "scene_recipe_word_count": _word_count(out.get("scene_recipe", "")) if out else None,
                   "repair_used": repaired, "model": client.model, "enable_thinking": False, "key_serialized": False}
        except Exception as exc:
            row = {"schema": SCHEMA, "kind": "visual_episode_failure_reason", "episode_id": epid, "house_id": ep["house_id"],
                   "valid_json": False, "api_failed_after_retries": True, "raw_error": _redact(exc), "key_serialized": False}
        _append(args.failures, row)
        if client.telemetry()["estimated_cost_cny"] > args.cost_cap_cny: break

    valid = [r for r in _rows(args.failures) if r.get("kind") == "visual_episode_failure_reason" and r.get("valid_json")]
    material = [{"episode_id": r["episode_id"], **r["response"]} for r in valid]
    if material:
        cluster_prompt = ("Cluster these visual ObjectNav failure reasons without a preset taxonomy. Return JSON only: "
            "{\"clusters\":[{\"failure_reason\":\"one sentence\",\"scene_recipe\":\"at most 20 words, room layout only\",\"member_episode_ids\":[\"...\"]}]}.\n" + json.dumps(material, ensure_ascii=False))
        out, raw, repaired = _clusters_json(client, cluster_prompt)
        clusters = out if isinstance(out, dict) else {"clusters": [], "raw_response": raw, "valid_json": False}
        for c in clusters.get("clusters") or []:
            if _word_count(c.get("scene_recipe", "")) > 20: c["scene_recipe_over_20_words"] = True
        clusters.update({"schema": SCHEMA, "kind": "visual_failure_clusters", "model": client.model,
                         "source_failure_count": len(material), "cluster_repair_used": repaired, "key_serialized": False})
        _write_json(args.clusters, clusters)
    print(json.dumps(client.telemetry(), ensure_ascii=False))
    return 0


def generate(args):
    clusters = json.loads(Path(args.clusters).read_text(encoding="utf-8")).get("clusters") or []
    jobs_done = {r.get("job_id") for r in _rows(args.ledger) if r.get("job_id")}
    for ci, cluster in enumerate(clusters, 1):
        recipe = str(cluster.get("scene_recipe") or "")
        if not recipe or _word_count(recipe) > 20: continue
        for ri in range(1, args.per_recipe + 1):
            job = "c44_c%02d_r%02d" % (ci, ri)
            if job in jobs_done: continue
            cmd = [sys.executable, "-m", "tools.stage_a.holodeck_generation_pipeline", "generate-one", "--job-id", job,
                "--query", recipe, "--tag", "c44_targeted", "--scene-dir", args.scene_dir, "--ledger", args.ledger,
                "--corpus", args.corpus, "--asset-root", args.asset_root, "--holodeck-repo", args.holodeck_repo,
                "--timeout-minutes", str(args.timeout_minutes), "--failure-reason", str(cluster.get("failure_reason") or "")]
            subprocess.run(cmd, cwd=str(Path(__file__).resolve().parents[2]), check=False)
    _write_json(args.excluded, {"schema": SCHEMA, "kind": "excluded_card43_degenerate_scenes",
                                "house_ids": list(DEGENERATE_HOUSES), "n_excluded": len(DEGENERATE_HOUSES),
                                "reason": "two one-reachable-position scenes and one GetReachablePositions bounds error"})
    return 0


def selftest():
    checks = [("yaw faces +z at 0 degrees", abs(_yaw_toward([0,0],[0,1])) < 1e-9),
              ("yaw faces +x at 90 degrees", abs(_yaw_toward([0,0],[1,0])-90) < 1e-9),
              ("recipe word count", _word_count("a bathroom behind the kitchen") == 5),
              ("three frozen degenerate ids", len(DEGENERATE_HOUSES) == 3)]
    for label, ok in checks: print("[%s] %s" % ("PASS" if ok else "FAIL", label))
    return 0 if all(x[1] for x in checks) else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("render"); r.add_argument("--episodes", required=True); r.add_argument("--corpus", required=True); r.add_argument("--asset-root", required=True); r.add_argument("--frames", required=True); r.add_argument("--index", required=True)
    a = sub.add_parser("attribute"); a.add_argument("--episodes", required=True); a.add_argument("--frames", required=True); a.add_argument("--index", required=True); a.add_argument("--decision-log", required=True); a.add_argument("--failures", required=True); a.add_argument("--clusters", required=True); a.add_argument("--thinking-ab", required=True); a.add_argument("--cost-cap-cny", type=float, default=30.0); a.add_argument("--workers", type=int, default=8)
    g = sub.add_parser("generate"); g.add_argument("--clusters", required=True); g.add_argument("--ledger", required=True); g.add_argument("--scene-dir", required=True); g.add_argument("--corpus", required=True); g.add_argument("--asset-root", required=True); g.add_argument("--holodeck-repo", required=True); g.add_argument("--excluded", required=True); g.add_argument("--per-recipe", type=int, default=5); g.add_argument("--timeout-minutes", type=float, default=60.0)
    x = ap.parse_args()
    if x.selftest: return selftest()
    return {"render": render_frames, "attribute": attribute, "generate": generate}.get(x.cmd, lambda: ap.error("subcommand required")) (x)


if __name__ == "__main__": raise SystemExit(main())
