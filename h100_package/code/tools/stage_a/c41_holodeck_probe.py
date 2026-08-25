#!/usr/bin/env python3
"""Card 41 staged Holodeck/qwen generation and intervene_api load probe."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
import time
import traceback
from pathlib import Path

from .c41_procthor_bakeoff import QwenClient
from .credentials import load_credentials
from .intervene_api import conformance, get_backend


def _redact(text, secret):
    safe = str(text).replace(secret, "<redacted>") if secret else str(text)
    return re.sub(r"sk-[A-Za-z0-9_-]+", "<redacted>", safe)


def _base_result(model, asset_root):
    return {
        "schema": "navforge.c41.holodeck.v1",
        "model": model,
        "llm_backend": "DashScope OpenAI-compatible endpoint",
        "asset_root": str(asset_root),
        "asset_download": {
            "official_archive_bytes": 23177386496,
            "background": True,
            "initial_downloader": "python -m objathor.dataset.download_assets",
            "initial_failure_at_bytes": 14529265664,
            "initial_failure_stage": "HTTP streamed asset archive download",
            "initial_raw_error": (
                "requests.exceptions.ChunkedEncodingError: Connection broken: "
                "IncompleteRead(14529265664 bytes read, 8648120832 more expected)"),
            "recovery": "validated HTTP Range chunks from byte 14529265664, then official Objathor unpack",
        },
        "key_serialized": False,
        "stages": [],
        "generation": {"attempted": False, "generated": False,
                       "scene_path": None},
        "ai2thor_load": {"attempted": False, "loaded": False},
        "conformance": {"attempted": False, "passed": 0, "total": 11},
        "object_type_undefined": {"measured": False, "value": None},
        "blocked": False,
    }


def _write(path, result):
    Path(path).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n",
                          encoding="utf-8")


def llm_probe(cfg):
    del cfg
    started = time.monotonic()
    client = QwenClient(timeout=90, retries=3)
    response = client.complete(
        [{"role": "user", "content": "Reply with the integer 0 only."}],
        max_tokens=8)
    return {"ok": bool(str(response).strip()),
            "response_chars": len(str(response)),
            "wall_clock_s": time.monotonic() - started,
            "response_serialized": False,
            "api": client.telemetry()}


class QwenChatAdapter(object):
    """Callable surface expected by Holodeck's 2023 LangChain integration."""

    def __init__(self):
        self.client = QwenClient(timeout=180, retries=3)

    def __call__(self, prompt):
        return self.client.complete(
            [{"role": "system", "content": (
                "Follow the requested output format exactly. Return no Markdown fences.")},
             {"role": "user", "content": str(prompt)}],
            max_tokens=2048)


def _alarm(_signum, _frame):
    raise TimeoutError("Holodeck Card 41 hard time limit reached")


def generate(args, cfg, result):
    os.environ["OBJATHOR_ASSETS_BASE_DIR"] = str(Path(args.asset_root).resolve())
    os.environ["OPENAI_API_BASE"] = cfg["base_url"]
    sys.path.insert(0, str(Path(args.holodeck_repo).resolve()))

    # Change upstream constants in memory only; the external Holodeck checkout
    # remains unmodified and the receipt records the exact requested model.
    import ai2holodeck.constants as constants
    constants.LLM_MODEL_NAME = cfg["model"]
    import ai2holodeck.generation.holodeck as hd_module
    hd_module.LLM_MODEL_NAME = cfg["model"]
    adapter = QwenChatAdapter()
    # Holodeck only calls the returned object as ``llm(prompt)``.  Replacing the
    # legacy completions constructor in memory routes those same prompts to the
    # model's supported Chat Completions endpoint.
    hd_module.OpenAI = lambda **_kwargs: adapter
    import compress_json

    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(int(args.time_limit_hours * 3600))
    stage = "initialization"
    result["generation"]["attempted"] = True
    try:
        started = time.monotonic()
        model = hd_module.Holodeck(
            openai_api_key=cfg["api_key"], openai_org=None,
            objaverse_asset_dir=constants.OBJATHOR_ASSETS_DIR,
            single_room=True)
        result["stages"].append({"name": stage, "ok": True,
                                 "wall_clock_s": time.monotonic() - started})

        scene = model.empty_house(model.get_empty_scene())
        scene["query"] = args.query.replace("_", " ")
        pipeline = [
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
        for stage, fn in pipeline:
            started = time.monotonic()
            scene = fn(scene)
            result["stages"].append({"name": stage, "ok": True,
                                     "wall_clock_s": time.monotonic() - started})
            _write(args.out, result)

        stage = "floor_object_placement"
        started = time.monotonic()
        scene["floor_objects"] = model.floor_object_generator.generate_objects(
            scene, use_constraint=True)
        result["stages"].append({"name": stage, "ok": True,
                                 "n_objects": len(scene["floor_objects"]),
                                 "wall_clock_s": time.monotonic() - started})
        _write(args.out, result)

        stage = "wall_object_placement"
        started = time.monotonic()
        scene["wall_objects"] = model.wall_object_generator.generate_wall_objects(
            scene, use_constraint=True)
        scene["objects"] = scene["floor_objects"] + scene["wall_objects"]
        result["stages"].append({"name": stage, "ok": True,
                                 "n_objects": len(scene["wall_objects"]),
                                 "wall_clock_s": time.monotonic() - started})

        # Small-object generation starts THOR itself.  It is deliberately kept
        # as a separately named level so any raw error is actionable.
        stage = "small_object_placement"
        started = time.monotonic()
        scene = model.generate_small_objects(scene, used_assets=[])
        scene["objects"] += scene.get("small_objects", [])
        result["stages"].append({"name": stage, "ok": True,
                                 "n_objects": len(scene.get("small_objects", [])),
                                 "wall_clock_s": time.monotonic() - started})

        stage = "save_scene"
        save_dir = Path(args.save_dir).resolve()
        save_dir.mkdir(parents=True, exist_ok=True)
        scene_path = save_dir / "c41_holodeck_house.json"
        compress_json.dump(scene, str(scene_path), json_kwargs=dict(indent=2))
        result["generation"].update(generated=True, scene_path=str(scene_path),
                                    n_objects=len(scene.get("objects", [])))
        result["stages"].append({"name": stage, "ok": True})
        _write(args.out, result)

        stage = "intervene_api_load"
        result["ai2thor_load"]["attempted"] = True
        backend = get_backend("thor", asset_directory=constants.OBJATHOR_ASSETS_DIR)
        try:
            loaded = bool(backend.load(scene))
            result["ai2thor_load"].update(
                loaded=loaded,
                runtime="Holodeck-pinned AI2-THOR with ProceduralAssetHookRunner",
                procedural_asset_hook_runner=True)
            metadata = backend.controller.last_event.metadata.get("objects", [])
            undefined = sum(str(o.get("objectType")) == "Undefined" for o in metadata)
            result["object_type_undefined"] = {
                "measured": True, "value": bool(undefined),
                "count": int(undefined), "n_metadata_objects": len(metadata)}
        finally:
            backend.close()
        result["stages"].append({"name": stage,
                                 "ok": result["ai2thor_load"]["loaded"]})

        if result["ai2thor_load"]["loaded"]:
            stage = "intervene_api_conformance"
            result["conformance"]["attempted"] = True
            backend = get_backend("thor", asset_directory=constants.OBJATHOR_ASSETS_DIR)
            try:
                checks = conformance(backend, scene, verbose=False)
            finally:
                backend.close()
            passed = sum(bool(v) for v in checks.values())
            result["conformance"].update(passed=passed, checks=checks,
                                         status="pass" if passed == 11 else "fail")
            result["stages"].append({"name": stage, "ok": passed == 11})
    except Exception as exc:
        result["blocked"] = True
        result["failure"] = {
            "stage": stage,
            "exception_type": type(exc).__name__,
            "raw_error": _redact(str(exc), cfg["api_key"]),
            "traceback": _redact(traceback.format_exc(), cfg["api_key"]),
        }
        result["stages"].append({"name": stage, "ok": False})
    finally:
        signal.alarm(0)
        result["generation_qwen_telemetry"] = adapter.client.telemetry()
        _write(args.out, result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--holodeck-repo", required=True)
    ap.add_argument("--asset-root", required=True)
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--query", default=(
        "a compact living room with a sofa, a coffee table, and a floor lamp"))
    ap.add_argument("--time-limit-hours", type=float, default=3.0)
    ap.add_argument("--llm-only", action="store_true")
    args = ap.parse_args()
    cfg = load_credentials()
    result = _base_result(cfg["model"], args.asset_root)
    try:
        result["llm_probe"] = llm_probe(cfg)
    except Exception as exc:
        result["llm_probe"] = {"ok": False,
                               "exception_type": type(exc).__name__,
                               "raw_error": _redact(str(exc), cfg["api_key"])}
        result["blocked"] = True
        _write(args.out, result)
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return 2
    if not args.llm_only:
        generate(args, cfg, result)
    else:
        _write(args.out, result)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0 if not result.get("blocked") else 2


if __name__ == "__main__":
    raise SystemExit(main())
