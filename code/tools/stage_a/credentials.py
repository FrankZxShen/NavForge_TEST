#!/usr/bin/env python3
"""Load NavForge API credentials without ever serializing or printing the secret."""

from __future__ import annotations

import argparse
import json
import os
import stat
import subprocess
import tempfile
from pathlib import Path


DEFAULT_PATH = Path.home() / ".navforge" / "credentials"
DEFAULT_MODEL = "qwen3.7-flash"
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
KEY_ENVS = ("NAVFORGE_API_KEY", "DASHSCOPE_API_KEY", "OPENAI_API_KEY")


def _parse(path):
    fields = {}
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise RuntimeError("credential line has no ':' separator")
        key, value = line.split(":", 1)
        fields[key.strip().upper()] = value.strip()
    return fields


def load_credentials(path=None):
    """Return runtime credentials from environment first, then the private file.

    Callers must not log the returned ``api_key``.  The returned ``source`` is a
    non-secret label suitable for receipts.
    """
    path = Path(path or os.environ.get("NAVFORGE_CREDENTIALS", DEFAULT_PATH))
    fields = _parse(path) if path.is_file() else {}
    api_key, source = "", ""
    for name in KEY_ENVS:
        value = os.environ.get(name, "").strip()
        if value:
            api_key, source = value, "environment:%s" % name
            break
    if not api_key:
        api_key = fields.get("API", "")
        source = "~/.navforge/credentials"
    if not api_key:
        raise RuntimeError("no API key in environment or ~/.navforge/credentials")
    model = (os.environ.get("NAVFORGE_MODEL")
             or os.environ.get("HOLODECK_LLM_MODEL")
             or fields.get("MODEL") or DEFAULT_MODEL).strip()
    base_url = (os.environ.get("NAVFORGE_BASE_URL")
                or os.environ.get("DASHSCOPE_BASE_URL")
                or DEFAULT_BASE_URL).rstrip("/")
    return {"api_key": api_key, "model": model, "base_url": base_url,
            "source": source}


def audit(repo, credential_path=None):
    repo = Path(repo).resolve()
    path = Path(credential_path or DEFAULT_PATH).resolve()
    cfg = load_credentials(path)
    dmode = stat.S_IMODE(path.parent.stat().st_mode)
    fmode = stat.S_IMODE(path.stat().st_mode)
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "API_KEY.txt"],
        cwd=str(repo), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        check=False).returncode == 0
    example = repo / "API_KEY.txt.example"
    expected = "API: <your-key-here>\nMODEL: qwen3.7-flash\n"
    return {
        "schema": "navforge.c41.credentials.v1",
        "credential_source": cfg["source"],
        "model": cfg["model"],
        "base_url_host": cfg["base_url"].split("//", 1)[-1].split("/", 1)[0],
        "api_key_present": bool(cfg["api_key"]),
        "api_key_length": len(cfg["api_key"]),
        "secret_not_serialized": True,
        "directory_mode_octal": oct(dmode),
        "credential_mode_octal": oct(fmode),
        "repo_api_key_absent": not (repo / "API_KEY.txt").exists(),
        "repo_api_key_tracked": tracked,
        "example_exact": example.is_file()
                         and example.read_text(encoding="utf-8") == expected,
        "ok": (dmode == 0o700 and fmode == 0o600 and not tracked
               and not (repo / "API_KEY.txt").exists()
               and example.is_file()
               and example.read_text(encoding="utf-8") == expected
               and cfg["model"] == DEFAULT_MODEL),
    }


def selftest():
    with tempfile.TemporaryDirectory(prefix="c41_cred_") as tmp:
        path = Path(tmp) / "credentials"
        path.write_text("API: secret-for-test\nMODEL: qwen3.7-flash\n",
                        encoding="utf-8")
        old = os.environ.pop("NAVFORGE_API_KEY", None)
        try:
            got = load_credentials(path)
        finally:
            if old is not None:
                os.environ["NAVFORGE_API_KEY"] = old
        checks = [
            ("private file parser", got["api_key"] == "secret-for-test"),
            ("model parser", got["model"] == DEFAULT_MODEL),
            ("fixed compatible endpoint", got["base_url"] == DEFAULT_BASE_URL),
        ]
    for label, ok in checks:
        print("[%s] %s" % ("PASS" if ok else "FAIL", label))
    print("selftest: %d/%d" % (sum(bool(x[1]) for x in checks), len(checks)))
    return 0 if all(x[1] for x in checks) else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default="")
    ap.add_argument("--credentials", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not args.repo or not args.out:
        ap.error("--repo and --out are required")
    result = audit(args.repo, args.credentials or None)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n",
                              encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
