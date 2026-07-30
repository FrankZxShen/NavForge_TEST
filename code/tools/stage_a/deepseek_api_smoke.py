#!/usr/bin/env python3
"""Make one tiny DeepSeek chat request without printing or storing the API key."""

from __future__ import annotations

import json
import os
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def main() -> int:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit(
            "DEEPSEEK_API_KEY is missing. Enter it with `read -rsp`, then export it."
        )

    base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
    model = os.environ.get("HOLODECK_LLM_MODEL", "deepseek-v4-pro")
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": "Reply with exactly: NAVFORGE_API_OK",
            }
        ],
        "max_tokens": 32,
        "temperature": 0,
        "stream": False,
    }
    request = Request(
        base_url + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": "Bearer " + api_key,
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=90) as response:
            body = json.loads(response.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"].strip()
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        print(f"DeepSeek HTTP {exc.code}: {detail}", file=sys.stderr)
        return 1
    except (URLError, TimeoutError, KeyError, ValueError) as exc:
        print(f"DeepSeek request/response error: {exc}", file=sys.stderr)
        return 1

    print(f"model={model}")
    print(f"reply={content[:200]}")
    if content != "NAVFORGE_API_OK":
        print("API answered, but the exact-format check failed.", file=sys.stderr)
        return 2
    print("PASS: DeepSeek key, endpoint, model, and exact-format response all work.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
