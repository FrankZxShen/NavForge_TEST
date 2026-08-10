"""Small callable DeepSeek adapter for Holodeck's legacy LLM interface.

Holodeck expects one operation: ``text = llm(prompt)``.  Keeping that tiny
contract avoids upgrading its pinned OpenAI/LangChain dependency stack.
"""

import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class DeepSeekLLM:
    def __init__(
        self,
        model_name,
        max_tokens=2048,
        api_key=None,
        base_url=None,
        timeout=180,
        retries=3,
    ):
        self.model_name = model_name
        self.max_tokens = int(max_tokens)
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        self.base_url = (
            base_url
            or os.environ.get("DEEPSEEK_BASE_URL")
            or "https://api.deepseek.com"
        ).rstrip("/")
        self.timeout = int(timeout)
        self.retries = int(retries)
        if not self.api_key:
            raise ValueError(
                "DEEPSEEK_API_KEY is missing. Enter it in the shell; "
                "do not put it in source code."
            )

    def __call__(self, prompt, stop=None, **kwargs):
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": str(prompt)}],
            "max_tokens": self.max_tokens,
            "temperature": float(os.environ.get("HOLODECK_LLM_TEMPERATURE", "0")),
            "stream": False,
        }
        if stop:
            payload["stop"] = stop

        request = Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": "Bearer " + self.api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )

        last_error = None
        for attempt in range(self.retries):
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                content = body["choices"][0]["message"]["content"]
                if not isinstance(content, str) or not content.strip():
                    raise RuntimeError("DeepSeek returned an empty completion")
                usage = body.get("usage", {})
                if usage:
                    log_path = os.environ.get(
                        "HOLODECK_TOKEN_LOG",
                        os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "..", "..", "deepseek_token_usage.jsonl"))
                    os.makedirs(os.path.dirname(log_path), exist_ok=True)
                    with open(log_path, "a") as fh:
                        fh.write(json.dumps(usage, ensure_ascii=False) + "\n")
                return content
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
                last_error = RuntimeError(
                    "DeepSeek HTTP {}: {}".format(exc.code, detail)
                )
                if exc.code not in (408, 429, 500, 502, 503, 504):
                    break
            except (URLError, TimeoutError, KeyError, ValueError) as exc:
                last_error = RuntimeError(
                    "DeepSeek request/response error: {}".format(exc)
                )
            if attempt + 1 < self.retries:
                time.sleep(2 ** attempt)

        raise last_error or RuntimeError("DeepSeek request failed")
