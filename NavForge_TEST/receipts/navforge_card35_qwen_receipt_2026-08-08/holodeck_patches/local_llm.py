"""Local vLLM adapter for Holodeck - OpenAI-compatible endpoint."""
import json, os, time
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


class LocalLLM:
    def __init__(self, model_name="local", max_tokens=2048, api_key=None,
                 base_url=None, timeout=180, retries=3):
        self.model_name = model_name
        self.max_tokens = int(max_tokens)
        self.base_url = (base_url or os.environ.get("LOCAL_LLM_URL",
                          "http://localhost:8000")).rstrip("/")
        self.timeout = int(timeout)
        self.retries = int(retries)

    def __call__(self, prompt, stop=None, **kwargs):
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": str(prompt)}],
            "max_tokens": self.max_tokens,
            "temperature": float(os.environ.get("HOLODECK_LLM_TEMPERATURE", "0.3")),
            "stream": False,
        }
        if stop:
            payload["stop"] = stop

        request = Request(
            self.base_url + "/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        last_error = None
        for attempt in range(self.retries):
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                content = body["choices"][0]["message"]["content"]
                if not isinstance(content, str) or not content.strip():
                    last_error = RuntimeError("Local LLM returned empty completion")
                    if attempt + 1 < self.retries:
                        time.sleep(2 ** attempt)
                        continue
                    raise last_error
                return content
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
                last_error = RuntimeError(f"Local LLM HTTP {exc.code}: {detail}")
                if exc.code not in (408, 429, 500, 502, 503, 504):
                    break
            except (URLError, TimeoutError, KeyError, ValueError) as exc:
                last_error = RuntimeError(f"Local LLM error: {exc}")
            if attempt + 1 < self.retries:
                time.sleep(2 ** attempt)
        raise last_error or RuntimeError("Local LLM request failed")
