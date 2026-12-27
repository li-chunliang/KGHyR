"""Minimal client for a locally served llama.cpp model (Qwen2.5-1.5B-Instruct, Q4_K_M).

Runs against `llama-server` over the OpenAI-compatible /v1/chat/completions route.
All responses are cached on disk, so re-running an experiment never pays twice.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request

DEFAULT_URL = os.environ.get("KGHYR_LLM_URL", "http://127.0.0.1:8099/v1/chat/completions")


class LLMClient:
    def __init__(self, url: str = DEFAULT_URL, cache_path: str | None = None, temperature: float = 0.0,
                 max_tokens: int = 96, timeout: float = 120.0):
        self.url = url
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.calls = 0
        self.cache_path = cache_path
        self.cache: dict[str, str] = {}
        if cache_path and os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    self.cache[rec["k"]] = rec["v"]

    # ---------- low level ----------
    def _post(self, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.url, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def chat(self, system: str, user: str, key: str | None = None) -> str:
        """Return the assistant text. `key` enables the on-disk cache."""
        if key is not None and key in self.cache:
            return self.cache[key]
        payload = {
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "cache_prompt": True,
        }
        last_err = None
        for attempt in range(3):
            try:
                out = self._post(payload)
                text = out["choices"][0]["message"]["content"]
                self.calls += 1
                if key is not None:
                    self.cache[key] = text
                    if self.cache_path:
                        with open(self.cache_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps({"k": key, "v": text}, ensure_ascii=False) + "\n")
                return text
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:  # noqa: PERF203
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"llama-server unavailable: {last_err}")

    # ---------- health ----------
    def alive(self) -> bool:
        try:
            with urllib.request.urlopen(self.url.replace("/v1/chat/completions", "/health"), timeout=5) as r:
                return r.status == 200
        except Exception:
            return False


def stable_key(*parts: str) -> str:
    return hashlib.md5("||".join(parts).encode("utf-8")).hexdigest()[:16]
