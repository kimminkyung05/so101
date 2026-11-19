"""Shared Gemini Robotics ER 2 client (google-genai, v1beta - the configuration verified in gemini_test.py)."""
from __future__ import annotations

import json
import os
import re
import time

from dotenv import load_dotenv

from src import config


class GeminiUnavailable(RuntimeError):
    """kind: "rate_limit" (429 RESOURCE_EXHAUSTED) | "unavailable" (anything else: network, 5xx, auth...)
    scope: "daily" | "minute" | None (rate limits only)
    retry_after_s: seconds the SERVER said to wait (RetryInfo.retryDelay); None if it gave none."""

    def __init__(self, message: str, *, kind: str = "unavailable", scope: str | None = None,
                 retry_after_s: float | None = None):
        super().__init__(message)
        self.kind, self.scope, self.retry_after_s = kind, scope, retry_after_s


def classify_error(exc) -> GeminiUnavailable:
    msg = str(exc)
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        m = _RETRY_DELAY.search(msg)
        scope = "daily" if "PerDay" in msg else ("minute" if "PerMinute" in msg else None)
        return GeminiUnavailable(f"Gemini call failed: {msg}", kind="rate_limit", scope=scope,
                                 retry_after_s=float(m.group(1)) if m else None)
    return GeminiUnavailable(f"Gemini call failed: {msg}")


def make_client():
    """Create a google-genai client with api_version=v1beta. Raises GeminiUnavailable if no key."""
    load_dotenv(config.PROJECT_ROOT / ".env")
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise GeminiUnavailable("GEMINI_API_KEY is not set (.env)")
    from google import genai
    from google.genai import types
    return genai.Client(api_key=key, http_options=types.HttpOptions(api_version=config.GEMINI_API_VERSION))


_RETRY_DELAY = re.compile(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s")
MAX_RATE_LIMIT_WAIT = 90.0      # s - per-minute limits are waited out; daily limits are not


def generate(client, contents, *, config_kwargs: dict | None = None, retries: int = 3, model: str | None = None):
    """generate_content with retries.

    429 RESOURCE_EXHAUSTED: the free tier allows 5 requests/minute per model. The server says how
    long to wait (retryDelay); if that is <= MAX_RATE_LIMIT_WAIT we wait and retry, otherwise
    (e.g. daily quota) we fail fast. 5xx: short backoff.
    """
    from google.genai import types
    cfg = types.GenerateContentConfig(**(config_kwargs or {}))
    last = None
    for attempt in range(retries + 1):
        try:
            return client.models.generate_content(model=model or config.GEMINI_MODEL, contents=contents, config=cfg)
        except Exception as e:  # noqa: BLE001 - surface after retries
            last = e
            msg = str(e)
            if attempt >= retries:
                break
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                m = _RETRY_DELAY.search(msg)
                wait = float(m.group(1)) + 1.0 if m else 30.0
                if wait > MAX_RATE_LIMIT_WAIT or "PerDay" in msg:
                    break
                print(f"[GEMINI] rate limited (429), waiting {wait:.0f}s as requested by the server", flush=True)
                time.sleep(wait)
                continue
            if any(c in msg for c in ("500", "503", "UNAVAILABLE")):
                time.sleep(2 * (attempt + 1))
                continue
            break
    raise classify_error(last) from last


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str):
    """Parse JSON from a model response (tolerates ```json fences and leading prose)."""
    if text is None:
        raise ValueError("empty response")
    m = _FENCE.search(text)
    candidate = m.group(1) if m else text
    candidate = candidate.strip()
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass
    for open_c, close_c in (("[", "]"), ("{", "}")):
        s, e = candidate.find(open_c), candidate.rfind(close_c)
        if s != -1 and e > s:
            try:
                return json.loads(candidate[s:e + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"no valid JSON in response: {text[:200]!r}")
