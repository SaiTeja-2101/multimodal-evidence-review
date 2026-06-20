"""Gemini API wrapper: structured output, determinism, retries, and caching.

Uses the native ``google-genai`` SDK with ``response_schema`` so the model
returns JSON that already matches our Pydantic models. A content-hash disk
cache keyed by ``(model, prompt, image bytes, schema)`` means re-runs and
repeated calls cost nothing — important for the operational analysis and for
determinism.
"""
from __future__ import annotations

import hashlib
import re
import threading
import time
from pathlib import Path
from typing import List, Optional, Type

from pydantic import BaseModel

import config
from image_utils import PreparedImage


class RateLimiter:
    """Lets at most ``rpm`` requests start per minute (shared across threads).

    It simply remembers when each recent request started and, if we've already
    used our allowance in the last 60 seconds, sleeps until the oldest one ages
    out. Keeps us under the free-tier limit without guesswork.
    """

    def __init__(self, rpm: int) -> None:
        self.min_interval = 60.0 / max(1, rpm)
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = self._next_allowed - now
            if wait > 0:
                time.sleep(wait)
                now = time.monotonic()
            self._next_allowed = now + self.min_interval

# Lazy import so the offline/mock path works without the SDK installed.
try:
    from google import genai
    from google.genai import types as genai_types
    from google.genai import errors as genai_errors
    _SDK_OK = True
except Exception:  # pragma: no cover
    _SDK_OK = False


class UsageStats:
    """Aggregate token/call accounting for the operational analysis."""

    def __init__(self) -> None:
        self.calls = 0
        self.cache_hits = 0
        self.prompt_tokens = 0
        self.output_tokens = 0
        self.images_sent = 0

    def as_dict(self) -> dict:
        return {
            "model_calls": self.calls,
            "cache_hits": self.cache_hits,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "images_sent": self.images_sent,
        }


class GeminiClient:
    def __init__(self, model: Optional[str] = None, mock: bool = False) -> None:
        self.model = model or config.MODEL_PRIMARY
        self.mock = mock
        self.usage = UsageStats()
        self.limiter = RateLimiter(config.REQUESTS_PER_MINUTE)
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        if not mock:
            if not _SDK_OK:
                raise RuntimeError("google-genai not installed; use mock=True for offline runs.")
            self._client = genai.Client(api_key=config.get_api_key())

    # ----------------------------------------------------------------- cache
    def _cache_path(self, key: str) -> Path:
        return config.CACHE_DIR / f"{key}.json"

    def _cache_key(self, system: str, user: str, images: List[PreparedImage], schema_name: str) -> str:
        h = hashlib.sha256()
        h.update(self.model.encode())
        h.update(b"\x00" + system.encode() + b"\x00" + user.encode() + b"\x00" + schema_name.encode())
        for im in images:
            h.update((im.sha or im.error).encode())
        return h.hexdigest()[:32]

    # --------------------------------------------------------------- request
    def generate(
        self,
        *,
        system: str,
        user: str,
        images: List[PreparedImage],
        response_model: Type[BaseModel],
    ) -> BaseModel:
        """Return a validated ``response_model`` instance for the given inputs."""
        usable = [im for im in images if im.ok]
        key = self._cache_key(system, user, usable, response_model.__name__)

        if config.USE_CACHE:
            cp = self._cache_path(key)
            if cp.exists():
                self.usage.cache_hits += 1
                return response_model.model_validate_json(cp.read_text(encoding="utf-8"))

        if self.mock:
            obj = self._mock_response(response_model)
        else:
            obj = self._call_api(system, user, usable, response_model)

        if config.USE_CACHE:
            self._cache_path(key).write_text(obj.model_dump_json(), encoding="utf-8")
        return obj

    def _call_api(self, system, user, usable, response_model):
        parts = [genai_types.Part.from_text(text=user)]
        for im in usable:
            parts.append(genai_types.Part.from_bytes(data=im.data, mime_type=im.mime))
        self.usage.images_sent += len(usable)

        cfg = genai_types.GenerateContentConfig(
            system_instruction=system,
            temperature=config.TEMPERATURE,
            response_mime_type="application/json",
            response_schema=response_model,
        )

        last_err = None
        for attempt in range(config.MAX_RETRIES):
            self.limiter.acquire()  # stay under the requests-per-minute cap
            try:
                resp = self._client.models.generate_content(
                    model=self.model,
                    contents=[genai_types.Content(role="user", parts=parts)],
                    config=cfg,
                )
                self.usage.calls += 1
                self._record_usage(resp)
                # SDK parses response_schema into .parsed; fall back to raw text.
                if getattr(resp, "parsed", None) is not None:
                    parsed = resp.parsed
                    return parsed if isinstance(parsed, response_model) else response_model.model_validate(parsed)
                return response_model.model_validate_json(resp.text)
            except Exception as e:  # noqa: BLE001 — retry on any transient API error
                last_err = e
                if not self._is_retryable(e) or attempt == config.MAX_RETRIES - 1:
                    break
                # Prefer the delay the API tells us to wait; else exponential backoff.
                delay = self._suggested_delay(e) or config.RETRY_BASE_DELAY * (2 ** attempt)
                print(f"  [retry {attempt + 1}/{config.MAX_RETRIES}] {type(e).__name__}; waiting {delay:.0f}s")
                time.sleep(delay)
        raise RuntimeError(f"Gemini call failed after retries: {type(last_err).__name__}: {last_err}")

    @staticmethod
    def _suggested_delay(e: Exception) -> Optional[float]:
        """Pull the 'retry in Ns' hint out of a 429 message, if present."""
        m = re.search(r"retry in ([0-9.]+)s", str(e), re.IGNORECASE)
        if not m:
            m = re.search(r"retryDelay'?:?\s*'?([0-9.]+)s", str(e))
        return float(m.group(1)) + 1.0 if m else None

    @staticmethod
    def _is_retryable(e: Exception) -> bool:
        if _SDK_OK and isinstance(e, genai_errors.APIError):
            return getattr(e, "code", 0) in (429, 500, 502, 503, 504)
        return True  # network/transient

    def _record_usage(self, resp) -> None:
        um = getattr(resp, "usage_metadata", None)
        if um:
            self.usage.prompt_tokens += getattr(um, "prompt_token_count", 0) or 0
            self.usage.output_tokens += getattr(um, "candidates_token_count", 0) or 0

    # ------------------------------------------------------------------ mock
    @staticmethod
    def _mock_response(response_model):
        """Deterministic placeholder so the pipeline runs end-to-end offline."""
        fields = {}
        for name, field in response_model.model_fields.items():
            ann = field.annotation
            if ann is bool:
                fields[name] = False
            elif ann is list or getattr(ann, "__origin__", None) is list:
                fields[name] = []
            else:
                fields[name] = "unknown"
        return response_model.model_validate(fields)
