"""Google Gemini VLM provider (google-genai SDK, ``generate_content``).

Credentials: ``GEMINI_API_KEY`` (or ``GOOGLE_API_KEY``, which wins when both are set). Use a
paid-tier key: Google may use free-tier prompts to improve its products, and the photos of the
hidden test missions must not leave our hands that way. Set up to match the Claude provider
wherever the APIs allow:

- **Structured output:** ``response_mime_type`` application/json with ``response_json_schema``
  (plain JSON Schema), so the reply follows the schema.
- **Images:** inline JPEG parts, as sent to every model, at ``media_resolution`` HIGH (1,120
  tokens per image on Gemini 3 and 4, the level Google recommends for images).
- **Thinking:** ``thinking_level`` from ``--vlm-effort`` (``low`` by default, as for Claude);
  ``max_output_tokens`` counts thinking tokens, like Claude's ``max_tokens``. Sampling settings
  stay at the API defaults (Gemini 3.5 and later ignore them anyway).
- **One call, one answer:** automatic continuation off.
- **Retries:** the SDK's are off (``HttpRetryOptions(attempts=1)``); ``vivid2.vlm.retry``
  retries with the mission clock held.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from vivid2.stack.base import UsageStats
from vivid2.vlm.base import ImageInput, VLMError, VLMProvider, image_bytes, price_key
from vivid2.vlm.retry import TransientVLMError, call_with_retries, is_transient_status, retry_after_s

# USD per 1M tokens (input, cached input, output incl. thinking): paid tier, Standard, prompts up
# to 200K tokens, from ai.google.dev/gemini-api/docs/pricing on 2026-12-28. Used only for the cost
# column of reports. PRICE_CHANGES: announced prices from a date on (UTC).
PRICES = {
    "gemini-4-carbon": (4.00, 0.20, 20.00),
    "gemini-4-neon": (3.00, 0.15, 15.00),
    "gemini-4-hydrogen": (1.50, 0.075, 7.50),
    "gemini-helium": (1.50, 0.075, 7.50),
    "gemini-3.8-flash": (0.75, 0.075, 3.75),
    "gemini-3.6-flash": (0.75, 0.075, 3.75),
    "gemini-3.1-pro-preview": (2.00, 0.20, 12.00),
    "gemini-3-flash-preview": (0.50, 0.05, 3.00),
}
PRICE_CHANGES = {
    "gemini-3.8-flash": [("2027-01-01", (1.50, 0.15, 7.50))],
    "gemini-3.6-flash": [("2027-01-01", (1.50, 0.15, 7.50))],
}
DEFAULT_MODEL = "gemini-4-carbon"

# Finish reasons that mean the model declined (a refusal, scored as an abstention like Claude's).
_BLOCKED = {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "LANGUAGE", "IMAGE_SAFETY",
            "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION", "MODEL_ARMOR"}


def prices_on(model: str, day: Optional[dt.date] = None) -> Optional[Tuple[float, float, float]]:
    """The model's prices on ``day`` (UTC today by default), with any announced change applied."""
    key = price_key(PRICES, model)
    if key is None:
        return None
    base = PRICES[key]
    day = day or dt.datetime.now(dt.timezone.utc).date()
    for since, p in PRICE_CHANGES.get(key, []):
        if day >= dt.date.fromisoformat(since):
            base = p
    return base


def _retry_delay_s(e: Any) -> Optional[float]:
    """Retry-After, or the RetryInfo ``retryDelay`` ("30s") in the error body."""
    s = retry_after_s(getattr(getattr(e, "response", None), "headers", None))
    if s is not None:
        return s
    m = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", str(getattr(e, "details", "")))
    return float(m.group(1)) if m else None


def api_error(e: BaseException) -> VLMError:
    """A google-genai exception as a VLMError; TransientVLMError if retrying may help."""
    from google.genai import errors

    if isinstance(e, errors.APIError):
        msg = f"API error {e.code} {e.status or ''}: {e.message or e}".replace("  ", " ")
        if e.code == 429 and "PerDay" in str(e.details):
            return VLMError(msg)  # a daily quota: waiting minutes will not help
        headers = getattr(getattr(e, "response", None), "headers", None)
        if isinstance(e.code, int) and is_transient_status(e.code, headers):
            return TransientVLMError(msg, _retry_delay_s(e))
        return VLMError(msg)
    mod = type(e).__module__ or ""
    if isinstance(e, (ConnectionError, TimeoutError)) or mod.startswith(("httpx", "httpcore", "aiohttp")):
        return TransientVLMError(f"connection error: {type(e).__name__}: {e}")
    return VLMError(f"{type(e).__name__}: {e}")


class GeminiVLM(VLMProvider):
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        effort: str = "low",
        max_tokens: int = 16000,  # max_output_tokens: thinking counts, as Claude's does
        max_image_side: int = 1024,  # for raw arrays only: JPEG bytes are sent as they are
        media_resolution: str = "high",
        timeout_s: float = 60.0,
        api_key: Optional[str] = None,
    ):
        from google import genai  # optional dependency: pip install vivid2[gemini]
        from google.genai import types

        self._types = types
        # The SDK's enums accept unknown values (with a warning): check against their members.
        levels = {m.value: m for m in types.ThinkingLevel if m.name != "THINKING_LEVEL_UNSPECIFIED"}
        if effort.upper() not in levels:
            raise ValueError(f"effort {effort!r}: this google-genai offers thinking levels "
                             f"{[v.lower() for v in levels]}")
        self._level = levels[effort.upper()]
        resolutions = {m.value: m for m in types.MediaResolution}
        key = f"MEDIA_RESOLUTION_{media_resolution.upper()}"
        if key not in resolutions or media_resolution.lower() == "unspecified":
            raise ValueError("media_resolution must be low, medium or high")
        self._resolution = resolutions[key]
        self.client = genai.Client(api_key=api_key, http_options=types.HttpOptions(
            timeout=int(timeout_s * 1000),  # milliseconds
            retry_options=types.HttpRetryOptions(attempts=1)))  # retried by vivid2.vlm.retry, clock held
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.max_image_side = max_image_side
        self.media_resolution = media_resolution

    def fingerprint(self) -> Dict[str, Any]:
        return {**super().fingerprint(), "effort": self.effort, "max_tokens": self.max_tokens,
                "max_image_side": self.max_image_side, "media_resolution": self.media_resolution}

    def query(
        self,
        images: List[ImageInput],
        prompt: str,
        schema: Dict[str, Any],
        system: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], UsageStats]:
        types = self._types
        contents: List[Any] = [types.Part.from_bytes(data=image_bytes(img, self.max_image_side), mime_type="image/jpeg")
                               for img in images]
        contents.append(prompt)
        config = types.GenerateContentConfig(
            system_instruction=system or None,
            response_mime_type="application/json",
            response_json_schema=schema,
            thinking_config=types.ThinkingConfig(thinking_level=self._level),
            media_resolution=self._resolution,
            max_output_tokens=self.max_tokens,
            automatic_continuation=False,
        )
        return call_with_retries(lambda: self._attempt(contents, config))

    def _attempt(self, contents: List[Any], config: Any) -> Tuple[Dict[str, Any], UsageStats]:
        """One API call; an error worth retrying raises TransientVLMError."""
        t0 = time.perf_counter()
        try:
            resp = self.client.models.generate_content(model=self.model, contents=contents, config=config)
        except Exception as e:
            raise api_error(e) from e
        latency = time.perf_counter() - t0

        served = getattr(resp, "model_version", None) or self.model
        u = resp.usage_metadata
        prompt_tokens = getattr(u, "prompt_token_count", 0) or 0
        cached = getattr(u, "cached_content_token_count", 0) or 0
        out_tokens = (getattr(u, "candidates_token_count", 0) or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
        usage = UsageStats(latency_s=latency, input_tokens=prompt_tokens, output_tokens=out_tokens, model=served)
        pin, pcache, pout = prices_on(served) or prices_on(self.model) or (0.0, 0.0, 0.0)
        usage.cost_usd = ((prompt_tokens - cached) * pin + cached * pcache + out_tokens * pout) / 1e6

        block = getattr(getattr(resp, "prompt_feedback", None), "block_reason", None)
        if block:
            raise VLMError(f"refused: prompt blocked ({getattr(block, 'name', block)})")
        if not resp.candidates:
            raise VLMError("no candidates in response")
        finish = getattr(resp.candidates[0].finish_reason, "name", None) or str(resp.candidates[0].finish_reason)
        if finish == "MAX_TOKENS":
            raise VLMError("response truncated at max_output_tokens")
        if finish in _BLOCKED:
            raise VLMError(f"refused: {finish}")
        if finish not in ("STOP", "FINISH_REASON_UNSPECIFIED", "None"):
            raise VLMError(f"response ended: {finish}")
        text = resp.text
        if not text:
            raise VLMError("no text in response")
        try:
            out = json.loads(text)
        except json.JSONDecodeError as e:
            raise VLMError(f"invalid JSON in reply: {text[:200]!r}") from e
        if not isinstance(out, dict):
            raise VLMError(f"reply is not a JSON object: {text[:200]!r}")
        return out, usage
