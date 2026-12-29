"""OpenAI (GPT) VLM provider, through the Responses API.

Credentials resolve the standard SDK way (``OPENAI_API_KEY``). Set up to match the Claude
provider wherever the APIs allow, so the models are compared on the same footing:

- **Structured output:** ``text.format`` json_schema with ``strict: true``, so the reply is valid
  JSON for the schema (Claude: ``output_config.format``). Strict mode needs every property
  required and ``additionalProperties: false`` on every object; ``strict_schema`` adds both to a
  looser schema (an optional property becomes required but nullable, and a null answer for it is
  dropped). The reference stacks' schemas are strict already.
- **Images:** base64 JPEG, as sent to every model, with ``detail: "high"`` (up to 2048 px and
  2,500 patches of 32 px), so every image VIVID 2 sends (at most 1568 px) reaches the model
  at its full resolution.
- **Thinking:** ``reasoning.effort`` from ``--vlm-effort`` (``low`` by default, as for Claude);
  ``max_output_tokens`` counts reasoning tokens, like Claude's ``max_tokens``. Sampling settings
  stay at the API defaults.
- **Not stored:** ``store=False``, so OpenAI keeps no copy of the photos (hidden test missions).
- **Retries:** the SDK's are off; ``vivid2.vlm.retry`` retries with the mission clock held.
"""
from __future__ import annotations

import copy
import json
import time
from typing import Any, Dict, List, Optional, Tuple

from vivid2.stack.base import UsageStats
from vivid2.vlm.base import ImageInput, VLMError, VLMProvider, encode_jpeg, price_for
from vivid2.vlm.retry import TransientVLMError, call_with_retries, is_transient_status, retry_after_s

# USD per 1M tokens (input, cached input, output): standard tier, short context (up to 272K input
# tokens), from developers.openai.com/api/docs/pricing on 2026-12-28. Used only for the cost
# column of reports; reasoning tokens bill as output.
PRICES = {
    "gpt-6.3-astra": (8.00, 0.40, 40.00),
    "gpt-6.2-astra": (8.00, 0.40, 40.00),
    "gpt-6-astra": (10.00, 1.00, 50.00),
    "gpt-6.2-sol": (2.00, 0.10, 10.00),
    "gpt-6.1-sol": (2.00, 0.10, 10.00),
    "gpt-6-sol": (2.00, 0.20, 10.00),
    "gpt-6.1-terra": (1.00, 0.05, 5.00),
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-5.6-sol": (5.00, 0.50, 30.00),
    "gpt-5.6-terra": (2.00, 0.20, 12.00),
    "gpt-5.6-luna": (0.20, 0.02, 1.20),
    "gpt-5.5": (5.00, 0.50, 30.00),
    "gpt-5.4": (2.50, 0.25, 15.00),
    "gpt-5.4-mini": (0.75, 0.075, 4.50),
}
DEFAULT_MODEL = "gpt-6.3-astra"

# 429s that waiting will not fix: the account is out of credit or over its spend limit.
_NOT_RETRYABLE_CODES = {"insufficient_quota", "credit_balance_exhausted", "project_spend_limit_exceeded",
                        "billing_hard_limit_reached"}


def api_error(e: BaseException) -> VLMError:
    """An OpenAI SDK exception as a VLMError; TransientVLMError if retrying may help."""
    import openai

    if isinstance(e, openai.APIStatusError):
        msg = f"API error {e.status_code}: {e.message}"
        headers = getattr(e.response, "headers", None)
        if getattr(e, "code", None) in _NOT_RETRYABLE_CODES:
            return VLMError(msg)
        if is_transient_status(e.status_code, headers):
            return TransientVLMError(msg, retry_after_s(headers))
        return VLMError(msg)
    if isinstance(e, openai.APIConnectionError):  # incl. APITimeoutError
        return TransientVLMError(f"connection error: {e}")
    return VLMError(f"{type(e).__name__}: {e}")


def strict_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    """``schema`` as OpenAI's strict mode needs it: every object closed, every property required
    (an optional one made nullable). Already strict parts are left as they are."""
    node = copy.deepcopy(schema)

    def visit(n: Any) -> None:
        if not isinstance(n, dict):
            return
        props = n.get("properties")
        if n.get("type") == "object" or isinstance(props, dict):
            props = props or {}
            n.setdefault("additionalProperties", False)
            required = list(n.get("required", []))
            for k, p in props.items():
                if k not in required:
                    required.append(k)
                    props[k] = _nullable(p)
            n["required"] = required
        for key in ("properties", "$defs", "definitions"):
            for p in (n.get(key) or {}).values():
                visit(p)
        if isinstance(n.get("items"), dict):
            visit(n["items"])
        for key in ("anyOf", "oneOf", "prefixItems"):
            for p in n.get(key) or []:
                visit(p)

    visit(node)
    return node


def _nullable(p: Dict[str, Any]) -> Dict[str, Any]:
    p = dict(p)
    t = p.get("type")
    if isinstance(t, str):
        p["type"] = [t, "null"]
        if "enum" in p and None not in p["enum"]:
            p["enum"] = list(p["enum"]) + [None]
    elif isinstance(t, list):
        if "null" not in t:
            p["type"] = t + ["null"]
    else:
        p = {"anyOf": [p, {"type": "null"}]}
    return p


def drop_added_nulls(value: Any, schema: Dict[str, Any]) -> Any:
    """Undo ``strict_schema`` on a reply: a null for a property the original schema left optional is dropped."""
    if isinstance(value, dict) and isinstance(schema, dict):
        props = schema.get("properties") or {}
        required = set(schema.get("required", []))
        return {k: drop_added_nulls(v, props.get(k, {})) for k, v in value.items()
                if not (v is None and k in props and k not in required)}
    if isinstance(value, list) and isinstance(schema, dict) and isinstance(schema.get("items"), dict):
        return [drop_added_nulls(v, schema["items"]) for v in value]
    return value


class OpenAIVLM(VLMProvider):
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        effort: str = "low",
        max_tokens: int = 16000,  # max_output_tokens: reasoning counts, as Claude's thinking does
        max_image_side: int = 1024,  # for raw arrays only: JPEG bytes are sent as they are
        detail: str = "high",
        timeout_s: float = 60.0,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        from openai import OpenAI  # optional dependency: pip install vivid2[openai]

        if detail not in ("low", "high", "original", "auto"):
            raise ValueError("detail must be low, high, original or auto")
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_s,
                             max_retries=0)  # retried by vivid2.vlm.retry, with the clock held
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.max_image_side = max_image_side
        self.detail = detail

    def fingerprint(self) -> Dict[str, Any]:
        return {**super().fingerprint(), "effort": self.effort, "max_tokens": self.max_tokens,
                "max_image_side": self.max_image_side, "detail": self.detail}

    def query(
        self,
        images: List[ImageInput],
        prompt: str,
        schema: Dict[str, Any],
        system: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], UsageStats]:
        content: List[Dict[str, Any]] = []
        for img in images:
            data, _ = encode_jpeg(img, self.max_image_side)
            content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{data}",
                            "detail": self.detail})
        content.append({"type": "input_text", "text": prompt})
        kwargs: Dict[str, Any] = dict(
            model=self.model,
            input=[{"role": "user", "content": content}],
            text={"format": {"type": "json_schema", "name": "reply", "schema": strict_schema(schema),
                             "strict": True}},
            reasoning={"effort": self.effort},
            max_output_tokens=self.max_tokens,
            store=False,
        )
        if system:
            kwargs["instructions"] = system
        return call_with_retries(lambda: self._attempt(kwargs, schema))

    def _attempt(self, kwargs: Dict[str, Any], schema: Dict[str, Any]) -> Tuple[Dict[str, Any], UsageStats]:
        """One API call; an error worth retrying raises TransientVLMError."""
        t0 = time.perf_counter()
        try:
            resp = self.client.responses.create(**kwargs)
        except Exception as e:
            raise api_error(e) from e
        latency = time.perf_counter() - t0

        served = getattr(resp, "model", None) or self.model
        u = resp.usage
        inp = getattr(u, "input_tokens", 0) or 0
        cached = getattr(getattr(u, "input_tokens_details", None), "cached_tokens", 0) or 0
        out_tokens = getattr(u, "output_tokens", 0) or 0
        usage = UsageStats(latency_s=latency, input_tokens=inp, output_tokens=out_tokens, model=served)
        pin, pcache, pout = price_for(PRICES, served, self.model) or (0.0, 0.0, 0.0)
        usage.cost_usd = ((inp - cached) * pin + cached * pcache + out_tokens * pout) / 1e6

        if resp.status == "failed":
            err = getattr(resp, "error", None)
            code = getattr(err, "code", None)
            msg = f"response failed: {code}: {getattr(err, 'message', '')}"
            if code == "server_error":
                raise TransientVLMError(msg)
            raise VLMError(msg)
        if resp.status == "incomplete":
            reason = getattr(getattr(resp, "incomplete_details", None), "reason", None)
            if reason == "max_output_tokens":
                raise VLMError("response truncated at max_output_tokens")
            if reason == "content_filter":
                raise VLMError("refused: content filter")
            raise VLMError(f"response incomplete: {reason}")
        for item in resp.output or []:
            for part in getattr(item, "content", None) or []:
                if getattr(part, "type", None) == "refusal":
                    raise VLMError(f"refused: {getattr(part, 'refusal', '')}")
        text = resp.output_text
        if not text:
            raise VLMError("no text in response")
        try:
            out = json.loads(text)
        except json.JSONDecodeError as e:
            raise VLMError(f"invalid JSON in reply: {text[:200]!r}") from e
        return drop_added_nulls(out, schema), usage
