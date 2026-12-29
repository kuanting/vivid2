"""A busy API costs no mission time and loses no answer: retries with the clock held (vivid2.vlm.retry),
and the OpenAI and Gemini providers set up like Claude's."""
import asyncio
import datetime as dt
import json
from types import SimpleNamespace

import numpy as np
import pytest

from vivid2.stack.base import UsageStats
from vivid2.team_runtime import ClockState, PauseLedger
from vivid2.vlm import retry
from vivid2.vlm.base import VLMError, encode_jpeg_bytes, price_for

JPEG = encode_jpeg_bytes(np.zeros((8, 8, 3), np.uint8))
from vivid2.vlm.retry import (HOLD_OWNER, APIUnavailable, RetryPolicy, ThinkCall, TransientVLMError, call_with_retries,
                              clock_hold, is_transient_status, retry_after_s)


class FakeTime:
    """Wall time that moves only when the code sleeps or an attempt takes time."""

    def __init__(self):
        self.t = 100.0
        self.sleeps = []

    def sleep(self, s):
        self.sleeps.append(round(s, 3))
        self.t += s

    def now(self):
        return self.t


@pytest.fixture
def clock(monkeypatch):
    ft = FakeTime()
    monkeypatch.setattr(retry, "_sleep", ft.sleep)
    monkeypatch.setattr(retry, "_now", ft.now)
    monkeypatch.setattr(retry.random, "uniform", lambda a, b: 1.0)  # no jitter
    return ft


class Hold:
    def __init__(self, can=True):
        self.can = can
        self.events = []

    def hold(self, owner):
        self.events.append(("hold", owner))
        return "token" if self.can else None

    def release(self, token, info):
        self.events.append(("release", token, info))


def attempts(ft, script):
    """An attempt function playing ``script``: (seconds it takes, exception or None)."""
    calls = []

    def attempt():
        took, err = script[len(calls)]
        calls.append(took)
        ft.t += took
        if err is not None:
            raise err
        return {"ok": True}, UsageStats(latency_s=took, input_tokens=10, output_tokens=5, cost_usd=0.01)

    return attempt, calls


def test_an_answer_at_once_needs_no_hold(clock):
    attempt, calls = attempts(clock, [(3.0, None)])
    h = Hold()
    with clock_hold(h):
        out, usage = call_with_retries(attempt)
    assert out == {"ok": True} and usage.retries == 0 and h.events == [] and clock.sleeps == []


def test_a_rate_limit_is_waited_out_with_the_clock_held_and_the_answer_charged_in_full(clock):
    attempt, calls = attempts(clock, [(0.5, TransientVLMError("429")), (0.4, TransientVLMError("529")),
                                      (6.0, None)])
    h = Hold()
    token = HOLD_OWNER.set("Drone2")
    try:
        with clock_hold(h):
            out, usage = call_with_retries(attempt)
    finally:
        HOLD_OWNER.reset(token)
    assert out == {"ok": True} and len(calls) == 3
    assert usage.retries == 2 and usage.retry_wait_s == pytest.approx(6.0) and usage.latency_s == 6.0
    # backoff 2 s then 4 s while held; then, clock running, the answer's 6 s less the first attempt's 0.5 s
    assert clock.sleeps == [2.0, 4.0, 5.5]
    assert h.events[0] == ("hold", "Drone2")
    kind, tok, info = h.events[1]
    assert (kind, tok, info["attempts"], info["answered"]) == ("release", "token", 3, True)


def test_the_server_s_retry_after_is_honoured(clock):
    attempt, _ = attempts(clock, [(0.1, TransientVLMError("429", retry_after_s=9.0)), (1.0, None)])
    with clock_hold(Hold()):
        call_with_retries(attempt)
    assert clock.sleeps[0] == 9.0


def test_retries_that_run_out_lose_the_answer_to_the_api_and_release_the_clock(clock):
    attempt, calls = attempts(clock, [(0.1, TransientVLMError("overloaded"))] * 3)
    h = Hold()
    with clock_hold(h), pytest.raises(APIUnavailable, match="API unavailable after 3 attempts"):
        call_with_retries(attempt, RetryPolicy(attempts=3))
    assert len(calls) == 3 and h.events[-1][0] == "release" and h.events[-1][2]["answered"] is False
    assert isinstance(APIUnavailable("x"), VLMError)  # the stack sees an abstention


def test_the_total_wait_is_capped(clock):
    attempt, calls = attempts(clock, [(0.1, TransientVLMError("429"))] * 8)
    with clock_hold(Hold()), pytest.raises(APIUnavailable):
        call_with_retries(attempt, RetryPolicy(attempts=8, first_delay_s=2.0, max_wait_s=7.0))
    assert clock.sleeps == [2.0, 4.0] and len(calls) == 3  # the next wait (8 s) would pass 7 s


def test_a_real_error_is_not_retried_and_still_releases_the_clock(clock):
    attempt, calls = attempts(clock, [(0.1, TransientVLMError("429")), (0.2, VLMError("API error 400"))])
    h = Hold()
    with clock_hold(h), pytest.raises(VLMError, match="400"):
        call_with_retries(attempt)
    assert len(calls) == 2 and [e[0] for e in h.events] == ["hold", "release"]
    attempt, calls = attempts(clock, [(0.1, VLMError("refused"))])
    with clock_hold(h), pytest.raises(VLMError, match="refused"):
        call_with_retries(attempt)
    assert len(calls) == 1


def test_without_a_held_clock_retries_just_wait(clock):
    attempt, _ = attempts(clock, [(0.5, TransientVLMError("429")), (6.0, None)])
    _, usage = call_with_retries(attempt)  # offline: no clock hold installed
    assert clock.sleeps == [2.0] and usage.retries == 1
    attempt, _ = attempts(clock, [(0.5, TransientVLMError("429")), (6.0, None)])
    h = Hold(can=False)  # a clock that cannot pause: nothing to charge afterwards
    clock.sleeps.clear()
    with clock_hold(h):
        call_with_retries(attempt)
    assert clock.sleeps == [2.0] and h.events[1][1] is None


def test_retry_after_and_transient_status_follow_the_sdks():
    assert retry_after_s({"retry-after-ms": "1500"}) == 1.5
    assert retry_after_s({"retry-after": "7"}) == 7.0
    assert retry_after_s({"retry-after": "Wed, 21 Oct 2015 07:28:00 GMT"}) == 0.0  # in the past
    assert retry_after_s({}) is None and retry_after_s(None) is None
    assert all(is_transient_status(s) for s in (408, 409, 429, 500, 503, 529))
    assert not any(is_transient_status(s) for s in (400, 401, 403, 404, 413))
    assert not is_transient_status(429, {"x-should-retry": "false"})
    assert is_transient_status(400, {"x-should-retry": "true"})


# -- the runner's side: one clock for photos and holds -------------------------------------------------

class World:
    def __init__(self):
        self.calls = []

    def pause(self):
        self.calls.append("pause")

    def resume(self):
        self.calls.append("resume")


def test_a_photo_during_a_hold_does_not_restart_the_clock():
    w, c = World(), ClockState(0)
    assert c.hold(w)
    c.photo_pause(w)
    c.photo_resume(w)  # the hold still has the clock
    assert w.calls == ["pause", "pause"]
    c.unhold(w)
    assert w.calls == ["pause", "pause", "resume"]


def test_a_hold_during_a_photo_keeps_the_clock_until_both_end():
    w, c = World(), ClockState(0)
    c.photo_pause(w)
    assert c.hold(w)  # already paused: no second pause request
    c.unhold(w)
    assert w.calls == ["pause"]
    c.photo_resume(w)
    assert w.calls == ["pause", "resume"]


def test_a_clock_that_cannot_pause_is_not_held():
    w, c = World(), ClockState(0)
    c.pause_to_record = False
    assert not c.hold(w) and w.calls == []


def test_a_gimbal_command_waits_for_a_hold_to_end():
    w, c = World(), ClockState(0)
    c.hold(w)
    order = []

    async def main():
        async def command():
            async with c.command():
                order.append("command")

        task = asyncio.ensure_future(command())
        await asyncio.sleep(0.15)
        order.append("unhold")
        c.unhold(w)
        await task

    asyncio.run(main())
    assert order == ["unhold", "command"]


def test_a_team_drone_is_not_charged_its_own_hold_but_others_are():
    led = PauseLedger()
    led.intervals = [(2.0, 3.0)]  # a photo batch
    led.holds = [(4.0, 8.0, "Drone1"), (2.5, 5.0, "Drone2")]
    # Drone1 thinking over [0, 10]: the batch (1 s) and Drone2's hold, less its own hold: [2, 4) = 2 s
    assert led.overlap(0.0, 10.0, exclude="Drone1") == pytest.approx(2.0)
    # Drone2: the batch and Drone1's hold, less its own: [2, 2.5) + [5, 8) = 3.5 s
    assert led.overlap(0.0, 10.0, exclude="Drone2") == pytest.approx(3.5)
    # anyone else: the union of all of it, [2, 8) = 6 s
    assert led.overlap(0.0, 10.0) == pytest.approx(6.0)


def test_run_clock_hold_logs_each_hold_and_counts_lost_answers(tmp_path):
    from vivid2.recorder import Recorder, RunLog
    from vivid2.runner import RunClockHold

    w, c, rec = World(), ClockState(0), Recorder(tmp_path / "r")
    h = RunClockHold(w, c, rec)
    call = ThinkCall("Drone1")
    tok = h.hold(call)
    h.release(tok, {"attempts": 3, "waited_s": 6.0, "answered": True, "error": "429"})
    assert c.pauses == 1 and not c.is_paused() and call.held_s() < 0.05
    h.release(h.hold(None), {"attempts": 8, "waited_s": 600.0, "answered": False, "error": "529"})
    rec.close()
    assert w.calls == ["pause", "resume", "pause", "resume"]
    r = h.record()
    assert (r["calls_retried"], r["retries"], r["gave_up"], r["not_held"]) == (2, 9, 1, 0)
    events = RunLog.load(tmp_path / "r")["events"]
    assert [(e["kind"], e["held"], e["attempts"]) for e in events] == [("api_hold", True, 3), ("api_hold", True, 8)]


def test_a_call_s_own_holds_count_once_when_its_threads_hold_together(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(retry.time, "monotonic", lambda: now[0])
    call = ThinkCall("Drone1")
    call.hold_started()
    now[0] = 1.0
    call.hold_started()
    now[0] = 3.0
    call.hold_ended()
    assert call.held_s() == 3.0  # still held by the first
    now[0] = 4.0
    call.hold_ended()
    now[0] = 9.0
    assert call.held_s() == 4.0


# -- providers ---------------------------------------------------------------------------------------

def test_prices_match_dated_snapshots_but_not_other_models():
    table = {"gpt-6.2-sol": (2.0, 0.1, 10.0), "gpt-5.4": (2.5, 0.25, 15.0), "gpt-5.4-mini": (0.75, 0.075, 4.5)}
    assert price_for(table, "gpt-6.2-sol-2026-11-20") == (2.0, 0.1, 10.0)
    assert price_for(table, "gpt-5.4-mini-2026-03-17") == (0.75, 0.075, 4.5)
    assert price_for(table, "gpt-6.2-sol-pro") is None
    assert price_for(table, "unknown", "gpt-5.4") == (2.5, 0.25, 15.0)


def test_strict_schema_closes_objects_and_makes_optional_fields_nullable():
    from vivid2.vlm.openai_provider import drop_added_nulls, strict_schema

    loose = {"type": "object", "properties": {
        "a": {"type": "string"}, "b": {"type": "number"}, "c": {"type": "string", "enum": ["x", "y"]},
        "d": {"type": "array", "items": {"type": "object", "properties": {"e": {"type": "integer"}}}}},
        "required": ["a"]}
    s = strict_schema(loose)
    assert s["additionalProperties"] is False and s["required"] == ["a", "b", "c", "d"]
    assert s["properties"]["b"]["type"] == ["number", "null"] and s["properties"]["c"]["enum"] == ["x", "y", None]
    inner = s["properties"]["d"]["items"]
    assert inner["additionalProperties"] is False and inner["properties"]["e"]["type"] == ["integer", "null"]
    assert loose["required"] == ["a"]  # the caller's schema is untouched
    reply = {"a": "hi", "b": None, "c": "x", "d": [{"e": None}]}
    assert drop_added_nulls(reply, loose) == {"a": "hi", "c": "x", "d": [{}]}
    from vivid2.stack.reference.reasoners import ASSESSMENT_SCHEMA
    assert strict_schema(ASSESSMENT_SCHEMA) == ASSESSMENT_SCHEMA  # the reference schemas are strict already


def _openai_status_error(openai, cls, status, code=None, headers=None):
    import httpx2

    req = httpx2.Request("POST", "https://api.openai.com/v1/responses")
    resp = httpx2.Response(status, request=req, headers=headers or {})
    return cls("boom", response=resp, body={"code": code} if code else None)


def test_openai_provider_request_and_reply(monkeypatch):
    openai = pytest.importorskip("openai")
    from vivid2.vlm.openai_provider import OpenAIVLM, api_error

    monkeypatch.setenv("OPENAI_API_KEY", "test")
    vlm = OpenAIVLM(model="gpt-6.2-sol")
    assert vlm.client.max_retries == 0
    sent = {}

    def create(**kw):
        sent.update(kw)
        return SimpleNamespace(
            model="gpt-6.2-sol-2026-11-20", status="completed", output=[], output_text=json.dumps({"ok": 1}),
            usage=SimpleNamespace(input_tokens=1000, output_tokens=200,
                                  input_tokens_details=SimpleNamespace(cached_tokens=400)))

    vlm.client = SimpleNamespace(responses=SimpleNamespace(create=create))
    out, usage = vlm.query([JPEG], "find people", {"type": "object", "properties": {"ok": {"type": "integer"}},
                                                              "required": ["ok"], "additionalProperties": False}, "sys")
    assert out == {"ok": 1} and usage.model == "gpt-6.2-sol-2026-11-20"
    assert usage.cost_usd == pytest.approx((600 * 2.0 + 400 * 0.1 + 200 * 10.0) / 1e6)
    image, text = sent["input"][0]["content"]
    assert image["type"] == "input_image" and image["detail"] == "high" and image["image_url"].startswith(
        "data:image/jpeg;base64,")
    assert text == {"type": "input_text", "text": "find people"}
    assert sent["store"] is False and sent["reasoning"] == {"effort": "low"} and sent["instructions"] == "sys"
    assert sent["text"]["format"]["strict"] is True and sent["max_output_tokens"] == 16000

    assert isinstance(api_error(_openai_status_error(openai, openai.RateLimitError, 429, headers={"retry-after": "3"})),
                      TransientVLMError)
    assert api_error(_openai_status_error(openai, openai.RateLimitError, 429)).retry_after_s is None
    quota = api_error(_openai_status_error(openai, openai.RateLimitError, 429, code="insufficient_quota"))
    assert isinstance(quota, VLMError) and not isinstance(quota, TransientVLMError)
    assert isinstance(api_error(_openai_status_error(openai, openai.InternalServerError, 503)), TransientVLMError)
    assert not isinstance(api_error(_openai_status_error(openai, openai.BadRequestError, 400)), TransientVLMError)


def test_openai_provider_turns_unfinished_replies_into_abstentions(monkeypatch):
    pytest.importorskip("openai")
    from vivid2.vlm.openai_provider import OpenAIVLM

    monkeypatch.setenv("OPENAI_API_KEY", "test")
    vlm = OpenAIVLM()
    usage = SimpleNamespace(input_tokens=1, output_tokens=1, input_tokens_details=None)
    replies = [
        (SimpleNamespace(model="m", status="incomplete", incomplete_details=SimpleNamespace(reason="max_output_tokens"),
                         output=[], output_text="", usage=usage), "truncated"),
        (SimpleNamespace(model="m", status="completed", output_text="", usage=usage,
                         output=[SimpleNamespace(content=[SimpleNamespace(type="refusal", refusal="no")])]), "refused"),
        (SimpleNamespace(model="m", status="completed", output=[], output_text="not json", usage=usage), "invalid JSON"),
    ]
    for resp, msg in replies:
        vlm.client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kw: resp))
        with pytest.raises(VLMError, match=msg):
            vlm.query([JPEG], "p", {"type": "object", "properties": {}})


def test_gemini_provider_request_and_reply(monkeypatch):
    pytest.importorskip("google.genai")
    from google.genai import types

    from vivid2.vlm.gemini_provider import GeminiVLM

    vlm = GeminiVLM(model="gemini-4-carbon", api_key="test")
    sent = {}

    def generate_content(model, contents, config):
        sent.update(model=model, contents=contents, config=config)
        return SimpleNamespace(
            model_version="gemini-4-carbon-001", prompt_feedback=None, text=json.dumps({"ok": 1}),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
            usage_metadata=SimpleNamespace(prompt_token_count=1500, cached_content_token_count=500,
                                           candidates_token_count=100, thoughts_token_count=300))

    vlm.client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    schema = {"type": "object", "properties": {"ok": {"type": "integer"}}, "required": ["ok"]}
    out, usage = vlm.query([JPEG], "find people", schema, "sys")
    assert out == {"ok": 1} and usage.output_tokens == 400 and usage.model == "gemini-4-carbon-001"
    assert usage.cost_usd == pytest.approx((1000 * 4.0 + 500 * 0.2 + 400 * 20.0) / 1e6)
    cfg = sent["config"]
    assert cfg.response_json_schema == schema and cfg.response_mime_type == "application/json"
    assert cfg.thinking_config.thinking_level == types.ThinkingLevel.LOW
    assert cfg.media_resolution == types.MediaResolution.MEDIA_RESOLUTION_HIGH
    assert cfg.automatic_continuation is False and cfg.system_instruction == "sys" and cfg.max_output_tokens == 16000
    assert sent["contents"][0].inline_data.mime_type == "image/jpeg" and sent["contents"][-1] == "find people"


def test_gemini_client_retries_are_off_and_errors_classified():
    pytest.importorskip("google.genai")
    from google.genai import errors

    from vivid2.vlm.gemini_provider import GeminiVLM, api_error, prices_on

    vlm = GeminiVLM(api_key="test")
    assert vlm.client._api_client._http_options.retry_options.attempts == 1
    busy = errors.APIError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "slow down",
                                           "details": [{"retryDelay": "12s"}]}})
    e = api_error(busy)
    assert isinstance(e, TransientVLMError) and e.retry_after_s == 12.0
    daily = errors.APIError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota",
                                            "details": [{"quotaId": "GenerateRequestsPerDayPerProject"}]}})
    assert not isinstance(api_error(daily), TransientVLMError)
    assert isinstance(api_error(errors.APIError(503, {"error": {"code": 503, "message": "x"}})), TransientVLMError)
    assert not isinstance(api_error(errors.APIError(400, {"error": {"code": 400, "message": "x"}})), TransientVLMError)
    assert isinstance(api_error(TimeoutError("read")), TransientVLMError)
    # announced price changes apply from their date on
    assert prices_on("gemini-3.8-flash", dt.date(2026, 12, 31)) == (0.75, 0.075, 3.75)
    assert prices_on("gemini-3.8-flash", dt.date(2027, 1, 1)) == (1.50, 0.15, 7.50)
    assert prices_on("gemini-4-carbon-001") == (4.00, 0.20, 20.00) and prices_on("nope") is None


def test_gemini_rejects_a_thinking_level_it_does_not_know():
    pytest.importorskip("google.genai")
    from vivid2.vlm.gemini_provider import GeminiVLM

    with pytest.raises(ValueError, match="thinking levels"):
        GeminiVLM(api_key="test", effort="max")


def test_claude_provider_retries_itself(monkeypatch, clock):
    anthropic = pytest.importorskip("anthropic")
    import httpx2

    from vivid2.vlm.anthropic_provider import AnthropicVLM

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    vlm = AnthropicVLM(model="claude-opus-5-6", fallbacks=False)
    assert vlm.client.max_retries == 0
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    calls = []

    def create(**kw):
        calls.append(kw)
        if len(calls) == 1:
            raise anthropic.RateLimitError("busy", response=httpx2.Response(429, request=req,
                                                                             headers={"retry-after": "5"}), body=None)
        return SimpleNamespace(model="claude-opus-5-6", stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=1000, output_tokens=100),
                               content=[SimpleNamespace(type="text", text='{"ok": 1}')])

    vlm.client = SimpleNamespace(messages=SimpleNamespace(create=create))
    out, usage = vlm.query([JPEG], "p", {"type": "object"})
    assert out == {"ok": 1} and usage.retries == 1 and clock.sleeps[0] == 5.0 and len(calls) == 2
    assert usage.cost_usd == pytest.approx((1000 * 4.0 + 100 * 20.0) / 1e6)


def test_make_vlm_builds_each_provider(monkeypatch):
    from vivid2.registry import make_vlm, vlm_agent_name

    if pytest.importorskip("openai"):
        monkeypatch.setenv("OPENAI_API_KEY", "test")
        v = make_vlm({"vlm": "openai", "vlm_model": "gpt-6-luna", "vlm_effort": "medium"})
        assert (type(v).__name__, v.model, v.effort) == ("OpenAIVLM", "gpt-6-luna", "medium")
        assert vlm_agent_name("vlm", v) == "vlm-gpt-6-luna"
    pytest.importorskip("google.genai")
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    v = make_vlm({"vlm": "gemini"})
    assert (type(v).__name__, v.model, v.effort) == ("GeminiVLM", "gemini-4-carbon", "low")
