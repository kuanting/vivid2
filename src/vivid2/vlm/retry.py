"""Retries for a busy or failing API, with the mission clock held.

Thinking takes mission time (``MissionContext.think``): the drone flies on while the model
answers. A rate limit, an overloaded server or a dropped connection is the provider's problem,
not the model's, and how often it happens depends on the account and the hour. So it must not
cost mission time, and it must not lose the answer.

The SDKs' own retries are off (they would wait with the clock running). A provider raises
``TransientVLMError`` for an error worth retrying, and ``call_with_retries`` retries it:

1. The first attempt runs with the clock running, as every call does.
2. When it fails, the runner's clock hold (``clock_hold``) pauses the simulator. The backoff and
   the later attempts take no mission time.
3. When an attempt answers, the clock runs again, and the call waits out that attempt's own
   latency, less the first attempt's time (already charged), with the clock running. So the
   answer arrives the same mission time after the call as if the API had answered at once.
4. If retries run out, ``APIUnavailable`` (a ``VLMError``) is raised: the stack treats it as an
   abstention, and the runner records it, so the run can be retried instead of scored
   (``meta.json`` ``api``).

Without a clock hold (offline evaluation, tests, a clock that cannot pause) retries simply wait.
Retry settings never change an answer, so they are not part of a provider's fingerprint.
"""
from __future__ import annotations

import contextlib
import contextvars
import email.utils
import random
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, Mapping, Optional, Protocol, Tuple

from vivid2.stack.base import UsageStats
from vivid2.vlm.base import VLMError

class ThinkCall:
    """One ``think`` call of a drone, and how long that call itself has held the clock.

    A call is not charged for its own hold, only for its answer's latency. Another call's hold, even
    of the same drone (a mapper beside the person search), does not excuse it. The call's threads
    (tiles asked in parallel) may hold at the same time: that time counts once.
    """

    def __init__(self, drone: Optional[str] = None):
        self.drone = drone
        self._lock = threading.Lock()
        self._open = 0
        self._since = 0.0
        self._total = 0.0

    def hold_started(self) -> None:
        with self._lock:
            if not self._open:
                self._since = time.monotonic()
            self._open += 1

    def hold_ended(self) -> None:
        with self._lock:
            self._open -= 1
            if not self._open:
                self._total += time.monotonic() - self._since

    def held_s(self) -> float:
        with self._lock:
            return self._total + (time.monotonic() - self._since if self._open else 0.0)


# The ``think`` call a model is asked in, set by the runner's ``think`` (copied into its worker thread).
HOLD_OWNER: contextvars.ContextVar[Optional[ThinkCall]] = contextvars.ContextVar("vivid2_hold_owner", default=None)


class TransientVLMError(VLMError):
    """The API failed, not the model (rate limit, overload, server error, lost connection): retry it."""

    def __init__(self, message: str, retry_after_s: Optional[float] = None):
        super().__init__(message)
        self.retry_after_s = retry_after_s


class APIUnavailable(VLMError):
    """Retries ran out: the answer was lost to the API, not to the model."""


@dataclass(frozen=True)
class RetryPolicy:
    attempts: int = 8           # including the first
    first_delay_s: float = 2.0  # then doubling, with +-25 % jitter
    max_delay_s: float = 60.0   # one wait, unless the server asks for longer (Retry-After)
    max_wait_s: float = 600.0   # all waits of one call together

    def delay_s(self, retry: int, retry_after_s: Optional[float] = None) -> float:
        d = min(self.max_delay_s, self.first_delay_s * 2 ** (retry - 1)) * random.uniform(0.75, 1.25)
        if retry_after_s is not None and retry_after_s > d:
            d = float(retry_after_s)
        return d


DEFAULT_POLICY = RetryPolicy()


class ClockHold(Protocol):
    """The runner's handle on the run's clock (``runner.RunClockHold``); methods are called from worker threads."""

    def hold(self, owner: Optional[ThinkCall]) -> Any:
        """Pause the clock; a token for ``release``, or None if the clock cannot be held."""

    def release(self, token: Any, info: Dict[str, Any]) -> None:
        """End a hold (``token`` may be None: it was never held). ``info`` says how the call went."""


_hold: Optional[ClockHold] = None
_hold_lock = threading.Lock()


@contextlib.contextmanager
def clock_hold(hold: Optional[ClockHold]) -> Iterator[None]:
    """Install the run's clock hold for the duration of a run (one run at a time per process)."""
    global _hold
    with _hold_lock:
        prev, _hold = _hold, hold
    try:
        yield
    finally:
        with _hold_lock:
            _hold = prev


def retry_after_s(headers: Optional[Mapping[str, str]]) -> Optional[float]:
    """Seconds a server asks to wait: ``retry-after-ms``, or ``retry-after`` in seconds or as an HTTP date."""
    if not headers:
        return None
    try:
        return float(headers.get("retry-after-ms")) / 1000.0
    except (TypeError, ValueError):
        pass
    value = headers.get("retry-after")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        pass
    date = email.utils.parsedate_tz(value)
    return max(0.0, email.utils.mktime_tz(date) - time.time()) if date else None


def is_transient_status(status: int, headers: Optional[Mapping[str, str]] = None) -> bool:
    """The SDKs' own rule: retry 408, 409, 429 and 5xx, unless the server says ``x-should-retry``."""
    flag = (headers or {}).get("x-should-retry")
    if flag in ("true", "false"):
        return flag == "true"
    return status in (408, 409, 429) or status >= 500


_sleep = time.sleep  # module-level, so tests can replace them
_now = time.monotonic


def call_with_retries(attempt: Callable[[], Tuple[Dict[str, Any], UsageStats]],
                      policy: RetryPolicy = DEFAULT_POLICY) -> Tuple[Dict[str, Any], UsageStats]:
    """``attempt()`` until it answers (module docstring). Its ``UsageStats.latency_s`` must be its own time."""
    sleep, now = _sleep, _now
    t0 = now()
    try:
        return attempt()
    except TransientVLMError as e:
        err = e
    first_s = now() - t0
    hold = _hold
    token = None
    if hold is not None:
        try:
            token = hold.hold(HOLD_OWNER.get())
        except Exception:
            token = None
    tries, waited = 1, 0.0
    usage: Optional[UsageStats] = None
    out: Dict[str, Any] = {}
    try:
        while tries < policy.attempts:
            d = policy.delay_s(tries, err.retry_after_s)
            if waited + d > policy.max_wait_s:
                break
            sleep(d)
            waited += d
            tries += 1
            try:
                out, usage = attempt()
                break
            except TransientVLMError as e:
                err = e
    finally:
        if hold is not None:
            info = {"attempts": tries, "waited_s": round(waited, 3), "first_s": round(first_s, 3),
                    "answered": usage is not None, "error": str(err)[:300]}
            with contextlib.suppress(Exception):
                hold.release(token, info)
    if usage is None:
        raise APIUnavailable(f"API unavailable after {tries} attempts over {waited:.0f} s: {err}") from err
    if token is not None:
        # The answering attempt ran with the clock held: charge its thinking time now, clock running.
        sleep(max(0.0, usage.latency_s - first_s))
    usage.retries = tries - 1
    usage.retry_wait_s = round(waited, 3)
    return out, usage
