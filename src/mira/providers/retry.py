"""Bounded HTTP retry policy shared by code-hosting providers.

This module intentionally owns no client, pool, or cooldown. Providers keep
their existing ``httpx.AsyncClient`` scopes and call :func:`request_with_retry`
for individual reads; the decorator here only decides whether a single GET or
HEAD response may be sent again.

Exhaustion and budget exhaustion return the final response instead of raising,
so provider-specific status handling, error translation, and best-effort
fallbacks stay exactly where they were.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, ParamSpec, TypeVar, cast

import httpx
from tenacity import RetryCallState, retry, retry_if_result
from tenacity.stop import stop_base
from tenacity.wait import wait_base, wait_random_exponential

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
RETRY_BUDGET_SECONDS = 30.0
_FALLBACK_MAX_SECONDS = 4.0
_SAFE_METHODS = frozenset({"GET", "HEAD"})

P = ParamSpec("P")
R = TypeVar("R")


def _utcnow() -> datetime:
    return datetime.now(UTC)


def parse_retry_after(value: str | None, *, now: datetime) -> float | None:
    """Parse an HTTP ``Retry-After`` header into a nonnegative delay.

    Accepts either a non-negative number of seconds or an HTTP-date. Returns
    ``None`` when the value is absent, malformed, negative, or non-finite, so
    the caller can fall back to its normal backoff.
    """
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None

    try:
        seconds = float(text)
    except ValueError:
        try:
            target = parsedate_to_datetime(text)
        except (TypeError, ValueError, OverflowError):
            return None
        if target is None:
            return None
        if target.tzinfo is None:
            target = target.replace(tzinfo=UTC)
        try:
            remaining = (target - now).total_seconds()
        except (TypeError, OverflowError):
            return None
        return max(0.0, remaining)

    if seconds != seconds or seconds < 0:
        return None
    if math.isinf(seconds):
        # A literal "inf"/"infinity" is malformed, but an all-digit value that
        # overflows float is a valid unbounded instruction: stop, don't retry.
        if text.lower() in {"inf", "+inf", "infinity", "+infinity"}:
            return None
        return float("inf")
    return seconds


def _last_result(retry_state: RetryCallState) -> Any | None:
    outcome = retry_state.outcome
    if outcome is None or outcome.failed:
        return None
    return outcome.result()


def _header(result: object, name: str) -> str | None:
    headers = getattr(result, "headers", None)
    if headers is None:
        return None
    getter = getattr(headers, "get", None)
    if getter is not None:
        value = getter(name)
        if value is not None:
            return value
    # Plain mapping fallbacks (some transports/tests are not HTTPX headers).
    keys = getattr(headers, "keys", None)
    if keys is None:
        return None
    wanted = name.lower()
    for key in keys():
        if str(key).lower() == wanted:
            return headers[key]
    return None


def _is_rate_limited_read(result: object) -> bool:
    """True only for a rate-limited read; writes are never replayed."""
    if getattr(result, "status_code", None) != 429:
        return False
    method = getattr(getattr(result, "request", None), "method", "")
    return str(method).upper() in _SAFE_METHODS


def _final_response(retry_state: RetryCallState) -> httpx.Response:
    """Return the last response instead of leaking a Tenacity ``RetryError``."""
    outcome = retry_state.outcome
    if outcome is None:
        raise RuntimeError("retry finished without an outcome")
    if outcome.failed:
        exception = outcome.exception()
        if exception is not None:
            raise exception
        raise RuntimeError("retry finished with an unknown failure")
    response = outcome.result()
    if response is None:
        raise RuntimeError("retry finished without a response")
    return cast(httpx.Response, response)


class RetryAfterWait(wait_base):
    """Tenacity wait strategy that prefers an HTTP ``Retry-After`` value.

    ``fallback`` supplies the delay when the header is missing or unusable;
    it defaults to a short randomized exponential backoff.
    """

    def __init__(
        self,
        *,
        fallback: wait_base | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._fallback = (
            fallback
            if fallback is not None
            else wait_random_exponential(multiplier=1, max=_FALLBACK_MAX_SECONDS)
        )
        self._now = now or _utcnow
        super().__init__()

    def compute(self, retry_state: RetryCallState) -> float:
        result = _last_result(retry_state)
        header = _header(result, "retry-after")
        if header is not None:
            delay = parse_retry_after(header, now=self._now())
            if delay is not None:
                return delay
        return float(self._fallback(retry_state))

    def __call__(self, retry_state: RetryCallState) -> float:
        # Tenacity calls `stop` before `wait` on 8.2 and after it on 9.x. Cache
        # the single computed delay on the per-invocation state so both use the
        # same value (important when the fallback is randomized).
        cached = getattr(retry_state, "proposed_sleep", None)
        if isinstance(cached, tuple) and cached[0] == retry_state.attempt_number:
            return float(cached[1])
        delay = self.compute(retry_state)
        with contextlib.suppress(AttributeError):
            retry_state.proposed_sleep = (retry_state.attempt_number, delay)
        return delay


class _RetryBudgetStop(stop_base):
    """Stop after ``max_attempts`` or once the scheduling budget is spent.

    The proposed delay is recomputed here rather than read from
    ``retry_state.upcoming_sleep`` so the same policy works on Tenacity 8.2
    (which runs ``stop`` before ``wait``) and Tenacity 9.x.
    """

    def __init__(
        self,
        *,
        max_attempts: int,
        budget_seconds: float,
        wait: RetryAfterWait,
        elapsed: Callable[[RetryCallState], float] | None = None,
    ) -> None:
        self._max_attempts = max_attempts
        self._budget_seconds = budget_seconds
        self._wait = wait
        self._elapsed = elapsed
        super().__init__()

    def _elapsed_seconds(self, retry_state: RetryCallState) -> float:
        if self._elapsed is not None:
            return float(self._elapsed(retry_state))
        value = retry_state.seconds_since_start
        return 0.0 if value is None else float(value)

    def __call__(self, retry_state: RetryCallState) -> bool:
        if retry_state.attempt_number >= self._max_attempts:
            return True
        # `wait` caches the delay on `retry_state`; this reads that same value.
        proposed = self._wait(retry_state)
        return self._elapsed_seconds(retry_state) + proposed > self._budget_seconds


def retry_rate_limited(
    *,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    now: Callable[[], datetime] | None = None,
    fallback: wait_base | None = None,
    elapsed: Callable[[RetryCallState], float] | None = None,
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R]]]:
    """Build an async decorator retrying bounded GET/HEAD 429 responses.

    ``elapsed`` overrides how much wall time has passed since the invocation
    began; production uses Tenacity's monotonic ``seconds_since_start``. It
    exists so tests can simulate slow requests without real waiting.
    """

    def decorator(fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
        wait = RetryAfterWait(fallback=fallback, now=now)
        wrapped = retry(
            sleep=sleep,
            stop=_RetryBudgetStop(
                max_attempts=MAX_ATTEMPTS,
                budget_seconds=RETRY_BUDGET_SECONDS,
                wait=wait,
                elapsed=elapsed,
            ),
            wait=wait,
            retry=retry_if_result(_is_rate_limited_read),
            retry_error_callback=_final_response,
        )(fn)
        return cast(Callable[P, Awaitable[R]], wrapped)

    return decorator


@retry_rate_limited()
async def request_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    **kwargs: Any,
) -> httpx.Response:
    """Send one HTTPX request, retrying bounded GET/HEAD 429 responses.

    This helper deliberately performs no authentication, status validation,
    body parsing, or exception translation; callers keep their own contracts.
    """
    return await client.request(method, url, **kwargs)
