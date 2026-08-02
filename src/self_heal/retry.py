# Retry helpers for transient LLM provider errors (429, 503, timeouts)

from __future__ import annotations

import asyncio
import random
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import cache
from typing import TypeVar

T = TypeVar("T")

# Match status codes only as whole numbers so incidental digits in an error
# message (IDs, timestamps, byte counts, codes like 5031) are not mistaken
# for a transient status.
_TRANSIENT_STATUS_RE = re.compile(r"\b(429|502|503|504)\b")
_TRANSIENT_CLASS_NAMES = {
    "RateLimitError",
    "APITimeoutError",
    "APIConnectionError",
    "ServiceUnavailableError",
    "Timeout",
    "TimeoutError",
    "TimeoutException",
    "ConnectTimeout",
    "ReadTimeout",
    "RemoteProtocolError",
}
_TRANSIENT_MESSAGE_PATTERNS = (
    re.compile(r"\brate limit (?:exceeded|reached)\b"),
    re.compile(r"\brate limited\b"),
    re.compile(r"\btoo many requests\b"),
    re.compile(r"\bservice unavailable\b"),
    re.compile(r"\b(?:connection|request|read|connect|network|operation)\s+timeout\b"),
    re.compile(r"\btimeout after\b"),
    re.compile(r"\btimed out\b"),
)


@dataclass
class RetryConfig:
    """Policy for retrying transient LLM provider errors.

    Args:
        max_retries: Maximum number of retries after the initial attempt.
        base_delay: Initial wait in seconds before the first retry.
        max_delay: Upper cap on inter-retry delay (seconds).
        backoff_factor: Multiplier applied to the delay after each retry.
        jitter: Fractional jitter applied to each delay (0.25 = ±25%).
            Set to 0 to disable.
        extra_status_codes: Additional HTTP status codes (as strings) to
            treat as transient, matched as whole words like the built-ins.
        extra_class_names: Additional exception class names to treat as
            transient.
        extra_phrases: Additional substrings matched case-insensitively
            against the exception message.

    The three `extra_*` fields widen the built-in matchers rather than
    replacing them, so a provider-specific code can be added without
    silently switching off the defaults.
    """

    max_retries: int = 3
    base_delay: float = 1.0
    max_delay: float = 30.0
    backoff_factor: float = 2.0
    jitter: float = 0.25
    extra_status_codes: tuple[str, ...] = ()
    extra_class_names: tuple[str, ...] = ()
    extra_phrases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("extra_status_codes", "extra_class_names", "extra_phrases"):
            value = getattr(self, name)
            if isinstance(value, str):
                # A bare str is iterable, so this would otherwise silently
                # match every single character.
                raise TypeError(
                    f"{name} must be a sequence of strings, not a bare str"
                )
            setattr(self, name, tuple(value))
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if self.base_delay < 0:
            raise ValueError("base_delay must be >= 0")
        if self.max_delay < 0:
            raise ValueError("max_delay must be >= 0")
        if self.backoff_factor < 0:
            raise ValueError("backoff_factor must be >= 0")
        if self.jitter < 0:
            raise ValueError("jitter must be >= 0")


def _compute_delay(config: RetryConfig, attempt: int) -> float:
    """Exponential backoff with bounded random jitter, capped at max_delay."""
    raw = config.base_delay * config.backoff_factor**attempt
    if config.jitter > 0:
        raw *= 1.0 + random.uniform(-config.jitter, config.jitter)
    return min(max(raw, 0.0), config.max_delay)


@cache
def _word_pattern(items: tuple[str, ...]) -> re.Pattern[str] | None:
    """Compile *items* into a whole-word alternation, or None if empty.

    Custom status codes get the same word-boundary treatment as the
    built-ins, so adding "529" cannot start matching "5291".
    """
    if not items:
        return None
    return re.compile(r"\b(?:" + "|".join(re.escape(i) for i in items) + r")\b")


def _is_transient(exc: BaseException, config: RetryConfig | None = None) -> bool:
    """Return True if *exc* looks like a transient provider error worth retrying.

    Any `extra_*` matchers on *config* widen the built-in sets; they never
    replace them, so the defaults stay in force whatever the caller adds.
    """
    class_names = _TRANSIENT_CLASS_NAMES
    if config is not None and config.extra_class_names:
        class_names = class_names | set(config.extra_class_names)
    if type(exc).__name__ in class_names:
        return True
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    msg = str(exc).lower()
    if _TRANSIENT_STATUS_RE.search(msg):
        return True
    if any(pattern.search(msg) for pattern in _TRANSIENT_MESSAGE_PATTERNS):
        return True

    if config is None:
        return False
    extra_status = _word_pattern(config.extra_status_codes)
    if extra_status is not None and extra_status.search(msg):
        return True
    return any(phrase.lower() in msg for phrase in config.extra_phrases)


def with_retry(
    fn: Callable[[], T],
    config: RetryConfig,
    on_retry: Callable[[int, float, BaseException], None] | None = None,
) -> T:
    """Call *fn()* and retry on transient errors using exponential backoff.

    Args:
        fn: Zero-argument callable to invoke.
        config: Retry policy.
        on_retry: Optional callback invoked before each retry with
            ``(retry_number, delay_seconds, exception)``.

    Raises:
        The original exception if it is not transient or retries are exhausted.
    """
    for attempt in range(config.max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            if not _is_transient(exc, config) or attempt == config.max_retries:
                raise
            delay = _compute_delay(config, attempt)
            if on_retry is not None:
                on_retry(attempt + 1, delay, exc)
            time.sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


async def awith_retry(
    afn: Callable[[], Awaitable[T]],
    config: RetryConfig,
    on_retry: Callable[[int, float, BaseException], None] | None = None,
) -> T:
    """Async variant of :func:`with_retry`.

    Args:
        afn: Zero-argument async callable (or callable returning an awaitable).
        config: Retry policy.
        on_retry: Optional callback invoked before each retry.
    """
    for attempt in range(config.max_retries + 1):
        try:
            return await afn()
        except Exception as exc:
            if not _is_transient(exc, config) or attempt == config.max_retries:
                raise
            delay = _compute_delay(config, attempt)
            if on_retry is not None:
                on_retry(attempt + 1, delay, exc)
            await asyncio.sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover
