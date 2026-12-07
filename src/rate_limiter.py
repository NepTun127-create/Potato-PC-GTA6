"""Adaptive rate limiter and smart model failover for OpenRouter.

This module provides a thread-safe, OpenRouter-aware layer that:

* inspects rate-limit metadata (``Retry-After``, ``X-RateLimit-*`` headers,
  and nested upstream error bodies) to classify the throttle scope;
* paces outbound requests to stay under free-tier burst limits; and
* routes requests across candidate models, putting only throttled models on
  cooldown and failing fast when the daily quota is exhausted.
"""

from __future__ import annotations

import json
import logging
import random
import threading
import time
from collections import deque
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from enum import Enum
from typing import Callable, Mapping

from .exceptions import PlannerError

logger = logging.getLogger(__name__)

# Default cooldown applied to a model when no ``Retry-After`` hint is present.
DEFAULT_MODEL_COOLDOWN_SECONDS: float = 15.0
# Default cooldown applied when the account-wide daily quota is exhausted.
DEFAULT_DAILY_QUOTA_SECONDS: float = 3600.0

# Error-message markers used to classify the throttle scope.
_DAILY_QUOTA_MARKERS: tuple[str, ...] = (
    "free-models-per-day",
    "daily limit",
    "daily quota",
    "free models per day",
)
_MODEL_COOLDOWN_MARKERS: tuple[str, ...] = (
    "free-models-per-min",
    "rate limit",
    "rate limited",
    "too many requests",
    "upstream",
)


class RateLimitScope(Enum):
    """Classification of an OpenRouter rate-limit condition."""

    DAILY_QUOTA = "daily_quota"
    MODEL_COOLDOWN = "model_cooldown"
    GLOBAL_BURST = "global_burst"


@dataclass(frozen=True)
class RateLimitInfo:
    """Parsed rate-limit metadata from an OpenRouter response.

    Attributes:
        scope: The classified throttle scope.
        retry_after_seconds: Recommended delay before the next request.
        remaining: ``X-RateLimit-Remaining`` value, if present.
        limit: ``X-RateLimit-Limit`` value, if present.
        reset_at: ``X-RateLimit-Reset`` as a Unix timestamp, if present.
    """

    scope: RateLimitScope
    retry_after_seconds: float
    remaining: int | None = None
    limit: int | None = None
    reset_at: float | None = None


class PlannerRateLimitError(PlannerError):
    """Raised when all candidate models are cooling down beyond the wait cap.

    Attributes:
        retry_after: Seconds until the earliest model becomes available.
        scope: The rate-limit scope that triggered the failure.
    """

    def __init__(
        self,
        retry_after: float,
        scope: RateLimitScope,
        message: str | None = None,
    ) -> None:
        self.retry_after: float = retry_after
        self.scope: RateLimitScope = scope
        super().__init__(
            message
            or (
                f"All models rate-limited (scope={scope.value}, "
                f"retry_after={retry_after:.1f}s)."
            )
        )


# ---------------------------------------------------------------------------
# Rate-limit metadata parsing
# ---------------------------------------------------------------------------
def _parse_int(value: str | None) -> int | None:
    """Parse a header value as an integer, returning ``None`` on failure."""
    if value is None:
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _parse_retry_after(value: str) -> float | None:
    """Parse a ``Retry-After`` header (seconds or RFC 2822 HTTP-date)."""
    value = value.strip()
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if parsed is None:
        return None
    return max(0.0, parsed.timestamp() - time.time())


def _normalize_reset(value: str | None) -> float | None:
    """Normalize an ``X-RateLimit-Reset`` value (ms or s) to a Unix timestamp."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number > 10_000_000_000:  # milliseconds
        number /= 1000.0
    return number


def parse_rate_limit_info(
    status_code: int,
    headers: Mapping[str, str],
    body_text: str,
) -> RateLimitInfo:
    """Parse rate-limit metadata from an OpenRouter response.

    Args:
        status_code: HTTP status code of the response.
        headers: Case-insensitive response headers.
        body_text: Raw response body text (may be JSON).

    Returns:
        A :class:`RateLimitInfo` describing the throttle scope and retry delay.
    """
    lower_headers: dict[str, str] = {k.lower(): v for k, v in headers.items()}

    retry_after: float | None = None
    if "retry-after" in lower_headers:
        retry_after = _parse_retry_after(lower_headers["retry-after"])

    limit: int | None = _parse_int(lower_headers.get("x-ratelimit-limit"))
    remaining: int | None = _parse_int(lower_headers.get("x-ratelimit-remaining"))
    reset_at: float | None = _normalize_reset(lower_headers.get("x-ratelimit-reset"))

    # Parse the JSON error body for nested upstream metadata.
    error_message: str = ""
    error_code: str | None = None
    nested_headers: dict[str, str] = {}
    try:
        payload: object = json.loads(body_text) if body_text.strip() else {}
    except json.JSONDecodeError:
        payload = {}

    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            error_message = str(error.get("message", ""))
            error_code = error.get("code")
            metadata = error.get("metadata")
            if isinstance(metadata, dict):
                raw_headers = metadata.get("headers")
                if isinstance(raw_headers, dict):
                    nested_headers = {
                        str(k).lower(): str(v) for k, v in raw_headers.items()
                    }
    elif isinstance(payload, str):
        error_message = payload

    # Prefer nested upstream headers for Retry-After / reset when absent.
    if retry_after is None and "retry-after" in nested_headers:
        retry_after = _parse_retry_after(nested_headers["retry-after"])
    if reset_at is None and "x-ratelimit-reset" in nested_headers:
        reset_at = _normalize_reset(nested_headers["x-ratelimit-reset"])

    combined_text: str = f"{error_message} {error_code or ''}".lower()

    # Classify the scope.
    if any(marker in combined_text for marker in _DAILY_QUOTA_MARKERS):
        scope = RateLimitScope.DAILY_QUOTA
    elif (
        remaining == 0
        and reset_at is not None
        and (reset_at - time.time()) > 3600
    ):
        scope = RateLimitScope.DAILY_QUOTA
    elif status_code == 429:
        scope = RateLimitScope.MODEL_COOLDOWN
    else:
        scope = RateLimitScope.GLOBAL_BURST

    # Compute a sensible retry_after fallback when no header was provided.
    if retry_after is None:
        if scope == RateLimitScope.DAILY_QUOTA:
            retry_after = DEFAULT_DAILY_QUOTA_SECONDS
        elif scope == RateLimitScope.MODEL_COOLDOWN:
            retry_after = DEFAULT_MODEL_COOLDOWN_SECONDS
        else:
            retry_after = 1.0

    return RateLimitInfo(
        scope=scope,
        retry_after_seconds=max(0.0, retry_after),
        remaining=remaining,
        limit=limit,
        reset_at=reset_at,
    )


# ---------------------------------------------------------------------------
# Outbound client pacer
# ---------------------------------------------------------------------------
class SlidingWindowPacer:
    """Paces outbound requests to stay under free-tier burst limits.

    Enforces a maximum requests-per-minute rate using a sliding window of
    monotonic timestamps, plus a minimum interval between consecutive
    requests. Thread-safe via a ``threading.Lock``.
    """

    def __init__(
        self,
        max_requests_per_minute: int = 12,
        min_interval_seconds: float = 1.5,
    ) -> None:
        self._max_rpm: int = max(1, max_requests_per_minute)
        self._min_interval: float = max(0.0, min_interval_seconds)
        self._timestamps: deque[float] = deque()
        self._lock: threading.Lock = threading.Lock()

    def acquire(self) -> float:
        """Wait (if needed) and record a request, returning seconds waited."""
        with self._lock:
            now: float = time.monotonic()
            self._prune(now)

            wait: float = 0.0
            if len(self._timestamps) >= self._max_rpm:
                wait = max(wait, 60.0 - (now - self._timestamps[0]))
            if self._timestamps:
                wait = max(wait, self._min_interval - (now - self._timestamps[-1]))

            if wait > 0:
                time.sleep(wait)
                now = time.monotonic()
                self._prune(now)

            self._timestamps.append(now)
            return wait

    def _prune(self, now: float) -> None:
        """Drop timestamps older than the 60-second sliding window."""
        while self._timestamps and now - self._timestamps[0] >= 60.0:
            self._timestamps.popleft()


# ---------------------------------------------------------------------------
# Per-model cooldown registry & failover router
# ---------------------------------------------------------------------------
class ModelFailoverRouter:
    """Routes requests across candidate models with per-model cooldowns.

    Maintains monotonic cooldown deadlines and consecutive-429 counters for
    each candidate model, applying full jitter to cooldowns to prevent
    thundering herds.
    """

    def __init__(
        self,
        models: tuple[str, ...],
        base_cooldown_seconds: float = DEFAULT_MODEL_COOLDOWN_SECONDS,
        max_cooldown_seconds: float = 120.0,
        telemetry: Callable[[str, str, str, int | None], None] | None = None,
        role: str = "generator",
    ) -> None:
        if not models:
            raise ValueError("At least one candidate model is required.")
        self._models: tuple[str, ...] = models
        self._base_cooldown: float = max(0.0, base_cooldown_seconds)
        self._max_cooldown: float = max(self._base_cooldown, max_cooldown_seconds)
        self._cooldown_until: dict[str, float] = {}
        self._consecutive_429s: dict[str, int] = {}
        self._lock: threading.Lock = threading.Lock()
        self._telemetry: Callable[[str, str, str, int | None], None] | None = telemetry
        self._role: str = role

    def _record(self, model: str, outcome: str, latency_ms: int | None = None) -> None:
        """Best-effort telemetry recording; never raises."""
        if self._telemetry is None:
            return
        try:
            self._telemetry(model, self._role, outcome, latency_ms)
        except Exception:  # pragma: no cover - defensive
            logger.debug("Telemetry recording failed for model %s.", model, exc_info=True)

    def mark_rate_limited(self, model: str, info: RateLimitInfo) -> float:
        """Put ``model`` on cooldown and return the applied cooldown seconds.

        Applies full jitter (``random.uniform(0.5, 1.25)``) to the base
        cooldown, scaled mildly by the model's consecutive-429 count and
        capped at ``max_cooldown_seconds``.
        """
        with self._lock:
            consecutive: int = self._consecutive_429s.get(model, 0) + 1
            self._consecutive_429s[model] = consecutive
            scale: int = min(consecutive, 3)
            cooldown: float = min(
                self._max_cooldown,
                random.uniform(0.5, 1.25) * self._base_cooldown * scale,
            )
            self._cooldown_until[model] = time.monotonic() + cooldown
            logger.warning(
                "Model %s rate-limited (scope=%s); cooling down for %.1fs.",
                model,
                info.scope.value,
                cooldown,
            )
            self._record(model, "rate_limited")
            return cooldown

    def mark_success(self, model: str, latency_ms: int | None = None) -> None:
        """Clear any cooldown and consecutive-429 counter for ``model``."""
        with self._lock:
            self._consecutive_429s.pop(model, None)
            self._cooldown_until.pop(model, None)
        self._record(model, "success", latency_ms)

    def mark_failed(self, model: str) -> None:
        """Exclude ``model`` from selection for the remainder of this request.

        Applies a short cooldown so :meth:`select_model` skips the model,
        without inflating the consecutive-429 counter used for real rate
        limits. Used as a soft penalty for deterministic failures (e.g. an
        unusable LLM payload) that should not be retried.
        """
        with self._lock:
            if model not in self._cooldown_until:
                self._cooldown_until[model] = time.monotonic() + self._base_cooldown
        self._record(model, "error")

    def select_model(self, max_wait_seconds: float = 20.0) -> str:
        """Return the next healthy model, waiting briefly if all are cooling.

        Args:
            max_wait_seconds: Maximum time to wait for a model to leave
                cooldown before raising :class:`PlannerRateLimitError`.

        Returns:
            The first candidate model not currently on cooldown.

        Raises:
            PlannerRateLimitError: If every model is on cooldown and the
                earliest recovery exceeds ``max_wait_seconds``.
        """
        with self._lock:
            now: float = time.monotonic()
            for model in self._models:
                if self._cooldown_until.get(model, 0.0) <= now:
                    return model

            earliest_model: str = min(
                self._models,
                key=lambda m: self._cooldown_until.get(m, 0.0),
            )
            remaining: float = self._cooldown_until[earliest_model] - now

            if remaining <= max_wait_seconds:
                logger.warning(
                    "All models cooling down; waiting %.1fs for %s.",
                    remaining,
                    earliest_model,
                )
                time.sleep(remaining)
                return earliest_model

            raise PlannerRateLimitError(
                retry_after=remaining,
                scope=RateLimitScope.MODEL_COOLDOWN,
            )
