"""Unit tests for the adaptive rate limiter and failover router."""

from __future__ import annotations

import json
import time
import unittest
from email.utils import formatdate
from unittest.mock import patch

from src.rate_limiter import (
    ModelFailoverRouter,
    PlannerRateLimitError,
    RateLimitInfo,
    RateLimitScope,
    SlidingWindowPacer,
    parse_rate_limit_info,
)


class _FakeClock:
    """A controllable monotonic clock for deterministic timing tests."""

    def __init__(self, start: float = 0.0) -> None:
        self.now: float = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _install_fake_clock(test_case: unittest.TestCase, start: float = 0.0):
    """Patch ``time.monotonic``/``time.sleep`` with a controllable clock.

    Returns a ``(clock, sleep_mock)`` tuple. ``time.sleep`` advances the
    clock by the requested amount, so cooldown deadlines behave
    deterministically.
    """
    clock = _FakeClock(start)
    monotonic = patch("src.rate_limiter.time.monotonic", side_effect=clock)
    sleep = patch("src.rate_limiter.time.sleep", side_effect=clock.advance)
    monotonic_mock = monotonic.start()
    sleep_mock = sleep.start()
    test_case.addCleanup(monotonic.stop)
    test_case.addCleanup(sleep.stop)
    return clock, sleep_mock


class SlidingWindowPacerTests(unittest.TestCase):
    """Outbound pacing: minimum interval and RPM sliding window."""

    def test_min_interval_enforced(self) -> None:
        clock, sleep_mock = _install_fake_clock(self)
        pacer = SlidingWindowPacer(max_requests_per_minute=12, min_interval_seconds=1.5)

        first_wait = pacer.acquire()
        second_wait = pacer.acquire()

        self.assertEqual(first_wait, 0.0)
        self.assertEqual(second_wait, 1.5)
        sleep_mock.assert_called_once_with(1.5)
        self.assertEqual(clock.now, 1.5)

    def test_rpm_sliding_window_throttles(self) -> None:
        clock, sleep_mock = _install_fake_clock(self)
        pacer = SlidingWindowPacer(max_requests_per_minute=2, min_interval_seconds=0.0)

        self.assertEqual(pacer.acquire(), 0.0)
        self.assertEqual(pacer.acquire(), 0.0)
        third_wait = pacer.acquire()

        self.assertEqual(third_wait, 60.0)
        sleep_mock.assert_called_once_with(60.0)
        self.assertEqual(clock.now, 60.0)

    def test_old_timestamps_pruned_from_window(self) -> None:
        clock, _ = _install_fake_clock(self)
        pacer = SlidingWindowPacer(max_requests_per_minute=2, min_interval_seconds=0.0)

        pacer.acquire()  # t=0
        clock.advance(61.0)
        # The 60s window has fully elapsed, so no throttling should occur.
        self.assertEqual(pacer.acquire(), 0.0)


class ParseRateLimitInfoTests(unittest.TestCase):
    """Parsing of OpenRouter rate-limit metadata."""

    def test_retry_after_seconds(self) -> None:
        info = parse_rate_limit_info(429, {"Retry-After": "30"}, "")
        self.assertEqual(info.retry_after_seconds, 30.0)
        self.assertEqual(info.scope, RateLimitScope.MODEL_COOLDOWN)

    def test_retry_after_http_date(self) -> None:
        future = time.time() + 60.0
        date_str = formatdate(future, usegmt=True)
        info = parse_rate_limit_info(429, {"Retry-After": date_str}, "")
        self.assertAlmostEqual(info.retry_after_seconds, 60.0, delta=2.0)

    def test_x_ratelimit_reset_milliseconds(self) -> None:
        info = parse_rate_limit_info(
            429, {"X-RateLimit-Reset": "1700000000000"}, ""
        )
        self.assertEqual(info.reset_at, 1700000000.0)

    def test_x_ratelimit_reset_seconds(self) -> None:
        info = parse_rate_limit_info(
            429, {"X-RateLimit-Reset": "1700000000"}, ""
        )
        self.assertEqual(info.reset_at, 1700000000.0)

    def test_nested_error_metadata_headers(self) -> None:
        body = json.dumps(
            {
                "error": {
                    "message": "rate limited",
                    "code": 429,
                    "metadata": {"headers": {"Retry-After": "42"}},
                }
            }
        )
        info = parse_rate_limit_info(429, {}, body)
        self.assertEqual(info.retry_after_seconds, 42.0)
        self.assertEqual(info.scope, RateLimitScope.MODEL_COOLDOWN)

    def test_daily_quota_classification(self) -> None:
        body = json.dumps(
            {"error": {"message": "free-models-per-day limit reached"}}
        )
        info = parse_rate_limit_info(429, {}, body)
        self.assertEqual(info.scope, RateLimitScope.DAILY_QUOTA)
        self.assertEqual(info.retry_after_seconds, 3600.0)

    def test_remaining_zero_distant_reset_is_daily_quota(self) -> None:
        reset = time.time() + 7200.0
        info = parse_rate_limit_info(
            429,
            {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(reset)},
            "",
        )
        self.assertEqual(info.scope, RateLimitScope.DAILY_QUOTA)

    def test_global_burst_for_non_429(self) -> None:
        info = parse_rate_limit_info(500, {}, "")
        self.assertEqual(info.scope, RateLimitScope.GLOBAL_BURST)
        self.assertEqual(info.retry_after_seconds, 1.0)


class ModelFailoverRouterTests(unittest.TestCase):
    """Per-model cooldown and failover routing."""

    MODELS: tuple[str, ...] = ("m1", "m2", "m3")

    def _info(self, scope: RateLimitScope = RateLimitScope.MODEL_COOLDOWN) -> RateLimitInfo:
        return RateLimitInfo(scope=scope, retry_after_seconds=15.0)

    def test_immediate_failover_after_single_429(self) -> None:
        _install_fake_clock(self)
        router = ModelFailoverRouter(self.MODELS)
        router.mark_rate_limited("m1", self._info())
        self.assertEqual(router.select_model(), "m2")

    def test_cooldown_expiration_recovery(self) -> None:
        clock, _ = _install_fake_clock(self)
        with patch("src.rate_limiter.random.uniform", return_value=1.0):
            router = ModelFailoverRouter(self.MODELS, base_cooldown_seconds=5.0)
            for model in self.MODELS:
                router.mark_rate_limited(model, self._info())

        clock.advance(6.0)
        self.assertEqual(router.select_model(), "m1")

    def test_mark_success_resets_cooldown(self) -> None:
        _install_fake_clock(self)
        router = ModelFailoverRouter(self.MODELS)
        router.mark_rate_limited("m1", self._info())
        router.mark_success("m1")
        self.assertEqual(router.select_model(), "m1")

    def test_sleeps_when_all_cooldowns_short(self) -> None:
        clock, sleep_mock = _install_fake_clock(self)
        with patch("src.rate_limiter.random.uniform", return_value=1.0):
            router = ModelFailoverRouter(self.MODELS, base_cooldown_seconds=5.0)
            for model in self.MODELS:
                router.mark_rate_limited(model, self._info())

        self.assertEqual(router.select_model(max_wait_seconds=20.0), "m1")
        sleep_mock.assert_called_once_with(5.0)
        self.assertEqual(clock.now, 5.0)

    def test_raises_when_all_cooldowns_exceed_max_wait(self) -> None:
        _install_fake_clock(self)
        with patch("src.rate_limiter.random.uniform", return_value=1.0):
            router = ModelFailoverRouter(self.MODELS, base_cooldown_seconds=100.0)
            for model in self.MODELS:
                router.mark_rate_limited(model, self._info())

        with self.assertRaises(PlannerRateLimitError) as ctx:
            router.select_model(max_wait_seconds=20.0)
        self.assertEqual(ctx.exception.retry_after, 100.0)
        self.assertEqual(ctx.exception.scope, RateLimitScope.MODEL_COOLDOWN)

    def test_consecutive_429s_scale_cooldown(self) -> None:
        _install_fake_clock(self)
        with patch("src.rate_limiter.random.uniform", return_value=1.0):
            router = ModelFailoverRouter(self.MODELS, base_cooldown_seconds=5.0)
            first = router.mark_rate_limited("m1", self._info())
            second = router.mark_rate_limited("m1", self._info())
        self.assertEqual(first, 5.0)
        self.assertEqual(second, 10.0)


class TelemetryTests(unittest.TestCase):
    """Best-effort telemetry hooks on the failover router."""

    def test_records_success_with_latency(self) -> None:
        calls: list[tuple] = []
        router = ModelFailoverRouter(
            ("m1",), telemetry=lambda *a: calls.append(a), role="generator"
        )
        router.mark_success("m1", latency_ms=42)
        self.assertEqual(calls, [("m1", "generator", "success", 42)])

    def test_records_rate_limited(self) -> None:
        calls: list[tuple] = []
        router = ModelFailoverRouter(
            ("m1",), telemetry=lambda *a: calls.append(a), role="critic"
        )
        router.mark_rate_limited("m1", RateLimitInfo(RateLimitScope.MODEL_COOLDOWN, 5.0))
        self.assertEqual(calls, [("m1", "critic", "rate_limited", None)])

    def test_records_failed(self) -> None:
        calls: list[tuple] = []
        router = ModelFailoverRouter(("m1",), telemetry=lambda *a: calls.append(a))
        router.mark_failed("m1")
        self.assertEqual(calls, [("m1", "generator", "error", None)])

    def test_telemetry_none_is_noop(self) -> None:
        router = ModelFailoverRouter(("m1",))
        router.mark_success("m1")  # must not raise
        router.mark_failed("m1")
        router.mark_rate_limited("m1", RateLimitInfo(RateLimitScope.MODEL_COOLDOWN, 5.0))

    def test_telemetry_exception_is_swallowed(self) -> None:
        def boom(*_a: object) -> None:
            raise RuntimeError("telemetry down")

        router = ModelFailoverRouter(("m1",), telemetry=boom)
        router.mark_success("m1")  # must not raise


if __name__ == "__main__":
    unittest.main()
