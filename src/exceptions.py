"""Shared exception hierarchy for the Potato PC Benchmark pipeline.

These exceptions live in their own module so that both :mod:`src.planner`
and :mod:`src.rate_limiter` can import them without creating a circular
import. ``planner`` re-exports them for backwards compatibility.
"""

from __future__ import annotations


class PlannerError(Exception):
    """Base exception for all planner failures."""


class PlannerConfigurationError(PlannerError):
    """Raised when required configuration (e.g. API key) is missing/invalid."""


class PlannerValidationError(PlannerError):
    """Raised when the LLM response cannot be parsed into valid scenarios."""
