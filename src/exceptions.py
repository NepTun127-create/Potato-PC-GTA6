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


class RendererError(Exception):
    """Base exception for all rendering failures."""


class RendererDependencyError(RendererError):
    """Raised when a required external dependency (ffmpeg/ffprobe/font) is missing."""


class PublisherError(Exception):
    """Base exception for all TikTok publishing failures."""


class PublisherAuthError(PublisherError):
    """Raised when TikTok OAuth2 authentication/authorization fails."""
