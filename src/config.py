"""Centralized configuration for the Potato PC Benchmark pipeline.

This module is responsible for loading environment variables, defining
filesystem paths, and exposing project-wide constants used across all
pipeline stages. It is intentionally free of business logic.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# --- Project root -----------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# --- Environment loading ----------------------------------------------------
_ENV_PATH: Path = PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=_ENV_PATH)


def _env_int(name: str, default: int) -> int:
    """Read an integer environment variable, falling back on parse errors."""
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    """Read a float environment variable, falling back on parse errors."""
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    """Read a boolean environment variable, falling back on parse errors."""
    raw: str | None = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}

# --- Filesystem paths -------------------------------------------------------
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
LOOPS_DIR: Path = ASSETS_DIR / "loops"
AUDIO_DIR: Path = ASSETS_DIR / "audio"
FONTS_DIR: Path = ASSETS_DIR / "fonts"
OUTPUT_DIR: Path = PROJECT_ROOT / "output"
DATABASE_PATH: Path = PROJECT_ROOT / "database.db"

# --- API configuration ------------------------------------------------------
OPENROUTER_ENDPOINT: str = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_ENDPOINT: str = "https://openrouter.ai/api/v1/models"

# Ordered candidate models for the failover router. ``openrouter/free`` is
# first so OpenRouter's native load balancer routes to an unthrottled model
# on the very first attempt; the rest are tried in order when it is throttled.
MODEL_CANDIDATES: tuple[str, ...] = (
    "openrouter/free",
    "google/gemma-4-26b-a4b-it:free",
    "google/gemma-4-31b-it:free",
)
DEFAULT_MODEL: str = "openrouter/free"

# When True, the planner falls back to a curated offline scenario bank if
# OpenRouter is unavailable (rate-limited, network error, or missing key).
ENABLE_OFFLINE_FALLBACK: bool = _env_bool("ENABLE_OFFLINE_FALLBACK", True)

# --- Rate limiter configuration (with optional .env overrides) --------------
OPENROUTER_MAX_RPM: int = _env_int("OPENROUTER_MAX_RPM", 12)
OPENROUTER_MIN_INTERVAL: float = _env_float("OPENROUTER_MIN_INTERVAL", 1.5)

# --- Expected loop assets ---------------------------------------------------
LOOP_FILENAMES: tuple[str, ...] = (
    "panic_sweat.mp4",
    "freeze_stare.mp4",
    "laptop_fire.mp4",
    "praying_gamer.mp4",
    "face_melt.mp4",
    "victory_2fps.mp4",
)

# --- Required directories ---------------------------------------------------
REQUIRED_DIRS: tuple[Path, ...] = (
    ASSETS_DIR,
    LOOPS_DIR,
    AUDIO_DIR,
    FONTS_DIR,
    OUTPUT_DIR,
)


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for directory in REQUIRED_DIRS:
        directory.mkdir(parents=True, exist_ok=True)


def get_api_key(name: str) -> str | None:
    """Return the value of an environment variable, or ``None`` if unset/empty."""
    value: str | None = os.getenv(name)
    return value if value else None
