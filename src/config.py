"""Centralized configuration for the Potato PC Benchmark pipeline.

This module is responsible for loading environment variables, defining
filesystem paths, and exposing project-wide constants used across all
pipeline stages. It is intentionally free of business logic.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

from dotenv import load_dotenv

from .exceptions import RendererDependencyError

logger = logging.getLogger(__name__)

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
# Local demo-rotation state (ignored by Git) so repeated dry-run/demo runs
# pick a fresh scenario, loop, and failure mode each time.
DEMO_HISTORY_PATH: Path = OUTPUT_DIR / ".demo_history.json"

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

# --- Critic (LLM-as-a-Judge) configuration ----------------------------------
# Minimum weighted score required for a scenario to pass the quality gate.
CRITIC_MIN_SCORE: float = min(10.0, max(1.0, _env_float("CRITIC_MIN_SCORE", 7.0)))
# Maximum number of bounded self-correction (revision) rounds per batch.
CRITIC_MAX_REVISION_ROUNDS: int = min(5, max(0, _env_int("CRITIC_MAX_REVISION_ROUNDS", 2)))

# --- TikTok API configuration ----------------------------------------------
TIKTOK_AUTH_URL: str = "https://www.tiktok.com/v2/auth/authorize/"
TIKTOK_TOKEN_URL: str = "https://open.tiktokapis.com/v2/oauth/token/"
TIKTOK_PUBLISH_INIT_URL: str = "https://open.tiktokapis.com/v2/post/publish/video/init/"
TIKTOK_PUBLISH_STATUS_URL: str = "https://open.tiktokapis.com/v2/post/publish/status/fetch/"
TIKTOK_VIDEO_LIST_URL: str = "https://open.tiktokapis.com/v2/video/list/"
TIKTOK_VIDEO_QUERY_URL: str = "https://open.tiktokapis.com/v2/video/query/"
TIKTOK_SCOPES: str = "video.publish,video.upload,video.list,video.query"
# Analytics-only scopes, kept separate so tokens minted before analytics
# support (without ``video.list``/``video.query``) still publish cleanly.
TIKTOK_ANALYTICS_SCOPES: str = "video.list,video.query"
TIKTOK_DEFAULT_PRIVACY: str = "SELF_ONLY"
TIKTOK_REDIRECT_URI: str = os.getenv("TIKTOK_REDIRECT_URI", "https://example.com/callback")

# --- TikTok analytics / closed-loop reinforcement --------------------------
# Weights for (likes, comments, shares) used to compute ``engagement_score``.
ENGAGEMENT_WEIGHTS: tuple[float, float, float] = (1.0, 2.0, 3.0)
ENGAGEMENT_NORMALIZER: float = 100.0
# Number of top-performing published scenarios injected as few-shot examples.
FEW_SHOT_TOP_N: int = min(5, max(0, _env_int("FEW_SHOT_TOP_N", 3)))

# --- Text-to-speech (Ukrainian neural voiceover) ----------------------------
TTS_VOICES: tuple[str, ...] = ("uk-UA-OstapNeural", "uk-UA-PolinaNeural")
TTS_RATE: str = "+15%"
TTS_ENABLED: bool = _env_bool("TTS_ENABLED", True)
TTS_CACHE_DIR: Path = ASSETS_DIR / "tts"

# --- Expected loop assets ---------------------------------------------------
# Fallback list used when ``assets/loops/`` contains no real ``*.mp4`` files.
DEFAULT_LOOP_FILENAMES: tuple[str, ...] = (
    "panic_sweat.mp4",
    "freeze_stare.mp4",
    "laptop_fire.mp4",
    "praying_gamer.mp4",
    "face_melt.mp4",
    "victory_2fps.mp4",
)

# Backwards-compatible alias (kept so earlier stages/tests keep working).
LOOP_FILENAMES: tuple[str, ...] = DEFAULT_LOOP_FILENAMES

# Semantic visual-matching hints for every loop asset. Used by the generator
# and critic prompts so the LLM picks a ``loop_tag`` whose visual content
# matches the joke's subject. Keys are the canonical ``*.mp4`` filenames.
LOOP_SEMANTIC_HINTS: dict[str, str] = {
    "panic_sweat.mp4": "паніка, піт, страх",
    "freeze_stare.mp4": "зависання, застиглий погляд",
    "laptop_fire.mp4": "ноутбук горить, перегрів",
    "praying_gamer.mp4": "геймер молиться про FPS",
    "face_melt.mp4": "обличчя плавиться від лагів",
    "victory_2fps.mp4": "перемога на 2 FPS",
    "blinding_laptop_glow.mp4": "сліпуче HDR/bloom-світіння екрана, флешбенг",
    "burning_pc_tower.mp4": "палаючий системний блок / вежа ПК",
    "gpu_lava_melt.mp4": "GPU плавиться як лава",
    "hazmat_cooling.mp4": "радіаційне/токсичне перегрівання, охолодження в хімзахисті",
    "jet_engine_laptop.mp4": "турбінний зліт, реактивний двигун ноутбука",
    "smoke_ceiling.mp4": "дим до стелі, пожежна сигналізація в квартирі",
    "sparks_repair.mp4": "коротке замикання, паяння/іскри під час гри",
}

# --- Failure modes (AI-selected PC failure choreography) --------------------
# Each scenario is assigned one of these visual/audio "failure modes" so the
# renderer can choreograph a distinct degradation effect per joke, eliminating
# visual repetition across TikTok posts.
FAILURE_MODES: tuple[str, ...] = (
    "thermal_meltdown",
    "bsod_crash",
    "powerpoint_slideshow",
    "jet_takeoff",
    "vram_artifact_hell",
)
DEFAULT_FAILURE_MODE: str = "thermal_meltdown"

# --- Rendering configuration ------------------------------------------------
VIDEO_WIDTH: int = 1080
VIDEO_HEIGHT: int = 1920
VIDEO_DURATION_SECONDS: float = 10.0
OUTPUT_FPS: int = 30
TEXT_WRAP_WIDTH: int = 26
FONT_FILENAME_CANDIDATES: tuple[str, ...] = (
    "NotoSans-Bold.ttf",
    "Montserrat-ExtraBold.ttf",
    "DejaVuSans-Bold.ttf",
)

# --- Required directories ---------------------------------------------------
REQUIRED_DIRS: tuple[Path, ...] = (
    ASSETS_DIR,
    LOOPS_DIR,
    AUDIO_DIR,
    FONTS_DIR,
    OUTPUT_DIR,
    TTS_CACHE_DIR,
)


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for directory in REQUIRED_DIRS:
        directory.mkdir(parents=True, exist_ok=True)


def discover_loop_filenames() -> tuple[str, ...]:
    """Return the sorted list of non-hidden ``*.mp4`` files in ``LOOPS_DIR``.

    Falls back to :data:`DEFAULT_LOOP_FILENAMES` when the directory contains
    no ``.mp4`` files (e.g. before real assets are added).
    """
    ensure_directories()
    discovered: list[str] = sorted(
        path.name for path in LOOPS_DIR.glob("*.mp4") if not path.name.startswith(".")
    )
    return tuple(discovered) if discovered else DEFAULT_LOOP_FILENAMES


def resolve_ffmpeg_binary() -> str:
    """Resolve an FFmpeg executable path, preferring the system binary.

    Order of resolution:

    1. ``ffmpeg`` found on ``PATH`` (native install on Linux/GitHub Actions
       or a configured Windows machine).
    2. The bundled binary shipped by ``imageio-ffmpeg`` (zero-dependency
       fallback for clean Windows laptops).

    Raises:
        RendererDependencyError: If neither source provides an FFmpeg binary.
    """
    system_ffmpeg: str | None = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg

        bundled: str = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled:
            return bundled
    except (ImportError, RuntimeError) as exc:
        logger.warning("imageio-ffmpeg fallback unavailable: %s", exc)

    raise RendererDependencyError(
        "FFmpeg is not installed and the bundled imageio-ffmpeg binary is "
        "unavailable. Install FFmpeg or add imageio-ffmpeg to dependencies."
    )


def get_api_key(name: str) -> str | None:
    """Return the value of an environment variable, or ``None`` if unset/empty."""
    value: str | None = os.getenv(name)
    return value if value else None


def resolve_font_path() -> Path:
    """Resolve a bold font file for text overlays.

    Checks ``FONTS_DIR`` for the preferred candidates in order, then falls
    back to any ``*.ttf`` present. Raises :class:`RendererDependencyError`
    when no usable font is found.
    """
    for name in FONT_FILENAME_CANDIDATES:
        candidate: Path = FONTS_DIR / name
        if candidate.is_file():
            return candidate

    ttf_files: list[Path] = sorted(FONTS_DIR.glob("*.ttf"))
    if ttf_files:
        return ttf_files[0]

    raise RendererDependencyError(
        f"No .ttf font found in {FONTS_DIR}. Add a bold Cyrillic font."
    )
