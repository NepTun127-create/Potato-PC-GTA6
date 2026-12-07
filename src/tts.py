"""Ukrainian neural text-to-speech via Microsoft Edge TTS.

Wraps ``edge_tts`` behind a fully offline-safe, sync-friendly interface so the
synchronous :mod:`src.renderer` pipeline can call it from both the CLI and
``unittest`` without an event loop. Every failure (network, websocket, missing
audio, or a missing ``edge_tts`` install) degrades to ``None`` rather than
raising, so voiceover is always optional.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import random
from pathlib import Path
from typing import Any, Mapping

from . import config

logger = logging.getLogger(__name__)


def _run(coro: Any) -> Any:
    """Run a coroutine synchronously, safe across nested event loops.

    Uses :func:`asyncio.run` and falls back to a dedicated event loop when a
    loop is already running (e.g. inside a Jupyter kernel or a test runner).
    """
    try:
        return asyncio.run(coro)
    except RuntimeError:
        loop: asyncio.AbstractEventLoop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()


def _cache_key(text: str, voice: str, rate: str) -> str:
    """Return a SHA-256 cache key for ``(text, voice, rate)``."""
    digest: str = hashlib.sha256(
        f"{text}\x00{voice}\x00{rate}".encode("utf-8")
    ).hexdigest()
    return digest


def _cache_path(text: str, voice: str, rate: str) -> Path:
    """Return the cached ``.mp3`` path for a synthesis request."""
    return config.TTS_CACHE_DIR / f"{_cache_key(text, voice, rate)}.mp3"


async def _synthesize_async(
    text: str, output_path: Path, voice: str, rate: str
) -> None:
    """Stream TTS audio to ``output_path`` using ``edge_tts``."""
    import edge_tts  # local import so the module loads without edge_tts

    communicate = edge_tts.Communicate(text, voice=voice, rate=rate)
    await communicate.save(str(output_path))


def synthesize(
    text: str, output_path: Path, voice: str | None = None
) -> Path | None:
    """Synthesize ``text`` to an ``.mp3`` file, returning its path or ``None``.

    Args:
        text: The Ukrainian text to speak.
        output_path: Destination ``.mp3`` path.
        voice: Optional edge-tts voice; a random configured voice is chosen
            when omitted.

    Returns:
        The written ``.mp3`` path, or ``None`` on any failure (offline-safe).
    """
    text = (text or "").strip()
    if not text:
        logger.warning("TTS skipped: empty text.")
        return None

    chosen_voice: str = voice or random.choice(config.TTS_VOICES)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        _run(_synthesize_async(text, output_path, chosen_voice, config.TTS_RATE))
    except ImportError:
        logger.warning("edge_tts is not installed; skipping voiceover.")
        return None
    except Exception as exc:  # network/websocket/NoAudioReceived, etc.
        logger.warning("TTS synthesis failed (offline-safe): %s", exc)
        return None

    if not output_path.is_file() or output_path.stat().st_size == 0:
        logger.warning("TTS produced no audio; skipping voiceover.")
        return None

    return output_path


def synthesize_scenario(scenario: Mapping[str, Any]) -> Path | None:
    """Synthesize a scenario's ``spec_text`` (fallback ``hook_text``).

    Returns ``None`` when TTS is disabled or synthesis fails.
    """
    if not config.TTS_ENABLED:
        return None

    text: str = str(scenario.get("spec_text") or scenario.get("hook_text") or "").strip()
    if not text:
        return None

    voice: str = random.choice(config.TTS_VOICES)
    cache: Path = _cache_path(text, voice, config.TTS_RATE)
    if cache.is_file() and cache.stat().st_size > 0:
        return cache

    return synthesize(text, cache, voice=voice)
