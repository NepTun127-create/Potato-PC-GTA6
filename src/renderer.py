"""Stage 4 — Video renderer (FFmpeg compositing and GPU-degradation pipeline).

This module turns a planned scenario (a row from ``content_plan``) into a
10-second, 1080x1920 vertical MP4 that satirizes running GTA 6 on a weak
laptop. It composites a character reaction loop with a progressive
"potato PC" degradation (FPS stutter, pixelation, thermal red tint), overlays
Cyrillic hook/spec banners and a dynamic FPS HUD, and mixes background audio.

It also generates placeholder loop/audio assets via FFmpeg ``lavfi`` sources
so the pipeline works end-to-end before the real Veo 3 assets arrive.
"""

from __future__ import annotations

import argparse
import logging
import random
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any, Mapping

from . import config, database
from .exceptions import RendererDependencyError, RendererError

logger = logging.getLogger(__name__)

# Audio asset filenames expected inside ``AUDIO_DIR``.
FAN_NOISE_FILENAME: str = "freesound_community-computerfanloop-43923.mp3"
ERROR_BEEP_FILENAME: str = "freesound_community-alarm-clock-90867.mp3"

# Minimum acceptable output size (bytes) to guard against empty/corrupt files.
_MIN_OUTPUT_BYTES: int = 50_000


def _configure_utf8_stdio() -> None:
    """Reconfigure stdout/stderr to UTF-8 on Windows (no-op elsewhere)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def _require_ffmpeg() -> None:
    """Raise :class:`RendererDependencyError` if no FFmpeg binary is available."""
    config.resolve_ffmpeg_binary()


def _run_ffmpeg(args: list[str]) -> None:
    """Run an FFmpeg command, raising :class:`RendererError` on failure."""
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        logger.error("FFmpeg failed (exit %d):\n%s", result.returncode, result.stderr)
        raise RendererError(
            f"FFmpeg exited with code {result.returncode}: {result.stderr[-500:]}"
        )


def _format_ffmpeg_filter_path(path: Path) -> str:
    """Format a filesystem path for safe use inside FFmpeg filter options.

    FFmpeg's ``drawtext`` ``fontfile=``/``textfile=`` options treat ``\\`` as
    an escape character and ``:`` as an option delimiter, which breaks Windows
    paths like ``C:\\Users\\...``. This helper:

    * normalizes to forward slashes (``path.resolve().as_posix()``);
    * escapes colons (``:`` -> ``\\:``);
    * escapes single quotes (``'`` -> ``\\'``).

    The result is safe to embed directly into a filter graph string.
    """
    normalized: str = path.resolve().as_posix()
    return normalized.replace(":", "\\:").replace("'", "\\'")


def _wrap_text(text: str, width: int = config.TEXT_WRAP_WIDTH) -> str:
    """Wrap ``text`` to ``width`` characters per line for safe overlays."""
    return textwrap.fill(text, width=width)


def _write_textfile(text: str, directory: Path, name: str) -> Path:
    """Write ``text`` as UTF-8 into ``directory`` and return the file path.

    Using ``textfile=`` avoids FFmpeg escaping issues with colons, quotes,
    ``%``, and Cyrillic characters.
    """
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


def _format_fps(value: float) -> str:
    """Format an FPS value without float artifacts (e.g. ``0.3`` not ``0.3000...``)."""
    return f"{value:g}"


def _build_filter_complex(
    hook_textfile: Path,
    spec_textfile: Path,
    font_path: Path,
    fps_start: int,
    fps_end: float,
    has_audio: bool,
) -> str:
    """Build the deterministic FFmpeg ``-filter_complex`` graph string."""
    font = _format_ffmpeg_filter_path(font_path)
    hook = _format_ffmpeg_filter_path(hook_textfile)
    spec = _format_ffmpeg_filter_path(spec_textfile)
    fps_end_str = _format_fps(fps_end)

    parts: list[str] = [
        # 1. Seamless loop normalization + dynamic FPS stutter.
        #    The ``fps`` filter cannot take a time-varying expression, so we
        #    normalize to 30 FPS, drop frames with ``select`` (0-3s smooth,
        #    3-7s every 5th frame = 6 FPS, 7-10s every 20th = 1.5 FPS), then
        #    re-duplicate to 30 FPS so the container stays TikTok-compatible.
        "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,"
        "crop=1080:1920,setsar=1,fps=30,"
        "select='if(lt(t,3),1,if(lt(t,7),not(mod(n,5)),not(mod(n-210,20))))',"
        "fps=30[base]",
        # 2. Pixelation degradation (t > 4) via nearest-neighbor down/up-scale.
        "[base]split[clean][lowres]",
        "[lowres]scale=180:320:flags=neighbor,scale=1080:1920:flags=neighbor[pix]",
        "[clean][pix]overlay=enable='gt(t,4)'[ovl]",
        # 3. Thermal red overheating (t > 5).
        "[ovl]eq=gamma_r='if(gt(t,5),1.6+0.3*sin(t*12),1.0)'[therm]",
        # 4. Top hook banner.
        f"[therm]drawtext=fontfile={font}:textfile={hook}:"
        f"fontsize=54:fontcolor=white:box=1:boxcolor=black@0.75:boxborderw=24:"
        f"x=(w-text_w)/2:y=185[hook]",
        # 5. Bottom spec banner.
        f"[hook]drawtext=fontfile={font}:textfile={spec}:"
        f"fontsize=44:fontcolor=white:box=1:boxcolor=black@0.75:boxborderw=22:"
        f"x=(w-text_w)/2:y=h-text_h-280[spec]",
        # 6. Dynamic top-right FPS HUD (three time-gated stages).
        f"[spec]drawtext=fontfile={font}:text='{fps_start} FPS':"
        f"fontsize=42:fontcolor=#00FF66:box=1:boxcolor=black@0.6:boxborderw=10:"
        f"x=w-text_w-45:y=95:enable='lt(t,3)'[fps1]",
        f"[fps1]drawtext=fontfile={font}:text='9 FPS':"
        f"fontsize=42:fontcolor=#FFD700:box=1:boxcolor=black@0.6:boxborderw=10:"
        f"x=w-text_w-45:y=95:enable='between(t,3,7)'[fps2]",
        f"[fps2]drawtext=fontfile={font}:text='{fps_end_str} FPS CRITICAL':"
        f"fontsize=42:fontcolor=#FF2A2A:box=1:boxcolor=black@0.6:boxborderw=10:"
        f"x=w-text_w-45:y=95:enable='gte(t,7)'[vout]",
    ]

    if has_audio:
        parts += [
            "[1:a]aformat=sample_rates=44100:channel_layouts=stereo,"
            "aloop=loop=-1,atrim=0:10,asetpts=N/SR/TB[fan]",
            "[2:a]aformat=sample_rates=44100:channel_layouts=stereo,"
            "adelay=4000|4000,atrim=0:10,asetpts=N/SR/TB[beep]",
            "[fan][beep]amix=inputs=2:duration=first:dropout_transition=0[aout]",
        ]
    else:
        parts.append("anullsrc=channel_layout=stereo:sample_rate=44100,atrim=0:10[aout]")

    return ";".join(parts)


def _build_ffmpeg_command(
    loop_path: Path,
    fan_noise: Path | None,
    error_beep: Path | None,
    filter_complex: str,
    output_path: Path,
    has_audio: bool,
) -> list[str]:
    """Assemble the full FFmpeg command line for a single render."""
    cmd: list[str] = [
        config.resolve_ffmpeg_binary(),
        "-y",
        "-stream_loop", "-1",
        "-t", str(config.VIDEO_DURATION_SECONDS),
        "-i", str(loop_path),
    ]
    if has_audio:
        cmd += ["-i", str(fan_noise), "-i", str(error_beep)]

    cmd += [
        "-filter_complex", filter_complex,
        "-map", "[vout]",
        "-map", "[aout]",
        "-r", str(config.OUTPUT_FPS),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "veryfast",
        "-crf", "23",
        "-c:a", "aac",
        "-ar", "44100",
        "-movflags", "+faststart",
        "-t", str(config.VIDEO_DURATION_SECONDS),
        str(output_path),
    ]
    return cmd


def _generate_loop_placeholder(
    output_path: Path, loop_name: str, font_path: Path | None
) -> None:
    """Generate a 4-second 1080x1920 H.264 placeholder loop via ``testsrc2``."""
    vf = "testsrc2=size=1080x1920:rate=30"
    if font_path is not None:
        vf += (
            f",drawtext=fontfile={font_path}:text='{loop_name}':"
            f"fontsize=60:fontcolor=white:x=(w-text_w)/2:y=(h-text_h)/2"
        )
    _run_ffmpeg([
        config.resolve_ffmpeg_binary(), "-y",
        "-f", "lavfi", "-i", vf,
        "-t", "4",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "veryfast", "-crf", "23",
        str(output_path),
    ])


def _generate_audio_placeholder(output_path: Path, source: str) -> None:
    """Generate a 10-second placeholder MP3 from a ``lavfi`` audio source."""
    _run_ffmpeg([
        config.resolve_ffmpeg_binary(), "-y",
        "-f", "lavfi", "-i", source,
        "-t", "10",
        "-c:a", "libmp3lame", "-q:a", "4",
        str(output_path),
    ])


def ensure_placeholder_assets(overwrite: bool = False) -> list[Path]:
    """Generate missing placeholder loop/audio assets.

    Returns the list of files created. Existing files are never overwritten
    unless ``overwrite=True``.
    """
    _require_ffmpeg()
    config.ensure_directories()

    try:
        font_path: Path | None = config.resolve_font_path()
    except RendererDependencyError:
        logger.warning("No font found; generating placeholders without text labels.")
        font_path = None

    created: list[Path] = []

    for filename in config.discover_loop_filenames():
        target = config.LOOPS_DIR / filename
        if target.is_file() and not overwrite:
            continue
        _generate_loop_placeholder(target, Path(filename).stem, font_path)
        created.append(target)

    audio_sources: dict[str, str] = {
        FAN_NOISE_FILENAME: "anoisesrc=color=pink:sample_rate=44100",
        ERROR_BEEP_FILENAME: "sine=frequency=880:sample_rate=44100",
    }
    for filename, source in audio_sources.items():
        target = config.AUDIO_DIR / filename
        if target.is_file() and not overwrite:
            continue
        _generate_audio_placeholder(target, source)
        created.append(target)

    return created


def _select_error_sfx() -> Path | None:
    """Randomly choose an error sound effect from ``AUDIO_DIR``.

    Picks a non-hidden ``*.mp3`` file excluding the fan-noise loop, falling
    back to :data:`ERROR_BEEP_FILENAME` when no other ``.mp3`` exists. Returns
    ``None`` when no usable error SFX is present.
    """
    candidates: list[Path] = [
        path
        for path in config.AUDIO_DIR.glob("*.mp3")
        if not path.name.startswith(".") and path.name != FAN_NOISE_FILENAME
    ]
    if not candidates:
        fallback: Path = config.AUDIO_DIR / ERROR_BEEP_FILENAME
        return fallback if fallback.is_file() else None
    return random.choice(candidates)


def render_scenario(
    scenario: Mapping[str, Any],
    output_path: Path | None = None,
    auto_placeholders: bool = True,
) -> Path:
    """Render a single scenario into a vertical MP4 and return its path."""
    _require_ffmpeg()

    required = ("id", "hook_text", "spec_text", "loop_tag", "fps_start", "fps_end")
    missing = [key for key in required if key not in scenario]
    if missing:
        raise RendererError(f"Scenario is missing required keys: {missing}")

    loop_tag = str(scenario["loop_tag"])
    loop_path = config.LOOPS_DIR / loop_tag
    if not loop_path.is_file():
        if auto_placeholders:
            ensure_placeholder_assets()
        if not loop_path.is_file():
            raise RendererError(f"Loop asset not found: {loop_path}")

    font_path = config.resolve_font_path()
    fps_start = int(scenario["fps_start"])
    fps_end = float(scenario["fps_end"])

    if output_path is None:
        output_path = (
            config.OUTPUT_DIR / f"video_{scenario['id']}_{Path(loop_tag).stem}.mp4"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fan_noise = config.AUDIO_DIR / FAN_NOISE_FILENAME
    error_beep = _select_error_sfx()
    has_audio = fan_noise.is_file() and error_beep is not None

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        hook_file = _write_textfile(
            _wrap_text(str(scenario["hook_text"])), tmp_dir, "hook.txt"
        )
        spec_file = _write_textfile(
            _wrap_text(str(scenario["spec_text"])), tmp_dir, "spec.txt"
        )
        filter_complex = _build_filter_complex(
            hook_file, spec_file, font_path, fps_start, fps_end, has_audio
        )
        cmd = _build_ffmpeg_command(
            loop_path,
            fan_noise if has_audio else None,
            error_beep if has_audio else None,
            filter_complex,
            output_path,
            has_audio,
        )
        logger.info("Rendering %s -> %s", loop_tag, output_path)
        _run_ffmpeg(cmd)

    if not output_path.is_file() or output_path.stat().st_size <= _MIN_OUTPUT_BYTES:
        raise RendererError(f"Rendered file missing or too small: {output_path}")

    return output_path


def _render_row(row: sqlite3.Row, preview: bool) -> Path:
    """Render a database row, updating its status unless ``preview`` is set."""
    scenario = dict(row)
    output_path = (
        config.OUTPUT_DIR / f"video_{row['id']}_{Path(row['loop_tag']).stem}.mp4"
    )
    try:
        result = render_scenario(scenario, output_path=output_path)
    except RendererError:
        if not preview:
            database.update_item_status(row["id"], "failed")
        raise
    if not preview:
        database.update_item_status(row["id"], "rendered")
    return result


def render_next_planned(preview: bool = False) -> Path | None:
    """Render the oldest ``'planned'`` row, or ``None`` if the queue is empty."""
    row = database.get_next_planned_item()
    if row is None:
        logger.info("No planned items in the queue.")
        return None
    return _render_row(row, preview)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="renderer",
        description="Render GTA 6 potato-PC videos from the content plan.",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Render the next planned item without changing its DB status.",
    )
    parser.add_argument(
        "--id",
        type=int,
        help="Render a specific database row by ID.",
    )
    parser.add_argument(
        "--generate-placeholders",
        action="store_true",
        help="Generate placeholder loop/audio assets and exit.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _build_arg_parser().parse_args(argv)

    if args.generate_placeholders:
        created = ensure_placeholder_assets()
        logger.info("Generated %d placeholder asset(s).", len(created))
        return 0

    if args.id is not None:
        row = database.get_item_by_id(args.id)
        if row is None:
            logger.error("No row with id=%d.", args.id)
            return 1
        try:
            result = _render_row(row, preview=False)
        except RendererError as exc:
            logger.error("Render failed: %s", exc)
            return 1
        logger.info("Rendered %s", result)
        return 0

    try:
        result = render_next_planned(preview=args.preview)
    except RendererError as exc:
        logger.error("Render failed: %s", exc)
        return 1

    if result is None:
        logger.info("Nothing to render.")
        return 0
    logger.info("Rendered %s", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
