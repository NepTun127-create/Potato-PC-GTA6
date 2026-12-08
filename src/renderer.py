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
import re
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any, Mapping

from . import config, database, demo_state, tts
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


# Typographic punctuation that the bundled font may lack; mapped to ASCII
# equivalents so FFmpeg ``drawtext`` never renders a missing-glyph ``?`` box.
_TYPOGRAPHIC_REPLACEMENTS: dict[str, str] = {
    "\u2026": "...",  # horizontal ellipsis …
    "\u2192": "->",   # rightwards arrow →
    "\u2014": "-",    # em dash —
    "\u2013": "-",    # en dash –
    "\u00ab": '"',    # left guillemet «
    "\u00bb": '"',    # right guillemet »
}


def _sanitize_drawtext_glyphs(text: str) -> str:
    """Normalize ``text`` so every glyph renders cleanly in ``drawtext``.

    ``libfreetype`` renders ``\\r`` (CRLF) and Unicode line/paragraph
    separators as a ``?`` glyph, and the bundled font lacks emoji and
    typographic punctuation. This helper:

    * normalizes every line break to a pure LF (``\\n``);
    * replaces non-breaking spaces and tabs with a standard space;
    * strips control characters, C1 controls, and non-BMP (emoji) characters;
    * maps typographic punctuation to ASCII equivalents;
    * collapses redundant blank lines and trims surrounding whitespace.

    The result preserves all Ukrainian Cyrillic letters while guaranteeing no
    missing-glyph ``?`` boxes appear on published videos.
    """
    # 1. Normalize all line/paragraph separators to a single LF.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    for separator in ("\u2028", "\u2029", "\u0085", "\x0b", "\x0c"):
        text = text.replace(separator, "\n")

    # 2. Replace non-breaking spaces and tabs with a standard ASCII space.
    text = text.replace("\u00a0", " ").replace("\t", " ")

    # 3. Drop control/C1/non-BMP characters and map typographic punctuation.
    cleaned: list[str] = []
    for ch in text:
        code: int = ord(ch)
        if code > 0xFFFF:
            continue
        if code == 0x7F or 0x80 <= code <= 0x9F:
            continue
        if code < 32 and ch != "\n":
            continue
        cleaned.append(_TYPOGRAPHIC_REPLACEMENTS.get(ch, ch))
    text = "".join(cleaned)

    # 4. Collapse 3+ consecutive newlines to a single blank line and trim.
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _write_textfile(text: str, directory: Path, name: str) -> Path:
    """Write ``text`` as UTF-8 into ``directory`` and return the file path.

    Opens the file with ``newline="\\n"`` so no ``\\r`` (``0x0D``) bytes are
    ever written — even on Windows, where :meth:`Path.write_text` would
    otherwise translate ``\\n`` to ``\\r\\n`` and ``libfreetype`` would render
    the stray ``\\r`` as a ``?`` glyph. Using ``textfile=`` also avoids FFmpeg
    escaping issues with colons, quotes, ``%``, and Cyrillic characters.
    """
    path = directory / name
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return path


def _format_fps(value: float) -> str:
    """Format an FPS value without float artifacts (e.g. ``0.3`` not ``0.3000...``)."""
    return f"{value:g}"


def _hook_drawtext(font: str, hook: str) -> str:
    """Return the top hook-banner ``drawtext`` filter fragment."""
    return (
        f"drawtext=fontfile={font}:textfile={hook}:"
        f"fontsize=54:fontcolor=white:box=1:boxcolor=black@0.75:boxborderw=24:"
        f"x=(w-text_w)/2:y=185"
    )


def _spec_drawtext(font: str, spec: str) -> str:
    """Return the bottom spec-banner ``drawtext`` filter fragment."""
    return (
        f"drawtext=fontfile={font}:textfile={spec}:"
        f"fontsize=44:fontcolor=white:box=1:boxcolor=black@0.75:boxborderw=22:"
        f"x=(w-text_w)/2:y=h-text_h-280"
    )


def _hud_drawtext(font: str, text: str, color: str, enable: str) -> str:
    """Return a top-right FPS HUD ``drawtext`` filter fragment."""
    return (
        f"drawtext=fontfile={font}:text='{text}':"
        f"fontsize=42:fontcolor={color}:box=1:boxcolor=black@0.6:boxborderw=10:"
        f"x=w-text_w-45:y=95:enable='{enable}'"
    )


def _afterburner_osd_text(
    failure_mode: str, fps_start: int, fps_end: float
) -> str:
    """Return the 4-line RivaTuner/Afterburner telemetry text for a mode."""
    fps_end_str: str = _format_fps(fps_end)
    if failure_mode == "bsod_crash":
        fps_line: str = f"FPS: {fps_start} -> 0 (HALTED)"
    else:
        fps_line = f"FPS: {fps_start} -> {fps_end_str}"
    return "\n".join(
        (
            "GPU: 64C -> 127C",
            "VRAM: 2048/2048 MB -> 0/2048 MB",
            "CPU: 100%  FAN: 9999 RPM",
            fps_line,
        )
    )


def _afterburner_osd(
    font: str,
    failure_mode: str,
    fps_start: int,
    fps_end: float,
    textfile: Path,
) -> str:
    """Return an amber-orange RivaTuner/Afterburner OSD ``drawtext`` fragment.

    Renders a 4-line telemetry block in the upper-left safe margin using a
    ``textfile`` (with ``expansion=none``) so colons and percent signs need no
    escaping and multi-line text is supported.
    """
    text: str = _afterburner_osd_text(failure_mode, fps_start, fps_end)
    textfile.write_text(text, encoding="utf-8")
    osd_file: str = _format_ffmpeg_filter_path(textfile)
    return (
        f"drawtext=fontfile={font}:textfile={osd_file}:expansion=none:"
        f"fontsize=34:fontcolor=#FF8C00:line_spacing=8:"
        f"box=1:boxcolor=black@0.55:boxborderw=12:x=45:y=95"
    )


def _build_audio_parts(
    failure_mode: str, has_audio: bool, tts_present: bool
) -> list[str]:
    """Build the audio filter chain for a failure mode, optionally with TTS.

    When ``tts_present`` is true, the fan is ducked while the voiceover speaks
    and a third ``[3:a]`` input is mixed in. Mode-specific tails (BSOD mute,
    VRAM bit-crush, jet turbine boost) are preserved.
    """
    if not has_audio:
        if tts_present:
            return [
                "anullsrc=channel_layout=stereo:sample_rate=44100,atrim=0:10[fan]",
                "[3:a]aformat=sample_rates=44100:channel_layouts=stereo,"
                "adelay=200|200,atrim=0:10,asetpts=N/SR/TB[tts]",
                "[fan][tts]amix=inputs=2:duration=first:dropout_transition=0:"
                "normalize=0[aout]",
            ]
        return [
            "anullsrc=channel_layout=stereo:sample_rate=44100,atrim=0:10[aout]"
        ]

    fan: str = (
        "[1:a]aformat=sample_rates=44100:channel_layouts=stereo,"
        "aloop=loop=-1,atrim=0:10,asetpts=N/SR/TB"
    )
    if failure_mode == "jet_takeoff":
        fan += ",volume=1.35"
    if tts_present:
        fan += ",volume='if(between(t,0.2,3.8),0.25,1)':eval=frame"
    fan += "[fan]"

    beep_delay: str = {
        "bsod_crash": "5000|5000",
        "powerpoint_slideshow": "4500|4500",
        "jet_takeoff": "5500|5500",
        "vram_artifact_hell": "4000|4000",
        "thermal_meltdown": "4000|4000",
    }.get(failure_mode, "4000|4000")
    beep: str = (
        "[2:a]aformat=sample_rates=44100:channel_layouts=stereo,"
        f"adelay={beep_delay},atrim=0:10,asetpts=N/SR/TB[beep]"
    )

    parts: list[str] = [fan, beep]
    if tts_present:
        parts.append(
            "[3:a]aformat=sample_rates=44100:channel_layouts=stereo,"
            "adelay=200|200,atrim=0:10,asetpts=N/SR/TB[tts]"
        )

    inputs: str = "3" if tts_present else "2"
    src: str = "[fan][beep][tts]" if tts_present else "[fan][beep]"
    normalize: str = (
        ":normalize=0"
        if (tts_present or failure_mode == "vram_artifact_hell")
        else ""
    )

    if failure_mode == "bsod_crash":
        parts.append(
            f"{src}amix=inputs={inputs}:duration=first:dropout_transition=0"
            f"{normalize}[amix]"
        )
        parts.append("[amix]volume=0:enable='gte(t,5.05)'[aout]")
    elif failure_mode == "vram_artifact_hell":
        parts.append(
            f"{src}amix=inputs={inputs}:duration=first:dropout_transition=0"
            f"{normalize}[amix]"
        )
        parts.append("[amix]asplit=2[aclean][adirty]")
        parts.append("[aclean]atrim=0:4,asetpts=PTS-STARTPTS[a1]")
        parts.append(
            "[adirty]atrim=4:10,asetpts=PTS-STARTPTS,"
            "acrusher=bits=4:mode=log:aa=1[a2]"
        )
        parts.append("[a1][a2]concat=n=2:v=0:a=1[aout]")
    else:
        parts.append(
            f"{src}amix=inputs={inputs}:duration=first:dropout_transition=0"
            f"{normalize}[aout]"
        )

    return parts


def _build_filter_complex(
    hook_textfile: Path,
    spec_textfile: Path,
    font_path: Path,
    fps_start: int,
    fps_end: float,
    has_audio: bool,
    failure_mode: str = config.DEFAULT_FAILURE_MODE,
    tts_path: Path | None = None,
) -> str:
    """Build the deterministic FFmpeg ``-filter_complex`` graph string.

    Dispatches on ``failure_mode`` to produce one of five distinct visual
    degradation choreographies (thermal meltdown, BSOD crash, PowerPoint
    slideshow, jet takeoff, or VRAM artifact hell), each with a matching
    DSP audio treatment.
    """
    font = _format_ffmpeg_filter_path(font_path)
    hook = _format_ffmpeg_filter_path(hook_textfile)
    spec = _format_ffmpeg_filter_path(spec_textfile)
    fps_end_str = _format_fps(fps_end)
    tts_present: bool = tts_path is not None
    osd_textfile: Path = hook_textfile.parent / "osd.txt"

    video_parts: list[str]
    audio_parts: list[str]

    if failure_mode == "bsod_crash":
        video_parts = [
            "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,"
            "crop=1080:1920,setsar=1,fps=30[base]",
            "[base]drawbox=x=0:y=0:w=iw:h=ih:color=#0078D7@0.97:t=fill:"
            "enable='gte(t,5)'[bsod]",
            f"[bsod]drawtext=fontfile={font}:text='\\:(':fontsize=120:"
            f"fontcolor=white:x=(w-text_w)/2:y=500:enable='gte(t,5)'[bsod1]",
            f"[bsod1]drawtext=fontfile={font}:text='CRITICAL_PROCESS_DIED\\: "
            f"GTA6.EXE':fontsize=48:fontcolor=white:x=(w-text_w)/2:y=700:"
            f"enable='gte(t,5)'[bsod2]",
            f"[bsod2]drawtext=fontfile={font}:text='0 FPS - SYSTEM HALTED':"
            f"fontsize=48:fontcolor=white:x=(w-text_w)/2:y=850:"
            f"enable='gte(t,5)'[bsod3]",
            f"[bsod3]{_hook_drawtext(font, hook)}[hook]",
            f"[hook]{_spec_drawtext(font, spec)}[spec]",
            f"[spec]{_hud_drawtext(font, f'{fps_start} FPS', '#00FF66', 'lt(t,5)')}"
            f"[fps1]",
            f"[fps1]{_hud_drawtext(font, '0 FPS', '#FF2A2A', 'gte(t,5)')}[hud]",
            f"[hud]{_afterburner_osd(font, failure_mode, fps_start, fps_end, osd_textfile)}[vout]",
        ]
        audio_parts = _build_audio_parts(failure_mode, has_audio, tts_present)

    elif failure_mode == "powerpoint_slideshow":
        video_parts = [
            "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,"
            "crop=1080:1920,setsar=1,fps=30,"
            "select='if(lt(t,5),not(mod(n,15)),not(mod(n,45)))',fps=30[base]",
            "[base]split[clean][lowres]",
            "[lowres]scale=180:320:flags=neighbor,scale=1080:1920:flags=neighbor"
            "[pix]",
            "[clean][pix]overlay=enable='gte(t,1.5)'[ovl]",
            "[ovl]drawgrid=width=0:height=6:thickness=1:color=black@0.25[grid]",
            f"[grid]{_hook_drawtext(font, hook)}[hook]",
            f"[hook]{_spec_drawtext(font, spec)}[spec]",
            f"[spec]{_hud_drawtext(font, '2 FPS', '#FFD700', 'lt(t,5)')}[fps1]",
            f"[fps1]{_hud_drawtext(font, '0.6 FPS', '#FF2A2A', 'gte(t,5)')}[hud]",
            f"[hud]{_afterburner_osd(font, failure_mode, fps_start, fps_end, osd_textfile)}[vout]",
        ]
        audio_parts = _build_audio_parts(failure_mode, has_audio, tts_present)

    elif failure_mode == "jet_takeoff":
        video_parts = [
            "[0:v]scale=1120:1980:force_original_aspect_ratio=increase,"
            "crop=1120:1980,setsar=1,fps=30[scaled]",
            "[scaled]crop=1080:1920:'20+14*sin(t*55)':'30+14*cos(t*48)'[shake]",
            "[shake]eq=brightness='if(gte(t,4),min(0.35,(t-4)*0.07),0)'[bright]",
            f"[bright]{_hook_drawtext(font, hook)}[hook]",
            f"[hook]{_spec_drawtext(font, spec)}[spec]",
            f"[spec]{_hud_drawtext(font, f'{fps_start} FPS', '#00FF66', 'lt(t,4)')}"
            f"[fps1]",
            f"[fps1]{_hud_drawtext(font, '999 FPS', '#FFD700', 'between(t,4,7)')}"
            f"[fps2]",
            f"[fps2]{_hud_drawtext(font, '0.1 FPS CRITICAL', '#FF2A2A', 'gte(t,7)')}"
            f"[hud]",
            f"[hud]{_afterburner_osd(font, failure_mode, fps_start, fps_end, osd_textfile)}[vout]",
        ]
        audio_parts = _build_audio_parts(failure_mode, has_audio, tts_present)

    elif failure_mode == "vram_artifact_hell":
        video_parts = [
            "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,"
            "crop=1080:1920,setsar=1,fps=30,"
            "select='if(lt(t,4),1,not(mod(n,150)))',fps=30[base]",
            "[base]split[clean][lowres]",
            "[lowres]scale=180:320:flags=neighbor,scale=1080:1920:flags=neighbor"
            "[pix]",
            "[clean][pix]overlay=enable='gte(t,4)'[ovl]",
            "[ovl]negate=enable='between(t,4.0,4.6)+between(t,6.0,6.8)+gte(t,8.2)'"
            "[neg]",
            "[neg]hue=h='(t-4)*140':enable='gte(t,4)'[hue]",
            f"[hue]{_hook_drawtext(font, hook)}[hook]",
            f"[hook]{_spec_drawtext(font, spec)}[spec]",
            f"[spec]{_hud_drawtext(font, f'{fps_start} FPS', '#00FF66', 'lt(t,4)')}"
            f"[fps1]",
            f"[fps1]{_hud_drawtext(font, '0.2 FPS', '#FF2A2A', 'gte(t,4)')}[hud]",
            f"[hud]{_afterburner_osd(font, failure_mode, fps_start, fps_end, osd_textfile)}[vout]",
        ]
        audio_parts = _build_audio_parts(failure_mode, has_audio, tts_present)

    else:  # thermal_meltdown (default)
        video_parts = [
            # Seamless loop normalization + dynamic FPS stutter: 0-3s smooth,
            # 3-7s every 5th frame (6 FPS), 7-10s every 20th (1.5 FPS).
            "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,"
            "crop=1080:1920,setsar=1,fps=30,"
            "select='if(lt(t,3),1,if(lt(t,7),not(mod(n,5)),not(mod(n-210,20))))',"
            "fps=30[base]",
            "[base]split[clean][lowres]",
            "[lowres]scale=180:320:flags=neighbor,scale=1080:1920:flags=neighbor"
            "[pix]",
            "[clean][pix]overlay=enable='gt(t,4)'[ovl]",
            "[ovl]eq=gamma_r='if(gt(t,5),1.6+0.3*sin(t*12),1.0)'[therm]",
            f"[therm]{_hook_drawtext(font, hook)}[hook]",
            f"[hook]{_spec_drawtext(font, spec)}[spec]",
            f"[spec]{_hud_drawtext(font, f'{fps_start} FPS', '#00FF66', 'lt(t,3)')}"
            f"[fps1]",
            f"[fps1]{_hud_drawtext(font, '9 FPS', '#FFD700', 'between(t,3,7)')}"
            f"[fps2]",
            f"[fps2]{_hud_drawtext(font, f'{fps_end_str} FPS CRITICAL', '#FF2A2A', 'gte(t,7)')}"
            f"[hud]",
            f"[hud]{_afterburner_osd(font, failure_mode, fps_start, fps_end, osd_textfile)}[vout]",
        ]
        audio_parts = _build_audio_parts(failure_mode, has_audio, tts_present)

    return ";".join(video_parts + audio_parts)


def _build_ffmpeg_command(
    loop_path: Path,
    fan_noise: Path | None,
    error_beep: Path | None,
    filter_complex: str,
    output_path: Path,
    has_audio: bool,
    tts_path: Path | None = None,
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
    if tts_path is not None:
        cmd += ["-i", str(tts_path)]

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


def _select_error_sfx(failure_mode: str = config.DEFAULT_FAILURE_MODE) -> Path | None:
    """Choose a mode-appropriate error sound effect from ``AUDIO_DIR``.

    Prefers a filename matching the failure mode's signature sound (``*kettle*``
    for thermal meltdown, ``*alarm*`` for the slideshow, ``*thud*`` for BSOD /
    jet takeoff, ``error_beep`` for VRAM artifacts), falling back to any
    non-fan ``*.mp3`` and finally :data:`ERROR_BEEP_FILENAME`. Returns ``None``
    when no usable error SFX is present.
    """
    mode_keywords: dict[str, tuple[str, ...]] = {
        "thermal_meltdown": ("kettle",),
        "powerpoint_slideshow": ("alarm",),
        "bsod_crash": ("thud",),
        "jet_takeoff": ("thud",),
        "vram_artifact_hell": ("error_beep",),
    }
    keywords = mode_keywords.get(failure_mode, ())

    candidates: list[Path] = [
        path
        for path in config.AUDIO_DIR.glob("*.mp3")
        if not path.name.startswith(".") and path.name != FAN_NOISE_FILENAME
    ]
    if not candidates:
        fallback: Path = config.AUDIO_DIR / ERROR_BEEP_FILENAME
        return fallback if fallback.is_file() else None

    for keyword in keywords:
        for path in candidates:
            if keyword in path.name.lower():
                return path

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
    failure_mode = str(scenario.get("failure_mode", config.DEFAULT_FAILURE_MODE))
    if failure_mode not in config.FAILURE_MODES:
        failure_mode = config.DEFAULT_FAILURE_MODE

    if output_path is None:
        output_path = (
            config.OUTPUT_DIR / f"video_{scenario['id']}_{Path(loop_tag).stem}.mp4"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fan_noise = config.AUDIO_DIR / FAN_NOISE_FILENAME
    error_beep = _select_error_sfx(failure_mode)
    has_audio = fan_noise.is_file() and error_beep is not None

    tts_path: Path | None = tts.synthesize_scenario(scenario)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        hook_file = _write_textfile(
            _wrap_text(_sanitize_drawtext_glyphs(str(scenario["hook_text"]))),
            tmp_dir,
            "hook.txt",
        )
        spec_file = _write_textfile(
            _wrap_text(_sanitize_drawtext_glyphs(str(scenario["spec_text"]))),
            tmp_dir,
            "spec.txt",
        )
        filter_complex = _build_filter_complex(
            hook_file, spec_file, font_path, fps_start, fps_end, has_audio,
            failure_mode, tts_path,
        )
        cmd = _build_ffmpeg_command(
            loop_path,
            fan_noise if has_audio else None,
            error_beep if has_audio else None,
            filter_complex,
            output_path,
            has_audio,
            tts_path,
        )
        logger.info(
            "Rendering %s -> %s [mode=%s]", loop_tag, output_path, failure_mode
        )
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
    """Render the next ``'planned'`` row, or ``None`` if the queue is empty.

    In ``preview`` mode, demo rotation is applied so consecutive ``--preview``
    runs pick a fresh scenario, loop, and failure mode.
    """
    seen_ids: list[int] = []
    if preview:
        row, seen_ids = demo_state.select_next_demo_item()
    else:
        row = database.get_next_planned_item()
    if row is None:
        logger.info("No planned items in the queue.")
        return None
    result = _render_row(row, preview)
    if preview:
        demo_state.record_rotation(
            int(row["id"]),
            str(row["loop_tag"]),
            str(row["failure_mode"]),
            seen_ids,
        )
    return result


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
