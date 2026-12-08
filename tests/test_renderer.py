"""Unit tests for the Stage 4 FFmpeg renderer (``src.renderer``)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import config, renderer
from src.exceptions import RendererDependencyError, RendererError


def _scenario(**overrides: object) -> dict:
    base: dict = {
        "id": 1,
        "hook_text": "GTA 6 НА СЛАБКОМУ НОУТІ",
        "spec_text": "Intel Celeron, 4 ГБ RAM",
        "loop_tag": "panic_sweat.mp4",
        "fps_start": 60,
        "fps_end": 0.4,
        "failure_mode": "thermal_meltdown",
    }
    base.update(overrides)
    return base


class ResolveFontPathTests(unittest.TestCase):
    """Font resolution and missing-font error handling."""

    def test_returns_preferred_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fonts = Path(tmp)
            (fonts / "NotoSans-Bold.ttf").write_text("fake", encoding="utf-8")
            with patch("src.config.FONTS_DIR", fonts):
                result = config.resolve_font_path()
            self.assertEqual(result, fonts / "NotoSans-Bold.ttf")

    def test_falls_back_to_any_ttf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fonts = Path(tmp)
            (fonts / "SomeOther.ttf").write_text("fake", encoding="utf-8")
            with patch("src.config.FONTS_DIR", fonts):
                result = config.resolve_font_path()
            self.assertEqual(result, fonts / "SomeOther.ttf")

    def test_raises_when_no_font(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fonts = Path(tmp)
            with patch("src.config.FONTS_DIR", fonts):
                with self.assertRaises(RendererDependencyError):
                    config.resolve_font_path()


class TextWrappingTests(unittest.TestCase):
    """Text wrapping and safe textfile creation."""

    def test_wrap_text_respects_width(self) -> None:
        text = "Це дуже довгий український текст який потрібно перенести на кілька рядків"
        wrapped = renderer._wrap_text(text, width=26)
        for line in wrapped.splitlines():
            self.assertLessEqual(len(line), 26)

    def test_write_textfile_handles_special_characters(self) -> None:
        text = "Хук: 100% 'цитата' — тест"
        with tempfile.TemporaryDirectory() as tmp:
            path = renderer._write_textfile(text, Path(tmp), "hook.txt")
            self.assertEqual(path.read_text(encoding="utf-8"), text)
            self.assertEqual(path.name, "hook.txt")


class GlyphSanitizationTests(unittest.TestCase):
    """UTF-8 glyph sanitization prevents missing-glyph ``?`` boxes."""

    def test_ukrainian_letters_write_cleanly_without_corruption(self) -> None:
        text = "І Ї Є Ґ — український тест"
        with tempfile.TemporaryDirectory() as tmp:
            path = renderer._write_textfile(text, Path(tmp), "uk.txt")
            written = path.read_text(encoding="utf-8")
        self.assertNotIn("?", written)
        for letter in ("І", "Ї", "Є", "Ґ"):
            self.assertIn(letter, written)

    def test_sanitize_strips_non_bmp_emoji(self) -> None:
        text = "GTA 6 🔥💀 на слабкому ноуті"
        result = renderer._sanitize_drawtext_glyphs(text)
        self.assertNotIn("🔥", result)
        self.assertNotIn("💀", result)
        self.assertIn("GTA 6", result)
        self.assertIn("на слабкому ноуті", result)

    def test_sanitize_replaces_typographic_symbols(self) -> None:
        text = "Охолодження — пакет… «цитата» → тест"
        result = renderer._sanitize_drawtext_glyphs(text)
        self.assertEqual(result, 'Охолодження - пакет... "цитата" -> тест')

    def test_sanitize_preserves_ukrainian_letters(self) -> None:
        text = "І Ї Є Ґ А Я а я"
        self.assertEqual(renderer._sanitize_drawtext_glyphs(text), text)

    def test_sanitized_text_writes_cleanly(self) -> None:
        text = "GTA 6 🔥 — «тест»"
        with tempfile.TemporaryDirectory() as tmp:
            path = renderer._write_textfile(
                renderer._sanitize_drawtext_glyphs(text), Path(tmp), "clean.txt"
            )
            written = path.read_text(encoding="utf-8")
        self.assertNotIn("?", written)
        self.assertNotIn("🔥", written)
        self.assertNotIn("—", written)
        self.assertNotIn("«", written)

    def test_write_textfile_never_emits_cr_bytes(self) -> None:
        # Multi-paragraph Ukrainian text with CRLF, Unicode line separators,
        # non-breaking spaces, and emojis must write as pure LF with no `?`.
        text = (
            "Перший абзац\r\n"
            "Другий абзац\u2028"
            "Третій\u00a0абзац 🔥\u2029"
            "Четвертий абзац"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = renderer._write_textfile(
                renderer._sanitize_drawtext_glyphs(text), Path(tmp), "multi.txt"
            )
            raw = path.read_bytes()
        self.assertIn(b"\n", raw)
        self.assertNotIn(b"\r", raw)
        self.assertNotIn(b"?", raw)
        self.assertNotIn(b"\xc2\xa0", raw)  # no non-breaking space
        self.assertNotIn(b"\xf0\x9f\x94\xa5", raw)  # no fire emoji

    def test_sanitize_normalizes_line_separators(self) -> None:
        text = "a\r\nb\rc\u2028d\u2029e\u0085f\x0bg\x0ch"
        result = renderer._sanitize_drawtext_glyphs(text)
        self.assertNotIn("\r", result)
        self.assertNotIn("\u2028", result)
        self.assertNotIn("\u2029", result)
        self.assertNotIn("\u0085", result)
        self.assertNotIn("\x0b", result)
        self.assertNotIn("\x0c", result)
        self.assertEqual(result.count("\n"), 7)

    def test_sanitize_collapses_blank_lines_and_trims(self) -> None:
        text = "  перший\n\n\n\nдругий  "
        result = renderer._sanitize_drawtext_glyphs(text)
        self.assertEqual(result, "перший\n\nдругий")


class FilterComplexTests(unittest.TestCase):
    """FFmpeg ``-filter_complex`` graph construction."""

    def _build(self, has_audio: bool = True) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            hook = tmp_dir / "hook.txt"
            spec = tmp_dir / "spec.txt"
            hook.write_text("hook", encoding="utf-8")
            spec.write_text("spec", encoding="utf-8")
            return renderer._build_filter_complex(
                hook, spec, Path("/fonts/f.ttf"), 55, 0.3, has_audio
            )

    def test_contains_resolution_and_fps_stutter(self) -> None:
        fc = self._build()
        self.assertIn("1080:1920", fc)
        self.assertIn("fps=30", fc)
        self.assertIn("select='if(lt(t,3),1,if(lt(t,7),not(mod(n,5))", fc)
        self.assertIn("not(mod(n-210,20))", fc)

    def test_contains_pixelation_and_thermal(self) -> None:
        fc = self._build()
        self.assertIn("flags=neighbor", fc)
        self.assertIn("gamma_r", fc)
        self.assertIn("overlay=enable='gt(t,4)'", fc)

    def test_contains_banner_positions(self) -> None:
        fc = self._build()
        self.assertIn("y=185", fc)
        self.assertIn("y=h-text_h-280", fc)

    def test_contains_three_fps_hud_stages(self) -> None:
        fc = self._build()
        self.assertIn("#00FF66", fc)
        self.assertIn("#FFD700", fc)
        self.assertIn("#FF2A2A", fc)
        self.assertIn("enable='lt(t,3)'", fc)
        self.assertIn("enable='between(t,3,7)'", fc)
        self.assertIn("enable='gte(t,7)'", fc)
        self.assertIn("0.3 FPS CRITICAL", fc)

    def test_audio_mix_when_present(self) -> None:
        fc = self._build(has_audio=True)
        self.assertIn("adelay=4000|4000", fc)
        self.assertIn("amix", fc)
        self.assertIn("aloop", fc)

    def test_silent_track_when_no_audio(self) -> None:
        fc = self._build(has_audio=False)
        self.assertIn("anullsrc", fc)
        self.assertNotIn("amix", fc)


class FailureModeFilterTests(unittest.TestCase):
    """Five distinct failure-mode FFmpeg choreographies."""

    def _build(self, failure_mode: str, has_audio: bool = True) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            hook = tmp_dir / "hook.txt"
            spec = tmp_dir / "spec.txt"
            hook.write_text("hook", encoding="utf-8")
            spec.write_text("spec", encoding="utf-8")
            return renderer._build_filter_complex(
                hook, spec, Path("/fonts/f.ttf"), 60, 0.4, has_audio,
                failure_mode,
            )

    def test_all_modes_build_valid_graphs(self) -> None:
        for mode in config.FAILURE_MODES:
            fc = self._build(mode)
            self.assertIn("1080:1920", fc)
            self.assertIn("[vout]", fc)
            self.assertIn("[aout]", fc)

    def test_bsod_crash_renders_blue_screen_and_mutes_audio(self) -> None:
        fc = self._build("bsod_crash")
        self.assertIn("#0078D7", fc)
        self.assertIn("CRITICAL_PROCESS_DIED", fc)
        self.assertIn("volume=0:enable='gte(t,5.05)'", fc)

    def test_jet_takeoff_scales_and_shakes_within_bounds(self) -> None:
        fc = self._build("jet_takeoff")
        self.assertIn("1120:1980", fc)
        self.assertIn("crop=1080:1920:'20+14*sin(t*55)':'30+14*cos(t*48)'", fc)
        self.assertIn("999 FPS", fc)
        self.assertIn("0.1 FPS CRITICAL", fc)

    def test_vram_artifact_hell_uses_atrim_acrusher_concat(self) -> None:
        fc = self._build("vram_artifact_hell")
        self.assertIn("atrim=0:4", fc)
        self.assertIn("atrim=4:10", fc)
        self.assertIn("acrusher=bits=4:mode=log:aa=1", fc)
        self.assertIn("concat=n=2:v=0:a=1", fc)
        self.assertIn("negate", fc)
        self.assertIn("hue=h='(t-4)*140'", fc)
        self.assertNotIn("acrusher=bits=4:mode=log:aa=1:enable=", fc)

    def test_powerpoint_slideshow_uses_select_and_grid(self) -> None:
        fc = self._build("powerpoint_slideshow")
        self.assertIn("mod(n,15)", fc)
        self.assertIn("mod(n,45)", fc)
        self.assertIn("drawgrid", fc)

    def test_thermal_meltdown_is_default(self) -> None:
        fc = self._build("thermal_meltdown")
        self.assertIn("gamma_r", fc)
        self.assertIn("overlay=enable='gt(t,4)'", fc)


class LoopAssetCompatibilityTests(unittest.TestCase):
    """Every discovered loop asset yields a valid filter graph + command."""

    def _build_for_loop(self, loop_tag: str, failure_mode: str) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            hook = tmp_dir / "hook.txt"
            spec = tmp_dir / "spec.txt"
            hook.write_text("hook", encoding="utf-8")
            spec.write_text("spec", encoding="utf-8")
            return renderer._build_filter_complex(
                hook, spec, Path("/fonts/f.ttf"), 60, 0.4, True, failure_mode
            )

    def test_filter_complex_valid_for_every_loop(self) -> None:
        for loop_tag in config.discover_loop_filenames():
            for mode in config.FAILURE_MODES:
                fc = self._build_for_loop(loop_tag, mode)
                self.assertIn("1080:1920", fc, f"{loop_tag}/{mode}")
                self.assertIn("[vout]", fc, f"{loop_tag}/{mode}")
                self.assertIn("[aout]", fc, f"{loop_tag}/{mode}")

    def test_ffmpeg_command_builds_for_every_loop(self) -> None:
        for loop_tag in config.discover_loop_filenames():
            loop_path = config.LOOPS_DIR / loop_tag
            cmd = renderer._build_ffmpeg_command(
                loop_path,
                Path("/audio/fan.mp3"),
                Path("/audio/beep.mp3"),
                "FILTER",
                Path("/out/v.mp4"),
                has_audio=True,
            )
            self.assertEqual(cmd[cmd.index("-i") + 1], str(loop_path))
            self.assertIn("-filter_complex", cmd)
            self.assertIn("[vout]", cmd[cmd.index("-map") + 1])


class SelectErrorSfxModeTests(unittest.TestCase):
    """Mode-aware error SFX selection."""

    def test_thermal_prefers_kettle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp)
            (audio / renderer.FAN_NOISE_FILENAME).write_bytes(b"x")
            (audio / "kettle_whistle.mp3").write_bytes(b"x")
            (audio / "alarm.mp3").write_bytes(b"x")
            with patch("src.config.AUDIO_DIR", audio):
                result = renderer._select_error_sfx("thermal_meltdown")
        self.assertEqual(result.name, "kettle_whistle.mp3")

    def test_powerpoint_prefers_alarm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp)
            (audio / renderer.FAN_NOISE_FILENAME).write_bytes(b"x")
            (audio / "alarm_clock.mp3").write_bytes(b"x")
            (audio / "kettle.mp3").write_bytes(b"x")
            with patch("src.config.AUDIO_DIR", audio):
                result = renderer._select_error_sfx("powerpoint_slideshow")
        self.assertEqual(result.name, "alarm_clock.mp3")

    def test_bsod_prefers_thud(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp)
            (audio / renderer.FAN_NOISE_FILENAME).write_bytes(b"x")
            (audio / "thud.mp3").write_bytes(b"x")
            (audio / "alarm.mp3").write_bytes(b"x")
            with patch("src.config.AUDIO_DIR", audio):
                result = renderer._select_error_sfx("bsod_crash")
        self.assertEqual(result.name, "thud.mp3")

    def test_falls_back_to_random_when_no_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp)
            (audio / renderer.FAN_NOISE_FILENAME).write_bytes(b"x")
            (audio / "random.mp3").write_bytes(b"x")
            with patch("src.config.AUDIO_DIR", audio), \
                 patch("src.renderer.random.choice", side_effect=lambda seq: seq[0]):
                result = renderer._select_error_sfx("thermal_meltdown")
        self.assertEqual(result.name, "random.mp3")


class FfmpegCommandTests(unittest.TestCase):
    """FFmpeg command-line assembly."""

    def test_command_contains_encoding_flags(self) -> None:
        cmd = renderer._build_ffmpeg_command(
            Path("/loops/a.mp4"),
            Path("/audio/fan.mp3"),
            Path("/audio/beep.mp3"),
            "FILTER",
            Path("/out/v.mp4"),
            has_audio=True,
        )
        joined = " ".join(cmd)
        self.assertIn("libx264", joined)
        self.assertIn("yuv420p", joined)
        self.assertIn("veryfast", joined)
        self.assertIn("aac", joined)
        self.assertIn("+faststart", joined)
        self.assertIn("-stream_loop", joined)
        self.assertIn("-filter_complex", joined)
        self.assertIn("-map", joined)

    def test_command_omits_audio_inputs_when_silent(self) -> None:
        cmd = renderer._build_ffmpeg_command(
            Path("/loops/a.mp4"),
            None,
            None,
            "FILTER",
            Path("/out/v.mp4"),
            has_audio=False,
        )
        self.assertNotIn("/audio/fan.mp3", cmd)
        self.assertNotIn("/audio/beep.mp3", cmd)


class RenderNextPlannedTests(unittest.TestCase):
    """Database status transitions for ``render_next_planned``."""

    def test_success_marks_rendered(self) -> None:
        row = _scenario()
        with patch("src.renderer.database.get_next_planned_item", return_value=row), \
             patch("src.renderer.render_scenario", return_value=Path("/out/v.mp4")) as render, \
             patch("src.renderer.database.update_item_status") as update:
            result = renderer.render_next_planned(preview=False)
        self.assertEqual(result, Path("/out/v.mp4"))
        render.assert_called_once()
        update.assert_called_once_with(1, "rendered")

    def test_failure_marks_failed_and_reraises(self) -> None:
        row = _scenario()
        with patch("src.renderer.database.get_next_planned_item", return_value=row), \
             patch("src.renderer.render_scenario", side_effect=RendererError("boom")), \
             patch("src.renderer.database.update_item_status") as update:
            with self.assertRaises(RendererError):
                renderer.render_next_planned(preview=False)
        update.assert_called_once_with(1, "failed")

    def test_preview_does_not_update_status(self) -> None:
        row = _scenario()
        with patch("src.renderer.demo_state.select_next_demo_item", return_value=(row, [])), \
             patch("src.renderer.render_scenario", return_value=Path("/out/v.mp4")), \
             patch("src.renderer.demo_state.record_rotation") as record, \
             patch("src.renderer.database.update_item_status") as update:
            renderer.render_next_planned(preview=True)
        update.assert_not_called()
        record.assert_called_once()

    def test_empty_queue_returns_none(self) -> None:
        with patch("src.renderer.database.get_next_planned_item", return_value=None), \
             patch("src.renderer.render_scenario") as render:
            result = renderer.render_next_planned()
        self.assertIsNone(result)
        render.assert_not_called()


class RenderScenarioValidationTests(unittest.TestCase):
    """Input validation for ``render_scenario``."""

    def test_missing_keys_raises(self) -> None:
        with patch("src.renderer._require_ffmpeg"):
            with self.assertRaises(RendererError):
                renderer.render_scenario({"id": 1})


class FormatFfmpegFilterPathTests(unittest.TestCase):
    """Windows-safe FFmpeg filter path escaping."""

    def test_escapes_windows_drive_letter_path(self) -> None:
        # Simulate a Windows path by constructing a Path with a drive-like
        # prefix; the helper normalizes to forward slashes and escapes colons.
        with patch("pathlib.Path.resolve", return_value=Path("C:/Users/Teacher/project/assets/fonts/NotoSans-Bold.ttf")):
            result = renderer._format_ffmpeg_filter_path(Path("C:\\Users\\Teacher\\project\\assets\\fonts\\NotoSans-Bold.ttf"))
        self.assertEqual(result, "C\\:/Users/Teacher/project/assets/fonts/NotoSans-Bold.ttf")

    def test_escapes_colons_and_quotes(self) -> None:
        with patch("pathlib.Path.resolve", return_value=Path("/tmp/a:b'c.txt")):
            result = renderer._format_ffmpeg_filter_path(Path("/tmp/a:b'c.txt"))
        self.assertEqual(result, "/tmp/a\\:b\\'c.txt")

    def test_unix_path_unchanged(self) -> None:
        with patch("pathlib.Path.resolve", return_value=Path("/home/user/font.ttf")):
            result = renderer._format_ffmpeg_filter_path(Path("/home/user/font.ttf"))
        self.assertEqual(result, "/home/user/font.ttf")


class SelectErrorSfxTests(unittest.TestCase):
    """Varied comedic error SFX selection."""

    def test_picks_non_fan_noise_mp3(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp)
            (audio / renderer.FAN_NOISE_FILENAME).write_bytes(b"x")
            (audio / "alarm.mp3").write_bytes(b"x")
            (audio / "kettle.mp3").write_bytes(b"x")
            with patch("src.config.AUDIO_DIR", audio), \
                 patch("src.renderer.random.choice", side_effect=lambda seq: seq[0]):
                result = renderer._select_error_sfx()
        self.assertIsNotNone(result)
        self.assertNotEqual(result.name, renderer.FAN_NOISE_FILENAME)

    def test_falls_back_to_error_beep(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp)
            (audio / renderer.FAN_NOISE_FILENAME).write_bytes(b"x")
            (audio / renderer.ERROR_BEEP_FILENAME).write_bytes(b"x")
            with patch("src.config.AUDIO_DIR", audio):
                result = renderer._select_error_sfx()
        self.assertEqual(result.name, renderer.ERROR_BEEP_FILENAME)

    def test_returns_none_when_no_audio(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp)
            with patch("src.config.AUDIO_DIR", audio):
                result = renderer._select_error_sfx()
        self.assertIsNone(result)


class AfterburnerOsdTests(unittest.TestCase):
    """RivaTuner/Afterburner OSD telemetry text and drawtext fragment."""

    def test_osd_text_has_four_lines(self) -> None:
        text = renderer._afterburner_osd_text("thermal_meltdown", 60, 0.4)
        lines = text.split("\n")
        self.assertEqual(len(lines), 4)
        self.assertIn("GPU: 64C -> 127C", lines[0])
        self.assertIn("VRAM: 2048/2048 MB -> 0/2048 MB", lines[1])
        self.assertIn("FAN: 9999 RPM", lines[2])

    def test_bsod_fps_line_is_halted(self) -> None:
        text = renderer._afterburner_osd_text("bsod_crash", 60, 0.4)
        self.assertIn("FPS: 60 -> 0 (HALTED)", text)

    def test_osd_fragment_uses_textfile_and_expansion_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            textfile = Path(tmp) / "osd.txt"
            frag = renderer._afterburner_osd(
                "/fonts/f.ttf", "jet_takeoff", 60, 0.4, textfile
            )
            self.assertIn("textfile=", frag)
            self.assertIn("expansion=none", frag)
            self.assertIn("fontcolor=#FF8C00", frag)
            self.assertIn("x=45:y=95", frag)
            self.assertTrue(textfile.is_file())


class AudioPartsTests(unittest.TestCase):
    """3-stream TTS audio graph construction."""

    def test_no_audio_no_tts_uses_anullsrc(self) -> None:
        parts = renderer._build_audio_parts("thermal_meltdown", False, False)
        self.assertEqual(len(parts), 1)
        self.assertIn("anullsrc", parts[0])
        self.assertIn("[aout]", parts[0])

    def test_no_audio_with_tts_mixes_over_anullsrc(self) -> None:
        parts = renderer._build_audio_parts("thermal_meltdown", False, True)
        joined = ";".join(parts)
        self.assertIn("[3:a]", joined)
        self.assertIn("amix=inputs=2", joined)
        self.assertIn("[aout]", joined)

    def test_tts_adds_third_input_and_ducking(self) -> None:
        parts = renderer._build_audio_parts("thermal_meltdown", True, True)
        joined = ";".join(parts)
        self.assertIn("amix=inputs=3", joined)
        self.assertIn("[3:a]", joined)
        self.assertIn("if(between(t,0.2,3.8),0.25,1)", joined)
        self.assertIn("eval=frame", joined)

    def test_no_tts_keeps_two_inputs(self) -> None:
        parts = renderer._build_audio_parts("thermal_meltdown", True, False)
        joined = ";".join(parts)
        self.assertIn("amix=inputs=2", joined)
        self.assertNotIn("[3:a]", joined)

    def test_bsod_preserves_mute_tail(self) -> None:
        parts = renderer._build_audio_parts("bsod_crash", True, False)
        joined = ";".join(parts)
        self.assertIn("volume=0:enable='gte(t,5.05)'", joined)

    def test_vram_preserves_acrusher_without_enable(self) -> None:
        parts = renderer._build_audio_parts("vram_artifact_hell", True, False)
        joined = ";".join(parts)
        self.assertIn("acrusher=bits=4:mode=log:aa=1", joined)
        self.assertIn("concat=n=2:v=0:a=1", joined)

    def test_jet_preserves_turbine_boost(self) -> None:
        parts = renderer._build_audio_parts("jet_takeoff", True, False)
        joined = ";".join(parts)
        self.assertIn("volume=1.35", joined)


if __name__ == "__main__":
    unittest.main()
