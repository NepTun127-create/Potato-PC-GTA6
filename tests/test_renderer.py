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
        with patch("src.renderer.database.get_next_planned_item", return_value=row), \
             patch("src.renderer.render_scenario", return_value=Path("/out/v.mp4")), \
             patch("src.renderer.database.update_item_status") as update:
            renderer.render_next_planned(preview=True)
        update.assert_not_called()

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


if __name__ == "__main__":
    unittest.main()
