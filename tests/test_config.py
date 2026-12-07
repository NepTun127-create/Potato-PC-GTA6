"""Unit tests for cross-platform configuration (``src.config``)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import config
from src.exceptions import RendererDependencyError


class ResolveFfmpegBinaryTests(unittest.TestCase):
    """FFmpeg binary resolution (system vs bundled fallback)."""

    def test_uses_system_ffmpeg_when_present(self) -> None:
        with patch("src.config.shutil.which", return_value="/usr/bin/ffmpeg"):
            result = config.resolve_ffmpeg_binary()
        self.assertEqual(result, "/usr/bin/ffmpeg")

    def test_falls_back_to_imageio_when_absent(self) -> None:
        fake_module = type("FakeImageio", (), {"get_ffmpeg_exe": lambda: "/tmp/ffmpeg"})
        with patch("src.config.shutil.which", return_value=None), \
             patch.dict("sys.modules", {"imageio_ffmpeg": fake_module}):
            result = config.resolve_ffmpeg_binary()
        self.assertEqual(result, "/tmp/ffmpeg")

    def test_raises_when_neither_available(self) -> None:
        import builtins

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "imageio_ffmpeg":
                raise ImportError("imageio_ffmpeg not installed")
            return real_import(name, *args, **kwargs)

        with patch("src.config.shutil.which", return_value=None), \
             patch("builtins.__import__", side_effect=fake_import):
            with self.assertRaises(RendererDependencyError):
                config.resolve_ffmpeg_binary()


class DiscoverLoopFilenamesTests(unittest.TestCase):
    """Dynamic loop discovery in ``LOOPS_DIR``."""

    def test_discovers_sorted_mp4_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            loops = Path(tmp)
            (loops / "b.mp4").write_bytes(b"x")
            (loops / "a.mp4").write_bytes(b"x")
            (loops / "hidden.mp4").write_bytes(b"x")
            (loops / ".hidden.mp4").write_bytes(b"x")
            (loops / "not_video.txt").write_text("x", encoding="utf-8")
            with patch("src.config.LOOPS_DIR", loops):
                result = config.discover_loop_filenames()
        self.assertEqual(result, ("a.mp4", "b.mp4", "hidden.mp4"))

    def test_falls_back_to_defaults_when_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            loops = Path(tmp)
            with patch("src.config.LOOPS_DIR", loops):
                result = config.discover_loop_filenames()
        self.assertEqual(result, config.DEFAULT_LOOP_FILENAMES)


class LoopAssetIntegrityTests(unittest.TestCase):
    """Real ``assets/loops/*.mp4`` files are normalized and discoverable."""

    def test_discovers_all_real_mp4_files(self) -> None:
        real = sorted(
            p.name for p in config.LOOPS_DIR.glob("*.mp4")
            if not p.name.startswith(".")
        )
        self.assertEqual(list(config.discover_loop_filenames()), real)
        self.assertEqual(len(real), 13)

    def test_no_double_mp4_extensions(self) -> None:
        for name in config.discover_loop_filenames():
            self.assertFalse(
                name.endswith(".mp4.mp4"),
                f"loop asset has a double extension: {name}",
            )
            self.assertEqual(name.count(".mp4"), 1, f"unexpected name: {name}")

    def test_every_loop_has_semantic_hint(self) -> None:
        for name in config.discover_loop_filenames():
            self.assertIn(name, config.LOOP_SEMANTIC_HINTS, f"missing hint: {name}")


class DemoWindowsBatTests(unittest.TestCase):
    """``demo_windows.bat`` is safe for any clean Windows ``cmd.exe``."""

    def _bat_bytes(self) -> bytes:
        bat_path = config.PROJECT_ROOT / "demo_windows.bat"
        return bat_path.read_bytes()

    def test_uses_crlf_line_endings(self) -> None:
        data = self._bat_bytes()
        self.assertIn(b"\r\n", data)
        # No bare LF without a preceding CR.
        self.assertEqual(data.count(b"\n"), data.count(b"\r\n"))

    def test_contains_no_non_ascii_bytes(self) -> None:
        data = self._bat_bytes()
        non_ascii = [byte for byte in data if byte > 127]
        self.assertEqual(non_ascii, [])

    def test_sets_working_directory_and_utf8(self) -> None:
        text = self._bat_bytes().decode("ascii")
        self.assertIn('cd /d "%~dp0"', text)
        self.assertIn('set "PYTHONUTF8=1"', text)
        self.assertIn('set "PYTHONIOENCODING=utf-8"', text)

    def test_checks_py_launcher_before_python(self) -> None:
        text = self._bat_bytes().decode("ascii")
        self.assertLess(text.index("py -3"), text.index("python -c"))


if __name__ == "__main__":
    unittest.main()
