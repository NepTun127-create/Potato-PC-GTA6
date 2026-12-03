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


if __name__ == "__main__":
    unittest.main()
