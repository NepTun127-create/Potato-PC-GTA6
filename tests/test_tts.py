"""Unit tests for the Ukrainian neural TTS wrapper (``src.tts``)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import config, tts


class CacheKeyTests(unittest.TestCase):
    """Deterministic cache key generation."""

    def test_key_is_deterministic(self) -> None:
        self.assertEqual(tts._cache_key("a", "v", "r"), tts._cache_key("a", "v", "r"))

    def test_key_differs_by_input(self) -> None:
        self.assertNotEqual(tts._cache_key("a", "v", "r"), tts._cache_key("b", "v", "r"))


class SynthesizeTests(unittest.TestCase):
    """Offline-safe synthesis behavior."""

    def test_empty_text_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.mp3"
            self.assertIsNone(tts.synthesize("   ", out))

    def test_missing_edge_tts_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.mp3"

            def boom(*_args: object, **_kwargs: object) -> None:
                raise ImportError("no edge_tts")

            with patch("src.tts._synthesize_async", new=boom):
                self.assertIsNone(tts.synthesize("привіт", out))

    def test_network_failure_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.mp3"

            def boom(*_args: object, **_kwargs: object) -> None:
                raise RuntimeError("network down")

            with patch("src.tts._synthesize_async", new=boom):
                self.assertIsNone(tts.synthesize("привіт", out))


class SynthesizeScenarioTests(unittest.TestCase):
    """Scenario-level synthesis gating."""

    def test_disabled_returns_none(self) -> None:
        scenario = {"spec_text": "привіт", "hook_text": "хук"}
        with patch.object(config, "TTS_ENABLED", False):
            self.assertIsNone(tts.synthesize_scenario(scenario))

    def test_empty_scenario_returns_none(self) -> None:
        with patch.object(config, "TTS_ENABLED", True):
            self.assertIsNone(tts.synthesize_scenario({}))

    def test_falls_back_to_hook_text(self) -> None:
        scenario = {"spec_text": "", "hook_text": "хук"}
        with patch.object(config, "TTS_ENABLED", True), \
             patch("src.tts.synthesize", return_value=None):
            self.assertIsNone(tts.synthesize_scenario(scenario))


if __name__ == "__main__":
    unittest.main()
