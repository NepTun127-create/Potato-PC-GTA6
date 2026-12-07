"""Unit tests for the Mission Control dashboard generator (``src.dashboard``)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src import dashboard, database


class EscapeTests(unittest.TestCase):
    """HTML escaping of dynamic strings."""

    def test_escapes_angle_brackets(self) -> None:
        self.assertEqual(dashboard._esc("<script>alert(1)</script>"), "&lt;script&gt;alert(1)&lt;/script&gt;")

    def test_escapes_none_to_empty(self) -> None:
        self.assertEqual(dashboard._esc(None), "")


class FormatScoreTests(unittest.TestCase):
    """Critic score formatting."""

    def test_formats_float(self) -> None:
        self.assertEqual(dashboard._fmt_score(8.7), "8.7")

    def test_none_renders_dash(self) -> None:
        self.assertEqual(dashboard._fmt_score(None), "—")

    def test_invalid_renders_dash(self) -> None:
        self.assertEqual(dashboard._fmt_score("not-a-number"), "—")


class ModelHealthTests(unittest.TestCase):
    """Aggregation of model telemetry into outcome buckets."""

    def test_buckets_outcomes(self) -> None:
        rows = [
            {"model_id": "m1", "outcome": "success"},
            {"model_id": "m1", "outcome": "success"},
            {"model_id": "m1", "outcome": "rate_limited"},
            {"model_id": "m2", "outcome": "error"},
        ]
        health = dashboard._build_model_health(rows)
        self.assertEqual(health["m1"]["success"], 2)
        self.assertEqual(health["m1"]["rate_limited"], 1)
        self.assertEqual(health["m1"]["error"], 0)
        self.assertEqual(health["m2"]["error"], 1)

    def test_ignores_unknown_outcomes(self) -> None:
        rows = [{"model_id": "m1", "outcome": "weird"}]
        health = dashboard._build_model_health(rows)
        self.assertEqual(health["m1"], {"success": 0, "rate_limited": 0, "error": 0})


class GenerateDashboardTests(unittest.TestCase):
    """End-to-end HTML generation."""

    def test_generates_self_contained_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            database.init_db(db_path)
            database.insert_scenarios(
                [
                    {
                        "hook_text": "GTA 6 НА ОФІСНОМУ НОУТІ",
                        "spec_text": "spec",
                        "loop_tag": "panic_sweat.mp4",
                        "failure_mode": "jet_takeoff",
                    }
                ],
                db_path=db_path,
            )
            out = Path(tmp) / "index.html"
            with patch_database(db_path):
                result = dashboard.generate_dashboard(out)
            self.assertEqual(result, out)
            self.assertTrue(out.is_file())
            content = out.read_text(encoding="utf-8")
            self.assertIn("Potato PC Benchmark", content)
            self.assertIn("const DATA =", content)
            self.assertIn("GTA 6 НА ОФІСНОМУ НОУТІ", content)
            self.assertIn("<noscript>", content)

    def test_creates_parent_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            database.init_db(db_path)
            out = Path(tmp) / "nested" / "dir" / "index.html"
            with patch_database(db_path):
                dashboard.generate_dashboard(out)
            self.assertTrue(out.is_file())


def patch_database(db_path: Path):
    """Patch the dashboard's database calls to use a temp DB."""
    from unittest.mock import patch

    real_summary = database.get_metrics_summary
    real_telemetry = database.get_model_telemetry
    real_recent = database.get_recent_scenarios

    return patch.multiple(
        "src.dashboard.database",
        get_metrics_summary=lambda: real_summary(db_path=db_path),
        get_model_telemetry=lambda **kw: real_telemetry(db_path=db_path, **kw),
        get_recent_scenarios=lambda **kw: real_recent(db_path=db_path, **kw),
    )


if __name__ == "__main__":
    unittest.main()
