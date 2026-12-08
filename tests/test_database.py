"""Unit tests for the SQLite persistence layer (``src.database``)."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from src import database


class MigrationTests(unittest.TestCase):
    """Idempotent schema migration for legacy ``content_plan`` tables."""

    def _legacy_db(self, path: Path) -> None:
        """Create a legacy ``content_plan`` table missing the critic columns."""
        connection = sqlite3.connect(path)
        connection.execute(
            """
            CREATE TABLE content_plan (
                id                INTEGER PRIMARY KEY AUTOINCREMENT,
                hook_text         TEXT    NOT NULL,
                spec_text         TEXT    NOT NULL,
                loop_tag          TEXT    NOT NULL,
                fps_start         INTEGER DEFAULT 60,
                fps_end           REAL    DEFAULT 0.4,
                status            TEXT    DEFAULT 'planned',
                tiktok_publish_id TEXT,
                created_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.execute(
            "INSERT INTO content_plan (hook_text, spec_text, loop_tag) "
            "VALUES ('hook', 'spec', 'panic_sweat.mp4')"
        )
        connection.commit()
        connection.close()

    def _columns(self, path: Path) -> set[str]:
        connection = sqlite3.connect(path)
        names = {
            str(row[1]) for row in connection.execute("PRAGMA table_info(content_plan)")
        }
        connection.close()
        return names

    def test_migrates_legacy_table_without_data_loss(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            self._legacy_db(db_path)

            database.init_db(db_path)

            columns = self._columns(db_path)
            for name in ("critic_score", "critic_feedback", "revision_count", "generator_model"):
                self.assertIn(name, columns)

            # Existing row must survive the migration.
            with database.get_connection(db_path) as connection:
                row = connection.execute(
                    "SELECT hook_text, revision_count FROM content_plan"
                ).fetchone()
            self.assertEqual(row["hook_text"], "hook")
            self.assertEqual(row["revision_count"], 0)

    def test_migration_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            self._legacy_db(db_path)
            database.init_db(db_path)
            database.init_db(db_path)  # second call must not raise
            columns = self._columns(db_path)
            self.assertIn("critic_score", columns)

    def test_migrates_legacy_table_adding_failure_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            self._legacy_db(db_path)
            database.init_db(db_path)
            columns = self._columns(db_path)
            self.assertIn("failure_mode", columns)
            with database.get_connection(db_path) as connection:
                row = connection.execute(
                    "SELECT failure_mode FROM content_plan"
                ).fetchone()
            self.assertEqual(row["failure_mode"], "thermal_meltdown")


class InsertScenariosTests(unittest.TestCase):
    """Critic fields are persisted with safe defaults."""

    def test_insert_persists_critic_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            database.init_db(db_path)
            inserted = database.insert_scenarios(
                [
                    {
                        "hook_text": "hook",
                        "spec_text": "spec",
                        "loop_tag": "panic_sweat.mp4",
                        "critic_score": 8.7,
                        "critic_feedback": "чудово",
                        "revision_count": 1,
                        "generator_model": "model-a",
                    }
                ],
                db_path=db_path,
            )
            self.assertEqual(inserted, 1)
            with database.get_connection(db_path) as connection:
                row = connection.execute(
                    "SELECT critic_score, critic_feedback, revision_count, "
                    "generator_model FROM content_plan"
                ).fetchone()
            self.assertEqual(row["critic_score"], 8.7)
            self.assertEqual(row["critic_feedback"], "чудово")
            self.assertEqual(row["revision_count"], 1)
            self.assertEqual(row["generator_model"], "model-a")

    def test_insert_uses_safe_defaults_when_critic_fields_omitted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            database.init_db(db_path)
            database.insert_scenarios(
                [
                    {
                        "hook_text": "hook",
                        "spec_text": "spec",
                        "loop_tag": "panic_sweat.mp4",
                    }
                ],
                db_path=db_path,
            )
            with database.get_connection(db_path) as connection:
                row = connection.execute(
                    "SELECT critic_score, critic_feedback, revision_count, "
                    "generator_model FROM content_plan"
                ).fetchone()
            self.assertIsNone(row["critic_score"])
            self.assertIsNone(row["critic_feedback"])
            self.assertEqual(row["revision_count"], 0)
            self.assertIsNone(row["generator_model"])

    def test_insert_persists_failure_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            database.init_db(db_path)
            database.insert_scenarios(
                [
                    {
                        "hook_text": "hook",
                        "spec_text": "spec",
                        "loop_tag": "panic_sweat.mp4",
                        "failure_mode": "jet_takeoff",
                    }
                ],
                db_path=db_path,
            )
            with database.get_connection(db_path) as connection:
                row = connection.execute(
                    "SELECT failure_mode FROM content_plan"
                ).fetchone()
            self.assertEqual(row["failure_mode"], "jet_takeoff")

    def test_insert_defaults_failure_mode_when_omitted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            database.init_db(db_path)
            database.insert_scenarios(
                [
                    {
                        "hook_text": "hook",
                        "spec_text": "spec",
                        "loop_tag": "panic_sweat.mp4",
                    }
                ],
                db_path=db_path,
            )
            with database.get_connection(db_path) as connection:
                row = connection.execute(
                    "SELECT failure_mode FROM content_plan"
                ).fetchone()
            self.assertEqual(row["failure_mode"], "thermal_meltdown")


class GetNextPlannedItemTests(unittest.TestCase):
    """Newest-first selection and demo rotation (exclude_ids/exclude_loops)."""

    def _init_db(self, path: Path) -> None:
        database.init_db(path)
        database.insert_scenarios(
            [
                {
                    "hook_text": "hook-a",
                    "spec_text": "spec-a",
                    "loop_tag": "panic_sweat.mp4",
                    "failure_mode": "thermal_meltdown",
                },
                {
                    "hook_text": "hook-b",
                    "spec_text": "spec-b",
                    "loop_tag": "laptop_fire.mp4",
                    "failure_mode": "jet_takeoff",
                },
                {
                    "hook_text": "hook-c",
                    "spec_text": "spec-c",
                    "loop_tag": "freeze_stare.mp4",
                    "failure_mode": "bsod_crash",
                },
            ],
            db_path=path,
        )

    def test_returns_newest_first(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            self._init_db(db_path)
            row = database.get_next_planned_item(db_path=db_path)
            self.assertEqual(row["hook_text"], "hook-c")  # id DESC

    def test_exclude_ids_skips_seen_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            self._init_db(db_path)
            row = database.get_next_planned_item(
                db_path=db_path, exclude_ids=[3]
            )
            self.assertEqual(row["hook_text"], "hook-b")

    def test_exclude_loops_skips_loop_tag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            self._init_db(db_path)
            row = database.get_next_planned_item(
                db_path=db_path, exclude_loops=["freeze_stare.mp4"]
            )
            self.assertEqual(row["hook_text"], "hook-b")

    def test_falls_back_when_all_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            self._init_db(db_path)
            row = database.get_next_planned_item(
                db_path=db_path,
                exclude_ids=[1, 2, 3],
                exclude_loops=["panic_sweat.mp4", "laptop_fire.mp4", "freeze_stare.mp4"],
            )
            self.assertIsNotNone(row)
            self.assertEqual(row["hook_text"], "hook-c")  # newest fallback


class AnalyticsRepositoryTests(unittest.TestCase):
    """Closed-loop analytics repository functions."""

    def _init_db(self, path: Path) -> None:
        database.init_db(path)
        database.insert_scenarios(
            [
                {
                    "hook_text": "hook-a",
                    "spec_text": "spec-a",
                    "loop_tag": "panic_sweat.mp4",
                    "failure_mode": "jet_takeoff",
                },
                {
                    "hook_text": "hook-b",
                    "spec_text": "spec-b",
                    "loop_tag": "laptop_fire.mp4",
                    "failure_mode": "thermal_meltdown",
                },
            ],
            db_path=path,
        )
        with database.get_connection(path) as connection:
            connection.execute(
                "UPDATE content_plan SET status = 'published' WHERE id = 1"
            )

    def test_set_tiktok_video_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            self._init_db(db_path)
            database.set_tiktok_video_id(1, "vid-123", db_path=db_path)
            with database.get_connection(db_path) as connection:
                row = connection.execute(
                    "SELECT tiktok_video_id FROM content_plan WHERE id = 1"
                ).fetchone()
            self.assertEqual(row["tiktok_video_id"], "vid-123")

    def test_update_video_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            self._init_db(db_path)
            database.update_video_metrics(
                1, 100, 10, 5, 2, 12.5, tiktok_video_id="vid-1", db_path=db_path
            )
            with database.get_connection(db_path) as connection:
                row = connection.execute(
                    "SELECT views, likes, comments, shares, engagement_score, "
                    "tiktok_video_id, metrics_updated_at FROM content_plan WHERE id = 1"
                ).fetchone()
            self.assertEqual(row["views"], 100)
            self.assertEqual(row["likes"], 10)
            self.assertEqual(row["comments"], 5)
            self.assertEqual(row["shares"], 2)
            self.assertEqual(row["engagement_score"], 12.5)
            self.assertEqual(row["tiktok_video_id"], "vid-1")
            self.assertIsNotNone(row["metrics_updated_at"])

    def test_get_top_performing_published(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            self._init_db(db_path)
            database.update_video_metrics(
                1, 100, 10, 5, 2, 12.5, tiktok_video_id="vid-1", db_path=db_path
            )
            rows = database.get_top_performing_published(limit=3, db_path=db_path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["hook_text"], "hook-a")
            self.assertEqual(rows[0]["failure_mode"], "jet_takeoff")

    def test_get_published_without_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            self._init_db(db_path)
            rows = database.get_published_without_metrics(db_path=db_path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["hook_text"], "hook-a")

    def test_get_metrics_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            self._init_db(db_path)
            database.update_video_metrics(
                1, 100, 10, 5, 2, 12.5, tiktok_video_id="vid-1", db_path=db_path
            )
            summary = database.get_metrics_summary(db_path=db_path)
            self.assertEqual(summary["total_published"], 1)
            self.assertEqual(summary["total_views"], 100)
            self.assertEqual(summary["total_likes"], 10)
            self.assertEqual(summary["total_comments"], 5)
            self.assertEqual(summary["total_shares"], 2)
            self.assertEqual(summary["queue_counts"]["planned"], 1)
            self.assertEqual(summary["queue_counts"]["published"], 1)
            self.assertEqual(summary["failure_mode_counts"]["jet_takeoff"], 1)

    def test_get_recent_scenarios(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            self._init_db(db_path)
            rows = database.get_recent_scenarios(limit=50, db_path=db_path)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["hook_text"], "hook-b")  # newest first

    def test_record_and_get_model_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            database.init_db(db_path)
            database.record_model_telemetry(
                "model-a", "generator", "success", 123, db_path=db_path
            )
            database.record_model_telemetry(
                "model-a", "critic", "rate_limited", None, db_path=db_path
            )
            rows = database.get_model_telemetry(limit=10, db_path=db_path)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["model_id"], "model-a")
            self.assertEqual(rows[0]["role"], "critic")
            self.assertEqual(rows[0]["outcome"], "rate_limited")
            self.assertEqual(rows[1]["latency_ms"], 123)


if __name__ == "__main__":
    unittest.main()
