"""Unit tests for the pipeline orchestrator (``src.main``)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import config, database, demo_state, main
from src.exceptions import PublisherError, RendererError


def _fake_item() -> dict:
    return {
        "id": 7,
        "hook_text": "GTA 6 НА СЛАБКОМУ НОУТІ",
        "spec_text": "Специфікація",
        "loop_tag": "freeze_stare.mp4",
        "fps_start": 60,
        "fps_end": 0.4,
    }


class RunPipelineDryRunTests(unittest.TestCase):
    """``run_pipeline`` in dry-run mode."""

    def test_dry_run_skips_upload_and_keeps_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "video_7_freeze_stare.mp4"
            video.write_bytes(b"x" * 100)

            with patch.object(main.config, "ensure_directories") as ensure, \
                 patch.object(main.database, "init_db") as init_db, \
                 patch.object(main.database, "count_planned_items", return_value=0), \
                 patch.object(main.planner, "ensure_content_plan") as plan, \
                 patch.object(main.demo_state, "select_next_demo_item", return_value=(_fake_item(), [])) as select, \
                 patch.object(main.renderer, "render_scenario", return_value=video) as render, \
                 patch.object(main.database, "update_item_status") as update, \
                 patch.object(main.demo_state, "record_rotation") as record, \
                 patch.object(main.publisher, "publish_video") as publish:
                result = main.run_pipeline(dry_run=True)
                kept = video.exists()  # file kept in dry-run

        ensure.assert_called_once()
        init_db.assert_called_once()
        plan.assert_called_once()
        select.assert_called_once()
        render.assert_called_once()
        record.assert_called_once()
        publish.assert_not_called()
        update.assert_not_called()
        self.assertEqual(result["status"], "dry_run")
        self.assertEqual(result["item_id"], 7)
        self.assertEqual(result["video_path"], str(video))
        self.assertTrue(kept)

    def test_empty_queue_returns_empty(self) -> None:
        with patch.object(main.config, "ensure_directories"), \
             patch.object(main.database, "init_db"), \
             patch.object(main.database, "count_planned_items", return_value=5), \
             patch.object(main.database, "get_next_planned_item", return_value=None):
            result = main.run_pipeline()
        self.assertEqual(result, {"status": "empty"})


class RunPipelinePublishTests(unittest.TestCase):
    """``run_pipeline`` in full publish mode."""

    def test_publish_success_updates_status_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "video_7_freeze_stare.mp4"
            video.write_bytes(b"x" * 100)

            with patch.object(main.config, "ensure_directories"), \
                 patch.object(main.database, "init_db"), \
                 patch.object(main.database, "count_planned_items", return_value=5), \
                 patch.object(main.database, "get_next_planned_item", return_value=_fake_item()), \
                 patch.object(main.renderer, "render_scenario", return_value=video), \
                 patch.object(main.publisher, "build_caption", return_value="caption"), \
                 patch.object(main.publisher, "publish_video", return_value="pub-9") as publish, \
                 patch.object(main.database, "update_item_status") as update:
                result = main.run_pipeline()

        publish.assert_called_once_with(video, "caption")
        update.assert_called_once_with(7, "published", tiktok_publish_id="pub-9")
        self.assertEqual(result["status"], "published")
        self.assertEqual(result["publish_id"], "pub-9")
        self.assertFalse(video.exists())  # temp file removed

    def test_publish_keeps_video_when_requested(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "video_7_freeze_stare.mp4"
            video.write_bytes(b"x" * 100)

            with patch.object(main.config, "ensure_directories"), \
                 patch.object(main.database, "init_db"), \
                 patch.object(main.database, "count_planned_items", return_value=5), \
                 patch.object(main.database, "get_next_planned_item", return_value=_fake_item()), \
                 patch.object(main.renderer, "render_scenario", return_value=video), \
                 patch.object(main.publisher, "build_caption", return_value="caption"), \
                 patch.object(main.publisher, "publish_video", return_value="pub-9"), \
                 patch.object(main.database, "update_item_status"):
                main.run_pipeline(keep_video=True)
                kept = video.exists()

        self.assertTrue(kept)

    def test_publish_failure_marks_failed_and_reraises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "video_7_freeze_stare.mp4"
            video.write_bytes(b"x" * 100)

            with patch.object(main.config, "ensure_directories"), \
                 patch.object(main.database, "init_db"), \
                 patch.object(main.database, "count_planned_items", return_value=5), \
                 patch.object(main.database, "get_next_planned_item", return_value=_fake_item()), \
                 patch.object(main.renderer, "render_scenario", return_value=video), \
                 patch.object(main.publisher, "build_caption", return_value="caption"), \
                 patch.object(main.publisher, "publish_video", side_effect=PublisherError("boom")), \
                 patch.object(main.database, "update_item_status") as update:
                with self.assertRaises(PublisherError):
                    main.run_pipeline()

        update.assert_called_once_with(7, "failed")

    def test_render_failure_marks_failed_and_reraises(self) -> None:
        with patch.object(main.config, "ensure_directories"), \
             patch.object(main.database, "init_db"), \
             patch.object(main.database, "count_planned_items", return_value=5), \
             patch.object(main.database, "get_next_planned_item", return_value=_fake_item()), \
             patch.object(main.renderer, "render_scenario", side_effect=RendererError("boom")), \
             patch.object(main.database, "update_item_status") as update:
            with self.assertRaises(RendererError):
                main.run_pipeline()

        update.assert_called_once_with(7, "failed")


class DemoRotationTests(unittest.TestCase):
    """Consecutive dry-runs rotate scenario IDs and loop tags."""

    def test_two_dry_runs_select_distinct_ids_and_loops(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            history_path = Path(tmp) / ".demo_history.json"

            database.init_db(db_path)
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
                db_path=db_path,
            )

            with patch.object(database, "DATABASE_PATH", db_path), \
                 patch.object(config, "DEMO_HISTORY_PATH", history_path):
                item1, seen1 = demo_state.select_next_demo_item()
                demo_state.record_rotation(
                    int(item1["id"]),
                    str(item1["loop_tag"]),
                    str(item1["failure_mode"]),
                    seen1,
                )
                item2, seen2 = demo_state.select_next_demo_item()
                demo_state.record_rotation(
                    int(item2["id"]),
                    str(item2["loop_tag"]),
                    str(item2["failure_mode"]),
                    seen2,
                )

        self.assertNotEqual(int(item1["id"]), int(item2["id"]))
        self.assertNotEqual(item1["loop_tag"], item2["loop_tag"])


if __name__ == "__main__":
    unittest.main()
