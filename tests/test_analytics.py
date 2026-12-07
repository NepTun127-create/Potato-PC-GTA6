"""Unit tests for the TikTok analytics sync module (``src.analytics``)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import analytics, config, database
from src.exceptions import PublisherAuthError


class _FakeResponse:
    """Minimal stand-in for ``requests.Response``."""

    def __init__(self, status_code: int, json_body: object | None = None) -> None:
        self.status_code = status_code
        self._json_body = json_body

    def json(self) -> object:
        if self._json_body is None:
            raise ValueError("no json")
        return self._json_body


class EngagementScoreTests(unittest.TestCase):
    """Normalized engagement score computation."""

    def test_zero_views_uses_denominator_one(self) -> None:
        score = analytics._compute_engagement_score(0, 0, 0, 0)
        self.assertEqual(score, 0.0)

    def test_weighted_score(self) -> None:
        # likes*1 + comments*2 + shares*3 = 1 + 4 + 9 = 14; /10 views * 100 = 140
        score = analytics._compute_engagement_score(10, 1, 2, 3)
        self.assertEqual(score, 140.0)

    def test_rounds_to_two_decimals(self) -> None:
        score = analytics._compute_engagement_score(3, 1, 0, 0)
        self.assertEqual(score, 33.33)


class MatchVideoToRowTests(unittest.TestCase):
    """Video-to-row matching by id then caption prefix."""

    def _row(self, **overrides: object) -> dict:
        base: dict = {
            "id": 1,
            "tiktok_video_id": "vid-1",
            "hook_text": "GTA 6 НА ОФІСНОМУ НОУТІ",
        }
        base.update(overrides)
        return base

    def test_matches_by_video_id(self) -> None:
        row = self._row()
        video = {"id": "vid-1", "title": "unrelated"}
        self.assertIs(analytics._match_video_to_row(video, [row]), row)

    def test_falls_back_to_caption_prefix(self) -> None:
        row = self._row(tiktok_video_id=None)
        video = {"id": "vid-9", "title": "GTA 6 НА ОФІСНОМУ НОУТІ ЗА 200$"}
        self.assertIs(analytics._match_video_to_row(video, [row]), row)

    def test_returns_none_when_no_match(self) -> None:
        row = self._row(tiktok_video_id=None)
        video = {"id": "vid-9", "title": "зовсім інший текст"}
        self.assertIsNone(analytics._match_video_to_row(video, [row]))


class ListVideosTests(unittest.TestCase):
    """Graceful degradation of the ``video.list`` endpoint."""

    def test_returns_videos_on_success(self) -> None:
        body = {"data": {"videos": [{"id": "v1"}]}}
        with patch("src.analytics.requests.post", return_value=_FakeResponse(200, body)):
            videos = analytics._list_videos("token")
        self.assertEqual(videos, [{"id": "v1"}])

    def test_returns_empty_on_scope_error(self) -> None:
        body = {"error": {"code": "scope_not_authorized", "message": "nope"}}
        with patch("src.analytics.requests.post", return_value=_FakeResponse(200, body)):
            videos = analytics._list_videos("token")
        self.assertEqual(videos, [])

    def test_returns_empty_on_non_json(self) -> None:
        with patch("src.analytics.requests.post", return_value=_FakeResponse(500, None)):
            videos = analytics._list_videos("token")
        self.assertEqual(videos, [])


class QueryVideosTests(unittest.TestCase):
    """Fallback ``video.query`` endpoint."""

    def test_returns_empty_when_no_ids(self) -> None:
        self.assertEqual(analytics._query_videos("token", []), [])

    def test_returns_videos_on_success(self) -> None:
        body = {"data": {"videos": [{"id": "v1"}]}}
        with patch("src.analytics.requests.post", return_value=_FakeResponse(200, body)):
            videos = analytics._query_videos("token", ["v1"])
        self.assertEqual(videos, [{"id": "v1"}])


class SyncMetricsTests(unittest.TestCase):
    """End-to-end sync with graceful auth degradation."""

    def test_returns_zero_on_auth_error(self) -> None:
        with patch(
            "src.analytics.publisher.refresh_access_token",
            side_effect=PublisherAuthError("no token"),
        ):
            self.assertEqual(analytics.sync_metrics(), 0)

    def test_returns_zero_when_no_videos(self) -> None:
        with patch("src.analytics.publisher.refresh_access_token", return_value="tok"), \
             patch("src.analytics._list_videos", return_value=[]), \
             patch("src.analytics.database.get_published_without_metrics", return_value=[]), \
             patch("src.analytics._query_videos", return_value=[]):
            self.assertEqual(analytics.sync_metrics("tok"), 0)

    def test_updates_matching_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            database.init_db(db_path)
            database.insert_scenarios(
                [
                    {
                        "hook_text": "GTA 6 НА ОФІСНОМУ НОУТІ",
                        "spec_text": "spec",
                        "loop_tag": "panic_sweat.mp4",
                        "status": "published",
                    }
                ],
                db_path=db_path,
            )
            with database.get_connection(db_path) as connection:
                connection.execute(
                    "UPDATE content_plan SET status = 'published', "
                    "tiktok_video_id = 'vid-1' WHERE id = 1"
                )

            videos = [
                {
                    "id": "vid-1",
                    "title": "GTA 6 НА ОФІСНОМУ НОУТІ",
                    "view_count": 10,
                    "like_count": 1,
                    "comment_count": 2,
                    "share_count": 3,
                }
            ]
            real_without = database.get_published_without_metrics
            real_update = database.update_video_metrics
            with patch("src.analytics.publisher.refresh_access_token", return_value="tok"), \
                 patch("src.analytics._list_videos", return_value=videos), \
                 patch("src.analytics.database.get_published_without_metrics",
                       side_effect=lambda: real_without(db_path=db_path)), \
                 patch("src.analytics.database.update_video_metrics",
                       side_effect=lambda *a, **kw: real_update(*a, db_path=db_path, **kw)):
                updated = analytics.sync_metrics("tok")
            self.assertEqual(updated, 1)


if __name__ == "__main__":
    unittest.main()
