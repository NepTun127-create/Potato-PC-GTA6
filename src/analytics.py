"""Closed-loop reinforcement via TikTok video analytics.

This module pulls engagement metrics from the TikTok Content Posting API and
writes them back into ``content_plan`` so the planner can inject the
top-performing scenarios as few-shot examples (see
:func:`src.planner._build_few_shot_block`).

The sync is deliberately **graceful**: any authentication, scope, sandbox, or
network failure is logged and treated as a no-op (returning ``0``) so a
metrics outage can never block the publishing pipeline.
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Any

import requests

from . import config, database, publisher
from .exceptions import PublisherAuthError, PublisherError

logger = logging.getLogger(__name__)

# TikTok error codes that indicate the token lacks analytics scopes or is
# running in a Sandbox without video data — both are safe to skip.
_GRACEFUL_ERROR_CODES: frozenset[str] = frozenset(
    {"scope_not_authorized", "access_token_invalid", "access_token_expired"}
)


def _configure_stdout() -> None:
    """Reconfigure stdout/stderr to UTF-8 where the platform supports it."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass


def _compute_engagement_score(
    views: int, likes: int, comments: int, shares: int
) -> float:
    """Compute a normalized engagement score from raw TikTok metrics."""
    like_w, comment_w, share_w = config.ENGAGEMENT_WEIGHTS
    numerator: float = likes * like_w + comments * comment_w + shares * share_w
    denominator: int = max(views, 1)
    return round(numerator / denominator * config.ENGAGEMENT_NORMALIZER, 2)


def _list_videos(access_token: str) -> list[dict[str, Any]]:
    """Fetch the most recent videos via ``/v2/video/list/``.

    Returns an empty list on any graceful-degradation condition.
    """
    response = requests.post(
        config.TIKTOK_VIDEO_LIST_URL,
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
        },
        json={"max_count": 20},
        timeout=30,
    )
    try:
        payload: dict[str, Any] = response.json()
    except ValueError:
        logger.warning("TikTok video list returned non-JSON (HTTP %s).", response.status_code)
        return []

    error_code: Any = payload.get("error", {}).get("code", "ok")
    if response.status_code != 200 or error_code != "ok":
        if str(error_code) in _GRACEFUL_ERROR_CODES:
            logger.warning("TikTok video list unavailable (error=%s); skipping sync.", error_code)
        else:
            logger.warning(
                "TikTok video list failed (HTTP %s, error=%s): %s",
                response.status_code,
                error_code,
                payload.get("error", {}).get("message", payload),
            )
        return []

    videos: Any = payload.get("data", {}).get("videos", [])
    return videos if isinstance(videos, list) else []


def _query_videos(access_token: str, video_ids: list[str]) -> list[dict[str, Any]]:
    """Fallback fetch via ``/v2/video/query/`` for known ``video_id`` values."""
    if not video_ids:
        return []
    response = requests.post(
        config.TIKTOK_VIDEO_QUERY_URL,
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
        },
        json={"filters": {"video_ids": video_ids}},
        timeout=30,
    )
    try:
        payload: dict[str, Any] = response.json()
    except ValueError:
        logger.warning("TikTok video query returned non-JSON (HTTP %s).", response.status_code)
        return []

    error_code: Any = payload.get("error", {}).get("code", "ok")
    if response.status_code != 200 or error_code != "ok":
        logger.warning(
            "TikTok video query failed (HTTP %s, error=%s); skipping fallback.",
            response.status_code,
            error_code,
        )
        return []

    videos: Any = payload.get("data", {}).get("videos", [])
    return videos if isinstance(videos, list) else []


def _match_video_to_row(
    video: dict[str, Any], rows: list[Any]
) -> Any | None:
    """Match a TikTok video dict to a ``content_plan`` row.

    Primary key is ``tiktok_video_id == video.id``; falls back to caption
    prefix matching against ``hook_text``.
    """
    video_id: str = str(video.get("id", ""))
    title: str = str(video.get("title", "")).strip()

    for row in rows:
        if video_id and str(row["tiktok_video_id"]) == video_id:
            return row

    for row in rows:
        hook: str = str(row["hook_text"]).strip()
        if hook and title.startswith(hook):
            return row

    return None


def sync_metrics(access_token: str | None = None) -> int:
    """Sync TikTok engagement metrics into ``content_plan``.

    Args:
        access_token: Optional access token; refreshed via the publisher when
            omitted.

    Returns:
        The number of rows updated (``0`` on any graceful-degradation path).
    """
    database.init_db()

    if access_token is None:
        try:
            access_token = publisher.refresh_access_token()
        except PublisherAuthError as exc:
            logger.warning("Skipping metrics sync (auth unavailable): %s", exc)
            return 0

    videos: list[dict[str, Any]] = _list_videos(access_token)

    # Fallback: query known video ids when ``video.list`` is unavailable.
    if not videos:
        known_rows = database.get_published_without_metrics()
        known_ids: list[str] = [
            str(r["tiktok_video_id"])
            for r in known_rows
            if r["tiktok_video_id"]
        ]
        videos = _query_videos(access_token, known_ids)

    if not videos:
        logger.info("No TikTok videos returned; nothing to sync.")
        return 0

    candidates: list[Any] = database.get_published_without_metrics()
    updated: int = 0

    for video in videos:
        row = _match_video_to_row(video, candidates)
        if row is None:
            continue

        views: int = int(video.get("view_count", 0) or 0)
        likes: int = int(video.get("like_count", 0) or 0)
        comments: int = int(video.get("comment_count", 0) or 0)
        shares: int = int(video.get("share_count", 0) or 0)
        score: float = _compute_engagement_score(views, likes, comments, shares)

        database.update_video_metrics(
            int(row["id"]),
            views,
            likes,
            comments,
            shares,
            score,
            tiktok_video_id=str(video.get("id", "")) or None,
        )
        updated += 1

    logger.info("Synced metrics for %d scenario(s).", updated)
    return updated


def _print_top(limit: int = 3) -> None:
    """Print the top-performing published scenarios to stdout."""
    rows = database.get_top_performing_published(limit=limit)
    if not rows:
        print("No published scenarios with views yet.")
        return
    for index, row in enumerate(rows, start=1):
        print(
            f"{index}. [{row['failure_mode']}] {row['hook_text']} "
            f"(views={row['views']}, likes={row['likes']}, "
            f"engagement={row['engagement_score']})"
        )


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the analytics CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="analytics",
        description="Sync TikTok video analytics and inspect top performers.",
    )
    parser.add_argument(
        "--sync-metrics",
        action="store_true",
        help="Pull TikTok engagement metrics into the local database.",
    )
    parser.add_argument(
        "--top",
        type=int,
        nargs="?",
        const=3,
        default=None,
        metavar="N",
        help="Print the top N performing scenarios (default 3).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the analytics CLI.

    Returns:
        Process exit code (``0`` on success, ``1`` on unexpected failure).
    """
    _configure_stdout()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args: argparse.Namespace = _build_arg_parser().parse_args(argv)

    try:
        if args.sync_metrics:
            sync_metrics()
        if args.top is not None:
            _print_top(args.top)
        if not args.sync_metrics and args.top is None:
            _build_arg_parser().print_help()
        return 0
    except (PublisherError, PublisherAuthError) as exc:
        logger.error("Analytics failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
