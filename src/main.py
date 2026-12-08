"""Main pipeline orchestrator for the Potato PC Benchmark project.

Coordinates the full content pipeline across stages:

1. planning  — top up the ``content_plan`` queue via OpenRouter (or offline
   fallback);
2. rendering — turn the oldest planned scenario into a vertical MP4;
3. publishing — upload the rendered video to TikTok and record the publish ID.

The orchestrator advances each item's status through the lifecycle
(``planned`` -> ``rendered`` -> ``published`` / ``failed``) and cleans up
temporary rendered files unless ``keep_video`` is requested.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from . import analytics, config, database, demo_state, planner, publisher, renderer
from .exceptions import PublisherError, RendererError

logger = logging.getLogger(__name__)


def _configure_utf8_stdio() -> None:
    """Reconfigure stdout/stderr to UTF-8 on Windows (no-op elsewhere)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def run_pipeline(
    dry_run: bool = False,
    keep_video: bool = False,
    sync_metrics: bool = False,
) -> dict[str, Any]:
    """Run one full pipeline iteration (plan -> render -> publish).

    Args:
        dry_run: When ``True``, render but skip the TikTok upload and leave the
            item status as ``'planned'``.
        keep_video: When ``True``, retain the rendered ``.mp4`` in ``output/``
            after a successful publish.
        sync_metrics: When ``True``, sync TikTok analytics before the pipeline
            loop (best-effort; never blocks posting).

    Returns:
        A status dictionary describing the outcome.

    Raises:
        RendererError: If rendering fails (item is marked ``'failed'``).
        PublisherError: If publishing fails (item is marked ``'failed'``).
    """
    config.ensure_directories()
    database.init_db()

    # 0. Optionally sync TikTok analytics before planning/rendering.
    if sync_metrics:
        updated: int = analytics.sync_metrics()
        logger.info("Analytics sync updated %d rows.", updated)

    # 1. Top up the queue if fewer than 2 planned items remain.
    if database.count_planned_items() < 2:
        planner.ensure_content_plan()

    # 2. Fetch the next planned scenario. In dry-run mode, apply demo rotation
    #    so consecutive runs pick a fresh scenario, loop, and failure mode.
    seen_ids: list[int] = []
    if dry_run:
        item, seen_ids = demo_state.select_next_demo_item()
    else:
        item = database.get_next_planned_item()
    if item is None:
        logger.info("No planned items in the queue.")
        return {"status": "empty"}

    item_id: int = int(item["id"])
    scenario: dict[str, Any] = dict(item)

    critic_score = scenario.get("critic_score")
    revision_count = scenario.get("revision_count")
    failure_mode = scenario.get("failure_mode")
    if critic_score is not None:
        logger.info(
            "Selected scenario #%d (critic_score=%.1f/10, revisions=%s, mode=%s).",
            item_id,
            float(critic_score),
            revision_count if revision_count is not None else 0,
            failure_mode if failure_mode is not None else "thermal_meltdown",
        )

    # 3. Render the video.
    try:
        video_path: Path = renderer.render_scenario(scenario)
    except RendererError:
        database.update_item_status(item_id, "failed")
        raise

    # 4. Dry-run: skip upload, keep status and file, and record rotation state.
    if dry_run:
        demo_state.record_rotation(
            item_id,
            str(scenario.get("loop_tag", "")),
            str(scenario.get("failure_mode", config.DEFAULT_FAILURE_MODE)),
            seen_ids,
        )
        logger.info("Dry-run mode: skipping upload for item %d.", item_id)
        return {
            "status": "dry_run",
            "item_id": item_id,
            "video_path": str(video_path),
        }

    # 5. Publish and record the result.
    try:
        caption: str = publisher.build_caption(scenario)
        publish_id, video_id = publisher.publish_video_with_video_id(
            video_path, caption
        )
    except PublisherError:
        database.update_item_status(item_id, "failed")
        raise

    database.update_item_status(item_id, "published", tiktok_publish_id=publish_id)
    if video_id is not None:
        database.set_tiktok_video_id(item_id, video_id)
    logger.info(
        "Item %d published (publish_id=%s, video_id=%s).",
        item_id,
        publish_id,
        video_id,
    )

    # 6. Clean up the temporary rendered file unless requested to keep it.
    if not keep_video:
        try:
            video_path.unlink(missing_ok=True)
            logger.info("Removed temporary render %s.", video_path)
        except OSError as exc:
            logger.warning("Failed to remove %s: %s", video_path, exc)

    return {
        "status": "published",
        "item_id": item_id,
        "publish_id": publish_id,
        "video_id": video_id,
        "video_path": str(video_path),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="main",
        description="Run the Potato PC Benchmark pipeline end-to-end.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Render but skip the TikTok upload (status stays 'planned').",
    )
    parser.add_argument(
        "--keep-video",
        action="store_true",
        help="Keep the rendered .mp4 in output/ after publishing.",
    )
    parser.add_argument(
        "--sync-metrics",
        action="store_true",
        help="Sync TikTok analytics before running the pipeline loop.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the pipeline as a CLI command.

    Returns:
        Process exit code (``0`` on success, ``1`` on failure).
    """
    _configure_utf8_stdio()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args: argparse.Namespace = _build_arg_parser().parse_args(argv)

    try:
        result: dict[str, Any] = run_pipeline(
            dry_run=args.dry_run,
            keep_video=args.keep_video,
            sync_metrics=args.sync_metrics,
        )
        logger.info("Pipeline finished: %s", result)
        return 0
    except (RendererError, PublisherError) as exc:
        logger.error("Pipeline failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
