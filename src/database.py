"""SQLite persistence layer for the Potato PC Benchmark pipeline.

Provides a connection manager, schema initialization, and typed repository
functions for the ``content_plan`` table used to track generated scenarios
through the render and publish lifecycle.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

from .config import DATABASE_PATH, DEFAULT_FAILURE_MODE

_SCHEMA_SQL: str = """
CREATE TABLE IF NOT EXISTS content_plan (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    hook_text         TEXT    NOT NULL,
    spec_text         TEXT    NOT NULL,
    loop_tag          TEXT    NOT NULL,
    fps_start         INTEGER DEFAULT 60,
    fps_end           REAL    DEFAULT 0.4,
    status            TEXT    DEFAULT 'planned',
    tiktok_publish_id TEXT,
    created_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

# Columns added in later stages. ``init_db`` migrates legacy databases that
# predate these columns via idempotent ``ALTER TABLE`` statements.
_CRITIC_COLUMNS: tuple[tuple[str, str], ...] = (
    ("critic_score", "REAL DEFAULT NULL"),
    ("critic_feedback", "TEXT DEFAULT NULL"),
    ("revision_count", "INTEGER NOT NULL DEFAULT 0"),
    ("generator_model", "TEXT DEFAULT NULL"),
    ("failure_mode", f"TEXT NOT NULL DEFAULT '{DEFAULT_FAILURE_MODE}'"),
)

# Analytics / closed-loop reinforcement columns (TikTok metrics + video id).
_ANALYTICS_COLUMNS: tuple[tuple[str, str], ...] = (
    ("tiktok_video_id", "TEXT DEFAULT NULL"),
    ("views", "INTEGER DEFAULT 0"),
    ("likes", "INTEGER DEFAULT 0"),
    ("comments", "INTEGER DEFAULT 0"),
    ("shares", "INTEGER DEFAULT 0"),
    ("engagement_score", "REAL DEFAULT NULL"),
    ("metrics_updated_at", "TIMESTAMP DEFAULT NULL"),
)

# Persistent OpenRouter model-health telemetry (survives stateless CI runs).
_MODEL_TELEMETRY_SQL: str = """
CREATE TABLE IF NOT EXISTS model_telemetry (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    model_id    TEXT    NOT NULL,
    role        TEXT    NOT NULL,
    outcome     TEXT    NOT NULL,
    latency_ms  INTEGER DEFAULT NULL
);
"""


def _migrate_schema(connection: sqlite3.Connection) -> None:
    """Add any missing columns to ``content_plan`` (idempotent migration).

    Inspects ``PRAGMA table_info(content_plan)`` and issues ``ALTER TABLE``
    for each column in :data:`_CRITIC_COLUMNS` and :data:`_ANALYTICS_COLUMNS`
    that is not already present. This keeps ``database.db`` (tracked in Git)
    forward-compatible without dropping or recreating existing data.
    """
    existing: set[str] = {
        str(row["name"]) for row in connection.execute("PRAGMA table_info(content_plan)")
    }
    for name, definition in (*_CRITIC_COLUMNS, *_ANALYTICS_COLUMNS):
        if name not in existing:
            connection.execute(f"ALTER TABLE content_plan ADD COLUMN {name} {definition}")


@contextmanager
def get_connection(db_path: Path = DATABASE_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with row-factory enabled and foreign keys on."""
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db(db_path: Path = DATABASE_PATH) -> None:
    """Create the database file and initialize/migrate the schema if needed."""
    with get_connection(db_path) as connection:
        connection.execute(_SCHEMA_SQL)
        connection.execute(_MODEL_TELEMETRY_SQL)
        _migrate_schema(connection)


def count_planned_items(db_path: Path = DATABASE_PATH) -> int:
    """Return the number of rows with status ``'planned'``."""
    with get_connection(db_path) as connection:
        row = connection.execute(
            "SELECT COUNT(*) AS count FROM content_plan WHERE status = 'planned'"
        ).fetchone()
    return int(row["count"])


def insert_scenarios(
    scenarios: list[dict[str, Any]], db_path: Path = DATABASE_PATH
) -> int:
    """Bulk-insert scenario dictionaries into ``content_plan``.

    Returns the number of rows inserted.
    """
    if not scenarios:
        return 0

    columns: tuple[str, ...] = (
        "hook_text",
        "spec_text",
        "loop_tag",
        "fps_start",
        "fps_end",
        "critic_score",
        "critic_feedback",
        "revision_count",
        "generator_model",
        "failure_mode",
    )
    placeholders: str = ", ".join("?" for _ in columns)
    sql: str = f"INSERT INTO content_plan ({', '.join(columns)}) VALUES ({placeholders})"

    rows: list[tuple[Any, ...]] = [
        (
            scenario["hook_text"],
            scenario["spec_text"],
            scenario["loop_tag"],
            scenario.get("fps_start", 60),
            scenario.get("fps_end", 0.4),
            scenario.get("critic_score"),
            scenario.get("critic_feedback"),
            scenario.get("revision_count", 0),
            scenario.get("generator_model"),
            scenario.get("failure_mode", DEFAULT_FAILURE_MODE),
        )
        for scenario in scenarios
    ]

    with get_connection(db_path) as connection:
        connection.executemany(sql, rows)
    return len(rows)


def get_existing_hook_texts(db_path: Path = DATABASE_PATH) -> set[str]:
    """Return the set of distinct ``hook_text`` values currently stored."""
    with get_connection(db_path) as connection:
        rows = connection.execute(
            "SELECT DISTINCT hook_text FROM content_plan"
        ).fetchall()
    return {str(row["hook_text"]) for row in rows}


def get_next_planned_item(
    db_path: Path = DATABASE_PATH,
    exclude_ids: Sequence[int] | None = None,
    exclude_loops: Sequence[str] | None = None,
) -> sqlite3.Row | None:
    """Fetch the newest ``'planned'`` row, or ``None`` if none exist.

    Rows are ordered by ``id DESC`` so consecutive demo/dry-run executions
    start from the most recently generated (Critic-scored) scenarios rather
    than repeating the oldest item.

    Args:
        exclude_ids: When provided, prefer rows whose ``id`` is not in this
            sequence (used to rotate across scenarios on repeated runs).
        exclude_loops: When provided, prefer rows whose ``loop_tag`` is not in
            this sequence (used to avoid repeating the same video loop).

    If every ``'planned'`` row is excluded, the function falls back cleanly to
    the newest ``'planned'`` row so the pipeline never stalls.
    """
    exclude_ids = tuple(exclude_ids or ())
    exclude_loops = tuple(exclude_loops or ())

    with get_connection(db_path) as connection:
        if exclude_ids or exclude_loops:
            clauses: list[str] = []
            params: list[Any] = []
            if exclude_ids:
                clauses.append(f"id NOT IN ({', '.join('?' * len(exclude_ids))})")
                params.extend(exclude_ids)
            if exclude_loops:
                clauses.append(
                    f"loop_tag NOT IN ({', '.join('?' * len(exclude_loops))})"
                )
                params.extend(exclude_loops)
            where: str = " AND ".join(clauses)
            row = connection.execute(
                f"SELECT * FROM content_plan WHERE status = 'planned' "
                f"AND {where} ORDER BY id DESC LIMIT 1",
                params,
            ).fetchone()
            if row is not None:
                return row

        return connection.execute(
            "SELECT * FROM content_plan WHERE status = 'planned' "
            "ORDER BY id DESC LIMIT 1"
        ).fetchone()


def get_item_by_id(item_id: int, db_path: Path = DATABASE_PATH) -> sqlite3.Row | None:
    """Fetch a single row by its primary key, or ``None`` if not found."""
    with get_connection(db_path) as connection:
        return connection.execute(
            "SELECT * FROM content_plan WHERE id = ?", (item_id,)
        ).fetchone()


def update_item_status(
    item_id: int,
    status: str,
    tiktok_publish_id: str | None = None,
    db_path: Path = DATABASE_PATH,
) -> None:
    """Update the status and optional TikTok publish ID of a row."""
    with get_connection(db_path) as connection:
        connection.execute(
            "UPDATE content_plan SET status = ?, tiktok_publish_id = ? WHERE id = ?",
            (status, tiktok_publish_id, item_id),
        )


def set_tiktok_video_id(
    item_id: int, tiktok_video_id: str, db_path: Path = DATABASE_PATH
) -> None:
    """Persist the TikTok ``video_id`` for a published row."""
    with get_connection(db_path) as connection:
        connection.execute(
            "UPDATE content_plan SET tiktok_video_id = ? WHERE id = ?",
            (tiktok_video_id, item_id),
        )


def update_video_metrics(
    item_id: int,
    views: int,
    likes: int,
    comments: int,
    shares: int,
    engagement_score: float,
    tiktok_video_id: str | None = None,
    db_path: Path = DATABASE_PATH,
) -> None:
    """Update engagement metrics and stamp ``metrics_updated_at``."""
    with get_connection(db_path) as connection:
        connection.execute(
            "UPDATE content_plan SET views = ?, likes = ?, comments = ?, "
            "shares = ?, engagement_score = ?, tiktok_video_id = COALESCE(?, tiktok_video_id), "
            "metrics_updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (views, likes, comments, shares, engagement_score, tiktok_video_id, item_id),
        )


def get_top_performing_published(
    limit: int = 3, db_path: Path = DATABASE_PATH
) -> list[sqlite3.Row]:
    """Return published rows with views, ordered by engagement then views."""
    with get_connection(db_path) as connection:
        return connection.execute(
            "SELECT hook_text, spec_text, failure_mode, loop_tag, views, "
            "likes, engagement_score FROM content_plan "
            "WHERE status = 'published' AND views > 0 "
            "ORDER BY engagement_score DESC NULLS LAST, views DESC LIMIT ?",
            (limit,),
        ).fetchall()


def get_published_without_metrics(db_path: Path = DATABASE_PATH) -> list[sqlite3.Row]:
    """Return published rows missing metrics or a TikTok video id."""
    with get_connection(db_path) as connection:
        return connection.execute(
            "SELECT * FROM content_plan WHERE status = 'published' AND "
            "(metrics_updated_at IS NULL OR tiktok_video_id IS NULL)"
        ).fetchall()


def get_metrics_summary(db_path: Path = DATABASE_PATH) -> dict[str, Any]:
    """Aggregate dashboard metrics across the whole ``content_plan`` table."""
    with get_connection(db_path) as connection:
        totals = connection.execute(
            "SELECT COUNT(*) AS total_published, "
            "COALESCE(SUM(views), 0) AS total_views, "
            "COALESCE(SUM(likes), 0) AS total_likes, "
            "COALESCE(SUM(comments), 0) AS total_comments, "
            "COALESCE(SUM(shares), 0) AS total_shares, "
            "AVG(critic_score) AS avg_critic_score "
            "FROM content_plan WHERE status = 'published'"
        ).fetchone()

        queue_rows = connection.execute(
            "SELECT status, COUNT(*) AS count FROM content_plan GROUP BY status"
        ).fetchall()
        queue_counts: dict[str, int] = {str(r["status"]): int(r["count"]) for r in queue_rows}

        failure_rows = connection.execute(
            "SELECT failure_mode, COUNT(*) AS count FROM content_plan "
            "GROUP BY failure_mode"
        ).fetchall()
        failure_mode_counts: dict[str, int] = {
            str(r["failure_mode"]): int(r["count"]) for r in failure_rows
        }

    return {
        "total_published": int(totals["total_published"]),
        "total_views": int(totals["total_views"]),
        "total_likes": int(totals["total_likes"]),
        "total_comments": int(totals["total_comments"]),
        "total_shares": int(totals["total_shares"]),
        "avg_critic_score": totals["avg_critic_score"],
        "queue_counts": queue_counts,
        "failure_mode_counts": failure_mode_counts,
    }


def get_recent_scenarios(
    limit: int = 50, db_path: Path = DATABASE_PATH
) -> list[sqlite3.Row]:
    """Return the most recent scenarios with full dashboard-relevant fields."""
    with get_connection(db_path) as connection:
        return connection.execute(
            "SELECT id, hook_text, spec_text, failure_mode, loop_tag, "
            "critic_score, revision_count, generator_model, status, views, "
            "likes, comments, shares, engagement_score, created_at "
            "FROM content_plan ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()


def record_model_telemetry(
    model_id: str,
    role: str,
    outcome: str,
    latency_ms: int | None = None,
    db_path: Path = DATABASE_PATH,
) -> None:
    """Append a row to the persistent ``model_telemetry`` table."""
    with get_connection(db_path) as connection:
        connection.execute(
            "INSERT INTO model_telemetry (model_id, role, outcome, latency_ms) "
            "VALUES (?, ?, ?, ?)",
            (model_id, role, outcome, latency_ms),
        )


def get_model_telemetry(
    limit: int = 500, db_path: Path = DATABASE_PATH
) -> list[sqlite3.Row]:
    """Return the most recent model telemetry rows (newest first)."""
    with get_connection(db_path) as connection:
        return connection.execute(
            "SELECT * FROM model_telemetry ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
