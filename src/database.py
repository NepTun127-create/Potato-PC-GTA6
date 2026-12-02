"""SQLite persistence layer for the Potato PC Benchmark pipeline.

Provides a connection manager, schema initialization, and typed repository
functions for the ``content_plan`` table used to track generated scenarios
through the render and publish lifecycle.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .config import DATABASE_PATH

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
    """Create the database file and initialize the schema if needed."""
    with get_connection(db_path) as connection:
        connection.execute(_SCHEMA_SQL)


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

    columns: tuple[str, ...] = ("hook_text", "spec_text", "loop_tag", "fps_start", "fps_end")
    placeholders: str = ", ".join("?" for _ in columns)
    sql: str = f"INSERT INTO content_plan ({', '.join(columns)}) VALUES ({placeholders})"

    rows: list[tuple[Any, ...]] = [
        (
            scenario["hook_text"],
            scenario["spec_text"],
            scenario["loop_tag"],
            scenario.get("fps_start", 60),
            scenario.get("fps_end", 0.4),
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


def get_next_planned_item(db_path: Path = DATABASE_PATH) -> sqlite3.Row | None:
    """Fetch the oldest row with status ``'planned'``, or ``None`` if none exist."""
    with get_connection(db_path) as connection:
        return connection.execute(
            "SELECT * FROM content_plan WHERE status = 'planned' "
            "ORDER BY id ASC LIMIT 1"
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
