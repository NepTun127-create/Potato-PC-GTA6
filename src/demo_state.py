"""Local demo-rotation state for repeated dry-run / demo executions.

Tracks which scenario IDs, loop tags, and failure modes have been used across
consecutive ``--dry-run`` / ``--preview`` runs so the professor can click
``demo_windows.bat`` (or run ``demo.sh``) repeatedly and always get a fresh,
different scenario, video loop, and failure mode.

The state lives in ``output/.demo_history.json`` (Git-ignored) and is fully
best-effort: any read/write failure degrades to an empty state so the pipeline
never crashes because of a corrupt or missing history file.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from . import config

logger = logging.getLogger(__name__)

# Maximum number of seen IDs retained before the rotation resets.
_MAX_SEEN_IDS: int = 10_000


def _load() -> dict[str, Any]:
    """Load the demo history, returning an empty dict on any failure."""
    path: Path = config.DEMO_HISTORY_PATH
    if not path.is_file():
        return {}
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        return data
    except (OSError, ValueError) as exc:
        logger.warning("Failed to read demo history %s: %s", path, exc)
        return {}


def _save(data: dict[str, Any]) -> None:
    """Persist the demo history, ignoring any write failure."""
    path: Path = config.DEMO_HISTORY_PATH
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
            newline="\n",
        )
    except OSError as exc:
        logger.warning("Failed to write demo history %s: %s", path, exc)


def get_rotation() -> tuple[list[int], str | None]:
    """Return ``(seen_ids, last_loop_tag)`` for the next dry-run rotation."""
    data: dict[str, Any] = _load()
    seen_ids: list[int] = [
        int(i) for i in data.get("seen_ids", []) if isinstance(i, (int, str))
    ]
    last_loop_tag: str | None = data.get("last_loop_tag")
    if not isinstance(last_loop_tag, str):
        last_loop_tag = None
    return seen_ids, last_loop_tag


def record_rotation(
    item_id: int, loop_tag: str, failure_mode: str, seen_ids: list[int]
) -> None:
    """Record the chosen scenario and update the seen-ID rotation state."""
    seen_ids = list(seen_ids)
    if item_id not in seen_ids:
        seen_ids.append(item_id)
    if len(seen_ids) > _MAX_SEEN_IDS:
        seen_ids = seen_ids[-_MAX_SEEN_IDS:]
    _save(
        {
            "seen_ids": seen_ids,
            "last_loop_tag": loop_tag,
            "last_failure_mode": failure_mode,
        }
    )


def reset_seen_ids() -> list[int]:
    """Clear the seen-ID list (keeping the last loop tag) for a fresh cycle.

    Returns the empty list so the caller can start a new rotation while still
    excluding the most recent loop tag on the very next turn.
    """
    data: dict[str, Any] = _load()
    _save(
        {
            "seen_ids": [],
            "last_loop_tag": data.get("last_loop_tag"),
            "last_failure_mode": data.get("last_failure_mode"),
        }
    )
    return []


def select_next_demo_item() -> tuple[Any, list[int]]:
    """Select the next planned item for a demo/dry-run, applying rotation.

    Returns ``(item, seen_ids)`` where ``item`` is a ``sqlite3.Row`` (or
    ``None`` if the queue is empty) and ``seen_ids`` is the updated rotation
    list to pass to :func:`record_rotation` after rendering.

    The selection prefers the newest planned row whose ``id`` is not in
    ``seen_ids`` and whose ``loop_tag`` differs from the last used loop. When
    every planned row has already been seen, the seen-ID list is reset so a
    fresh cycle begins (still avoiding the immediately-previous loop tag).
    """
    from . import database

    seen_ids, last_loop_tag = get_rotation()
    exclude_loops: list[str] | None = [last_loop_tag] if last_loop_tag else None

    item = database.get_next_planned_item(
        exclude_ids=seen_ids, exclude_loops=exclude_loops
    )
    if item is None:
        return None, seen_ids

    # If the fallback returned an already-seen row, we've wrapped around the
    # whole queue: reset the seen list and re-select for a fresh cycle.
    if int(item["id"]) in seen_ids:
        seen_ids = reset_seen_ids()
        item = database.get_next_planned_item(
            exclude_ids=seen_ids, exclude_loops=exclude_loops
        )
    return item, seen_ids
