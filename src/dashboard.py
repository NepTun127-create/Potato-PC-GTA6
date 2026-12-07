"""Mission Control web dashboard generator.

Renders a self-contained, dark-mode single-page dashboard at
``docs/index.html`` (ready for GitHub Pages ``/docs`` hosting) from the local
SQLite state. All dynamic strings are HTML-escaped to prevent XSS, and every
Chart.js visualization ships with a ``<noscript>``/``<table>`` fallback so the
page remains useful offline.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import sys
from pathlib import Path
from typing import Any

from . import config, database

logger = logging.getLogger(__name__)

# Failure modes shown in the distribution chart (stable ordering).
_FAILURE_MODES: tuple[str, ...] = config.FAILURE_MODES

# Statuses shown in the queue breakdown chart.
_STATUSES: tuple[str, ...] = ("planned", "rendered", "published", "failed")

# Human-readable Ukrainian labels for failure modes.
_FAILURE_MODE_LABELS: dict[str, str] = {
    "thermal_meltdown": "Термічне плавлення",
    "bsod_crash": "Синій екран смерті",
    "powerpoint_slideshow": "Слайдшоу PowerPoint",
    "jet_takeoff": "Зліт турбіни",
    "vram_artifact_hell": "Пекло артефактів VRAM",
}

_STATUS_LABELS: dict[str, str] = {
    "planned": "Заплановано",
    "rendered": "Відрендерено",
    "published": "Опубліковано",
    "failed": "Помилка",
}


def _configure_stdout() -> None:
    """Reconfigure stdout/stderr to UTF-8 where supported."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass


def _esc(value: Any) -> str:
    """HTML-escape a value for safe inline rendering."""
    return html.escape(str(value if value is not None else ""))


def _fmt_score(value: Any) -> str:
    """Format a critic score to one decimal place, or ``—`` when missing."""
    if value is None:
        return "—"
    try:
        return f"{float(value):.1f}"
    except (TypeError, ValueError):
        return "—"


def _build_kpi_cards(summary: dict[str, Any]) -> str:
    """Render the four KPI cards."""
    avg_score: Any = summary.get("avg_critic_score")
    avg_display: str = _fmt_score(avg_score)
    queue_depth: int = int(summary.get("queue_counts", {}).get("planned", 0))

    cards: list[tuple[str, str, str]] = [
        ("Опубліковано", str(summary.get("total_published", 0)), "📤"),
        ("Перегляди", str(summary.get("total_views", 0)), "👁️"),
        ("Середня оцінка критика", f"{avg_display} / 10", "🎯"),
        ("Черга (planned)", str(queue_depth), "⏳"),
    ]
    return "".join(
        f'<div class="kpi"><div class="kpi-icon">{icon}</div>'
        f'<div class="kpi-value">{_esc(value)}</div>'
        f'<div class="kpi-label">{_esc(label)}</div></div>'
        for label, value, icon in cards
    )


def _build_scenario_table(rows: list[Any]) -> str:
    """Render the scenario feed table (also used as the noscript fallback)."""
    if not rows:
        return '<p class="empty">Ще немає сценаріїв.</p>'

    head: str = (
        "<thead><tr><th>ID</th><th>Хук</th><th>Специфікація</th>"
        "<th>Режим відмови</th><th>Критик</th><th>Ревізії</th>"
        "<th>Статус</th><th>Перегляди</th><th>Лайки</th>"
        "<th>Коментарі</th><th>Шери</th><th>Залученість</th></tr></thead>"
    )
    body: list[str] = []
    for row in rows:
        failure_mode: str = str(row["failure_mode"])
        status: str = str(row["status"])
        body.append(
            "<tr>"
            f"<td>{_esc(row['id'])}</td>"
            f"<td>{_esc(row['hook_text'])}</td>"
            f"<td>{_esc(row['spec_text'])}</td>"
            f'<td><span class="badge fm-{_esc(failure_mode)}">'
            f"{_esc(_FAILURE_MODE_LABELS.get(failure_mode, failure_mode))}</span></td>"
            f"<td>{_fmt_score(row['critic_score'])}</td>"
            f"<td>{_esc(row['revision_count'])}</td>"
            f'<td><span class="badge st-{_esc(status)}">'
            f"{_esc(_STATUS_LABELS.get(status, status))}</span></td>"
            f"<td>{_esc(row['views'])}</td>"
            f"<td>{_esc(row['likes'])}</td>"
            f"<td>{_esc(row['comments'])}</td>"
            f"<td>{_esc(row['shares'])}</td>"
            f"<td>{_fmt_score(row['engagement_score'])}</td>"
            "</tr>"
        )
    return f"<table>{head}<tbody>{''.join(body)}</tbody></table>"


def _build_model_health(telemetry: list[Any]) -> dict[str, dict[str, int]]:
    """Aggregate model telemetry into per-model outcome counts."""
    health: dict[str, dict[str, int]] = {}
    for row in telemetry:
        model: str = str(row["model_id"])
        outcome: str = str(row["outcome"])
        bucket: dict[str, int] = health.setdefault(
            model, {"success": 0, "rate_limited": 0, "error": 0}
        )
        if outcome in bucket:
            bucket[outcome] += 1
    return health


def generate_dashboard(
    output_path: Path = config.PROJECT_ROOT / "docs" / "index.html",
) -> Path:
    """Generate the Mission Control dashboard HTML and return its path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    database.init_db()
    summary: dict[str, Any] = database.get_metrics_summary()
    telemetry: list[Any] = database.get_model_telemetry(limit=500)
    scenarios: list[Any] = database.get_recent_scenarios(limit=50)

    # Build chart datasets.
    queue_counts: dict[str, int] = summary.get("queue_counts", {})
    queue_data: list[int] = [int(queue_counts.get(s, 0)) for s in _STATUSES]

    failure_counts: dict[str, int] = summary.get("failure_mode_counts", {})
    failure_data: list[int] = [int(failure_counts.get(m, 0)) for m in _FAILURE_MODES]

    health: dict[str, dict[str, int]] = _build_model_health(telemetry)
    health_labels: list[str] = list(health.keys())
    health_success: list[int] = [health[m]["success"] for m in health_labels]
    health_rate_limited: list[int] = [health[m]["rate_limited"] for m in health_labels]
    health_error: list[int] = [health[m]["error"] for m in health_labels]

    # Timeline: use scenario creation order with cumulative views.
    timeline_rows: list[Any] = list(reversed(scenarios))
    timeline_labels: list[str] = [str(r["id"]) for r in timeline_rows]
    timeline_views: list[int] = [int(r["views"] or 0) for r in timeline_rows]
    timeline_engagement: list[float] = [
        float(r["engagement_score"] or 0.0) for r in timeline_rows
    ]

    data_payload: dict[str, Any] = {
        "queue": {"labels": list(_STATUSES), "data": queue_data},
        "failure": {"labels": list(_FAILURE_MODES), "data": failure_data},
        "health": {
            "labels": health_labels,
            "success": health_success,
            "rate_limited": health_rate_limited,
            "error": health_error,
        },
        "timeline": {
            "labels": timeline_labels,
            "views": timeline_views,
            "engagement": timeline_engagement,
        },
    }

    html_doc: str = _render_html(summary, scenarios, data_payload)
    output_path.write_text(html_doc, encoding="utf-8")
    logger.info("Dashboard written to %s", output_path)
    return output_path


def _render_html(
    summary: dict[str, Any],
    scenarios: list[Any],
    data: dict[str, Any],
) -> str:
    """Assemble the full self-contained HTML document."""
    kpi_cards: str = _build_kpi_cards(summary)
    scenario_table: str = _build_scenario_table(scenarios)
    data_json: str = json.dumps(data, ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html lang="uk">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Potato PC Benchmark — Mission Control</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
:root {{
  --bg: #0d1117; --panel: #161b22; --border: #30363d; --text: #e6edf3;
  --muted: #8b949e; --accent: #ff8c00; --green: #3fb950; --red: #f85149;
  --blue: #58a6ff; --purple: #bc8cff;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--bg); color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
header {{ padding: 24px 32px; border-bottom: 1px solid var(--border); }}
header h1 {{ margin: 0; font-size: 1.6rem; }}
header p {{ margin: 4px 0 0; color: var(--muted); }}
main {{ padding: 24px 32px; max-width: 1200px; margin: 0 auto; }}
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
  gap: 16px; margin-bottom: 24px; }}
.kpi {{ background: var(--panel); border: 1px solid var(--border);
  border-radius: 10px; padding: 20px; }}
.kpi-icon {{ font-size: 1.6rem; }}
.kpi-value {{ font-size: 2rem; font-weight: 700; margin: 6px 0; }}
.kpi-label {{ color: var(--muted); font-size: 0.85rem; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
  gap: 16px; margin-bottom: 24px; }}
.card {{ background: var(--panel); border: 1px solid var(--border);
  border-radius: 10px; padding: 20px; }}
.card h2 {{ margin: 0 0 12px; font-size: 1.1rem; }}
canvas {{ max-height: 300px; }}
.filters {{ display: flex; gap: 12px; margin-bottom: 16px; flex-wrap: wrap; }}
.filters select {{ background: var(--panel); color: var(--text);
  border: 1px solid var(--border); border-radius: 6px; padding: 8px 12px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
th {{ color: var(--muted); position: sticky; top: 0; background: var(--panel); }}
.badge {{ padding: 2px 8px; border-radius: 12px; font-size: 0.75rem; }}
.st-planned {{ background: #1f6feb33; color: var(--blue); }}
.st-rendered {{ background: #bc8cff33; color: var(--purple); }}
.st-published {{ background: #3fb95033; color: var(--green); }}
.st-failed {{ background: #f8514933; color: var(--red); }}
.fm-thermal_meltdown {{ background: #f8514933; color: var(--red); }}
.fm-bsod_crash {{ background: #58a6ff33; color: var(--blue); }}
.fm-powerpoint_slideshow {{ background: #bc8cff33; color: var(--purple); }}
.fm-jet_takeoff {{ background: #ff8c0033; color: var(--accent); }}
.fm-vram_artifact_hell {{ background: #3fb95033; color: var(--green); }}
.empty {{ color: var(--muted); }}
footer {{ padding: 16px 32px; color: var(--muted); font-size: 0.8rem;
  border-top: 1px solid var(--border); }}
</style>
</head>
<body>
<header>
  <h1>🥔 Potato PC Benchmark — Mission Control</h1>
  <p>Сатиричний TikTok-конвеєр про запуск GTA 6 на слабких ноутбуках</p>
</header>
<main>
  <section class="kpis">{kpi_cards}</section>

  <section class="grid">
    <div class="card"><h2>Перегляди та залученість</h2>
      <canvas id="timelineChart"></canvas></div>
    <div class="card"><h2>Розподіл статусів черги</h2>
      <canvas id="queueChart"></canvas></div>
    <div class="card"><h2>Режими відмови ПК</h2>
      <canvas id="failureChart"></canvas></div>
    <div class="card"><h2>Здоров'я моделей OpenRouter</h2>
      <canvas id="healthChart"></canvas></div>
  </section>

  <section class="card">
    <h2>Стрічка сценаріїв</h2>
    <div class="filters">
      <select id="statusFilter">
        <option value="">Всі статуси</option>
        <option value="planned">Заплановано</option>
        <option value="rendered">Відрендерено</option>
        <option value="published">Опубліковано</option>
        <option value="failed">Помилка</option>
      </select>
      <select id="modeFilter">
        <option value="">Всі режими відмови</option>
        {''.join(f'<option value="{_esc(m)}">{_esc(_FAILURE_MODE_LABELS.get(m, m))}</option>' for m in _FAILURE_MODES)}
      </select>
    </div>
    <div id="scenarioFeed">{scenario_table}</div>
  </section>
</main>
<footer>Згенеровано автоматично · Potato PC Benchmark</footer>

<script>
const DATA = {data_json};
const STATUS_LABELS = {json.dumps(_STATUS_LABELS, ensure_ascii=False)};
const MODE_LABELS = {json.dumps(_FAILURE_MODE_LABELS, ensure_ascii=False)};

function renderCharts() {{
  if (typeof Chart === 'undefined') return;
  const base = {{ responsive: true, maintainAspectRatio: false }};
  new Chart(document.getElementById('timelineChart'), {{
    type: 'line', data: {{ labels: DATA.timeline.labels, datasets: [
      {{ label: 'Перегляди', data: DATA.timeline.views, borderColor: '#58a6ff', tension: 0.3 }},
      {{ label: 'Залученість', data: DATA.timeline.engagement, borderColor: '#ff8c00', tension: 0.3, yAxisID: 'y1' }}
    ]}}, options: {{ ...base, scales: {{ y: {{ beginAtZero: true }}, y1: {{ position: 'right', beginAtZero: true, grid: {{ drawOnChartArea: false }} }} }} }}
  }});
  new Chart(document.getElementById('queueChart'), {{
    type: 'doughnut', data: {{ labels: DATA.queue.labels.map(l => STATUS_LABELS[l] || l), datasets: [
      {{ data: DATA.queue.data, backgroundColor: ['#58a6ff', '#bc8cff', '#3fb950', '#f85149'] }}
    ]}}, options: base
  }});
  new Chart(document.getElementById('failureChart'), {{
    type: 'bar', data: {{ labels: DATA.failure.labels.map(l => MODE_LABELS[l] || l), datasets: [
      {{ data: DATA.failure.data, backgroundColor: '#ff8c00' }}
    ]}}, options: {{ ...base, scales: {{ y: {{ beginAtZero: true, ticks: {{ precision: 0 }} }} }} }}
  }});
  new Chart(document.getElementById('healthChart'), {{
    type: 'bar', data: {{ labels: DATA.health.labels, datasets: [
      {{ label: 'success', data: DATA.health.success, backgroundColor: '#3fb950' }},
      {{ label: 'rate_limited', data: DATA.health.rate_limited, backgroundColor: '#ff8c00' }},
      {{ label: 'error', data: DATA.health.error, backgroundColor: '#f85149' }}
    ]}}, options: {{ ...base, scales: {{ x: {{ stacked: true }}, y: {{ stacked: true, beginAtZero: true, ticks: {{ precision: 0 }} }} }} }}
  }});
}}

function applyFilters() {{
  const status = document.getElementById('statusFilter').value;
  const mode = document.getElementById('modeFilter').value;
  const rows = document.querySelectorAll('#scenarioFeed tbody tr');
  rows.forEach(tr => {{
    const st = tr.querySelector('.badge.st-planned, .badge.st-rendered, .badge.st-published, .badge.st-failed');
    const fm = tr.querySelector('.badge[class*="fm-"]');
    const stVal = st ? st.className.match(/st-(\\w+)/)?.[1] : '';
    const fmVal = fm ? fm.className.match(/fm-(\\w+)/)?.[1] : '';
    const okStatus = !status || stVal === status;
    const okMode = !mode || fmVal === mode;
    tr.style.display = (okStatus && okMode) ? '' : 'none';
  }});
}}

document.getElementById('statusFilter').addEventListener('change', applyFilters);
document.getElementById('modeFilter').addEventListener('change', applyFilters);
renderCharts();
</script>
<noscript>
  <div class="card"><h2>Сценарії (без JavaScript)</h2>{scenario_table}</div>
</noscript>
</body>
</html>
"""


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the dashboard CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="dashboard",
        description="Regenerate the Mission Control dashboard (docs/index.html).",
    )
    parser.add_argument(
        "--output",
        metavar="PATH",
        default=str(config.PROJECT_ROOT / "docs" / "index.html"),
        help="Output HTML path (default: docs/index.html).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the dashboard CLI.

    Returns:
        Process exit code (``0`` on success, ``1`` on failure).
    """
    _configure_stdout()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args: argparse.Namespace = _build_arg_parser().parse_args(argv)
    try:
        path: Path = generate_dashboard(Path(args.output))
        print(f"Dashboard written to {path}")
        return 0
    except Exception as exc:  # pragma: no cover - defensive
        logger.error("Dashboard generation failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
