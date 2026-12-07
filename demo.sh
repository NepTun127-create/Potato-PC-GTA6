#!/usr/bin/env bash
# One-click demo for Linux/macOS.
# Runs the test suite, then the pipeline in safe preview mode, and prints the
# path of the rendered video.
set -euo pipefail

export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
export ENABLE_OFFLINE_FALLBACK=true

echo
echo "============================================================"
echo "  Potato PC Benchmark - One-Click Demo (Linux/macOS)"
echo "============================================================"
echo

# --- 1. Pick a Python runner: uv if available, else a local .venv -----------
if command -v uv >/dev/null 2>&1; then
    RUNNER="uv run python"
    echo "[1/5] Using uv."
elif [ -x ".venv/bin/python" ]; then
    RUNNER=".venv/bin/python"
    echo "[1/5] Using existing .venv."
else
    echo "[1/5] Creating .venv and installing dependencies..."
    python3 -m venv .venv
    .venv/bin/python -m pip install --quiet --upgrade pip
    .venv/bin/python -m pip install --quiet -r requirements.txt
    RUNNER=".venv/bin/python"
fi
echo

# --- 2. Run the automated test suite ----------------------------------------
echo "[2/5] Running the automated test suite..."
$RUNNER -m unittest discover -s tests -v
echo

# --- 3. Run the pipeline in safe preview mode -------------------------------
echo "[3/5] Running the pipeline in preview mode (no TikTok upload)..."
$RUNNER -m src.main --dry-run
echo

# --- 4. Rebuild the Mission Control dashboard -------------------------------
echo "[4/5] Rebuilding the Mission Control dashboard (docs/index.html)..."
$RUNNER -m src.dashboard || echo "[WARNING] Dashboard generation failed; continuing anyway..."
echo "  Dashboard: $(pwd)/docs/index.html"
echo

# --- 5. Report the newest rendered video ------------------------------------
NEWEST="$(ls -t output/*.mp4 2>/dev/null | head -n 1 || true)"
if [ -n "$NEWEST" ]; then
    echo "[5/5] Rendered video: $NEWEST"
else
    echo "[5/5] No rendered .mp4 found in output/."
fi
echo
echo "============================================================"
echo "  Done! The demo completed successfully."
echo "============================================================"
echo
