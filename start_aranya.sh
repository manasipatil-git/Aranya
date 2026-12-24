#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

VENV_PY=".venv/bin/python"
if [ ! -x "$VENV_PY" ]; then
  echo "ARANYA could not find .venv/bin/python"
  echo "First-time setup:"
  echo "  python3 -m venv .venv"
  echo "  .venv/bin/python -m pip install -r requirements.txt"
  exit 1
fi

if [ ! -f "frontend/dist/index.html" ]; then
  echo "Building frontend..."
  (cd frontend && npm ci && npm run build)
fi

"$VENV_PY" scripts/setup_models.py || true
echo "Starting ARANYA at http://127.0.0.1:8000/"
exec "$VENV_PY" scripts/run_evidence_lab.py --port "${1:-8000}"
