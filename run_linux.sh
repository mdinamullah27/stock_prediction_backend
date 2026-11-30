#!/usr/bin/env bash
# Run the FastAPI backend (Linux/macOS).
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d venv ]; then
  echo "ERROR: venv not found. Run ./setup_linux.sh first." >&2
  exit 1
fi
# shellcheck disable=SC1091
source venv/bin/activate

# HOST / PORT / LOG_LEVEL come from the environment if set, otherwise from .env.
# All other settings (weights, GROQ_API_KEY, ...) are read from .env by the app
# itself, so values exported here are never overridden by the file.
if [ -f .env ]; then
  _env_get() { sed -n "s/^$1=//p" .env | tail -1 | tr -d '\r'; }
  HOST="${HOST:-$(_env_get HOST)}"
  PORT="${PORT:-$(_env_get PORT)}"
  LOG_LEVEL="${LOG_LEVEL:-$(_env_get LOG_LEVEL)}"
fi
export HOST="${HOST:-0.0.0.0}"
export PORT="${PORT:-8000}"
export LOG_LEVEL="${LOG_LEVEL:-info}"

echo "==> Starting backend on http://${HOST}:${PORT} (docs at /docs)"
exec uvicorn app.main:app --host "$HOST" --port "$PORT" --log-level "$LOG_LEVEL"
