#!/usr/bin/env bash
# Backend setup for Linux/macOS: creates ./venv and installs requirements.txt.
set -euo pipefail
cd "$(dirname "$0")"

PY_BIN="${PYTHON:-}"
if [ -z "$PY_BIN" ]; then
  for cand in python3.12 python3.11 python3.10 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      PY_BIN="$cand"
      break
    fi
  done
fi
if [ -z "$PY_BIN" ]; then
  echo "ERROR: Python 3.10+ not found. Install Python or set PYTHON=/path/to/python3." >&2
  exit 1
fi

echo "==> Using $($PY_BIN --version 2>&1) ($PY_BIN)"
"$PY_BIN" -m venv venv
# shellcheck disable=SC1091
source venv/bin/activate
python -m pip install --upgrade pip
pip install --upgrade -r requirements.txt

if [ ! -f .env ]; then
  cp .env.example .env
  echo "==> Created .env from .env.example"
fi

mkdir -p weights
echo "==> Backend setup complete. Next: ./run_linux.sh"
