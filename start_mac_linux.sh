#!/usr/bin/env bash
# FlatHunt one-click start for macOS and Linux.
# macOS: right-click this file > Open With > Terminal, or run: bash start_mac_linux.sh
set -euo pipefail
cd "$(dirname "$0")"

PY="$(command -v python3 || command -v python || true)"
if [ -z "$PY" ]; then
  echo "Python is not installed. Download it from https://www.python.org/downloads/ and run this again."
  exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "Setting up FlatHunt for the first time. This takes 2-3 minutes..."
  "$PY" -m venv .venv
fi

if ! .venv/bin/python -c "import fastapi, uvicorn, openai, httpx" >/dev/null 2>&1; then
  echo "Installing the parts FlatHunt needs..."
  .venv/bin/python -m pip install --disable-pip-version-check -q -r requirements.txt
fi

exec .venv/bin/python scripts/launch.py
