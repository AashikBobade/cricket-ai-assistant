#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -d .venv ]]; then echo "Missing .venv. Follow README setup first."; exit 1; fi
source .venv/bin/activate
if ! curl -fsS http://127.0.0.1:11434/api/tags >/dev/null; then
  echo "Ollama is not running. Open the Ollama app or run: ollama serve"; exit 1
fi
if ! curl -fsS http://127.0.0.1:6333 >/dev/null; then
  echo "Starting Qdrant…"; docker compose up -d
fi
echo "Start API and UI in separate terminals:"
echo "  source .venv/bin/activate && uvicorn backend.main:app --reload"
echo "  source .venv/bin/activate && streamlit run frontend/app.py"
