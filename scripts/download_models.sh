#!/usr/bin/env bash
set -euo pipefail

# Pull the default 4B model and embedding model. Change MODEL to experiment.
MODEL="${OLLAMA_MODEL:-qwen3.5:4b}"
EMBEDDING="${EMBEDDING_MODEL:-nomic-embed-text:v1.5}"

echo "Pulling chat model: ${MODEL}"
ollama pull "${MODEL}"
echo "Pulling embedding model: ${EMBEDDING}"
ollama pull "${EMBEDDING}"
echo "Installed models:"
ollama list
