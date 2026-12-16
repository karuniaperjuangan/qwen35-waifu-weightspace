#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_PATH="$BASE_DIR/models/Qwen3.5-4B-Waifu-Abliterated-Q4_K_M.gguf"

echo "Starting llama-server (Metal GPU) on http://127.0.0.1:8081 ..."
/opt/homebrew/bin/llama-server \
  -m "$MODEL_PATH" \
  --alias Qwen3.5-4B-Waifu-Abliterated-Q4_K_M \
  --host 127.0.0.1 \
  --port 8081 \
  -ngl 99 \
  -c 8192 \
  --jinja \
  --reasoning-format deepseek \
  --temp 0.6 \
  --top-p 0.95 \
  --repeat-penalty 1.05 &
LLAMA_PID=$!

cleanup() {
  echo "Stopping llama-server (PID $LLAMA_PID)..."
  kill "$LLAMA_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

mkdir -p "$BASE_DIR/.openwebui-data"
echo "Starting Open WebUI on http://localhost:8080 (no Docker/Podman) ..."
DATA_DIR="$BASE_DIR/.openwebui-data" \
OPENAI_API_BASE_URL="http://127.0.0.1:8081/v1" \
OPENAI_API_KEY="sk-local" \
ENABLE_OPENAI_API="true" \
ENABLE_OLLAMA_API="false" \
WEBUI_AUTH="false" \
ENABLE_PERSISTENT_CONFIG="false" \
RAG_EMBEDDING_ENGINE="openai" \
BYPASS_EMBEDDING_AND_RETRIEVAL="true" \
DEFAULT_MODELS="Qwen3.5-4B-Waifu-Abliterated-Q4_K_M" \
ANONYMIZED_TELEMETRY="false" \
SCARF_NO_ANALYTICS="true" \
DO_NOT_TRACK="true" \
"$BASE_DIR/.openwebui-venv/bin/open-webui" serve --host 127.0.0.1 --port 8080
