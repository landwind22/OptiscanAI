#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

LOG_DIR="$ROOT_DIR/logs"
PID_DIR="$LOG_DIR/pids"
mkdir -p "$LOG_DIR" "$PID_DIR"

LLAMA_BIN="${LLAMA_SERVER_BIN:-$(command -v llama-server || echo "$HOME/.local/bin/llama-server")}"
BUN_BIN="${BUN_BIN:-$(command -v bun || echo "$HOME/.bun/bin/bun")}"
UVICORN_BIN="$ROOT_DIR/.venv/bin/uvicorn"

API_PORT="${API_PORT:-8088}"
FRONTEND_PORT="${FRONTEND_PORT:-3330}"
CHAT_PORT="${LOCAL_LLM_CHAT_PORT:-18081}"
EMBED_PORT="${LOCAL_LLM_EMBED_PORT:-18082}"
CHAT_MODEL_PATH="${LOCAL_LLM__MODEL_PATH:-}"
EMBED_MODEL_PATH="${LOCAL_LLM__EMBEDDING_MODEL_PATH:-}"
CHAT_ALIAS="${LOCAL_LLM__MODEL:-Qwen3-8B-Q4_K_M}"
EMBED_ALIAS="${LOCAL_LLM__EMBEDDING_MODEL:-bge-m3-q8_0}"

wait_for_http() {
  local name="$1"
  local url="$2"
  local timeout_s="${3:-90}"
  local elapsed=0
  while (( elapsed < timeout_s )); do
    if curl -fsS --max-time 2 "$url" >/dev/null 2>&1; then
      echo "[ok] $name ready at $url"
      return 0
    fi
    sleep 1
    elapsed=$((elapsed + 1))
  done
  echo "[error] $name did not become ready within ${timeout_s}s ($url)" >&2
  return 1
}

is_running() {
  local pid_file="$1"
  if [[ -f "$pid_file" ]]; then
    local pid
    pid="$(cat "$pid_file")"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
  fi
  return 1
}

if [[ "${LOCAL_LLM__ENABLED:-false}" == "true" && -x "$LLAMA_BIN" ]]; then
  if [[ -n "$CHAT_MODEL_PATH" && -f "$CHAT_MODEL_PATH" ]]; then
    if ! is_running "$PID_DIR/llama-chat.pid" && ! curl -fsS --max-time 2 "http://127.0.0.1:${CHAT_PORT}/health" >/dev/null 2>&1; then
      echo "[start] llama-server chat ($CHAT_ALIAS) on 127.0.0.1:${CHAT_PORT}"
      nohup "$LLAMA_BIN" \
        -m "$CHAT_MODEL_PATH" \
        --alias "$CHAT_ALIAS" \
        --host 127.0.0.1 \
        --port "$CHAT_PORT" \
        -c 4096 \
        -np 1 \
        -t 8 \
        --reasoning off \
        --flash-attn auto \
        >"$LOG_DIR/llama-chat.log" 2>&1 &
      echo $! >"$PID_DIR/llama-chat.pid"
    fi
    wait_for_http "llama-chat" "http://127.0.0.1:${CHAT_PORT}/health" 120
  else
    echo "[warn] Chat GGUF model not found at '$CHAT_MODEL_PATH' — skipping llama-chat" >&2
  fi

  if [[ -n "$EMBED_MODEL_PATH" && -f "$EMBED_MODEL_PATH" ]]; then
    if ! is_running "$PID_DIR/llama-embed.pid" && ! curl -fsS --max-time 2 "http://127.0.0.1:${EMBED_PORT}/health" >/dev/null 2>&1; then
      echo "[start] llama-server embeddings ($EMBED_ALIAS) on 127.0.0.1:${EMBED_PORT}"
      nohup "$LLAMA_BIN" \
        -m "$EMBED_MODEL_PATH" \
        --alias "$EMBED_ALIAS" \
        --embeddings \
        --pooling cls \
        --host 127.0.0.1 \
        --port "$EMBED_PORT" \
        -c 1024 \
        -np 2 \
        -t 4 \
        >"$LOG_DIR/llama-embed.log" 2>&1 &
      echo $! >"$PID_DIR/llama-embed.pid"
    fi
    wait_for_http "llama-embed" "http://127.0.0.1:${EMBED_PORT}/health" 60
  else
    echo "[warn] Embedding GGUF model not found at '$EMBED_MODEL_PATH' — skipping llama-embed" >&2
  fi
fi

if ! is_running "$PID_DIR/backend.pid" && ! curl -fsS --max-time 2 "http://127.0.0.1:${API_PORT}/health" >/dev/null 2>&1; then
  echo "[start] FastAPI backend on 0.0.0.0:${API_PORT}"
  PYTHONPATH="$ROOT_DIR" nohup "$UVICORN_BIN" backend.app.main:app \
    --host "${API_HOST:-0.0.0.0}" \
    --port "$API_PORT" \
    >"$LOG_DIR/backend.log" 2>&1 &
  echo $! >"$PID_DIR/backend.pid"
fi
wait_for_http "backend" "http://127.0.0.1:${API_PORT}/health/ready" 120

if ! is_running "$PID_DIR/frontend.pid" && ! curl -fsS --max-time 2 "http://127.0.0.1:${FRONTEND_PORT}/" >/dev/null 2>&1; then
  echo "[start] Next.js frontend on 127.0.0.1:${FRONTEND_PORT}"
  (
    cd "$ROOT_DIR/frontend"
    BACKEND_URL="http://127.0.0.1:${API_PORT}" PORT="$FRONTEND_PORT" \
      nohup "$BUN_BIN" run dev -- --port "$FRONTEND_PORT" --hostname 127.0.0.1 \
      >"$LOG_DIR/frontend.log" 2>&1 &
    echo $! >"$PID_DIR/frontend.pid"
  )
fi
wait_for_http "frontend" "http://127.0.0.1:${FRONTEND_PORT}/" 90

echo "[ready] OptiscanAI local stack is running:"
echo "  Frontend:        http://127.0.0.1:${FRONTEND_PORT}"
echo "  Backend API:     http://127.0.0.1:${API_PORT} (docs: /docs)"
echo "  Local GGUF LLM:  http://127.0.0.1:${CHAT_PORT}/v1 ($CHAT_ALIAS)"
echo "  Local Embeddings: http://127.0.0.1:${EMBED_PORT}/v1 ($EMBED_ALIAS)"
