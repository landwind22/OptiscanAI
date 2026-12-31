#!/usr/bin/env bash
set -euo pipefail

HF_SPACE="${HF_SPACE:-landwind22/optiscanai}"
HF_REPO_URL="https://huggingface.co/spaces/${HF_SPACE}"
EXPECTED_MODEL_SHA256="9b925c8173124605fb92acca2d8c762ea72e242bfda46b2f69bdfd592076af26"
EXPECTED_GATE_SHA256="b3642843993da60258b0960a0ee5b9e3479361f43d827cc9bc602a49852d5399"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
WORK_DIR="$(mktemp -d)"

trap 'rm -rf "$WORK_DIR"' EXIT

HF_BIN="${HF_BIN:-}"
if [ -z "$HF_BIN" ]; then
    if [ -x "${PROJECT_DIR}/.venv/bin/hf" ]; then
        HF_BIN="${PROJECT_DIR}/.venv/bin/hf"
    elif command -v hf >/dev/null 2>&1; then
        HF_BIN="$(command -v hf)"
    else
        echo "ERROR: hf CLI not found — install with: pip install 'huggingface_hub>=2.0'" >&2
        exit 1
    fi
fi

echo "=== OptiscanAI → Hugging Face Spaces Deployment ==="
echo "Space: ${HF_SPACE}"
echo "URL:   ${HF_REPO_URL}"

STAGE_DIR="${WORK_DIR}/hf_space"
WEIGHTS_DIR="${WORK_DIR}/hf_space_weights"
mkdir -p "$STAGE_DIR"

echo "[1/4] Syncing project files into staging directory..."
rsync -a \
    --exclude='/.git' \
    --exclude='/README.md' \
    --exclude='/Dockerfile' \
    --exclude='node_modules' \
    --exclude='.next' \
    --exclude='__pycache__' \
    --exclude='/.venv' \
    --exclude='/outputs' \
    --exclude='/data' \
    --exclude='/wandb' \
    --exclude='/mlruns' \
    --exclude='.env' \
    --exclude='.env.*' \
    --exclude='**/.env*' \
    --exclude='/uploads' \
    --exclude='*.pem' \
    --exclude='*.key' \
    --exclude='.claude' \
    --exclude='.codex' \
    --exclude='.pytest_cache' \
    --exclude='.ruff_cache' \
    --exclude='.mypy_cache' \
    --exclude='*.egg-info' \
    --exclude='/models/voice' \
    --exclude='*.onnx' \
    --exclude='/docs' \
    --exclude='/logs' \
    --exclude='/tests' \
    --exclude='/hf_space' \
    --exclude='/hf_space_weights' \
    --exclude='/pretrained_weights' \
    "${PROJECT_DIR}/" "${STAGE_DIR}/"

echo "[2/4] Writing Space metadata, Dockerfile, and verifying model weights..."
cat > "${STAGE_DIR}/README.md" << 'EOF'
---
title: OptiscanAI Clinical Screening
emoji: 👁️
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
startup_duration_timeout: 30m
pinned: false
license: apache-2.0
short_description: "AI retinal screening: 45 diseases, clinical reasoning"
---

# OptiscanAI: AI-Powered Retinal Disease Screening

Multi-label classification of 45 retinal diseases from fundus images using Graph Neural Networks with Clinical Knowledge Graph reasoning, embedded Ollama CPU GGUF inference (`Qwen3-1.7B-Q4_K_M` + `bge-m3-q8_0`), and local `whisper.cpp` + Piper voice support.

**Endpoints:**
- Web UI: `/`
- Health: `/health` and `/health/ready`
- System & LLM Info: `/api/v1/system/info`
- API Docs: `/docs`
EOF

cp "${PROJECT_DIR}/deploy/Dockerfile.hf" "${STAGE_DIR}/Dockerfile"

verify_or_fetch() {
    local rel="$1"
    local expected_sha="$2"
    local local_fallback="${3:-}"
    local target="${STAGE_DIR}/${rel}"
    local sz
    sz="$(wc -c < "$target" | tr -d ' ')"
    if [ "$sz" -lt 10000 ]; then
        if [ -n "$local_fallback" ] && [ -f "$local_fallback" ]; then
            cp "$local_fallback" "$target"
        else
            "$HF_BIN" download "$HF_SPACE" "$rel" --repo-type space --local-dir "$WEIGHTS_DIR"
            cp "${WEIGHTS_DIR}/${rel}" "$target"
        fi
    fi
    printf '%s  %s\n' "$expected_sha" "$target" | sha256sum -c -
}

verify_or_fetch "models/model_vignn_rank1.pth" "$EXPECTED_MODEL_SHA256" "${PROJECT_DIR}/outputs/models/model_vignn_rank1.pth"
verify_or_fetch "weights/fundus_gate.pth" "$EXPECTED_GATE_SHA256"

echo "[3/4] Uploading staged bundle to ${HF_SPACE}..."
COMMIT_MSG="Deploy OptiscanAI ($(cd "$PROJECT_DIR" && git rev-parse --short HEAD 2>/dev/null || echo manual))"
"$HF_BIN" upload "$HF_SPACE" "$STAGE_DIR" . \
    --repo-type space \
    --delete "*" \
    --commit-message "$COMMIT_MSG"

echo "[4/4] Waiting for Space to reach RUNNING and verifying live endpoints..."
if ! "$HF_BIN" spaces wait "$HF_SPACE" --timeout 30m; then
    "$HF_BIN" spaces logs "$HF_SPACE" --build --tail 80 || true
    "$HF_BIN" spaces logs "$HF_SPACE" --tail 80 || true
    exit 1
fi

HOST="$(printf '%s' "$HF_SPACE" | tr '/_' '--' | tr '[:upper:]' '[:lower:]')"
SPACE_URL="https://${HOST}.hf.space"
python3 - "$SPACE_URL" <<'PY'
import json, sys, time, urllib.request

url = sys.argv[1]
for path, pred in [
    ("/health", lambda d: bool(d.get("model_loaded"))),
    ("/health/ready", lambda d: d.get("status") == "ready" and bool(d.get("database_ready"))),
    (
        "/api/v1/system/info",
        lambda d: (
            bool(d.get("local_llm", {}).get("reachable"))
            and bool(d.get("local_llm", {}).get("embedding_reachable"))
            and bool(d.get("offline_rag", {}).get("loaded"))
        ),
    ),
]:
    for attempt in range(1, 11):
        try:
            with urllib.request.urlopen(f"{url}{path}", timeout=30) as r:
                data = json.loads(r.read().decode())
                if r.status == 200 and pred(data):
                    print(f"OK {path} -> {r.status}")
                    break
        except Exception as exc:
            print(f"Retry {path} ({attempt}/10): {type(exc).__name__}")
        time.sleep(15)
    else:
        print(f"FAILED {url}{path}", file=sys.stderr)
        sys.exit(1)
PY
echo "Space live: ${SPACE_URL}"
