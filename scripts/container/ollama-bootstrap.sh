#!/bin/sh
set -eu

MODE="${1:-serve}"

OLLAMA_CHAT_MODEL="${OLLAMA_CHAT_MODEL:-optiscan-chat}"
OLLAMA_CHAT_GGUF_URL="${OLLAMA_CHAT_GGUF_URL:-https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf}"
OLLAMA_CHAT_GGUF_SHA256="${OLLAMA_CHAT_GGUF_SHA256:-b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897}"
OLLAMA_CHAT_HF_REF="${OLLAMA_CHAT_HF_REF:-hf.co/unsloth/Qwen3-1.7B-GGUF:Q4_K_M}"
OLLAMA_CHAT_GGUF_FILE="${OLLAMA_CHAT_GGUF_FILE:-Qwen3-1.7B-Q4_K_M.gguf}"

OLLAMA_EMBED_MODEL="${OLLAMA_EMBED_MODEL:-optiscan-embed}"
OLLAMA_EMBED_GGUF_URL="${OLLAMA_EMBED_GGUF_URL:-https://huggingface.co/ggml-org/bge-m3-Q8_0-GGUF/resolve/main/bge-m3-q8_0.gguf}"
OLLAMA_EMBED_GGUF_SHA256="${OLLAMA_EMBED_GGUF_SHA256:-aa473d51f451a22f0fcf39ba3330c14bed38a385712b1113440f69df4047a173}"
OLLAMA_EMBED_HF_REF="${OLLAMA_EMBED_HF_REF:-hf.co/ggml-org/bge-m3-Q8_0-GGUF:Q8_0}"
OLLAMA_EMBED_GGUF_FILE="${OLLAMA_EMBED_GGUF_FILE:-bge-m3-q8_0.gguf}"

OLLAMA_MODELFILE_DIR="${OLLAMA_MODELFILE_DIR:-/opt/ollama}"
OLLAMA_GGUF_DIR="${OLLAMA_GGUF_DIR:-/opt/ollama/gguf}"
OLLAMA_MODELS="${OLLAMA_MODELS:-/opt/ollama/models}"
OLLAMA_CLEANUP_GGUF="${OLLAMA_CLEANUP_GGUF:-false}"
OLLAMA_BIND_HOST="${OLLAMA_HOST:-127.0.0.1:11434}"
OLLAMA_START_TEMP_SERVER="${OLLAMA_START_TEMP_SERVER:-true}"

log() {
    printf '[ollama-bootstrap] %s\n' "$*" >&2
}

normalize_host() {
    case "$1" in
        http://*|https://*)
            printf '%s\n' "$1"
            ;;
        0.0.0.0:*)
            printf 'http://127.0.0.1:%s\n' "${1#0.0.0.0:}"
            ;;
        *)
            printf 'http://%s\n' "$1"
            ;;
    esac
}

OLLAMA_API_HOST="$(normalize_host "$OLLAMA_BIND_HOST")"
export OLLAMA_MODELS
export OLLAMA_HOST="$OLLAMA_API_HOST"

TEMP_PID=""
LOCK_DIR=""

cleanup() {
    if [ -n "$TEMP_PID" ]; then
        pid="$TEMP_PID"
        TEMP_PID=""
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    fi
    if [ -n "$LOCK_DIR" ]; then
        rm -rf "$LOCK_DIR" 2>/dev/null || true
        LOCK_DIR=""
    fi
}

wait_for_ollama() {
    i=0
    max_wait="${1:-30}"
    while [ "$i" -lt "$max_wait" ]; do
        if [ -n "$TEMP_PID" ] && ! kill -0 "$TEMP_PID" 2>/dev/null; then
            return 1
        fi
        if ollama list >/dev/null 2>&1; then
            return 0
        fi
        i=$((i + 1))
        sleep 1
    done
    return 1
}

model_exists() {
    ollama list 2>/dev/null | awk -v n="$1" 'NR>1 && ($1 == n || $1 == n ":latest") { found=1 } END { exit !found }'
}

verify_sha256() {
    expected="$1"
    target="$2"
    printf '%s  %s\n' "$expected" "$target" | sha256sum -c - >/dev/null 2>&1
}

create_from_modelfile() {
    name="$1"
    modelfile="$2"
    from_ref="$3"
    tmp_mf="$(mktemp)"
    awk -v ref="$from_ref" '/^FROM / { print "FROM " ref; next } { print }' "$modelfile" > "$tmp_mf"
    if ! ollama create "$name" -f "$tmp_mf"; then
        rm -f "$tmp_mf"
        return 1
    fi
    rm -f "$tmp_mf"
}

ensure_model() {
    name="$1"
    modelfile="$2"
    gguf_path="$3"
    gguf_url="$4"
    gguf_sha256="$5"
    hf_ref="$6"

    if model_exists "$name"; then
        log "Model ${name} already registered"
        return 0
    fi

    if [ -f "$gguf_path" ]; then
        if verify_sha256 "$gguf_sha256" "$gguf_path"; then
            log "Creating ${name} from verified local GGUF ${gguf_path}"
            create_from_modelfile "$name" "$modelfile" "$gguf_path"
            if [ "$OLLAMA_CLEANUP_GGUF" = "true" ]; then
                rm -f "$gguf_path"
            fi
            return 0
        fi
        log "SHA-256 mismatch on existing ${gguf_path} — removing and re-downloading"
        rm -f "$gguf_path"
    fi

    if command -v curl >/dev/null 2>&1; then
        mkdir -p "$(dirname "$gguf_path")"
        tmp_gguf="$(mktemp "${gguf_path}.XXXXXX")"
        log "Downloading ${name} GGUF from ${gguf_url}"
        if ! curl -fsSL --retry 3 -o "$tmp_gguf" "$gguf_url"; then
            rm -f "$tmp_gguf"
            exit 1
        fi
        log "Verifying SHA-256 for ${name}"
        if ! verify_sha256 "$gguf_sha256" "$tmp_gguf"; then
            rm -f "$tmp_gguf"
            log "SHA-256 verification failed for ${name}"
            exit 1
        fi
        mv "$tmp_gguf" "$gguf_path"
        log "Creating ${name} from ${modelfile}"
        create_from_modelfile "$name" "$modelfile" "$gguf_path"
        if [ "$OLLAMA_CLEANUP_GGUF" = "true" ]; then
            rm -f "$gguf_path"
        fi
        return 0
    fi

    log "WARNING: curl unavailable — pulling unpinned ${hf_ref} via Ollama"
    ollama pull "$hf_ref"
    create_from_modelfile "$name" "$modelfile" "$hf_ref"
}

run_embed() {
    mkdir -p "$OLLAMA_MODELS"
    candidate_lock="${OLLAMA_MODELS}/.bootstrap.lock"
    if ! mkdir "$candidate_lock" 2>/dev/null; then
        log "Another ollama-bootstrap embed process holds ${candidate_lock} — skipping"
        return 0
    fi
    LOCK_DIR="$candidate_lock"
    trap cleanup EXIT INT TERM

    if ! ollama list >/dev/null 2>&1; then
        if [ "$OLLAMA_START_TEMP_SERVER" = "true" ]; then
            log "Starting temporary Ollama server on ${OLLAMA_BIND_HOST}"
            OLLAMA_HOST="$OLLAMA_BIND_HOST" ollama serve >/tmp/ollama-bootstrap.log 2>&1 &
            TEMP_PID="$!"
            if ! wait_for_ollama 30; then
                log "Temporary Ollama server failed to start"
                cat /tmp/ollama-bootstrap.log >&2 || true
                exit 1
            fi
        else
            log "Waiting for Ollama server at ${OLLAMA_HOST}"
            if ! wait_for_ollama 60; then
                log "Ollama server unreachable at ${OLLAMA_HOST}"
                exit 1
            fi
        fi
    fi

    ensure_model \
        "$OLLAMA_CHAT_MODEL" \
        "${OLLAMA_MODELFILE_DIR}/Modelfile.chat" \
        "${OLLAMA_GGUF_DIR}/${OLLAMA_CHAT_GGUF_FILE}" \
        "$OLLAMA_CHAT_GGUF_URL" \
        "$OLLAMA_CHAT_GGUF_SHA256" \
        "$OLLAMA_CHAT_HF_REF"

    ensure_model \
        "$OLLAMA_EMBED_MODEL" \
        "${OLLAMA_MODELFILE_DIR}/Modelfile.embed" \
        "${OLLAMA_GGUF_DIR}/${OLLAMA_EMBED_GGUF_FILE}" \
        "$OLLAMA_EMBED_GGUF_URL" \
        "$OLLAMA_EMBED_GGUF_SHA256" \
        "$OLLAMA_EMBED_HF_REF"

    log "Embedded models verified:"
    ollama list >&2
}

manifest_present() {
    raw="$1"
    case "$raw" in
        *:*)
            repo="${raw%:*}"
            tag="${raw##*:}"
            ;;
        *)
            repo="$raw"
            tag="latest"
            ;;
    esac
    case "$repo" in
        */*)
            path="${repo}"
            ;;
        *)
            path="library/${repo}"
            ;;
    esac
    [ -f "${OLLAMA_MODELS}/manifests/registry.ollama.ai/${path}/${tag}" ]
}

case "$MODE" in
    embed)
        run_embed
        ;;
    serve)
        mkdir -p "$OLLAMA_MODELS"
        if ! manifest_present "$OLLAMA_CHAT_MODEL" || ! manifest_present "$OLLAMA_EMBED_MODEL"; then
            log "One or more model manifests missing — scheduling background embed"
            (
                OLLAMA_START_TEMP_SERVER=false
                OLLAMA_CLEANUP_GGUF=true
                export OLLAMA_START_TEMP_SERVER OLLAMA_CLEANUP_GGUF
                if wait_for_ollama 60; then
                    "$0" embed
                else
                    log "Background embed skipped: Ollama did not become ready"
                fi
            ) &
        fi
        log "Exec ollama serve on ${OLLAMA_BIND_HOST} (models=${OLLAMA_MODELS})"
        exec env OLLAMA_HOST="$OLLAMA_BIND_HOST" /usr/bin/ollama serve
        ;;
    *)
        log "Usage: $0 [serve|embed]"
        exit 2
        ;;
esac
