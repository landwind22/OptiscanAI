# Environment Variables

Centralized reference for every environment variable. The authoritative sources
are [`.env.example`](../.env.example) (copy it to `.env`) and the
pydantic-settings classes in `backend/app/core/config.py`.

## How configuration is loaded

- The backend reads `.env` (local) and process environment via **pydantic-settings**.
- **Nested settings** use a double-underscore delimiter: `SECTION__FIELD`.
  Example: `DATABASE__URL`, `FUNDUS_GATE__ENABLED`, `STRIPE__API_KEY`.
- Precedence: process env > `.env` file > defaults in `config.py`.
- Most feature blocks are **opt-in** (`*__ENABLED=false` by default). Enabling a
  block is what activates the corresponding Phase (see `docs/17`, `docs/18`).
- **Never commit `.env`** or real secret values. Send provider keys in request
  headers, never URL query strings. See [`SECURITY.md`](../SECURITY.md).

## Core

| Variable | Default | Notes |
| --- | --- | --- |
| `MODEL_PATH` | `models/model_vignn_rank1.pth` | Active checkpoint |
| `MODEL_NAME` | `vignn` | Architecture key |
| `TRIAGE_MODEL_ENABLED` | `true` | Use the local learned triage head instead of calling an LLM. `false` restores the LLM → rules path |
| `TRIAGE_MODEL_PATH` | `models/triage/triage_model.json` | 3 KB JSON weights for the triage head. Missing/unreadable ⇒ falls back to rules (never fails a scan) |
| `NARRATOR_ENABLED` | **`false`** | Local narrative generation. Off by default: the narrator has not been clinically reviewed and was scored on 24 held-out cases. `false` ⇒ grounded template |
| `NARRATOR_MODEL_PATH` | `models/narrator` | Checkpoint dir **or** a Hub repo id (`Mpairwe49/retinalai-narrator-135m`). Missing/unreadable ⇒ template |
| `NARRATOR_PRECISION` | `bf16` | `bf16` (213 MB, recommended) \| `int8` (107 MB, ~8× slower) \| `nf4` (54 MB, **drops findings in 42% of cases** — not recommended) |
| `NARRATOR_DEVICE` | `cpu` | `cpu` or `cuda:N` |

> The narrator's output always has the AI-disclosure sentence appended by
> `src/narrator/service.py` — the teacher traces contain none, so it is enforced
> in code rather than trusted to the model.
| `NUM_CLASSES` | `45` | Multi-label output size |
| `API_HOST` / `API_PORT` | `0.0.0.0` / `8080` | Uvicorn bind |
| `DEBUG` | `false` | |
| `CUDA_VISIBLE_DEVICES` | `0` | `-1` for CPU-only |
| `DEVICE` | `auto` | `auto` \| `cpu` \| `cuda` |
| `CORS_ORIGINS` | (unset) | JSON list of allowed origins |
| `LOG_LEVEL` / `LOG_FORMAT` | `INFO` / `json` | `json` \| `text` |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per-IP token bucket |
| `SLA_MAX_LATENCY_P99_MS` | (auto: `500` CPU / `100` GPU) | Optional override for `/health/model` p99 latency SLA target |
| `PREDICTION_LOG_DIR` | `logs/predictions` | |
| `MAX_UPLOAD_SIZE` | `10485760` | Bytes (10 MB) |

## Authentication

| Variable | Default | Notes |
| --- | --- | --- |
| `AUTH_ENABLED` | `false` | **Set `true` in production** |
| `JWT_SECRET` | _(placeholder)_ | **Required** in prod (validator enforces). Generate: `openssl rand -hex 32` |
| `JWT_ALGORITHM` | `HS256` | |
| `JWT_ACCESS_TTL_SECONDS` | `900` | Access token TTL |
| `JWT_REFRESH_TTL_SECONDS` | `2592000` | Refresh token TTL (30 d) |

## Agentic AI (Local GGUF fallback chain: `local_gguf` → `deterministic_rules`)

No external cloud LLM or voice API keys are used. The runtime connects only to
local OpenAI-compatible `llama-server` or Ollama endpoints (unauthenticated
loopback / cluster-internal services) and falls back deterministically when
disabled or unreachable.

| Variable | Default | Notes |
| --- | --- | --- |
| `LOCAL_LLM__ENABLED` | `false` | Enable local quantized GGUF chat and embedding servers |
| `LOCAL_LLM__BASE_URL` | `http://127.0.0.1:18081/v1` | Local `llama-server` or Ollama chat completion base URL |
| `LOCAL_LLM__MODEL` | `Qwen3-8B-Q4_K_M` | Local chat model alias (`optiscan-chat` on Ollama / HF Spaces) |
| `LOCAL_LLM__MODEL_PATH` | `""` | Optional local GGUF chat model path metadata |
| `LOCAL_LLM__EMBEDDING_URL` | `http://127.0.0.1:18082/v1` | Local `llama-server` or Ollama embedding base URL |
| `LOCAL_LLM__EMBEDDING_MODEL` | `bge-m3-q8_0` | Local embedding model alias (`optiscan-embed` on Ollama / HF Spaces) |
| `LOCAL_LLM__EMBEDDING_MODEL_PATH` | `""` | Optional local GGUF embedding model path metadata |
| `LOCAL_LLM__TEMPERATURE` | `0.2` | Sampling temperature for local generation |
| `LOCAL_LLM__MAX_CONCURRENT` | `1` | Max concurrent local generation calls |
| `LOCAL_LLM__DISABLE_THINKING` | `true` | Send `chat_template_kwargs: {"enable_thinking": false}` and `reasoning_effort: "none"` for deterministic clinical output |
| `LOCAL_LLM__TIMEOUT_SECONDS` | `60.0` | HTTP timeout for local generation calls |
| `LOCAL_LLM__CACHE_TTL_SECONDS` | `300` | In-memory TTL cache for identical prompts |
| `LOCAL_LLM__CACHE_MAX_ENTRIES` | `64` | Max cached local LLM responses |
| `AGENT_MONITOR_INTERVAL`, `AGENT_GOVERNANCE_INTERVAL` | `60` / `300` | Scheduling (seconds) |

## Fundus Gate v2 (`FUNDUS_GATE__*`)

`ENABLED`, `VERSION` (`v1`\|`v2`), `LEARNED_WEIGHT` (0.4), `MIN_CONFIDENCE`
(0.70), `MODEL_PATH` (`weights/fundus_gate.pth`), `VISUAL_EVIDENCE`.

## Phase 1 — Observability & MLOps

| Block | Key vars |
| --- | --- |
| `TELEMETRY__*` | `ENABLED`, `OTLP_ENDPOINT`, `SERVICE_NAME`, `SAMPLE_RATE` |
| `MLFLOW__*` | `ENABLED`, `TRACKING_URI`, `MODEL_NAME`, `EXPERIMENT_NAME` |
| `ACTIVE_LEARNING_LOOP__*` | `ENABLED`, `RETRAIN_THRESHOLD`, `QUEUE_DIR` |
| `DRIFT__*` | `ENABLED`, `CHECK_INTERVAL`, `NANNYML_ENABLED`, `EVIDENTLY_ENABLED`, `ALERT_WEBHOOK_URL` |

## Phase 2/3/4 — Scale, Edge, Governance, Future

`RAY__*`, `KAFKA__*`, `MTLS__ENABLED`, `EDGE__{ONNX,COREML,QUANTIZED}_ENABLED`,
`FAIRNESS__ENABLED`, `RESILIENCE__ENABLED`, `MULTIMODAL__ENABLED`,
`FEDERATED__ENABLED`. All boolean opt-in; see `.env.example` for endpoints.

## Phase 5 — Offline / Mobile / Voice

| Block | Key vars |
| --- | --- |
| `OFFLINE_RAG__*` | `ENABLED`, `INDEX_DIR`, `SOURCE_DIR`, `BUNDLES_DIR`, `EMBEDDER_PATH`, `TOP_K`, `SIMILARITY_THRESHOLD`, `SYNC_INTERVAL_S`, `COMPRESSION`, `TARGET_BUNDLE_SIZE_MB` |
| `QUANTIZATION__*` | `ENABLED`, `ACTIVE_FORMAT` (`gguf_q4_k_m`\|`awq_4bit`\|`onnx_int8`), `TORCH_COMPILE_*`, `VLLM_ENABLED`, `MAX_FAITHFULNESS_DROP`, `MAX_P95_LATENCY_MS`, … |
| `VOICE_FIRST__*` | `ENABLED`, `DEFAULT_LANGUAGE` (`en-ug`), `ASR_BACKEND` (`whisper_cpp` \| `faster_whisper` \| `auto`), `ASR_MODEL` (`ggml-base-q5_1`), `ASR_MODEL_PATH` (`models/voice/ggml-base-q5_1.bin` locally; `/opt/voice-models/ggml-base-q5_1.bin` in Docker images), `TTS_ENGINE` (`piper` \| `gguf_tts` \| `auto`), `TTS_MODEL_PATH` (`models/voice/en_US-lessac-medium.onnx` locally; `/opt/voice-models/en_US-lessac-medium.onnx` in Docker images), `TTS_GGUF_URL` (optional local OpenAI-compatible speech endpoint), `VAD_SENSITIVITY`, `BARGE_IN_ENABLED`, `SPEECH_RATE`, `MAX_RECORDING_SECONDS` (`30.0`). All three Dockerfiles install `".[voice]"` (`pywhispercpp`, `piper-tts`), `cmake`, and `espeak-ng`, and verify SHA-256 digests under `/opt/voice-models/` |
| `MOBILE_BUNDLE__*` | `ENABLED`, `MAX_BUNDLE_SIZE_MB`, `TARGET_MODEL`, `INCLUDE_VOICE_MODELS`, `MIN_ANDROID_SDK`, `MIN_RAM_MB` |

## Phase 6 — Subscription billing (SaaS layer)

See [`docs/23-billing-platform.md`](23-billing-platform.md). Activated by flipping
the blocks below on.

| Block | Key vars |
| --- | --- |
| `DATABASE__*` | `ENABLED`, `URL` (`postgresql+asyncpg://…`), `POOL_SIZE`, `MAX_OVERFLOW`, `ECHO` |
| Postgres (sidecar) | `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`, `POSTGRES_HOST`, `POSTGRES_PORT`, `EMBEDDED_POSTGRES__ENABLED` |
| `BILLING__*` | `ENABLED`, `FREE_SCAN_LIMIT_MONTHLY`, `FREE_PERIOD_DAYS`, `QUOTA_CACHE_TTL_S`, `ANNUAL_DISCOUNT_PCT` |
| `EMAIL__*` | `ENABLED`, `PROVIDER` (`console`\|`smtp`\|`resend`\|`sendgrid`), `FROM_*`, provider keys/SMTP |
| `STRIPE__*` | `ENABLED`, `API_KEY`, `PUBLISHABLE_KEY`, `WEBHOOK_SECRET`, success/cancel/portal URLs, price IDs |
| `MOBILE_MONEY__*` | MTN + Airtel keys/secrets, `MTN_ENVIRONMENT`, `UGX_PER_USD` |
| `FLUTTERWAVE__*` | `ENABLED`, `SECRET_KEY`, `PUBLIC_KEY`, `SECRET_HASH` |
| `PUBLIC_APP_URL` | Origin for email links + Stripe redirects |

> For managed Postgres (Crane Cloud / RDS / Neon), point `DATABASE__URL` at it,
> set `EMBEDDED_POSTGRES__ENABLED=false`, **percent-encode** reserved characters
> in the password, and mirror `POSTGRES_HOST/PORT/USER` so the container can
> `pg_isready` + run migrations. See [`docs/26-database-migrations.md`](26-database-migrations.md).

## Frontend (Next.js)

Frontend variables are prefixed `NEXT_PUBLIC_` and **baked into the browser
bundle at build time** (never put secrets here). Defined in `frontend/.env.local`
(dev) and `frontend/.env.production`.

| Variable | Example | Notes |
| --- | --- | --- |
| `NEXT_PUBLIC_API_URL` | `http://localhost:8080` (dev) / `https://www.optiscan.makstartup.com` (prod) | Backend base URL. Left empty in the Docker build — nginx proxies `/api`. |
| `NEXT_PUBLIC_WS_URL` | _(unset)_ | Optional WebSocket base URL override for `/v1/voice/stream` (falls back to `NEXT_PUBLIC_API_URL`, then same-origin `window.location.host`). |

## CI / deploy secrets (GitHub Actions)

Not app config, but required by the workflows (set as repo/org secrets):
`DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`, `HF_TOKEN` (`hf auth login` / `hf upload`
authenticate solely via `HF_TOKEN`; `HF_USERNAME` may be kept for git-based
tools), `DATABASE_URL`,
`CRANE_CLOUD_EMAIL`/`_PASSWORD`/`_CPU_APP_ID`/`_GPU_APP_ID`/`_CPU_URL`. See
[`docs/25-ci-cd-pipeline.md`](25-ci-cd-pipeline.md).

## Embedded Ollama CPU runtime (HF Spaces & Podman)

| Variable | Default (`Dockerfile.hf` / `podman-compose.yml`) | Notes |
| --- | --- | --- |
| `OLLAMA_HOST` | `127.0.0.1:11434` (`0.0.0.0:11434` sidecar) | Bind address for Ollama server. |
| `OLLAMA_MODELS` | `/opt/ollama/models` (`/root/.ollama/models` sidecar) | Model blob/manifest store (`ollama` sidecar mounts `ollama-models:/root/.ollama:Z`). |
| `OLLAMA_FLASH_ATTENTION` | `1` | Enables optimized Flash Attention path. |
| `OLLAMA_KV_CACHE_TYPE` | `q8_0` | Halves KV-cache RAM footprint with near-zero quality drop. |
| `OLLAMA_NUM_PARALLEL` | `1` | Avoids memory-bandwidth thrashing on CPU-only hosts. |
| `OLLAMA_MAX_LOADED_MODELS` | `2` | Keeps `optiscan-chat` and `optiscan-embed` warm simultaneously. |
| `OLLAMA_KEEP_ALIVE` | `10m` | Keeps models resident between clinical requests. |
| `OMP_NUM_THREADS` | `2` (`4` sidecar) | Matches physical CPU cores to prevent thread oversubscription. |
