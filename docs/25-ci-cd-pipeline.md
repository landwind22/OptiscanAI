# CI/CD Pipeline

All automation lives in [`.github/workflows/`](../.github/workflows/). Seven
workflows cover linting/testing, image build & deploy, security, HF Spaces,
keepalive, and the SaaS smoke + quantization gates.

| Workflow | Triggers | What it does |
| --- | --- | --- |
| `ml-pipeline.yml` | push/PR to `main`/`dev`, manual | **Lint** (ruff + `black --check`, pinned `black==26.12.0`), **frontend** (`bun install --frozen-lockfile`, lint, build), then **test** (`pytest`, LFS-smudged for model load). The primary quality gate. |
| `docker-publish.yml` | push to `main`/`dev` (on `deploy/Dockerfile.cpu`, `src/`, `backend/`, `frontend/`, `configs/`, `models/`, …), tags `v*`, manual | Test → build & push CPU image (`deploy/Dockerfile.cpu`, tags `cpu`, `latest`, `cpu-<sha-short>`) to Docker Hub → deploy to Crane Cloud. GPU image (`deploy/Dockerfile`, tags `gpu`, `gpu-<sha-short>`) is opt-in via `workflow_dispatch` (`include_gpu=true`). |
| `security-scan.yml` | push/PR, weekly (Mon 06:00) | `pip-audit` (`requirements.txt`), Trivy image scan (builds `deploy/Dockerfile.cpu`) → SARIF, TruffleHog secrets, SPDX SBOM artifact. |
| `deploy-hf-spaces.yml` | push to `main`/`dev` (on `src/`, `backend/`, `frontend/`, `deploy/Dockerfile.hf`, `deploy/ollama/**`, `scripts/container/**`, …), manual | Test, stage clean Space bundle (verifying `models/model_vignn_rank1.pth` and `weights/fundus_gate.pth` SHA-256), upload via `hf upload --repo-type space --delete "*"` to `landwind22/optiscanai`, wait for `RUNNING`, and verify `/health` + `/health/ready` + `/api/v1/system/info`. |
| `hf-keepalive.yml` | cron `0 */6 * * *`, manual | Pings `https://landwind22-optiscanai.hf.space/health` every 6h to keep the `cpu-basic` Space warm. |
| `billing-smoke.yml` | push/PR | Smoke tests for the subscription/billing platform. |
| `quantization.yml` | push/PR | Quantization quality gate (faithfulness drop + p95 latency thresholds). |

## Required secrets

Set these as GitHub repo/org secrets (Settings → Secrets and variables → Actions):

| Secret | Used by |
| --- | --- |
| `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN` | `docker-publish` |
| `CRANE_CLOUD_EMAIL`, `CRANE_CLOUD_PASSWORD`, `CRANE_CLOUD_CPU_APP_ID`, `CRANE_CLOUD_GPU_APP_ID`, `CRANE_CLOUD_CPU_URL`, `DATABASE_URL` | `docker-publish` (deploy stage) |
| `HF_TOKEN` | `deploy-hf-spaces`, `hf-keepalive` |

All LLM, embedding, ASR, and TTS workloads run locally via quantized GGUF/ONNX models (Ollama / `llama.cpp`, `whisper.cpp`, Piper ONNX) with zero external cloud AI or voice API keys.

## Local equivalents

Run the same gates before pushing:

```bash
ruff check src/ backend/ scripts/ tests/ train.py
black --check src/ backend/ scripts/ tests/ train.py   # black==26.12.0
make test                                              # pytest
podman-compose -f deploy/podman-compose.yml config     # validate Podman Compose spec
make docker-build && make docker-build-cpu             # images (deploy/Dockerfile*)
```

## Notes

- Editing files under `.github/workflows/` over HTTPS requires the pushing token to carry the `workflow` OAuth scope.
- Crane Cloud's `PATCH /apps/{id}` `env_vars` is **add-only** — it adds keys but never overwrites one that exists.
- Model weights are Git LFS; both `docker-publish.yml` and `deploy-hf-spaces.yml` run `git lfs pull || true` and verify SHA-256 for both `models/model_vignn_rank1.pth` (`9b925c81...`) and `weights/fundus_gate.pth` (`b3642843...`), falling back to downloading the already-verified artifacts from `landwind22/optiscanai` if the mirror repo lacks LFS objects.
- `black` is pinned identically in CI and `pyproject.toml`; bump them together.
