from __future__ import annotations

import hashlib
import hmac
import json
import threading
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.core.config import LocalLLMSettings, Settings, settings
from backend.app.core.voice_pipeline import create_pipeline
from backend.app.core.voice_screening_session import VoiceScreeningSession
from backend.app.middleware.load_shedder import EventLoopLagMonitor, EventLoopLoadShedderMiddleware
from backend.app.middleware.rate_limit import RateLimiterMiddleware
from backend.app.offline_bundle import OfflineBundleManager
from backend.app.offline_rag import OfflineRAGPipeline
from backend.app.routers import analytics, governance, health, offline, payments
from src.agents import llm
from src.governance.audit import AuditEventType, AuditTrail
from src.narrator.guided_narrator import ClinicalGuardrailEngine, GuidedClinicalNarrator


@pytest.fixture
def isolated_llm_cfg(monkeypatch):
    monkeypatch.setattr(settings.local_llm, "enabled", False)
    monkeypatch.setattr(settings.local_llm, "base_url", "http://127.0.0.1:18081/v1")
    monkeypatch.setattr(settings.local_llm, "model", "Qwen3-8B-Q4_K_M")
    monkeypatch.setattr(settings.local_llm, "disable_thinking", True)
    monkeypatch.setattr(settings.local_llm, "cache_ttl_seconds", 300)
    monkeypatch.setattr(settings.local_llm, "cache_max_entries", 16)
    llm.reset_providers()
    yield settings
    llm.reset_providers()


def test_production_and_staging_reject_weak_jwt_secret():
    with pytest.raises(ValueError, match="JWT_SECRET"):
        Settings(environment="production", jwt_secret="short-secret")
    with pytest.raises(ValueError, match="JWT_SECRET"):
        Settings(environment="staging", jwt_secret=" " * 40)


def test_strip_think_tags_handles_closed_and_unclosed():
    assert llm._strip_think_tags("<think>internal</think>\nClinical report.") == "Clinical report."
    assert llm._strip_think_tags("<think>unclosed reasoning") == ""


def test_llm_fallback_chain_is_local_only(isolated_llm_cfg, monkeypatch):
    assert llm.get_fallback_chain() == ["deterministic_rules"]
    monkeypatch.setattr(isolated_llm_cfg.local_llm, "enabled", True)
    assert llm.get_fallback_chain() == ["local_gguf", "deterministic_rules"]
    assert "gemini_api_key" not in Settings.model_fields
    assert "sunbird" not in Settings.model_fields
    assert "api_key" not in LocalLLMSettings.model_fields
    assert "prefer_local" not in LocalLLMSettings.model_fields


@pytest.mark.asyncio
async def test_local_gguf_invoke_disables_thinking_caches_and_strips_think(
    isolated_llm_cfg, monkeypatch
):
    monkeypatch.setattr(isolated_llm_cfg.local_llm, "enabled", True)
    calls = 0
    captured: dict = {}

    class DummyResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "model": "Qwen3-8B-Q4_K_M",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "<think>step</think>DR detected (88%). Refer urgently."
                        },
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8},
            }

    dummy_client = MagicMock()
    dummy_client.is_closed = False

    async def fake_post(path, json=None):
        nonlocal calls
        calls += 1
        captured["path"] = path
        captured["payload"] = json
        return DummyResp()

    dummy_client.post = fake_post
    monkeypatch.setattr(llm, "_get_local_client", lambda: dummy_client)

    res1 = await llm.invoke("Summarize findings", max_tokens=200)
    res2 = await llm.invoke("Summarize findings", max_tokens=200)
    assert res1["fallback"] is False
    assert res1["provider"] == "local_gguf"
    assert res1["text"] == "DR detected (88%). Refer urgently."
    assert captured["path"] == "/chat/completions"
    assert captured["payload"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert captured["payload"]["reasoning_effort"] == "none"
    assert res2.get("cached") is True
    assert calls == 1


@pytest.mark.asyncio
async def test_local_gguf_rejects_length_truncation_and_null_tool_args(
    isolated_llm_cfg, monkeypatch
):
    monkeypatch.setattr(isolated_llm_cfg.local_llm, "enabled", True)

    class TruncatedResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "model": "Qwen3-8B-Q4_K_M",
                "choices": [{"finish_reason": "length", "message": {"content": "<think>secret"}}],
            }

    class NullArgsToolResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "model": "Qwen3-8B-Q4_K_M",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {"id": "1", "function": {"name": "check_kg", "arguments": None}}
                            ],
                        },
                    }
                ],
            }

    dummy_client = MagicMock()
    dummy_client.is_closed = False
    dummy_client.post = AsyncMock(return_value=TruncatedResp())
    monkeypatch.setattr(llm, "_get_local_client", lambda: dummy_client)

    res = await llm.invoke("Truncate me", max_tokens=64)
    assert res["fallback"] is True
    assert res["text"] == ""

    dummy_client.post = AsyncMock(return_value=NullArgsToolResp())
    res_tool = await llm.invoke("Tool me", tools=[{"name": "check_kg", "description": "d"}])
    assert res_tool["fallback"] is False
    assert res_tool["tool_calls"][0]["input"] == {}


@pytest.mark.asyncio
async def test_llm_circuit_breaker_opens_and_short_circuits(isolated_llm_cfg, monkeypatch):
    monkeypatch.setattr(isolated_llm_cfg.local_llm, "enabled", True)
    fail_mock = AsyncMock(
        return_value={"text": "", "tool_calls": [], "fallback": True, "error": "down"}
    )
    monkeypatch.setattr(llm, "_invoke_local_gguf", fail_mock)

    for i in range(4):
        res = await llm.invoke(f"prompt-{i}")
        assert res["fallback"] is True

    assert fail_mock.await_count == 3
    assert llm.get_runtime_status()["circuit_breakers"]["local_gguf"]["state"] == "open"


@pytest.mark.asyncio
async def test_local_gguf_falls_back_to_deterministic_and_sends_no_auth_header(
    isolated_llm_cfg, monkeypatch
):
    monkeypatch.setattr(isolated_llm_cfg.local_llm, "enabled", True)
    client = llm._get_local_client()
    header_keys = {k.lower() for k in client.headers.keys()}
    assert "authorization" not in header_keys
    assert "x-api-key" not in header_keys

    monkeypatch.setattr(
        llm,
        "_invoke_local_gguf",
        AsyncMock(return_value={"text": "", "tool_calls": [], "fallback": True}),
    )

    res = await llm.invoke("Test fallback")
    assert res["provider"] == "none"
    assert res["model"] == "deterministic_fallback"
    assert res["fallback"] is True


def test_no_cloud_model_api_keys_in_docker_k8s_ci_or_pyproject():
    root = Path(__file__).resolve().parents[1]
    targets = [
        "deploy/Dockerfile",
        "deploy/Dockerfile.cpu",
        "deploy/Dockerfile.hf",
        "deploy/docker-compose.yml",
        "deploy/podman-compose.yml",
        "deploy/supervisord.conf",
        "scripts/container/ollama-bootstrap.sh",
        "k8s/base/backend-deployment.yaml",
        ".github/workflows/docker-publish.yml",
        ".github/workflows/deploy-hf-spaces.yml",
        ".github/scripts/crane_deploy.py",
        "pyproject.toml",
        "requirements.txt",
        ".env.example",
        "docs/24-environment-variables.md",
        "docs/25-ci-cd-pipeline.md",
    ]
    forbidden = (
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "SUNBIRD__",
        "google-genai",
        "google.genai",
        "LOCAL_LLM__API_KEY",
        "sunbird_client",
        "prefer_local",
        "gemini_agent",
    )
    for rel in targets:
        text = (root / rel).read_text(encoding="utf-8")
        for needle in forbidden:
            assert needle not in text, f"Found {needle!r} in {rel}"


@pytest.mark.asyncio
async def test_degradation_check_observes_open_local_llm_agent_breaker(monkeypatch):
    from backend.app.core import graceful_degradation as gd
    from src.serving.circuit_breaker import get_circuit_breaker_registry

    monkeypatch.setattr(gd.settings.resilience, "enabled", True)
    registry = get_circuit_breaker_registry()
    llm_cb = registry.get_or_create("llm_local_gguf", failure_threshold=1, recovery_timeout_s=60.0)
    agent_cb = registry.get_or_create(
        "local_llm_agent", failure_threshold=1, recovery_timeout_s=60.0
    )
    llm_cb.reset()
    agent_cb.reset()
    try:

        async def boom():
            raise RuntimeError("agent down")

        with pytest.raises(RuntimeError):
            await agent_cb.call(boom)

        gd.init_graceful_degradation()
        manager = gd.get_degradation_manager()
        assert manager is not None
        status = await manager.check_all()
        assert status["local_llm_agent"].healthy is False
    finally:
        llm_cb.reset()
        agent_cb.reset()


def test_guardrail_grounding_and_priority_preservation():
    engine = ClinicalGuardrailEngine()
    res = engine.verify_grounding(
        "Dr. Smith noted mild dry surface changes indicate follow-up.",
        detected_codes=set(),
        detected_names=set(),
    )
    assert res["is_grounded"] is True
    assert res["hallucinated_diseases"] == []

    bad = engine.verify_grounding(
        "Suspected ODC and CL findings require review.",
        detected_codes=set(),
        detected_names=set(),
    )
    assert bad["is_grounded"] is False
    assert "glaucoma" in bad["hallucinated_diseases"]
    assert "cataract" in bad["hallucinated_diseases"]

    narrator = GuidedClinicalNarrator()
    em = narrator.generate_grounded_report(
        [{"code": "CRAO", "name": "Central Retinal Artery Occlusion", "probability": 0.9}],
        referral_priority="EMERGENCY",
    )
    assert em.referral_priority.value == "EMERGENCY"
    urg = narrator.generate_grounded_report(
        [{"code": "DR", "name": "Diabetic Retinopathy", "probability": 0.85}],
        referral_priority="URGENT",
    )
    assert urg.referral_priority.value == "URGENT"


def test_offline_bundle_blocks_path_traversal(tmp_path: Path):
    bundles_dir = tmp_path / "bundles"
    bundles_dir.mkdir()
    evil = tmp_path / "offline_rag_vevil.tar.gz"
    evil.write_bytes(b"secret")

    mgr = OfflineBundleManager(index_dir=str(tmp_path / "idx"), bundles_dir=str(bundles_dir))
    assert mgr._resolve_bundle_path("../evil") is None
    assert mgr._resolve_bundle_path("../../evil") is None
    assert mgr._resolve_bundle_path("1.0.0\x00") is None


def test_offline_delta_handles_list_manifest_and_rejects_bad_component(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings.offline_rag, "enabled", True)
    monkeypatch.setattr(settings.offline_rag, "index_dir", str(tmp_path))

    class FakeMgr:
        def get_bundle_info(self):
            return {
                "version": "1.1.0",
                "contents": {
                    "files": [
                        {"name": "passages.json", "size_bytes": 100, "sha256": "abc"},
                        {"name": "embeddings.npy", "size_bytes": 200, "sha256": "def"},
                    ]
                },
            }

    monkeypatch.setattr(offline, "_get_bundle_manager", lambda: FakeMgr())
    app = FastAPI()
    app.include_router(offline.router)
    client = TestClient(app)

    resp = client.post(
        "/api/v1/offline/bundle/delta",
        json={"current_version": "1.0.0", "component_hashes": {"passages.json": "abc"}},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert [c["filename"] for c in data["changed_components"]] == ["embeddings.npy"]
    assert data["total_download_bytes"] == 200

    bad = client.get("/api/v1/offline/bundle/component/bad%00name")
    assert bad.status_code == 400


def test_offline_rag_numpy_cosine_and_llama_server(tmp_path: Path, monkeypatch):
    passages = [
        {"id": "p1", "text": "Diabetic retinopathy urgent referral", "metadata": {"code": "DR"}},
        {"id": "p2", "text": "Benign optic disc drusen observation", "metadata": {"code": "PLQ"}},
    ]
    mat = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    (tmp_path / "passages.json").write_text(json.dumps(passages))
    np.save(str(tmp_path / "embeddings.npy"), mat)
    (tmp_path / "bundle_meta.json").write_text(json.dumps({"version": "1.0.0"}))

    monkeypatch.setattr(settings.local_llm, "enabled", True)
    monkeypatch.setattr(settings.local_llm, "embedding_url", "http://127.0.0.1:18082/v1")

    class FakeResp:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [{"embedding": [0.99, 0.1]}]}

    import backend.app.offline_rag as offline_rag_mod

    fake_client = MagicMock()
    fake_client.is_closed = False
    fake_client.post.return_value = FakeResp()
    fake_httpx = MagicMock()
    fake_httpx.get.return_value = FakeResp()
    fake_httpx.Client.return_value = fake_client
    monkeypatch.setattr(offline_rag_mod, "_httpx", fake_httpx)

    pipeline = OfflineRAGPipeline(index_dir=str(tmp_path), similarity_threshold=0.2, cache_size=2)
    status = pipeline.get_pipeline_status()
    assert status["loaded"] is True
    assert status["index_backend"] == "numpy_cosine"
    assert status["embedder_type"] == "llama_server"

    results = pipeline.search("diabetic retinopathy", top_k=1)
    assert len(results) == 1
    assert results[0].passage_id == "p1"
    call_kwargs = fake_client.post.call_args.kwargs
    assert "headers" not in call_kwargs or "Authorization" not in call_kwargs["headers"]


def test_audit_trail_concurrent_multi_instance_integrity(tmp_path: Path):
    def worker(idx: int):
        trail = AuditTrail(log_dir=str(tmp_path))
        for j in range(15):
            trail.log_event(AuditEventType.PREDICTION_FLAGGED, f"worker-{idx}", {"seq": j})

    t1 = threading.Thread(target=worker, args=(1,))
    t2 = threading.Thread(target=worker, args=(2,))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    verifier = AuditTrail(log_dir=str(tmp_path))
    assert verifier.verify_integrity() is True
    assert len(verifier.get_events(limit=50)) == 30


def test_audit_trail_detects_timestamp_tampering(tmp_path: Path):
    trail = AuditTrail(log_dir=str(tmp_path))
    trail.log_event(AuditEventType.HUMAN_REVIEW, "dr-test", {"decision": "confirmed"})
    assert trail.verify_integrity() is True

    log_file = next(tmp_path.glob("audit_*.jsonl"))
    row = json.loads(log_file.read_text().strip())
    assert row["hash_version"] == 2
    row["timestamp"] = "1999-01-01T00:00:00+00:00"
    log_file.write_text(json.dumps(row) + "\n")

    assert AuditTrail(log_dir=str(tmp_path)).verify_integrity() is False

    row.pop("hash_version")
    log_file.write_text(json.dumps(row) + "\n")
    assert AuditTrail(log_dir=str(tmp_path)).verify_integrity() is False


def test_audit_trail_verifies_legacy_v1_and_mixed_v2_chain(tmp_path: Path):
    legacy_payload = json.dumps(
        {
            "type": AuditEventType.MODEL_DEPLOYED.value,
            "actor": "legacy-system",
            "details": {"environment": "staging"},
            "model": "v1.0",
        }
    )
    legacy_checksum = hashlib.sha256(legacy_payload.encode()).hexdigest()
    legacy_row = {
        "event_type": AuditEventType.MODEL_DEPLOYED.value,
        "timestamp": "2025-01-01T00:00:00+00:00",
        "actor": "legacy-system",
        "details": {"environment": "staging"},
        "model_version": "v1.0",
        "checksum": legacy_checksum,
    }
    log_file = tmp_path / "audit_2025-01.jsonl"
    log_file.write_text(json.dumps(legacy_row) + "\n\n")

    trail = AuditTrail(log_dir=str(tmp_path))
    trail.log_event(AuditEventType.HUMAN_REVIEW, "dr-test", {"decision": "confirmed"})
    assert trail.verify_integrity() is True
    assert len(trail.get_events(limit=10)) == 2

    tampered = dict(legacy_row, details={"environment": "production"})
    log_file.write_text(json.dumps(tampered) + "\n\n")
    assert AuditTrail(log_dir=str(tmp_path)).verify_integrity() is False


def test_audit_trail_fails_closed_on_malformed_rows_and_zero_limit(tmp_path: Path):
    trail = AuditTrail(log_dir=str(tmp_path))
    trail.log_event(AuditEventType.HUMAN_REVIEW, "dr-test", {"decision": "confirmed"})
    assert trail.get_events(limit=0) == []

    log_file = next(tmp_path.glob("audit_*.jsonl"))
    log_file.write_text('{"event_type": "human_review"}\n')
    assert AuditTrail(log_dir=str(tmp_path)).verify_integrity() is False

    log_file.write_text("{not-json\n")
    assert AuditTrail(log_dir=str(tmp_path)).verify_integrity() is False
    with pytest.raises(ValueError, match="Malformed audit tail"):
        AuditTrail(log_dir=str(tmp_path)).log_event(
            AuditEventType.HUMAN_REVIEW, "dr-test", {"decision": "confirmed"}
        )

    log_file.write_text("[]\n")
    assert AuditTrail(log_dir=str(tmp_path)).verify_integrity() is False
    with pytest.raises(ValueError, match="expected JSON object"):
        AuditTrail(log_dir=str(tmp_path)).log_event(
            AuditEventType.HUMAN_REVIEW, "dr-test", {"decision": "confirmed"}
        )

    log_file.write_bytes(b"\xff\xfe\n")
    assert AuditTrail(log_dir=str(tmp_path)).verify_integrity() is False


def test_mobile_bundle_tracks_piper_config_json_in_manifest(tmp_path: Path, monkeypatch):
    import tarfile

    import scripts.export_mobile_bundle as mb

    voice_dir = tmp_path / "models" / "voice"
    voice_dir.mkdir(parents=True)
    onnx_path = voice_dir / "en_US-lessac-medium.onnx"
    cfg_path = voice_dir / "en_US-lessac-medium.onnx.json"
    onnx_path.write_bytes(b"fake-onnx-model" * 1024)
    cfg_path.write_text('{"audio": {"sample_rate": 22050}}')

    monkeypatch.setattr(mb, "_PROJECT_ROOT", tmp_path)
    components = mb.discover_components(include_voice=True)
    by_name = {c.name: c for c in components}
    assert by_name["voice_tts"].included is True
    assert by_name["voice_tts_config"].included is True
    assert by_name["voice_tts_config"].sha256 == mb.sha256_file(cfg_path)

    out_dir = tmp_path / "bundle_out"
    manifest = mb.build_bundle(components, out_dir, max_size_mb=800, version="test")
    expected_total = round(sum(c["size_mb"] for c in manifest.components if c["included"]), 2)
    assert manifest.total_size_mb == expected_total

    archive_path = out_dir / "retinalai_mobile_vtest.tar.gz"
    with tarfile.open(archive_path, "r:gz") as tar:
        names = tar.getnames()
    assert any(n.endswith("flutter_assets/models/voice_tts.onnx.json") for n in names)

    cfg_path.unlink()
    missing_cfg = {c.name: c for c in mb.discover_components(include_voice=True)}
    assert missing_cfg["voice_tts"].included is False
    assert missing_cfg["voice_tts_config"].included is False


@pytest.mark.asyncio
async def test_system_info_compliance_reflects_runtime_settings(monkeypatch):
    monkeypatch.setattr(settings, "regulatory_mode", "research")
    monkeypatch.setattr(settings.model_card, "auto_generate", False)
    monkeypatch.setattr(settings.fairness, "enabled", False)
    monkeypatch.setattr(settings.privacy, "enabled", True)
    monkeypatch.setattr(settings.drift, "enabled", False)
    monkeypatch.setattr(settings.offline_rag, "enabled", False)
    monkeypatch.setattr(llm, "check_local_llm_health", AsyncMock(return_value={"reachable": False}))
    monkeypatch.setattr(llm, "check_embedding_health", AsyncMock(return_value={"reachable": False}))
    monkeypatch.setattr(
        llm,
        "get_runtime_status",
        lambda: {
            "active_provider": "deterministic_rules",
            "active_model": "none",
            "fallback_chain": ["deterministic_rules"],
            "circuit_breakers": {},
            "cache": {},
        },
    )

    info = await analytics.system_info()
    assert info["capabilities"]["drift_detection"] is False
    assert info["compliance"]["eu_ai_act"] == "pre_conformity"
    assert info["compliance"]["fda_samd"] == "pre_submission"
    assert info["compliance"]["data_governance"] is True
    assert info["compliance"]["model_cards"] is False
    assert info["compliance"]["fairness_evaluation"] is False


@pytest.mark.asyncio
async def test_governance_audit_endpoints_use_real_audit_methods(tmp_path: Path, monkeypatch):
    trail = AuditTrail(log_dir=str(tmp_path))
    trail.log_event(AuditEventType.HUMAN_REVIEW, "dr-test", {"decision": "confirmed"})

    monkeypatch.setattr(
        "src.governance.audit.AuditTrail",
        lambda log_dir="logs/audit": AuditTrail(log_dir=str(tmp_path)),
    )
    entries = await governance.query_audit_log(event_type="human_review", limit=10)
    assert entries["total"] == 1
    integrity = await governance.verify_audit_integrity()
    assert integrity["integrity_verified"] is True


def test_rate_limiter_lru_eviction_and_trusted_proxy_check():
    app = FastAPI()
    app.add_middleware(
        RateLimiterMiddleware,
        requests_per_minute=2,
        max_tracked_ips=3,
        trusted_proxies=frozenset(),
    )

    @app.get("/health")
    def health_route():
        return {"ok": True}

    @app.get("/work")
    def work():
        return {"ok": True}

    client = TestClient(app)
    for _ in range(5):
        assert client.get("/health").status_code == 200
    assert client.get("/work", headers={"x-forwarded-for": "1.1.1.1"}).status_code == 200
    assert client.get("/work", headers={"x-forwarded-for": "2.2.2.2"}).status_code == 200
    assert client.get("/work", headers={"x-forwarded-for": "3.3.3.3"}).status_code == 429


def test_load_shedder_exempts_health_and_sheds_when_lagging():
    app = FastAPI()
    monitor = EventLoopLagMonitor(max_lag_ms=50.0, consecutive_threshold=3)
    monitor._current_lag_ms = 200.0
    monitor._consecutive_over = 3
    assert monitor.consecutive_overloaded == 3
    app.add_middleware(EventLoopLoadShedderMiddleware, monitor=monitor)

    @app.get("/health")
    def health_route():
        return {"ok": True}

    @app.get("/predict")
    def predict_route():
        return {"ok": True}

    client = TestClient(app)
    assert client.get("/health").status_code == 200
    shed = client.get("/predict")
    assert shed.status_code == 503
    assert shed.headers["Retry-After"] == "5"


@pytest.mark.asyncio
async def test_device_aware_sla_target_cpu_vs_override(monkeypatch):
    monkeypatch.setattr(settings, "sla_max_latency_p99_ms", None)
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    assert health.get_sla_target_p99_ms() == 500.0

    orig_latencies = list(health.health_monitor.latencies)
    orig_total = health.health_monitor.total
    orig_errors = health.health_monitor.errors
    try:
        health.health_monitor.latencies.clear()
        health.health_monitor.total = 0
        health.health_monitor.errors = 0
        health.health_monitor.record(300.0, success=True)

        data_cpu = await health.model_health()
        assert data_cpu["sla_target_p99_ms"] == 500.0
        assert data_cpu["sla_compliant"] is True

        monkeypatch.setattr(settings, "sla_max_latency_p99_ms", 100.0)
        data_tight = await health.model_health()
        assert data_tight["sla_target_p99_ms"] == 100.0
        assert data_tight["sla_compliant"] is False
    finally:
        health.health_monitor.latencies.clear()
        health.health_monitor.latencies.extend(orig_latencies)
        health.health_monitor.total = orig_total
        health.health_monitor.errors = orig_errors


@pytest.mark.asyncio
async def test_circuit_breaker_recovers_from_half_open_to_closed():
    from src.serving.circuit_breaker import CircuitBreaker, CircuitState

    cb = CircuitBreaker(
        name="recovery_test", failure_threshold=2, recovery_timeout_s=0.0, half_open_max_calls=1
    )

    async def fail():
        raise RuntimeError("boom")

    async def succeed():
        return "ok"

    for _ in range(2):
        with pytest.raises(RuntimeError):
            await cb.call(fail)
    assert cb.state == CircuitState.HALF_OPEN
    assert await cb.call(succeed) == "ok"
    assert cb.state == CircuitState.CLOSED
    assert await cb.call(succeed) == "ok"


@pytest.mark.asyncio
async def test_review_resolve_requires_notes_for_override_and_rejection():
    from fastapi import HTTPException

    from backend.app.routers import review as review_router

    with pytest.raises(HTTPException) as exc_info:
        await review_router.resolve_review(
            "nonexistent",
            review_router.ReviewDecisionRequest(reviewer="dr-a", decision="rejected", notes="   "),
        )
    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_usage_service_record_event_signature_matches_voice_ws():
    from backend.app.models.usage_event import UsageEventType
    from backend.app.services.usage_service import record_event

    added = []

    class FakeDB:
        def add(self, obj):
            added.append(obj)

    await record_event(
        FakeDB(),
        organization_id="org-1",
        user_id="user-1",
        event_type=UsageEventType.SCAN,
        request_id="scan-1",
    )
    assert len(added) == 1
    assert added[0].request_id == "scan-1"


def test_payments_callbacks_fail_closed_in_staging_and_production(monkeypatch):
    app = FastAPI()
    app.include_router(payments.router)
    client = TestClient(app)

    for env in ("staging", "production"):
        monkeypatch.setattr(settings, "environment", env)
        monkeypatch.setattr(settings.mobile_money, "mtn_callback_secret", "")
        assert (
            client.post("/api/v1/payments/callback/mtn", json={"status": "successful"}).status_code
            == 503
        )
        assert (
            client.post(
                "/api/v1/payments/momo/callback/mtn", json={"status": "successful"}
            ).status_code
            == 503
        )

    secret = "test-hmac-secret"
    monkeypatch.setattr(settings.mobile_money, "mtn_callback_secret", secret)
    body = b'{"status":"successful"}'
    bad = client.post(
        "/api/v1/payments/callback/mtn",
        content=body,
        headers={"content-type": "application/json", "x-callback-signature": "wrong"},
    )
    assert bad.status_code == 401

    sig = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    good = client.post(
        "/api/v1/payments/callback/mtn",
        content=body,
        headers={"content-type": "application/json", "x-callback-signature": sig},
    )
    assert good.status_code == 200


@pytest.mark.asyncio
async def test_analytics_excludes_gate_rejections_and_handles_missing_dir(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr(settings, "prediction_log_dir", str(tmp_path / "missing"))
    empty = await analytics.analytics_summary()
    assert empty["gate_rejections"] == 0

    log_file = tmp_path / "predictions_2026-12-31.jsonl"
    rows = [
        {"event": "gate_rejection", "request_id": "rej-1", "passed": False},
        {
            "request_id": "ok-1",
            "inference_ms": 12.5,
            "referral_priority": "URGENT",
            "top_predictions": [{"code": "DR", "probability": 0.9}],
        },
    ]
    log_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    monkeypatch.setattr(settings, "prediction_log_dir", str(tmp_path))

    summary = await analytics.analytics_summary()
    assert summary["total_scans"] == 1
    assert summary["gate_rejections"] == 1
    assert summary["avg_inference_ms"] == 12.5
    assert summary["referral_distribution"] == {"URGENT": 1}


def test_voice_pipeline_isolates_buffers_and_preserves_vad_sensitivity():
    import backend.app.core.voice_pipeline as vp
    from backend.app.core.vad_engine import VADEngine

    old_vad = vp._global_vad
    try:
        vp._global_vad = VADEngine(sensitivity=0.9)
        s1 = VoiceScreeningSession(session_id="s1", language="en-ug")
        s2 = VoiceScreeningSession(session_id="s2", language="lg")
        p1 = create_pipeline(s1)
        p2 = create_pipeline(s2)

        assert p1.vad.sensitivity == 0.9
        assert p1.vad._model_lock is p2.vad._model_lock
        assert p1.asr is not p2.asr
        assert p1.vad is not p2.vad
        assert p1.tts is not p2.tts
        p1.asr.feed_audio(np.zeros(160, dtype=np.float32))
        assert len(p1.asr._audio_buffer) == 1
        assert len(p2.asr._audio_buffer) == 0
    finally:
        vp._global_vad = old_vad


@pytest.mark.asyncio
async def test_llm_health_probes_fall_back_to_v1_models_for_ollama(isolated_llm_cfg, monkeypatch):
    monkeypatch.setattr(isolated_llm_cfg.local_llm, "enabled", True)
    monkeypatch.setattr(isolated_llm_cfg.local_llm, "base_url", "http://127.0.0.1:11434/v1")
    monkeypatch.setattr(isolated_llm_cfg.local_llm, "model", "optiscan-chat")
    monkeypatch.setattr(isolated_llm_cfg.local_llm, "embedding_url", "http://127.0.0.1:11434/v1")
    monkeypatch.setattr(isolated_llm_cfg.local_llm, "embedding_model", "optiscan-embed")

    seen_urls: list[str] = []
    empty_mode = False

    class FakeResp:
        def __init__(self, status_code: int, payload=None):
            self.status_code = status_code
            self._payload = payload or {}

        def json(self):
            return self._payload

    class FakeAsyncClient:
        def __init__(self, timeout=2.0):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url: str, timeout=None):
            seen_urls.append(url)
            if url.endswith("/health"):
                return FakeResp(404)
            if empty_mode:
                return FakeResp(200, {"data": [], "models": []})
            if url.endswith("/v1/models"):
                return FakeResp(200, {"data": [{"id": "optiscan-chat:latest"}]})
            return FakeResp(200, {"models": [{"name": "optiscan-embed:latest"}]})

    monkeypatch.setattr(llm.httpx, "AsyncClient", FakeAsyncClient)

    chat_h = await llm.check_local_llm_health()
    embed_h = await llm.check_embedding_health()
    assert chat_h["reachable"] is True
    assert embed_h["reachable"] is True
    assert "http://127.0.0.1:11434/health" in seen_urls
    assert "http://127.0.0.1:11434/v1/models" in seen_urls
    assert "http://127.0.0.1:11434/api/tags" in seen_urls

    empty_mode = True
    empty_h = await llm.check_local_llm_health()
    assert empty_h["reachable"] is False
    assert empty_h["error"] == "model_not_loaded"


def test_offline_rag_detects_ollama_when_health_returns_404(tmp_path: Path, monkeypatch):
    passages = [
        {"id": "p1", "text": "Diabetic retinopathy urgent referral", "metadata": {"code": "DR"}},
        {"id": "p2", "text": "Benign drusen observation", "metadata": {"code": "PLQ"}},
    ]
    mat = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    (tmp_path / "passages.json").write_text(json.dumps(passages))
    np.save(str(tmp_path / "embeddings.npy"), mat)
    (tmp_path / "bundle_meta.json").write_text(json.dumps({"version": "1.0.0"}))

    monkeypatch.setattr(settings.local_llm, "enabled", True)
    monkeypatch.setattr(settings.local_llm, "embedding_url", "http://127.0.0.1:11434")
    monkeypatch.setattr(settings.local_llm, "embedding_model", "optiscan-embed")

    class ProbeResp:
        def __init__(self, status_code: int, payload=None):
            self.status_code = status_code
            self._payload = payload or {}

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self):
            return self._payload

    import backend.app.offline_rag as offline_rag_mod

    fake_client = MagicMock()
    fake_client.is_closed = False
    fake_client.post.return_value = ProbeResp(200, {"data": [{"embedding": [0.98, 0.05]}]})
    fake_httpx = MagicMock()
    fake_httpx.get.side_effect = lambda url, timeout=2.0: ProbeResp(
        404 if url.endswith("/health") else 200
    )
    fake_httpx.Client.return_value = fake_client
    monkeypatch.setattr(offline_rag_mod, "_httpx", fake_httpx)

    pipeline = OfflineRAGPipeline(index_dir=str(tmp_path), similarity_threshold=0.2, cache_size=2)
    status = pipeline.get_pipeline_status()
    assert status["loaded"] is True
    assert status["embedder_type"] == "ollama"

    results = pipeline.search("diabetic retinopathy", top_k=1)
    assert len(results) == 1
    assert results[0].passage_id == "p1"
    assert fake_client.post.call_args.args[0] == "http://127.0.0.1:11434/v1/embeddings"


def test_ollama_podman_and_hf_space_configuration_invariants():
    root = Path(__file__).resolve().parents[1]
    assert "https://landwind22-optiscanai.hf.space" in settings.cors_origins
    assert "https://landwind22-ura-efris.hf.space" in settings.cors_origins

    df_hf = (root / "deploy/Dockerfile.hf").read_text(encoding="utf-8")
    for token in (
        "FROM ollama/ollama:0.40.26 AS ollama-cpu",
        "rm -rf /usr/lib/ollama/cuda* /usr/lib/ollama/rocm* /usr/lib/ollama/vulkan* /usr/lib/ollama/mlx*",
        "libopenblas0",
        "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897",
        "aa473d51f451a22f0fcf39ba3330c14bed38a385712b1113440f69df4047a173",
        "HOME=/tmp/ollama-build-home",
        'HOME="/tmp/ollama-home"',
        "OLLAMA_FLASH_ATTENTION=1",
        "OLLAMA_KV_CACHE_TYPE=q8_0",
        "OLLAMA_NUM_PARALLEL=1",
        "LOCAL_LLM__ENABLED=true",
        "OFFLINE_RAG__ENABLED=true",
        "LOCAL_LLM__MODEL=optiscan-chat",
        "LOCAL_LLM__EMBEDDING_MODEL=optiscan-embed",
        "--start-period=120s",
    ):
        assert token in df_hf, f"Missing {token!r} in deploy/Dockerfile.hf"

    compose = (root / "deploy/podman-compose.yml").read_text(encoding="utf-8")
    assert "\nversion:" not in compose and not compose.startswith("version:")
    for token in (
        "docker.io/ollama/ollama:0.40.26",
        'OLLAMA_FLASH_ATTENTION: "1"',
        "OLLAMA_KV_CACHE_TYPE: q8_0",
        'OLLAMA_NUM_PARALLEL: "1"',
        "OLLAMA_MODELS: /root/.ollama/models",
        "./ollama:/opt/ollama:ro,z",
        "ollama-gguf:/tmp/gguf:Z",
        "no-new-privileges:true",
    ):
        assert token in compose, f"Missing {token!r} in deploy/podman-compose.yml"
    assert "/opt/ollama/gguf" not in compose

    mf_chat = (root / "deploy/ollama/Modelfile.chat").read_text(encoding="utf-8")
    mf_embed = (root / "deploy/ollama/Modelfile.embed").read_text(encoding="utf-8")
    assert "Qwen3-1.7B-Q4_K_M.gguf" in mf_chat and "PARAMETER num_ctx 4096" in mf_chat
    assert "bge-m3-q8_0.gguf" in mf_embed and "PARAMETER num_ctx 2048" in mf_embed

    bootstrap = (root / "scripts/container/ollama-bootstrap.sh").read_text(encoding="utf-8")
    for token in (
        "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897",
        "aa473d51f451a22f0fcf39ba3330c14bed38a385712b1113440f69df4047a173",
        "sha256sum -c -",
        ".bootstrap.lock",
        'exec env OLLAMA_HOST="$OLLAMA_BIND_HOST" /usr/bin/ollama serve',
    ):
        assert token in bootstrap, f"Missing {token!r} in scripts/container/ollama-bootstrap.sh"

    wf = (root / ".github/workflows/deploy-hf-spaces.yml").read_text(encoding="utf-8")
    assert "HF_SPACE: landwind22/optiscanai" in wf
    assert "tr -d '[:space:]'" in wf
    assert "::add-mask::" in wf
    assert '>> "$GITHUB_ENV"' in wf
    assert "--exclude='/data'" in wf
    assert "--exclude='*.egg-info'" in wf
    assert "b3642843993da60258b0960a0ee5b9e3479361f43d827cc9bc602a49852d5399" in wf
    assert "weights/fundus_gate.pth" in wf
    assert "permissions:\n  contents: read" in wf

    keepalive_wf = (root / ".github/workflows/hf-keepalive.yml").read_text(encoding="utf-8")
    assert "::add-mask::" in keepalive_wf
    assert 'os.environ.pop("HF_TOKEN", "")' in keepalive_wf

    docker_wf = (root / ".github/workflows/docker-publish.yml").read_text(encoding="utf-8")
    assert "9b925c8173124605fb92acca2d8c762ea72e242bfda46b2f69bdfd592076af26" in docker_wf
    assert "b3642843993da60258b0960a0ee5b9e3479361f43d827cc9bc602a49852d5399" in docker_wf
    assert "tr -d '[:space:]'" in docker_wf
    assert "::add-mask::" in docker_wf
    assert 'docker pull "$IMAGE_REF"' in docker_wf
    assert "password: ${{ env.DOCKERHUB_TOKEN }}" in docker_wf
    assert "file: deploy/Dockerfile.cpu" in docker_wf
    assert "if: ${{ !inputs.deploy_only && inputs.include_gpu }}" in docker_wf
    assert "needs: [build-and-push, build-and-push-gpu]" in docker_wf
    assert "!inputs.include_gpu || needs.build-and-push-gpu.result == 'success'" in docker_wf
