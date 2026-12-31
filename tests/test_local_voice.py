"""Tests for local voice pipeline (whisper.cpp GGML, Piper ONNX, GGUF TTS)."""

from __future__ import annotations

import io
import struct
import threading
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.core.asr_engine import ASREngine, TranscriptionResult
from backend.app.core.config import settings
from backend.app.core.tts_engine import TTSConfig, TTSEngine, pcm16_to_wav
from backend.app.core.vad_engine import VADEngine
from backend.app.core.voice_pipeline import (
    VoicePipeline,
    decode_audio_bytes,
    normalize_locale,
)
from backend.app.core.voice_screening_session import VoiceScreeningSession
from backend.app.offline_rag import OfflineRAGPipeline
from backend.app.routers import health, voice


@pytest.mark.parametrize(
    "session_language,expected",
    [("en-ug", "en"), ("en", "en"), ("lg", "lg"), ("", "en"), ("LG", "lg")],
)
def test_normalize_locale(session_language: str, expected: str) -> None:
    assert normalize_locale(session_language) == expected


def test_decode_audio_bytes_handles_odd_pcm_and_wav() -> None:
    f32, pcm = decode_audio_bytes(b"\x01\x02\x03")
    assert len(pcm) == 2
    assert f32.dtype == np.float32
    assert f32.size == 1

    samples = (np.sin(np.linspace(0, 10, 8000)) * 16000).astype(np.int16).tobytes()
    wav_in = pcm16_to_wav(samples, 8000)
    f32_w, pcm_w = decode_audio_bytes(wav_in, target_rate=16000)
    assert f32_w.size == 16000
    assert len(pcm_w) == 32000


def test_asr_stub_returns_unavailable_without_fake_text() -> None:
    engine = ASREngine()
    engine._model = None
    engine.feed_audio(np.zeros(1600, dtype=np.float32))
    result = engine.transcribe_final(locale="lg")
    assert result.available is False
    assert result.text == ""
    assert result.language == "lg"
    assert result.backend == "stub"


def test_asr_whisper_cpp_backend_respects_locale() -> None:
    captured: dict = {}

    class FakeCppModel:
        def transcribe(self, audio, **kw):
            captured["dtype"] = audio.dtype
            captured.update(kw)
            return [SimpleNamespace(text="blurry vision", t0=0, t1=120, probability=0.88)]

    engine = ASREngine(backend="whisper_cpp")
    engine._model = FakeCppModel()
    engine._backend_name = "whisper_cpp"
    res = engine.transcribe_array(np.zeros(1600, dtype=np.float32), locale="lg")
    assert res.available is True
    assert res.backend == "whisper_cpp"
    assert res.text == "blurry vision"
    assert res.language == "lg"
    assert res.confidence == pytest.approx(0.88)
    assert captured["language"] == "lg"
    assert "initial_prompt" not in captured
    assert captured["dtype"] == np.float32

    captured.clear()
    engine.transcribe_array(np.zeros(1600, dtype=np.float32), locale="en")
    assert captured["language"] == "en"
    assert "ophthalmologist" in captured["initial_prompt"]


@pytest.mark.asyncio
async def test_voice_pipeline_emits_error_when_asr_unavailable() -> None:
    asr = ASREngine()
    asr._model = None
    asr.feed_audio(np.zeros(1600, dtype=np.float32))
    session = VoiceScreeningSession(session_id="s-err", language="en-ug")
    pipeline = VoicePipeline(vad=VADEngine(), asr=asr, tts=TTSEngine(), session=session)
    events = await pipeline.handle_audio_end()
    assert len(events) == 1
    assert events[0].type == "error"
    assert session.transcripts == []


@pytest.mark.asyncio
async def test_tts_piper_streaming_chunks_and_wav_output() -> None:
    pcm = (np.arange(1000, dtype=np.int16)).tobytes()

    class FakeVoice:
        config = SimpleNamespace(sample_rate=22050)

        def synthesize(self, text, syn_config=None):
            yield SimpleNamespace(audio_int16_bytes=pcm, sample_rate=22050)

    engine = TTSEngine()
    engine._voice = FakeVoice()
    engine._backend_name = "piper"
    wav_bytes = engine.synthesize_wav_bytes("Check fundus", TTSConfig(locale="en"))
    assert wav_bytes[:4] == b"RIFF"
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        assert w.getframerate() == 22050
        assert w.getnframes() == 1000

    chunks = []
    async for chunk in engine.synthesize_stream("Check fundus", TTSConfig(locale="en")):
        chunks.append(chunk)
        engine.cancel()
    assert len(chunks) == 1
    assert engine.is_speaking is False


def _build_wav_header(channels: int, sample_rate: int, bits: int, data_len: int) -> bytes:
    byte_rate = sample_rate * channels * (bits // 8)
    block_align = channels * (bits // 8)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_len,
        b"WAVE",
        b"fmt ",
        16,
        1,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits,
        b"data",
        data_len,
    )
    return header + (b"\x00" * data_len)


def test_decode_audio_bytes_rejects_malformed_wav_headers() -> None:
    with pytest.raises(ValueError, match="Truncated WAV header"):
        decode_audio_bytes(b"RIFF\x00\x00")

    with pytest.raises(ValueError, match="Unsupported sample rate"):
        decode_audio_bytes(_build_wav_header(channels=1, sample_rate=0, bits=16, data_len=32))

    with pytest.raises(ValueError, match="Unsupported sample rate"):
        decode_audio_bytes(_build_wav_header(channels=1, sample_rate=1, bits=16, data_len=242))

    with pytest.raises(ValueError, match="Unsupported channel count|bad # of channels"):
        decode_audio_bytes(_build_wav_header(channels=0, sample_rate=16000, bits=16, data_len=32))


def test_asr_whisper_cpp_filters_nan_probability_and_json_serializes(monkeypatch) -> None:
    monkeypatch.setattr(settings.voice_first, "enabled", True)
    monkeypatch.setattr(settings, "auth_enabled", False)

    class NanCppModel:
        def transcribe(self, audio, **kw):
            return [SimpleNamespace(text="check macula", t0=0, t1=100, probability=float("nan"))]

    engine = ASREngine(backend="whisper_cpp")
    engine._model = NanCppModel()
    engine._backend_name = "whisper_cpp"
    res = engine.transcribe_array(np.zeros(1600, dtype=np.float32), locale="en")
    assert res.available is True
    assert res.confidence == 0.0
    assert res.text == "check macula"

    import backend.app.core.voice_pipeline as vp

    monkeypatch.setattr(vp, "get_voice_engines", lambda: (engine, TTSEngine()))
    app = FastAPI()
    app.include_router(voice.router)
    client = TestClient(app)
    wav = pcm16_to_wav(np.zeros(1600, dtype=np.int16).tobytes(), 16000)
    resp = client.post(
        "/api/v1/voice/transcribe",
        files={"file": ("clip.wav", wav, "audio/wav")},
        data={"language": "en"},
    )
    assert resp.status_code == 200
    assert resp.json()["confidence"] == 0.0
    assert resp.json()["text"] == "check macula"


def test_tts_gguf_server_sends_no_auth_header(monkeypatch) -> None:
    import backend.app.core.tts_engine as tts_mod

    wav_bytes = pcm16_to_wav(np.zeros(400, dtype=np.int16).tobytes(), 24000)
    fake_resp = MagicMock()
    fake_resp.content = wav_bytes
    fake_resp.raise_for_status.return_value = None
    fake_client = MagicMock()
    fake_client.is_closed = False
    fake_client.post.return_value = fake_resp
    monkeypatch.setattr(tts_mod.httpx, "Client", lambda **kw: fake_client)

    engine = TTSEngine(gguf_url="http://127.0.0.1:18083/v1")
    pcm, sr = engine._synthesize_gguf_server("Hello", TTSConfig())
    assert len(pcm) == 800
    assert sr == 24000
    call_kwargs = fake_client.post.call_args.kwargs
    assert "headers" not in call_kwargs or "Authorization" not in call_kwargs["headers"]
    engine.close()
    fake_client.close.assert_called_once()


def test_voice_synthesize_returns_503_when_tts_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(settings.voice_first, "enabled", True)
    monkeypatch.setattr(settings, "auth_enabled", False)

    import backend.app.core.voice_pipeline as vp

    stub_tts = TTSEngine()
    stub_tts._voice = None
    stub_tts._gguf_url = ""
    monkeypatch.setattr(vp, "get_voice_engines", lambda: (ASREngine(), stub_tts))

    app = FastAPI()
    app.include_router(voice.router)
    client = TestClient(app)
    resp = client.post("/api/v1/voice/synthesize", json={"text": "Unavailable test."})
    assert resp.status_code == 503


def test_voice_synthesize_returns_502_when_tts_produces_empty_pcm(monkeypatch) -> None:
    monkeypatch.setattr(settings.voice_first, "enabled", True)
    monkeypatch.setattr(settings, "auth_enabled", False)

    import backend.app.core.voice_pipeline as vp

    broken_tts = TTSEngine()
    broken_tts._voice = object()
    broken_tts._backend_name = "piper"
    monkeypatch.setattr(broken_tts, "_synthesize_full", lambda text, cfg: (b"", 22050))
    monkeypatch.setattr(vp, "get_voice_engines", lambda: (ASREngine(), broken_tts))

    app = FastAPI()
    app.include_router(voice.router)
    client = TestClient(app)
    resp = client.post("/api/v1/voice/synthesize", json={"text": "Broken synthesis."})
    assert resp.status_code == 502


def test_tts_fork_shares_http_client_and_closes_once(monkeypatch) -> None:
    import backend.app.core.tts_engine as tts_mod

    wav_bytes = pcm16_to_wav(np.zeros(200, dtype=np.int16).tobytes(), 24000)
    fake_resp = MagicMock()
    fake_resp.content = wav_bytes
    fake_resp.raise_for_status.return_value = None
    fake_client = MagicMock()
    fake_client.is_closed = False
    fake_client.post.return_value = fake_resp
    monkeypatch.setattr(tts_mod.httpx, "Client", lambda **kw: fake_client)

    parent = TTSEngine(gguf_url="http://127.0.0.1:18083/v1", engine="gguf_tts")
    child = parent.fork_for_session()
    pcm, sr = child._synthesize_gguf_server("Hello", TTSConfig())
    assert len(pcm) == 400
    assert sr == 24000
    assert parent._http_client_ref[0] is fake_client
    parent.close()
    fake_client.close.assert_called_once()
    assert child._http_client_ref[0] is None


@pytest.mark.asyncio
async def test_voice_pipeline_generate_response_emits_text_and_real_rate(monkeypatch) -> None:
    tts = TTSEngine(gguf_url="http://127.0.0.1:18083/v1", engine="gguf_tts")
    pcm = np.zeros(240, dtype=np.int16).tobytes()
    monkeypatch.setattr(tts, "synthesize_pcm", lambda text, cfg=None: (pcm, 24000))
    session = VoiceScreeningSession(session_id="s-gen", language="en-ug")
    pipeline = VoicePipeline(vad=VADEngine(), asr=ASREngine(), tts=tts, session=session)

    items = [item async for item in pipeline.generate_response("Refer urgently.")]
    assert items[0].type == "response_start"
    assert items[0].extra["sample_rate"] == 24000
    assert items[1].type == "response_chunk"
    assert items[1].data == "Refer urgently."
    assert any(isinstance(i, bytes) for i in items)
    assert items[-1].type == "response_end"


@pytest.mark.asyncio
async def test_voice_pipeline_throttles_partial_transcription(monkeypatch) -> None:
    calls = 0
    asr = ASREngine(backend="whisper_cpp")

    def fake_partial(locale=None):
        nonlocal calls
        calls += 1
        return TranscriptionResult(text="blurry", language=locale or "en", backend="whisper_cpp")

    monkeypatch.setattr(asr, "transcribe_partial", fake_partial)
    session = VoiceScreeningSession(session_id="s-thr", language="en-ug")
    pipeline = VoicePipeline(vad=VADEngine(), asr=asr, tts=TTSEngine(), session=session)
    chunk = np.zeros(1600, dtype=np.int16).tobytes()

    await pipeline.process_audio_chunk(chunk)
    await pipeline.process_audio_chunk(chunk)
    await pipeline.process_audio_chunk(chunk)
    assert calls == 1


def test_offline_rag_reset_instance_closes_http_client() -> None:
    prev = OfflineRAGPipeline._instance
    fake_client = MagicMock()
    fake_pipeline = OfflineRAGPipeline.__new__(OfflineRAGPipeline)
    fake_pipeline._http_client_lock = threading.Lock()
    fake_pipeline._reload_lock = threading.Lock()
    fake_pipeline._metrics_lock = threading.Lock()
    fake_pipeline._cache = {}
    fake_pipeline._http_client = fake_client
    fake_pipeline._index = None
    fake_pipeline._embeddings = None
    fake_pipeline._passages = []
    fake_pipeline._embedder = None
    fake_pipeline._loaded = True
    try:
        OfflineRAGPipeline._instance = fake_pipeline
        OfflineRAGPipeline.reset_instance()
        fake_client.close.assert_called_once()
        assert OfflineRAGPipeline._instance is None
    finally:
        OfflineRAGPipeline._instance = prev


def test_voice_http_endpoints(monkeypatch) -> None:
    monkeypatch.setattr(settings.voice_first, "enabled", True)
    monkeypatch.setattr(settings, "auth_enabled", False)

    fake_asr = ASREngine()
    monkeypatch.setattr(
        fake_asr,
        "transcribe_array",
        lambda audio, locale=None: TranscriptionResult(
            text="ten years diabetes",
            language=locale or "en",
            confidence=0.91,
            duration_ms=42.5,
            backend="whisper_cpp",
            available=True,
        ),
    )
    fake_tts = TTSEngine()
    monkeypatch.setattr(
        fake_tts,
        "synthesize_wav_strict",
        lambda text, cfg=None: (
            pcm16_to_wav(np.zeros(500, dtype=np.int16).tobytes(), 22050),
            22050,
        ),
    )
    fake_tts._backend_name = "piper"
    fake_tts._voice = object()

    import backend.app.core.voice_pipeline as vp

    monkeypatch.setattr(vp, "get_voice_engines", lambda: (fake_asr, fake_tts))
    monkeypatch.setattr(
        vp,
        "get_voice_status",
        lambda: {
            "enabled": True,
            "asr_backend": "whisper_cpp",
            "asr_loaded": True,
            "asr_model": "ggml-base-q5_1.bin",
            "tts_backend": "piper",
            "tts_loaded": True,
            "tts_model": "en_US-lessac-medium.onnx",
            "tts_sample_rate": 22050,
            "vad_ready": True,
        },
    )

    app = FastAPI()
    app.include_router(voice.router)
    client = TestClient(app)

    status = client.get("/api/v1/voice/status")
    assert status.status_code == 200
    assert status.json()["asr_backend"] == "whisper_cpp"
    assert status.json()["tts_backend"] == "piper"

    wav = pcm16_to_wav(np.zeros(1600, dtype=np.int16).tobytes(), 16000)
    tr = client.post(
        "/api/v1/voice/transcribe",
        files={"file": ("clip.wav", wav, "audio/wav")},
        data={"language": "en"},
    )
    assert tr.status_code == 200
    assert tr.json()["text"] == "ten years diabetes"

    sy = client.post("/api/v1/voice/synthesize", json={"text": "Routine follow-up."})
    assert sy.status_code == 200
    assert sy.headers["x-tts-backend"] == "piper"
    assert sy.content[:4] == b"RIFF"


def test_dockerfiles_install_voice_models_and_k8s_defines_llama_services() -> None:
    root = Path(__file__).resolve().parents[1]
    for df in ("deploy/Dockerfile", "deploy/Dockerfile.cpu", "deploy/Dockerfile.hf"):
        text = (root / df).read_text(encoding="utf-8")
        assert '".[voice]"' in text, f"{df} missing .[voice] install"
        assert "cmake" in text, f"{df} missing cmake in builder stage"
        assert "espeak-ng" in text, f"{df} missing espeak-ng package"
        assert "/opt/voice-models/" in text, f"{df} missing /opt/voice-models/ path"
        assert "sha256sum" in text, f"{df} missing SHA-256 verification"
        assert "ggml-base-q5_1.bin" in text, f"{df} missing whisper.cpp GGML base model"
        assert (
            "422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898" in text
        ), f"{df} missing ggml-base-q5_1 SHA-256 digest"
        assert "en_US-lessac-medium.onnx" in text, f"{df} missing Piper ONNX voice"
        assert "VOICE_FIRST__ASR_BACKEND=whisper_cpp" in text, f"{df} missing ASR backend env"

    k8s_llama = (root / "k8s/base/llama-services.yaml").read_text(encoding="utf-8")
    assert "name: llama-chat" in k8s_llama
    assert "name: llama-embed" in k8s_llama
    assert "18081" in k8s_llama and "18082" in k8s_llama


@pytest.mark.asyncio
async def test_health_ready_omits_sunbird_accounts(monkeypatch) -> None:
    monkeypatch.setattr(type(health.model_service), "is_loaded", property(lambda self: True))
    monkeypatch.setattr(health.settings.database, "enabled", False)
    payload = await health.readiness()
    assert payload["status"] == "ready"
    assert "sunbird_accounts" not in payload
    assert "voice_enabled" in payload
    assert list(payload["circuit_breakers"].keys()) == ["local_gguf"]
