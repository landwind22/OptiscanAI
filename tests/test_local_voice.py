"""Tests for the local voice pipeline (Whisper ASR, Piper TTS)."""

from __future__ import annotations

import numpy as np
import pytest

from backend.app.core.asr_engine import ASREngine
from backend.app.core.tts_engine import TTSConfig, TTSEngine
from backend.app.core.voice_pipeline import normalize_locale
from backend.app.routers import health


@pytest.mark.parametrize(
    "session_language,expected",
    [("en-ug", "en"), ("en", "en"), ("lg", "lg"), ("", "en"), ("LG", "lg")],
)
def test_normalize_locale(session_language: str, expected: str) -> None:
    assert normalize_locale(session_language) == expected


def test_asr_stub_when_no_local_model() -> None:
    engine = ASREngine()
    engine._model = None
    engine.feed_audio(np.zeros(1600, dtype=np.float32))
    result = engine.transcribe_final(locale="lg")
    assert result.text == "[ASR not available]"
    assert result.language == "lg"
    assert result.is_partial is False


def test_asr_uses_local_model_only() -> None:
    class FakeSegment:
        text, start, end, avg_logprob = "local result", 0.0, 1.0, -0.1

    class FakeModel:
        def transcribe(self, audio, **kw):
            return [FakeSegment()], type("I", (), {"language": "en"})()

    engine = ASREngine()
    engine._model = FakeModel()
    engine.feed_audio(np.zeros(1600, dtype=np.float32))
    out = engine.transcribe_final(locale="en")
    assert out.text == "local result"
    assert out.language == "en"
    assert out.is_partial is False


def test_asr_empty_local_result_stays_empty() -> None:
    class FakeModel:
        def transcribe(self, audio, **kw):
            return [], type("I", (), {"language": "lg"})()

    engine = ASREngine()
    engine._model = FakeModel()
    engine.feed_audio(np.zeros(1600, dtype=np.float32))
    out = engine.transcribe_final(locale="lg")
    assert out.text == ""
    assert out.language == "lg"
    assert not hasattr(engine, "_transcribe_cloud")


@pytest.mark.asyncio
async def test_tts_streams_stub_and_supports_barge_in() -> None:
    engine = TTSEngine()
    assert not hasattr(engine, "_synthesize_cloud")
    chunks = []
    async for chunk in engine.synthesize_stream("Patient screening ready", TTSConfig(locale="lg")):
        chunks.append(chunk)
        engine.cancel()
    assert len(chunks) == 1
    assert engine.is_speaking is False


@pytest.mark.asyncio
async def test_health_ready_omits_sunbird_accounts(monkeypatch) -> None:
    monkeypatch.setattr(type(health.model_service), "is_loaded", property(lambda self: True))
    monkeypatch.setattr(health.settings.database, "enabled", False)
    payload = await health.readiness()
    assert payload["status"] == "ready"
    assert "sunbird_accounts" not in payload
    assert list(payload["circuit_breakers"].keys()) == ["local_gguf"]
