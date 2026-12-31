"""Voice processing pipeline orchestrating VAD, local ASR, and local TTS."""

from __future__ import annotations

import asyncio
import io
import logging
import threading
import time
import wave
from pathlib import Path
from typing import Any, AsyncIterator, Optional

import numpy as np

from backend.app.core.asr_engine import ASREngine
from backend.app.core.tts_engine import TTSConfig, TTSEngine
from backend.app.core.vad_engine import VADEngine
from backend.app.core.voice_screening_session import VoiceScreeningSession

logger = logging.getLogger(__name__)

_TARGET_SAMPLE_RATE = 16000
_MAX_AUDIO_SECONDS = 120
_MIN_WAV_RATE = 1000
_MAX_WAV_RATE = 192000
_MAX_WAV_CHANNELS = 8
_init_lock = threading.Lock()


class VoiceEvent:
    """Event emitted by the voice pipeline to the WebSocket."""

    def __init__(
        self,
        event_type: str,
        data: Optional[str] = None,
        error: Optional[str] = None,
        **kwargs,
    ):
        self.type = event_type
        self.data = data
        self.error = error
        self.timestamp = time.time()
        self.extra = kwargs

    def to_dict(self) -> dict:
        d = {"type": self.type, "timestamp": self.timestamp}
        if self.data is not None:
            d["data"] = self.data
        if self.error is not None:
            d["error"] = self.error
        d.update(self.extra)
        return d


def normalize_locale(language: str) -> str:
    """Normalize a UI language tag (e.g. ``en-ug``) to a bare locale (``en``)."""
    return (language or "en").split("-")[0].lower()


def _resample_linear(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    duration = samples.size / float(src_rate)
    if duration > _MAX_AUDIO_SECONDS:
        raise ValueError(f"Audio duration exceeds {_MAX_AUDIO_SECONDS}s limit.")
    target_len = max(1, int(round(duration * dst_rate)))
    if target_len > dst_rate * _MAX_AUDIO_SECONDS:
        raise ValueError(f"Resampled audio exceeds {_MAX_AUDIO_SECONDS}s limit.")
    x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def decode_audio_bytes(
    raw_bytes: bytes, target_rate: int = _TARGET_SAMPLE_RATE
) -> tuple[np.ndarray, bytes]:
    """Decode WAV or raw PCM16 bytes into mono float32 samples and PCM16 bytes."""
    if not raw_bytes:
        return np.zeros(0, dtype=np.float32), b""

    if raw_bytes[:4] == b"RIFF":
        if len(raw_bytes) < 44:
            raise ValueError("Truncated WAV header.")
        try:
            with wave.open(io.BytesIO(raw_bytes), "rb") as wav_in:
                channels = wav_in.getnchannels()
                sample_width = wav_in.getsampwidth()
                sample_rate = wav_in.getframerate()
                nframes = wav_in.getnframes()
                if channels < 1 or channels > _MAX_WAV_CHANNELS:
                    raise ValueError(f"Unsupported channel count: {channels}")
                if sample_rate < _MIN_WAV_RATE or sample_rate > _MAX_WAV_RATE:
                    raise ValueError(f"Unsupported sample rate: {sample_rate}")
                if sample_width not in (1, 2):
                    raise ValueError(f"Unsupported WAV sample width: {sample_width}")
                if nframes / float(sample_rate) > _MAX_AUDIO_SECONDS:
                    raise ValueError(f"Audio duration exceeds {_MAX_AUDIO_SECONDS}s limit.")
                frames = wav_in.readframes(nframes)
            if sample_width == 2:
                audio_i16 = np.frombuffer(frames[: len(frames) & ~1], dtype=np.int16)
                if channels > 1:
                    usable = (audio_i16.size // channels) * channels
                    audio_f32 = (
                        audio_i16[:usable].reshape(-1, channels).mean(axis=1).astype(np.float32)
                        / 32768.0
                    )
                else:
                    audio_f32 = audio_i16.astype(np.float32) / 32768.0
            else:
                audio_u8 = np.frombuffer(frames, dtype=np.uint8)
                audio_f32 = (audio_u8.astype(np.float32) - 128.0) / 128.0
                if channels > 1:
                    usable = (audio_f32.size // channels) * channels
                    audio_f32 = audio_f32[:usable].reshape(-1, channels).mean(axis=1)
            audio_f32 = _resample_linear(audio_f32, sample_rate, target_rate)
            pcm16 = (np.clip(audio_f32, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
            return audio_f32, pcm16
        except wave.Error as exc:
            raise ValueError(f"Invalid WAV payload: {exc}") from exc

    aligned_len = len(raw_bytes) & ~1
    if aligned_len == 0:
        return np.zeros(0, dtype=np.float32), b""
    pcm16 = raw_bytes[:aligned_len]
    audio_f32 = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
    if audio_f32.size > _TARGET_SAMPLE_RATE * _MAX_AUDIO_SECONDS:
        raise ValueError(f"Audio duration exceeds {_MAX_AUDIO_SECONDS}s limit.")
    return audio_f32, pcm16


class VoicePipeline:
    """Orchestrates VAD -> ASR -> TTS for a single voice session."""

    def __init__(
        self,
        vad: VADEngine,
        asr: ASREngine,
        tts: TTSEngine,
        session: VoiceScreeningSession,
    ):
        self.vad = vad
        self.asr = asr
        self.tts = tts
        self.session = session
        self._tts_task: Optional[asyncio.Task] = None
        self._last_partial_at: float = 0.0
        self._partial_interval_s: float = 1.0
        self._partial_running: bool = False

    async def process_audio_chunk(self, chunk: bytes) -> list[VoiceEvent]:
        events: list[VoiceEvent] = []
        try:
            audio_np, pcm16 = decode_audio_bytes(chunk)
        except ValueError as exc:
            events.append(VoiceEvent("error", error=str(exc)))
            return events
        if not pcm16:
            return events

        vad_events = self.vad.process_chunk(pcm16)
        locale = normalize_locale(self.session.language)

        for ve in vad_events:
            if ve.event_type == "speech_start":
                events.append(VoiceEvent("vad_speech_start"))
                if self.session.barge_in_enabled and self.tts.is_speaking:
                    self.tts.cancel()
                    events.append(VoiceEvent("response_end", data="barge_in"))
            elif ve.event_type == "speech_end":
                events.append(VoiceEvent("vad_speech_end"))
                result = await asyncio.to_thread(self.asr.transcribe_final, locale)
                if not result.available:
                    events.append(VoiceEvent("error", error="Local ASR model not loaded"))
                elif result.text.strip():
                    events.append(
                        VoiceEvent(
                            "transcription",
                            data=result.text,
                            language=result.language,
                            confidence=result.confidence,
                            backend=result.backend,
                        )
                    )
                    self.session.add_transcript(result.text, result.duration_ms)

        self.asr.feed_audio(audio_np)

        now = time.monotonic()
        if not self._partial_running and (now - self._last_partial_at) >= self._partial_interval_s:
            self._partial_running = True
            self._last_partial_at = now
            try:
                partial = await asyncio.to_thread(self.asr.transcribe_partial, locale)
            finally:
                self._partial_running = False
            if partial and partial.available and partial.text.strip():
                events.append(VoiceEvent("partial_transcription", data=partial.text))

        return events

    async def handle_audio_end(self) -> list[VoiceEvent]:
        events: list[VoiceEvent] = []
        self._last_partial_at = 0.0
        locale = normalize_locale(self.session.language)
        result = await asyncio.to_thread(self.asr.transcribe_final, locale)
        if not result.available:
            events.append(VoiceEvent("error", error="Local ASR model not loaded"))
            return events
        if result.text.strip():
            events.append(
                VoiceEvent(
                    "transcription",
                    data=result.text,
                    language=result.language,
                    confidence=result.confidence,
                    backend=result.backend,
                )
            )
            self.session.add_transcript(result.text, result.duration_ms)
        return events

    async def generate_response(self, text: str) -> AsyncIterator[VoiceEvent | bytes]:
        tts_config = TTSConfig(
            language=self.session.language,
            speech_rate=self.session.speech_rate,
            sample_rate=self.tts.sample_rate,
            locale=normalize_locale(self.session.language),
        )

        t0 = time.perf_counter()
        pcm, out_rate = await asyncio.to_thread(self.tts.synthesize_pcm, text, tts_config)
        yield VoiceEvent(
            "response_start",
            sample_rate=out_rate,
            backend=self.tts.backend_name,
        )
        yield VoiceEvent("response_chunk", data=text)

        if pcm:
            async for audio_chunk in self.tts.stream_pcm(pcm, out_rate, tts_config):
                yield audio_chunk
        elif not self.tts.is_available:
            async for audio_chunk in self.tts.synthesize_stream(text, tts_config):
                yield audio_chunk

        self.session.total_tts_ms += (time.perf_counter() - t0) * 1000
        if not self.tts._cancelled:
            yield VoiceEvent("response_end")

    def reset(self) -> None:
        self._last_partial_at = 0.0
        self._partial_running = False
        self.vad.reset()
        self.asr.reset()


_global_vad: Optional[VADEngine] = None
_global_asr: Optional[ASREngine] = None
_global_tts: Optional[TTSEngine] = None


def init_voice_pipeline(settings: Optional[Any] = None, preserve_existing: bool = False) -> None:
    """Initialize shared voice engines once at startup or first use."""
    global _global_vad, _global_asr, _global_tts

    from backend.app.core.config import settings as app_settings

    cfg = settings or app_settings.voice_first
    with _init_lock:
        if not (preserve_existing and _global_vad is not None):
            vad = VADEngine(sensitivity=cfg.vad_sensitivity)
            vad.initialize()
            _global_vad = vad

        if not (preserve_existing and _global_asr is not None):
            asr = ASREngine(
                model_size=cfg.asr_model,
                model_path=cfg.asr_model_path or None,
                language=normalize_locale(cfg.default_language),
                locale=normalize_locale(cfg.default_language),
                backend=cfg.asr_backend,
                max_audio_seconds=cfg.max_recording_seconds,
            )
            asr.initialize()
            _global_asr = asr

        if not (preserve_existing and _global_tts is not None):
            tts = TTSEngine(
                model_path=cfg.tts_model_path,
                gguf_url=cfg.tts_gguf_url,
                engine=cfg.tts_engine,
            )
            tts.initialize()
            _global_tts = tts

    logger.info(
        "Voice pipeline initialized (asr=%s loaded=%s, tts=%s loaded=%s)",
        _global_asr.backend_name if _global_asr else "none",
        _global_asr.is_available if _global_asr else False,
        _global_tts.backend_name if _global_tts else "none",
        _global_tts.is_available if _global_tts else False,
    )


def shutdown_voice_pipeline() -> None:
    if _global_tts is not None:
        _global_tts.close()


def get_voice_engines() -> tuple[ASREngine, TTSEngine]:
    if _global_asr is None or _global_tts is None:
        init_voice_pipeline(preserve_existing=True)
    assert _global_asr is not None and _global_tts is not None
    return _global_asr, _global_tts


def get_voice_status() -> dict[str, Any]:
    from backend.app.core.config import settings as app_settings

    cfg = app_settings.voice_first
    asr_loaded = bool(_global_asr and _global_asr.is_available)
    tts_loaded = bool(_global_tts and _global_tts.is_available)
    return {
        "enabled": bool(cfg.enabled),
        "asr_backend": _global_asr.backend_name if _global_asr else "uninitialized",
        "asr_loaded": asr_loaded,
        "asr_model": Path(cfg.asr_model_path or cfg.asr_model).name,
        "tts_backend": _global_tts.backend_name if _global_tts else "uninitialized",
        "tts_loaded": tts_loaded,
        "tts_model": (
            "gguf_tts"
            if (_global_tts and _global_tts.backend_name == "gguf_tts")
            else Path(cfg.tts_model_path).name
        ),
        "tts_sample_rate": _global_tts.sample_rate if _global_tts else 22050,
        "vad_ready": _global_vad is not None,
    }


def create_pipeline(session: VoiceScreeningSession) -> VoicePipeline:
    """Create a VoicePipeline with per-session buffers sharing loaded model handles."""
    if _global_vad is None or _global_asr is None or _global_tts is None:
        init_voice_pipeline(preserve_existing=True)
    assert _global_vad is not None and _global_asr is not None and _global_tts is not None

    return VoicePipeline(
        vad=_global_vad.fork_for_session(),
        asr=_global_asr.fork_for_session(normalize_locale(session.language)),
        tts=_global_tts.fork_for_session(),
        session=session,
    )
