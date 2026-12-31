"""Local Text-to-Speech engine supporting Piper ONNX voices and optional llama.cpp GGUF TTS."""

from __future__ import annotations

import asyncio
import io
import logging
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Optional

import httpx
import numpy as np

logger = logging.getLogger(__name__)

PiperVoice: Any = None
_SynthesisConfig: Any = None
_piper_available = False
try:
    from piper_tts import PiperVoice
    from piper_tts import SynthesisConfig as _SynthesisConfig

    _piper_available = True
except ImportError:
    try:
        from piper import PiperVoice

        try:
            from piper import SynthesisConfig as _SynthesisConfig
        except ImportError:
            pass
        _piper_available = True
    except ImportError:
        pass


@dataclass
class TTSConfig:
    """TTS synthesis configuration."""

    language: str = "en-ug"
    speech_rate: float = 1.0
    sample_rate: int = 22050
    audio_format: str = "pcm16"
    chunk_size_samples: int = 4096
    locale: str = "en"
    voice_id: str = "default"


def pcm16_to_wav(pcm_bytes: bytes, sample_rate: int) -> bytes:
    """Wrap raw mono 16-bit PCM frames into a RIFF WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(int(sample_rate))
        wav_file.writeframes(pcm_bytes)
    return buf.getvalue()


def _normalize_speech_url(raw_url: str) -> str:
    base = raw_url.strip().rstrip("/")
    if base.endswith("/v1/audio/speech"):
        return base
    if base.endswith("/audio/speech"):
        return base
    if base.endswith("/v1"):
        return f"{base}/audio/speech"
    return f"{base}/v1/audio/speech"


class TTSEngine:
    """Local Piper TTS engine with optional local GGUF TTS server fallback.

    Parameters
    ----------
    model_path : str
        Path to local Piper ``.onnx`` voice model (matching ``.onnx.json`` beside it).
    config_path : str | None
        Optional explicit path to Piper config JSON.
    sample_rate : int
        Default PCM16 output sample rate.
    gguf_url : str
        Optional local OpenAI-compatible server base URL (with or without ``/v1``).
    engine : str
        Preferred engine: ``"piper"``, ``"gguf_tts"``, or ``"auto"``.
    """

    def __init__(
        self,
        model_path: str = "models/voice/en_US-lessac-medium.onnx",
        config_path: Optional[str] = None,
        sample_rate: int = 22050,
        gguf_url: str = "",
        engine: str = "piper",
    ):
        self._model_path = model_path
        self._config_path = config_path
        self._sample_rate = sample_rate
        self._gguf_url = gguf_url.strip().rstrip("/")
        self._preferred_engine = (engine or "piper").lower()
        self._voice: Any = None
        self._voice_lock = threading.Lock()
        self._http_client_ref: list[Optional[httpx.Client]] = [None]
        self._backend_name = "stub"
        self._is_speaking = False
        self._cancelled = False

    def fork_for_session(self) -> "TTSEngine":
        """Create a per-session TTS engine sharing the loaded voice handle, client, and lock."""
        clone = TTSEngine(
            model_path=self._model_path,
            config_path=self._config_path,
            sample_rate=self._sample_rate,
            gguf_url=self._gguf_url,
            engine=self._preferred_engine,
        )
        clone._voice = self._voice
        clone._voice_lock = self._voice_lock
        clone._http_client_ref = self._http_client_ref
        clone._backend_name = self._backend_name
        return clone

    def initialize(self) -> None:
        if self._preferred_engine == "gguf_tts" and self._gguf_url:
            self._backend_name = "gguf_tts"
            logger.info("Configured local GGUF TTS endpoint: %s", self._gguf_url)
            return

        if _piper_available and PiperVoice is not None:
            model_path = Path(self._model_path)
            if model_path.is_file():
                try:
                    if self._config_path and Path(self._config_path).is_file():
                        self._voice = PiperVoice.load(str(model_path), str(self._config_path))
                    else:
                        self._voice = PiperVoice.load(str(model_path))
                    cfg = getattr(self._voice, "config", None)
                    sr = getattr(cfg, "sample_rate", None)
                    if isinstance(sr, int) and sr > 0:
                        self._sample_rate = sr
                    self._backend_name = "piper"
                    logger.info("Piper TTS loaded: %s (%d Hz)", model_path, self._sample_rate)
                    return
                except Exception as exc:
                    logger.error("Failed to load Piper TTS at %s: %s", model_path, exc)
            else:
                logger.warning("Piper voice model not found at %s", model_path)
        else:
            logger.warning("piper-tts not installed — TTS falling back to GGUF server or stub")

        if self._gguf_url:
            self._backend_name = "gguf_tts"
            logger.info("Configured local GGUF TTS endpoint: %s", self._gguf_url)

    def synthesize_pcm(self, text: str, config: Optional[TTSConfig] = None) -> tuple[bytes, int]:
        cfg = config or TTSConfig(sample_rate=self._sample_rate)
        return self._synthesize_full(text, cfg)

    def synthesize_wav_strict(
        self, text: str, config: Optional[TTSConfig] = None
    ) -> tuple[bytes, int]:
        cfg = config or TTSConfig(sample_rate=self._sample_rate)
        pcm, out_rate = self._synthesize_full(text, cfg)
        if not pcm:
            raise RuntimeError("Local TTS synthesis produced no audio.")
        return pcm16_to_wav(pcm, out_rate), out_rate

    async def stream_pcm(
        self,
        audio_data: bytes,
        out_rate: int,
        config: Optional[TTSConfig] = None,
    ) -> AsyncIterator[bytes]:
        cfg = config or TTSConfig(sample_rate=out_rate or self._sample_rate)
        self._is_speaking = True
        self._cancelled = False
        try:
            chunk_size = cfg.chunk_size_samples * 2
            offset = 0
            rate = out_rate or self._sample_rate
            while offset < len(audio_data) and not self._cancelled:
                end = min(offset + chunk_size, len(audio_data))
                chunk_len = end - offset
                yield audio_data[offset:end]
                offset = end
                await asyncio.sleep(chunk_len / (rate * 2))
        finally:
            self._is_speaking = False

    async def synthesize_stream(
        self, text: str, config: Optional[TTSConfig] = None
    ) -> AsyncIterator[bytes]:
        cfg = config or TTSConfig(sample_rate=self._sample_rate)
        audio_data, out_rate = await asyncio.to_thread(self._synthesize_full, text, cfg)
        if not audio_data:
            self._is_speaking = True
            self._cancelled = False
            try:
                for chunk in self._generate_stub_audio(text, cfg):
                    if self._cancelled:
                        break
                    yield chunk
                    await asyncio.sleep(0.01)
            finally:
                self._is_speaking = False
            return
        async for chunk in self.stream_pcm(audio_data, out_rate, cfg):
            yield chunk

    def synthesize_wav_bytes(self, text: str, config: Optional[TTSConfig] = None) -> bytes:
        cfg = config or TTSConfig(sample_rate=self._sample_rate)
        pcm, out_rate = self._synthesize_full(text, cfg)
        if not pcm:
            pcm = b"".join(self._generate_stub_audio(text, cfg))
        return pcm16_to_wav(pcm, out_rate)

    def _synthesize_full(self, text: str, cfg: TTSConfig) -> tuple[bytes, int]:
        if not text.strip():
            return b"", self._sample_rate
        if self._preferred_engine == "gguf_tts" and self._gguf_url:
            pcm, sr = self._synthesize_gguf_server(text, cfg)
            if pcm:
                return pcm, sr
        if self._voice is not None:
            pcm, sr = self._synthesize_piper(text, cfg)
            if pcm:
                return pcm, sr
        if self._gguf_url:
            return self._synthesize_gguf_server(text, cfg)
        return b"", self._sample_rate

    def _synthesize_piper(self, text: str, cfg: TTSConfig) -> tuple[bytes, int]:
        length_scale = 1.0 / max(cfg.speech_rate, 0.5)
        out_rate = self._sample_rate
        try:
            with self._voice_lock:
                if hasattr(self._voice, "synthesize"):
                    if _SynthesisConfig is not None:
                        syn_cfg = _SynthesisConfig(length_scale=length_scale)
                        chunks = list(self._voice.synthesize(text, syn_config=syn_cfg))
                    else:
                        chunks = list(self._voice.synthesize(text))
                    pcm_parts: list[bytes] = []
                    for chunk in chunks:
                        if isinstance(chunk, (bytes, bytearray)):
                            pcm_parts.append(bytes(chunk))
                            continue
                        raw = getattr(chunk, "audio_int16_bytes", None)
                        if isinstance(raw, (bytes, bytearray)):
                            pcm_parts.append(bytes(raw))
                        sr = getattr(chunk, "sample_rate", None)
                        if isinstance(sr, int) and sr > 0:
                            out_rate = sr
                    if pcm_parts:
                        return b"".join(pcm_parts), out_rate
                if hasattr(self._voice, "synthesize_wav"):
                    buf = io.BytesIO()
                    with wave.open(buf, "wb") as wav_out:
                        self._voice.synthesize_wav(text, wav_out)
                    with wave.open(io.BytesIO(buf.getvalue()), "rb") as wav_in:
                        return wav_in.readframes(wav_in.getnframes()), wav_in.getframerate()
                return b"", out_rate
        except Exception as exc:
            logger.error("Piper TTS synthesis failed: %s", exc)
            return b"", out_rate

    def _synthesize_gguf_server(self, text: str, cfg: TTSConfig) -> tuple[bytes, int]:
        url = _normalize_speech_url(self._gguf_url)
        try:
            with self._voice_lock:
                client = self._http_client_ref[0]
                if client is None or client.is_closed:
                    client = httpx.Client(timeout=30.0)
                    self._http_client_ref[0] = client
            resp = client.post(
                url,
                json={
                    "model": "tts-1",
                    "voice": cfg.voice_id,
                    "input": text,
                    "speed": max(0.5, min(2.0, float(cfg.speech_rate))),
                    "response_format": "wav",
                },
            )
            resp.raise_for_status()
            raw = resp.content
            if raw[:4] == b"RIFF" and len(raw) >= 44:
                with wave.open(io.BytesIO(raw), "rb") as wav_in:
                    channels = wav_in.getnchannels()
                    width = wav_in.getsampwidth()
                    sr = wav_in.getframerate()
                    frames = wav_in.readframes(wav_in.getnframes())
                if width != 2 or channels < 1 or sr <= 0:
                    raise ValueError(f"Unsupported TTS WAV format: ch={channels} w={width} sr={sr}")
                pcm_i16 = np.frombuffer(frames[: len(frames) & ~1], dtype=np.int16)
                if channels > 1:
                    usable = (pcm_i16.size // channels) * channels
                    pcm_i16 = pcm_i16[:usable].reshape(-1, channels).mean(axis=1).astype(np.int16)
                return pcm_i16.tobytes(), sr
            return raw[: len(raw) & ~1], self._sample_rate
        except Exception as exc:
            logger.error("Local GGUF TTS request failed (%s): %s", url, exc)
            return b"", self._sample_rate

    def _generate_stub_audio(self, text: str, cfg: TTSConfig) -> list[bytes]:
        word_count = max(len(text.split()), 1)
        duration_s = word_count * 0.15 / max(cfg.speech_rate, 0.5)
        total_samples = int(duration_s * self._sample_rate)

        chunks = []
        remaining = total_samples
        while remaining > 0:
            chunk_samples = min(remaining, cfg.chunk_size_samples)
            samples = np.zeros(chunk_samples, dtype=np.int16)
            chunks.append(samples.tobytes())
            remaining -= chunk_samples
        return chunks

    def cancel(self) -> None:
        if self._is_speaking:
            self._cancelled = True

    def close(self) -> None:
        with self._voice_lock:
            client = self._http_client_ref[0]
            if client is not None:
                try:
                    client.close()
                except Exception as exc:
                    logger.debug("TTS HTTP client close error: %s", exc)
                self._http_client_ref[0] = None

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    @property
    def is_available(self) -> bool:
        return self._voice is not None or bool(self._gguf_url)

    @property
    def backend_name(self) -> str:
        if self._preferred_engine == "gguf_tts" and self._gguf_url:
            return "gguf_tts"
        if self._voice is not None:
            return "piper"
        if self._gguf_url:
            return "gguf_tts"
        return "stub"

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def model_path(self) -> str:
        return self._gguf_url if self.backend_name == "gguf_tts" else Path(self._model_path).name
