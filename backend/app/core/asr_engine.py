"""Local speech recognition engine supporting whisper.cpp (GGML/GGUF) and faster-whisper."""

from __future__ import annotations

import logging
import math
import numbers
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)
_PARTIAL_WINDOW_SAMPLES = 6 * 16000
_CLINICAL_INITIAL_PROMPT = (
    "Retinal ophthalmology screening: diabetic retinopathy, proliferative diabetic retinopathy, "
    "macular edema, optic disc cupping, central retinal artery occlusion, retinal vein occlusion, "
    "glaucoma, cataract, drusen, ophthalmologist."
)

WhisperCppModel: Any = None
_pywhispercpp_available = False
try:
    from pywhispercpp.model import Model as WhisperCppModel

    _pywhispercpp_available = True
except ImportError:
    pass

WhisperModel: Any = None
_faster_whisper_available = False
try:
    from faster_whisper import WhisperModel

    _faster_whisper_available = True
except ImportError:
    pass


@dataclass
class TranscriptionResult:
    """Result of ASR transcription."""

    text: str
    language: str = "en"
    confidence: float = 0.0
    duration_ms: float = 0.0
    is_partial: bool = False
    segments: list[dict] = None
    available: bool = True
    backend: str = "stub"
    error: Optional[str] = None

    def __post_init__(self):
        if self.segments is None:
            self.segments = []


class ASREngine:
    """Local ASR engine using whisper.cpp GGML/GGUF models or faster-whisper."""

    def __init__(
        self,
        model_size: str = "ggml-base-q5_1",
        model_path: Optional[str] = "models/voice/ggml-base-q5_1.bin",
        device: str = "cpu",
        compute_type: str = "int8",
        language: Optional[str] = "en",
        locale: str = "en",
        backend: str = "whisper_cpp",
        max_audio_seconds: float = 30.0,
    ):
        self._model_size = model_size
        self._model_path = model_path
        self._device = device
        self._compute_type = compute_type
        self._language = language
        self._locale = locale
        self._preferred_backend = (backend or "whisper_cpp").lower()
        self._max_samples = max(16000, int(max_audio_seconds * 16000))
        self._backend_name = "stub"
        self._model: Any = None
        self._model_lock = threading.Lock()
        self._audio_buffer: list[np.ndarray] = []
        self._buffered_samples = 0

    def fork_for_session(self, locale: str) -> "ASREngine":
        """Create a per-session ASR engine with isolated buffers sharing the loaded model."""
        clone = ASREngine(
            model_size=self._model_size,
            model_path=self._model_path,
            device=self._device,
            compute_type=self._compute_type,
            language=self._language,
            locale=locale,
            backend=self._preferred_backend,
            max_audio_seconds=self._max_samples / 16000.0,
        )
        clone._model = self._model
        clone._backend_name = self._backend_name
        clone._model_lock = self._model_lock
        return clone

    def initialize(self) -> None:
        order = self._backend_order()
        for candidate in order:
            if candidate == "whisper_cpp" and self._try_load_whisper_cpp():
                return
            if candidate == "faster_whisper" and self._try_load_faster_whisper():
                return

        logger.warning(
            "No local ASR backend loaded (tried=%s, model_path=%s) — running in stub mode",
            order,
            self._model_path,
        )

    def _backend_order(self) -> list[str]:
        if self._preferred_backend == "faster_whisper":
            return ["faster_whisper", "whisper_cpp"]
        return ["whisper_cpp", "faster_whisper"]

    def _try_load_whisper_cpp(self) -> bool:
        if not _pywhispercpp_available or WhisperCppModel is None:
            return False
        if not self._model_path or not Path(self._model_path).is_file():
            logger.debug("whisper.cpp model file not found at %s", self._model_path)
            return False
        try:
            self._model = WhisperCppModel(
                str(self._model_path),
                redirect_whispercpp_logs_to=os.devnull,
                n_threads=4,
            )
            self._backend_name = "whisper_cpp"
            logger.info("whisper.cpp ASR loaded: %s", self._model_path)
            return True
        except Exception as exc:
            logger.error("Failed to load whisper.cpp model at %s: %s", self._model_path, exc)
            return False

    def _try_load_faster_whisper(self) -> bool:
        if not _faster_whisper_available or WhisperModel is None:
            return False
        model_source = self._model_path or self._model_size
        if (
            model_source
            and (model_source.endswith(".bin") or model_source.endswith(".gguf"))
            and Path(model_source).is_file()
        ):
            return False
        try:
            self._model = WhisperModel(
                model_source,
                device=self._device,
                compute_type=self._compute_type,
            )
            self._backend_name = "faster_whisper"
            logger.info(
                "faster-whisper ASR loaded: model=%s device=%s compute=%s",
                model_source,
                self._device,
                self._compute_type,
            )
            return True
        except Exception as exc:
            logger.error("Failed to load faster-whisper model: %s", exc)
            return False

    def feed_audio(self, audio_chunk: np.ndarray) -> None:
        arr = np.asarray(audio_chunk, dtype=np.float32)
        if arr.size == 0:
            return
        self._audio_buffer.append(arr)
        self._buffered_samples += arr.size
        while self._buffered_samples > self._max_samples and len(self._audio_buffer) > 1:
            removed = self._audio_buffer.pop(0)
            self._buffered_samples -= removed.size

    def transcribe_partial(self, locale: Optional[str] = None) -> Optional[TranscriptionResult]:
        if not self._audio_buffer:
            return None
        audio = np.concatenate(self._audio_buffer)
        if len(audio) / 16000 < 0.5:
            return None
        window = audio[-_PARTIAL_WINDOW_SAMPLES:] if audio.size > _PARTIAL_WINDOW_SAMPLES else audio
        return self._transcribe(window, is_partial=True, locale=locale)

    def transcribe_final(self, locale: Optional[str] = None) -> TranscriptionResult:
        if not self._audio_buffer:
            return TranscriptionResult(
                text="",
                language=locale or self._locale or "en",
                is_partial=False,
                available=self.is_available,
                backend=self._backend_name,
            )
        audio = np.concatenate(self._audio_buffer)
        self.reset()
        return self._transcribe(audio, is_partial=False, locale=locale)

    def transcribe_array(
        self, audio: np.ndarray, locale: Optional[str] = None
    ) -> TranscriptionResult:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.size == 0:
            return TranscriptionResult(
                text="",
                language=locale or self._locale or "en",
                is_partial=False,
                available=self.is_available,
                backend=self._backend_name,
            )
        return self._transcribe(arr, is_partial=False, locale=locale)

    def _effective_language(self, locale: Optional[str]) -> Optional[str]:
        if locale:
            tag = locale.split("-")[0].lower().strip()
            if tag:
                return tag
        return self._language

    def _transcribe(
        self, audio: np.ndarray, is_partial: bool = False, locale: Optional[str] = None
    ) -> TranscriptionResult:
        t0 = time.perf_counter()
        target_lang = self._effective_language(locale)
        fallback_lang = target_lang or self._locale or "en"

        if self._model is None:
            return TranscriptionResult(
                text="",
                language=fallback_lang,
                is_partial=is_partial,
                duration_ms=(time.perf_counter() - t0) * 1000,
                available=False,
                backend="stub",
            )

        try:
            if self._backend_name == "whisper_cpp":
                return self._transcribe_whisper_cpp(audio, is_partial, target_lang, t0)
            return self._transcribe_faster_whisper(audio, is_partial, target_lang, t0)
        except Exception as exc:
            logger.error("Transcription failed (%s): %s", self._backend_name, exc)
            return TranscriptionResult(
                text="",
                language=fallback_lang,
                is_partial=is_partial,
                duration_ms=(time.perf_counter() - t0) * 1000,
                available=True,
                backend=self._backend_name,
                error=type(exc).__name__,
            )

    def _transcribe_whisper_cpp(
        self,
        audio: np.ndarray,
        is_partial: bool,
        language: Optional[str],
        t0: float,
    ) -> TranscriptionResult:
        kwargs: dict[str, object] = {"extract_probability": True}
        if language:
            kwargs["language"] = language
        if language in (None, "en"):
            kwargs["initial_prompt"] = _CLINICAL_INITIAL_PROMPT
        with self._model_lock:
            segments = self._model.transcribe(np.asarray(audio, dtype=np.float32), **kwargs)

        text_parts: list[str] = []
        segment_data: list[dict] = []
        probs: list[float] = []
        for seg in segments:
            text = str(getattr(seg, "text", "")).strip()
            if not text:
                continue
            prob = getattr(seg, "probability", None)
            safe_prob = (
                float(prob)
                if isinstance(prob, numbers.Real)
                and not isinstance(prob, bool)
                and math.isfinite(prob)
                else None
            )
            if safe_prob is not None:
                probs.append(safe_prob)
            text_parts.append(text)
            segment_data.append(
                {
                    "start": float(getattr(seg, "t0", 0)) / 100.0,
                    "end": float(getattr(seg, "t1", 0)) / 100.0,
                    "text": text,
                    "probability": safe_prob,
                }
            )

        avg_conf = sum(probs) / len(probs) if probs else 0.0
        if not math.isfinite(avg_conf):
            avg_conf = 0.0
        return TranscriptionResult(
            text=" ".join(text_parts),
            language=language or self._locale or "en",
            confidence=avg_conf,
            duration_ms=(time.perf_counter() - t0) * 1000,
            is_partial=is_partial,
            segments=segment_data,
            available=True,
            backend="whisper_cpp",
        )

    def _transcribe_faster_whisper(
        self,
        audio: np.ndarray,
        is_partial: bool,
        language: Optional[str],
        t0: float,
    ) -> TranscriptionResult:
        with self._model_lock:
            segments, info = self._model.transcribe(
                audio,
                language=language,
                beam_size=1 if is_partial else 5,
                best_of=1 if is_partial else 3,
                vad_filter=True,
                vad_parameters=dict(
                    min_silence_duration_ms=500,
                    speech_pad_ms=200,
                ),
            )
            seg_list = list(segments)

        text_parts: list[str] = []
        segment_data: list[dict] = []
        total_confidence = 0.0
        for seg in seg_list:
            text = seg.text.strip()
            text_parts.append(text)
            segment_data.append(
                {
                    "start": seg.start,
                    "end": seg.end,
                    "text": text,
                    "avg_logprob": seg.avg_logprob,
                }
            )
            total_confidence += float(np.exp(seg.avg_logprob))

        avg_confidence = total_confidence / max(len(seg_list), 1)
        if not math.isfinite(avg_confidence):
            avg_confidence = 0.0
        detected_lang = getattr(info, "language", None) if info else language
        return TranscriptionResult(
            text=" ".join(text_parts),
            language=detected_lang or language or self._locale or "en",
            confidence=avg_confidence,
            duration_ms=(time.perf_counter() - t0) * 1000,
            is_partial=is_partial,
            segments=segment_data,
            available=True,
            backend="faster_whisper",
        )

    def reset(self) -> None:
        self._audio_buffer.clear()
        self._buffered_samples = 0

    @property
    def is_available(self) -> bool:
        return self._model is not None

    @property
    def backend_name(self) -> str:
        return self._backend_name if self._model is not None else "stub"

    @property
    def model_source(self) -> str:
        return Path(str(self._model_path or self._model_size)).name
