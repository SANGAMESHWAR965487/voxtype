"""faster-whisper speech recognition engine implementation."""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Callable, Optional

from faster_whisper import WhisperModel
import numpy as np

from audio.audio_preprocessor import AudioPreprocessor
from speech.model_manager import WhisperModelManager
from speech.speech_engine import (
    InvalidAudioError,
    ModelNotFoundError,
    ModelNotLoadedError,
    SpeechEngine,
    SpeechEngineError,
    TranscriptionCancelledError,
)
from speech.transcription_result import TranscriptionResult, TranscriptionSegment
from utils.logging_manager import get_logger

logger = get_logger("speech.whisper_engine")

ModelFactory = Callable[..., Any]


class FasterWhisperEngine(SpeechEngine):
    """Local multilingual speech-to-text engine powered by faster-whisper."""

    def __init__(
        self,
        model_manager: Optional[WhisperModelManager] = None,
        model_factory: Optional[ModelFactory] = None,
    ) -> None:
        self._model_manager = model_manager or WhisperModelManager()
        self._model_factory: ModelFactory = model_factory or WhisperModel
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()

        self._model: Any = None
        self._loaded_model_name: Optional[str] = None
        self._device_used: str = "cpu"
        self._compute_type_used: str = "int8"

    @property
    def engine_name(self) -> str:
        return "faster-whisper"

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None

    @property
    def loaded_model_name(self) -> Optional[str]:
        with self._lock:
            return self._loaded_model_name

    @property
    def device_used(self) -> str:
        with self._lock:
            return self._device_used

    @property
    def compute_type_used(self) -> str:
        with self._lock:
            return self._compute_type_used

    def _resolve_device_and_compute(
        self,
        device: str,
        compute_type: str,
    ) -> tuple[str, str]:
        cap = self._model_manager.detect_best_device()
        resolved_device = cap.recommended_device if device == "auto" else device
        if compute_type == "auto":
            resolved_compute = "float16" if resolved_device == "cuda" else "int8"
        else:
            resolved_compute = compute_type
        return resolved_device, resolved_compute

    def load_model(
        self,
        model_name: str,
        *,
        device: str = "auto",
        compute_type: str = "auto",
        local_files_only: bool = True,
        low_resource_mode: bool = False,
    ) -> None:
        """Load and cache the requested Whisper model (reusing if already loaded)."""
        resolved_device, resolved_compute = self._resolve_device_and_compute(device, compute_type)

        with self._lock:
            if (
                self._model is not None
                and self._loaded_model_name == model_name
                and self._device_used == resolved_device
                and self._compute_type_used == resolved_compute
            ):
                logger.debug("Reusing cached Whisper model '%s' (%s/%s).", model_name, resolved_device, resolved_compute)
                return

        if local_files_only and not self._model_manager.is_model_downloaded(model_name):
            raise ModelNotFoundError(
                f"Whisper model '{model_name}' is not downloaded locally. "
                "Download it from AI Settings or Voice Typing first."
            )

        cpu_count = os.cpu_count() or 4
        cpu_threads = max(1, min(4, cpu_count // 2)) if low_resource_mode else min(8, cpu_count)

        t0 = time.perf_counter()
        loaded_model = None
        actual_device = resolved_device
        actual_compute = resolved_compute

        try:
            loaded_model = self._instantiate_model(
                model_name=model_name,
                device=resolved_device,
                compute_type=resolved_compute,
                local_files_only=local_files_only,
                cpu_threads=cpu_threads,
            )
        except Exception as exc:
            # If auto CUDA fails at runtime (e.g. missing cuBLAS/cuDNN DLLs), fall back to CPU INT8
            if resolved_device == "cuda" and device == "auto":
                logger.warning(
                    "CUDA Whisper model load failed (%s); falling back to CPU INT8.", exc
                )
                actual_device = "cpu"
                actual_compute = "int8"
                try:
                    loaded_model = self._instantiate_model(
                        model_name=model_name,
                        device="cpu",
                        compute_type="int8",
                        local_files_only=local_files_only,
                        cpu_threads=cpu_threads,
                    )
                except Exception as cpu_exc:
                    raise SpeechEngineError(
                        f"Failed to load Whisper model '{model_name}' on CPU fallback: {cpu_exc}"
                    ) from cpu_exc
            else:
                raise SpeechEngineError(
                    f"Failed to load Whisper model '{model_name}' ({resolved_device}/{resolved_compute}): {exc}"
                ) from exc

        elapsed = time.perf_counter() - t0
        with self._lock:
            self._model = loaded_model
            self._loaded_model_name = model_name
            self._device_used = actual_device
            self._compute_type_used = actual_compute

        logger.info(
            "Loaded Whisper model '%s' (%s/%s, threads=%d) in %.2fs",
            model_name,
            actual_device,
            actual_compute,
            cpu_threads,
            elapsed,
        )

    def _instantiate_model(
        self,
        *,
        model_name: str,
        device: str,
        compute_type: str,
        local_files_only: bool,
        cpu_threads: int,
    ) -> Any:
        local_path = self._model_manager.get_local_model_path(model_name)
        model_arg = str(local_path) if local_path is not None else model_name
        return self._model_factory(
            model_arg,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            local_files_only=local_files_only,
        )

    def unload_model(self) -> None:
        with self._lock:
            self._model = None
            self._loaded_model_name = None
        logger.info("Unloaded Whisper model from memory.")

    def cancel(self) -> None:
        self._cancel_event.set()

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        *,
        language: Optional[str] = None,
        language_mode: str = "auto",
        low_resource_mode: bool = False,
    ) -> TranscriptionResult:
        """Transcribe mono audio into Unicode text while preserving spoken language."""
        with self._lock:
            model = self._model
            model_name = self._loaded_model_name or "unknown"
            device_used = self._device_used
            compute_type = self._compute_type_used

        if model is None:
            raise ModelNotLoadedError("No Whisper model is currently loaded.")

        self._cancel_event.clear()
        audio_16k = self._validate_and_prepare_audio(audio, sample_rate)
        audio_duration = audio_16k.size / 16000.0

        # Handle empty, ultra-short, or pure digital silence cleanly without hallucination
        if audio_16k.size < 1600 or float(np.max(np.abs(audio_16k))) < 1e-5:
            return TranscriptionResult(
                text="",
                raw_text="",
                detected_language=language or "unknown",
                language_probability=0.0,
                language_mode=language_mode,
                segments=(),
                audio_duration_seconds=audio_duration,
                processing_time_seconds=0.0,
                model_name=model_name,
                device_used=device_used,
                compute_type=compute_type,
            )

        t0 = time.perf_counter()
        beam_size = 1 if low_resource_mode else 5
        try:
            segments_iter, info = model.transcribe(
                audio_16k,
                language=language,
                task="transcribe",
                beam_size=beam_size,
                vad_filter=False,
                condition_on_previous_text=True,
            )
            collected: list[TranscriptionSegment] = []
            text_parts: list[str] = []
            for seg in segments_iter:
                if self._cancel_event.is_set():
                    raise TranscriptionCancelledError("Transcription cancelled.")
                seg_text = str(getattr(seg, "text", "")).strip()
                if not seg_text:
                    continue
                collected.append(
                    TranscriptionSegment(
                        start=float(getattr(seg, "start", 0.0)),
                        end=float(getattr(seg, "end", 0.0)),
                        text=seg_text,
                        avg_logprob=float(getattr(seg, "avg_logprob", 0.0)),
                        no_speech_prob=float(getattr(seg, "no_speech_prob", 0.0)),
                    )
                )
                text_parts.append(seg_text)
        except TranscriptionCancelledError:
            raise
        except Exception as exc:
            logger.error("Whisper transcription failed: %s", exc)
            raise SpeechEngineError(f"Speech recognition failed: {exc}") from exc

        elapsed = time.perf_counter() - t0
        full_text = " ".join(text_parts).strip()
        detected_lang = str(getattr(info, "language", "") or language or "unknown")
        lang_prob = float(getattr(info, "language_probability", 0.0) or 0.0)

        logger.info(
            "Transcribed %.2fs audio in %.2fs (lang=%s %.0f%%, model=%s, words=%d)",
            audio_duration,
            elapsed,
            detected_lang,
            lang_prob * 100.0,
            model_name,
            len(full_text.split()) if full_text else 0,
        )

        return TranscriptionResult(
            text=full_text,
            raw_text=full_text,
            detected_language=detected_lang,
            language_probability=lang_prob,
            language_mode=language_mode,
            segments=tuple(collected),
            audio_duration_seconds=audio_duration,
            processing_time_seconds=elapsed,
            model_name=model_name,
            device_used=device_used,
            compute_type=compute_type,
        )

    @staticmethod
    def _validate_and_prepare_audio(audio: Any, sample_rate: int) -> np.ndarray:
        if audio is None:
            raise InvalidAudioError("Audio input cannot be None.")
        if sample_rate <= 0:
            raise InvalidAudioError(f"Invalid sample_rate: {sample_rate}")
        try:
            arr = np.asarray(audio, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise InvalidAudioError(f"Audio input could not be converted to float32: {exc}") from exc

        if arr.size == 0:
            return np.empty(0, dtype=np.float32)
        if arr.ndim > 2:
            raise InvalidAudioError(f"Expected 1D or 2D audio array, got {arr.ndim}D.")
        if not np.all(np.isfinite(arr)):
            raise InvalidAudioError("Audio input contains NaN or Inf values.")

        mono = AudioPreprocessor.to_mono(arr)
        if int(sample_rate) != AudioPreprocessor.TARGET_SAMPLE_RATE:
            mono = AudioPreprocessor.resample(mono, sample_rate, AudioPreprocessor.TARGET_SAMPLE_RATE)
        return np.clip(mono, -1.0, 1.0).astype(np.float32, copy=False)
