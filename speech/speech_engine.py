"""Abstract SpeechEngine interface and shared speech recognition exceptions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from speech.transcription_result import TranscriptionResult


class SpeechEngineError(RuntimeError):
    """Base exception for speech engine loading and transcription errors."""


class ModelNotFoundError(SpeechEngineError):
    """Raised when the requested local speech model has not been downloaded yet."""


class ModelNotLoadedError(SpeechEngineError):
    """Raised when transcription is attempted without a loaded model."""


class InvalidAudioError(SpeechEngineError):
    """Raised when input audio data is malformed or unusable."""


class TranscriptionCancelledError(SpeechEngineError):
    """Raised when an in-progress transcription is cancelled by the user."""


class SpeechEngine(ABC):
    """Replaceable speech-to-text engine interface."""

    @property
    @abstractmethod
    def engine_name(self) -> str:
        """Human-readable engine identifier."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Return True if a model is currently loaded and ready."""

    @property
    @abstractmethod
    def loaded_model_name(self) -> Optional[str]:
        """Return the currently loaded model identifier, if any."""

    @abstractmethod
    def load_model(
        self,
        model_name: str,
        *,
        device: str = "auto",
        compute_type: str = "auto",
        local_files_only: bool = True,
        low_resource_mode: bool = False,
    ) -> None:
        """Load the requested speech recognition model into memory."""

    @abstractmethod
    def unload_model(self) -> None:
        """Release model resources from memory."""

    @abstractmethod
    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        *,
        language: Optional[str] = None,
        language_mode: str = "auto",
        low_resource_mode: bool = False,
    ) -> TranscriptionResult:
        """Transcribe 1D mono audio into a structured `TranscriptionResult`."""

    @abstractmethod
    def cancel(self) -> None:
        """Request cancellation of the active transcription pass, if supported."""
