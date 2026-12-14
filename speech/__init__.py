"""VoxType speech recognition, model management, and language detection package."""

from speech.language_detector import LanguageDetector, LanguageInfo
from speech.model_manager import DeviceCapability, ModelStatus, WhisperModelManager
from speech.speech_engine import (
    InvalidAudioError,
    ModelNotFoundError,
    ModelNotLoadedError,
    SpeechEngine,
    SpeechEngineError,
    TranscriptionCancelledError,
)
from speech.transcription_result import TranscriptionResult, TranscriptionSegment
from speech.whisper_engine import FasterWhisperEngine

__all__ = [
    "DeviceCapability",
    "FasterWhisperEngine",
    "InvalidAudioError",
    "LanguageDetector",
    "LanguageInfo",
    "ModelNotFoundError",
    "ModelNotLoadedError",
    "ModelStatus",
    "SpeechEngine",
    "SpeechEngineError",
    "TranscriptionCancelledError",
    "TranscriptionResult",
    "TranscriptionSegment",
    "WhisperModelManager",
]
