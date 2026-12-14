"""Data models for speech transcription output and segment metadata."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TranscriptionSegment:
    """Single timed transcription segment returned by a speech engine."""

    start: float
    end: float
    text: str
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0


@dataclass(frozen=True)
class TranscriptionResult:
    """Structured multilingual output from a speech recognition pass."""

    text: str
    raw_text: str
    detected_language: str
    language_probability: float
    language_mode: str
    segments: tuple[TranscriptionSegment, ...]
    audio_duration_seconds: float
    processing_time_seconds: float
    model_name: str
    device_used: str
    compute_type: str

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()

    @property
    def word_count(self) -> int:
        stripped = self.text.strip()
        return len(stripped.split()) if stripped else 0

    @property
    def realtime_factor(self) -> float:
        if self.audio_duration_seconds <= 0.0:
            return 0.0
        return self.processing_time_seconds / self.audio_duration_seconds
