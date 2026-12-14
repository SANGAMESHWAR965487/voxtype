"""Audio resampling, normalization, noise handling, and modular VAD helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Dict

import numpy as np
from scipy.signal import resample_poly


@dataclass(frozen=True)
class AudioMetrics:
    """Real-time diagnostic metrics for an audio chunk."""

    rms: float
    peak: float
    normalized_level: float
    is_speech: bool
    is_clipped: bool


class VoiceActivityDetector(ABC):
    """Abstract interface allowing drop-in replacement (e.g., Silero VAD in Phase 3)."""

    @abstractmethod
    def is_speech(self, chunk: np.ndarray, threshold: float = 0.02) -> bool:
        """Return True if the provided mono float32 chunk contains speech."""


class EnergyVAD(VoiceActivityDetector):
    """Lightweight RMS energy-based Voice Activity Detector."""

    def is_speech(self, chunk: np.ndarray, threshold: float = 0.02) -> bool:
        if chunk.size == 0:
            return False
        rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))))
        return rms >= max(0.0, threshold)


class AudioPreprocessor:
    """Prepares raw microphone chunks into 16 kHz mono float32 audio."""

    TARGET_SAMPLE_RATE = 16000

    def __init__(
        self,
        target_sample_rate: int = TARGET_SAMPLE_RATE,
        vad: VoiceActivityDetector | None = None,
    ) -> None:
        if target_sample_rate <= 0:
            raise ValueError("target_sample_rate must be positive")
        self.target_sample_rate = int(target_sample_rate)
        self.vad: VoiceActivityDetector = vad or EnergyVAD()

    @staticmethod
    def to_mono(audio: np.ndarray) -> np.ndarray:
        """Convert 1D or multi-channel (N, C) PCM array into 1D float32 mono."""
        arr = np.asarray(audio, dtype=np.float32)
        if arr.size == 0:
            return np.empty(0, dtype=np.float32)
        if arr.ndim == 1:
            return np.ascontiguousarray(arr, dtype=np.float32)
        if arr.ndim == 2:
            if arr.shape[1] == 1:
                return np.ascontiguousarray(arr[:, 0], dtype=np.float32)
            return np.ascontiguousarray(np.mean(arr, axis=1, dtype=np.float32), dtype=np.float32)
        return np.ascontiguousarray(arr.reshape(-1), dtype=np.float32)

    @staticmethod
    def resample(audio: np.ndarray, orig_sr: float, target_sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
        """Resample 1D mono audio from `orig_sr` to `target_sr` using polyphase filtering."""
        arr = np.asarray(audio, dtype=np.float32)
        if arr.size == 0:
            return arr
        src_rate = int(round(orig_sr))
        dst_rate = int(round(target_sr))
        if src_rate <= 0 or dst_rate <= 0:
            raise ValueError(f"Invalid sample rates: orig_sr={orig_sr}, target_sr={target_sr}")
        if src_rate == dst_rate:
            return np.ascontiguousarray(arr, dtype=np.float32)

        ratio = Fraction(dst_rate, src_rate).limit_denominator(1000)
        resampled = resample_poly(arr, ratio.numerator, ratio.denominator)
        return np.ascontiguousarray(resampled, dtype=np.float32)

    @staticmethod
    def remove_dc_offset_and_noise_gate(
        audio: np.ndarray,
        noise_floor: float = 0.004,
    ) -> np.ndarray:
        """Remove DC offset and softly attenuate ultra-quiet background floor."""
        arr = np.asarray(audio, dtype=np.float32)
        if arr.size == 0:
            return arr
        centered = arr - np.mean(arr, dtype=np.float32)
        if noise_floor <= 0.0:
            return np.ascontiguousarray(centered, dtype=np.float32)

        abs_vals = np.abs(centered)
        # Soft-knee attenuation below noise_floor avoids harsh speech onset clipping
        gain = np.where(abs_vals < noise_floor, np.square(abs_vals / noise_floor), 1.0)
        return np.ascontiguousarray(centered * gain.astype(np.float32), dtype=np.float32)

    @staticmethod
    def normalize(
        audio: np.ndarray,
        target_peak: float = 0.9,
        min_peak_threshold: float = 0.015,
    ) -> np.ndarray:
        """Peak-normalize non-silent audio while avoiding amplifying pure noise."""
        arr = np.asarray(audio, dtype=np.float32)
        if arr.size == 0:
            return arr
        peak = float(np.max(np.abs(arr)))
        if peak < min_peak_threshold or peak <= 0.0:
            return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)
        scale = float(target_peak) / peak
        return np.clip(arr * scale, -1.0, 1.0).astype(np.float32, copy=False)

    def process_chunk(self, chunk: np.ndarray, input_sample_rate: float) -> np.ndarray:
        """Convert an incoming hardware chunk into target sample-rate mono float32."""
        mono = self.to_mono(chunk)
        if mono.size == 0:
            return mono
        resampled = self.resample(mono, input_sample_rate, self.target_sample_rate)
        return self.remove_dc_offset_and_noise_gate(resampled, noise_floor=0.003)

    def analyze_chunk(
        self,
        mono_chunk: np.ndarray,
        silence_threshold: float = 0.02,
        clipping_threshold: float = 0.98,
    ) -> AudioMetrics:
        """Compute amplitude, UI waveform level, speech activity, and clipping status."""
        if mono_chunk.size == 0:
            return AudioMetrics(
                rms=0.0,
                peak=0.0,
                normalized_level=0.0,
                is_speech=False,
                is_clipped=False,
            )

        rms = float(np.sqrt(np.mean(np.square(mono_chunk, dtype=np.float64))))
        peak = float(np.max(np.abs(mono_chunk)))

        # Map RMS onto a perceptual 0..1 visual scale (-55 dBFS floor -> 0 dBFS ceiling)
        if rms <= 1e-6:
            visual_level = 0.0
        else:
            db = 20.0 * math.log10(rms)
            visual_level = max(0.0, min(1.0, (db + 55.0) / 55.0))

        is_speech = self.vad.is_speech(mono_chunk, threshold=silence_threshold)
        is_clipped = peak >= clipping_threshold

        return AudioMetrics(
            rms=rms,
            peak=peak,
            normalized_level=visual_level,
            is_speech=is_speech,
            is_clipped=is_clipped,
        )

    def finalize_recording(
        self,
        audio_16k: np.ndarray,
        silence_threshold: float = 0.02,
        clipping_threshold: float = 0.98,
    ) -> tuple[np.ndarray, Dict[str, float | bool]]:
        """Run final DC removal, normalization, and summary analytics on a stopped recording."""
        mono = self.to_mono(audio_16k)
        if mono.size == 0:
            return mono, {
                "duration_seconds": 0.0,
                "rms_level": 0.0,
                "peak_level": 0.0,
                "clipped": False,
                "speech_ratio": 0.0,
            }

        raw_peak = float(np.max(np.abs(mono)))
        clipped = raw_peak >= clipping_threshold
        cleaned = self.remove_dc_offset_and_noise_gate(mono, noise_floor=0.003)
        normalized = self.normalize(cleaned)

        frame_size = max(1, int(self.target_sample_rate * 0.02))  # 20 ms frames
        speech_frames = 0
        total_frames = 0
        for start in range(0, normalized.size, frame_size):
            frame = normalized[start : start + frame_size]
            if frame.size == 0:
                continue
            total_frames += 1
            if self.vad.is_speech(frame, threshold=silence_threshold):
                speech_frames += 1

        rms_level = float(np.sqrt(np.mean(np.square(normalized, dtype=np.float64))))
        peak_level = float(np.max(np.abs(normalized)))
        duration_seconds = normalized.size / float(self.target_sample_rate)
        speech_ratio = (speech_frames / total_frames) if total_frames > 0 else 0.0

        return normalized, {
            "duration_seconds": duration_seconds,
            "rms_level": rms_level,
            "peak_level": peak_level,
            "clipped": clipped,
            "speech_ratio": speech_ratio,
        }
