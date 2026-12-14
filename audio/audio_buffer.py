"""Thread-safe PCM audio buffering and recording clip snapshot container."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
from typing import Deque, Optional

import numpy as np


@dataclass(frozen=True)
class RecordedAudioClip:
    """Temporarily retained mono PCM clip produced after a recording stops."""

    samples: np.ndarray
    sample_rate: int
    duration_seconds: float
    rms_level: float
    peak_level: float
    clipped: bool
    speech_ratio: float
    device_name: str = ""


class AudioBuffer:
    """Thread-safe FIFO audio buffer storing contiguous float32 mono samples."""

    def __init__(
        self,
        sample_rate: int = 16000,
        max_duration_seconds: Optional[float] = 300.0,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        self.sample_rate = int(sample_rate)
        self._max_samples: Optional[int] = (
            int(round(max_duration_seconds * self.sample_rate))
            if max_duration_seconds is not None and max_duration_seconds > 0
            else None
        )
        self._chunks: Deque[np.ndarray] = deque()
        self._total_samples: int = 0
        self._lock = threading.Lock()

    @property
    def sample_count(self) -> int:
        with self._lock:
            return self._total_samples

    @property
    def duration_seconds(self) -> float:
        with self._lock:
            return self._total_samples / float(self.sample_rate)

    @property
    def is_empty(self) -> bool:
        with self._lock:
            return self._total_samples == 0

    def append(self, chunk: np.ndarray) -> int:
        """Append a 1D or 2D audio chunk as contiguous float32 mono samples."""
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.reshape(-1)
        if arr.size == 0:
            return self.sample_count

        arr = np.ascontiguousarray(arr, dtype=np.float32)
        with self._lock:
            self._chunks.append(arr)
            self._total_samples += int(arr.size)

            if self._max_samples is not None:
                while self._total_samples > self._max_samples and self._chunks:
                    oldest = self._chunks[0]
                    excess = self._total_samples - self._max_samples
                    if oldest.size <= excess:
                        self._chunks.popleft()
                        self._total_samples -= int(oldest.size)
                    else:
                        self._chunks[0] = oldest[excess:]
                        self._total_samples -= excess
                        break
            return self._total_samples

    def peek_all(self) -> np.ndarray:
        """Return all buffered audio as a single 1D float32 array without clearing."""
        with self._lock:
            if not self._chunks:
                return np.empty(0, dtype=np.float32)
            if len(self._chunks) == 1:
                return self._chunks[0].copy()
            return np.concatenate(list(self._chunks)).astype(np.float32, copy=False)

    def consume_all(self) -> np.ndarray:
        """Return all buffered audio as a single 1D float32 array and clear the buffer."""
        with self._lock:
            if not self._chunks:
                return np.empty(0, dtype=np.float32)
            merged = (
                self._chunks[0].copy()
                if len(self._chunks) == 1
                else np.concatenate(list(self._chunks)).astype(np.float32, copy=False)
            )
            self._chunks.clear()
            self._total_samples = 0
            return merged

    def clear(self) -> None:
        """Discard all buffered audio samples."""
        with self._lock:
            self._chunks.clear()
            self._total_samples = 0
