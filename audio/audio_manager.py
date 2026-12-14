"""Background Qt audio pipeline coordinator connecting hardware capture to state and UI."""

from __future__ import annotations

import queue
import threading
import time
from typing import List, Optional

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal

from audio.audio_buffer import AudioBuffer, RecordedAudioClip
from audio.audio_preprocessor import AudioMetrics, AudioPreprocessor
from audio.device_manager import (
    AudioDeviceManager,
    MicrophoneDevice,
    MicrophoneError,
)
from audio.recorder import MicrophoneRecorder
from utils.logging_manager import get_logger

logger = get_logger("audio.audio_manager")

_STOP_SENTINEL = object()


class _AudioProcessingWorker(QThread):
    """Drains queued microphone chunks off the UI thread and runs preprocessing + VAD."""

    level_ready = Signal(float)
    metrics_ready = Signal(object)
    duration_ready = Signal(float)
    silence_changed = Signal(bool)
    worker_error = Signal(str)

    def __init__(
        self,
        chunk_queue: "queue.Queue[object]",
        audio_buffer: AudioBuffer,
        preprocessor: AudioPreprocessor,
        silence_threshold: float = 0.02,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._queue = chunk_queue
        self._buffer = audio_buffer
        self._preprocessor = preprocessor
        self._silence_threshold = silence_threshold
        self._stop_requested = threading.Event()
        self._last_speech_state: Optional[bool] = None
        self._last_emit_time: float = 0.0

    def update_silence_threshold(self, threshold: float) -> None:
        self._silence_threshold = max(0.001, float(threshold))

    def request_stop(self) -> None:
        self._stop_requested.set()
        try:
            self._queue.put_nowait(_STOP_SENTINEL)
        except queue.Full:
            pass

    def run(self) -> None:
        while not self._stop_requested.is_set() or not self._queue.empty():
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if item is _STOP_SENTINEL:
                break

            try:
                chunk, input_sr = item  # type: ignore[misc]
                processed_16k = self._preprocessor.process_chunk(chunk, input_sr)
                if processed_16k.size == 0:
                    continue

                self._buffer.append(processed_16k)
                metrics = self._preprocessor.analyze_chunk(
                    processed_16k,
                    silence_threshold=self._silence_threshold,
                )

                now = time.monotonic()
                if now - self._last_emit_time >= 0.04 or metrics.is_speech != self._last_speech_state:
                    self._last_emit_time = now
                    self.level_ready.emit(metrics.normalized_level)
                    self.metrics_ready.emit(metrics)
                    self.duration_ready.emit(self._buffer.duration_seconds)

                if metrics.is_speech != self._last_speech_state:
                    self._last_speech_state = metrics.is_speech
                    self.silence_changed.emit(metrics.is_speech)
            except Exception as exc:
                logger.error("Background audio worker failed: %s", exc)
                self.worker_error.emit(str(exc))


class AudioManager(QObject):
    """High-level microphone capture service used by the VoxType desktop UI."""

    devices_updated = Signal(list)
    level_updated = Signal(float)
    metrics_updated = Signal(object)
    recording_duration_updated = Signal(float)
    recording_completed = Signal(object)
    recording_error = Signal(str)
    silence_state_changed = Signal(bool)

    def __init__(
        self,
        device_manager: Optional[AudioDeviceManager] = None,
        recorder: Optional[MicrophoneRecorder] = None,
        preprocessor: Optional[AudioPreprocessor] = None,
        target_sample_rate: int = AudioPreprocessor.TARGET_SAMPLE_RATE,
        max_buffer_seconds: float = 300.0,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self.device_manager = device_manager or AudioDeviceManager()
        self.recorder = recorder or MicrophoneRecorder()
        self.preprocessor = preprocessor or AudioPreprocessor(target_sample_rate=target_sample_rate)
        self.target_sample_rate = int(target_sample_rate)
        self.buffer = AudioBuffer(
            sample_rate=self.target_sample_rate,
            max_duration_seconds=max_buffer_seconds,
        )

        self._chunk_queue: "queue.Queue[object]" = queue.Queue(maxsize=256)
        self._worker: Optional[_AudioProcessingWorker] = None
        self._last_recording: Optional[RecordedAudioClip] = None
        self._active_device: Optional[MicrophoneDevice] = None
        self._silence_threshold: float = 0.02

    @property
    def is_recording(self) -> bool:
        return self.recorder.is_recording

    @property
    def is_paused(self) -> bool:
        return self.recorder.is_paused

    @property
    def last_recording(self) -> Optional[RecordedAudioClip]:
        return self._last_recording

    @property
    def active_device(self) -> Optional[MicrophoneDevice]:
        return self._active_device

    def refresh_devices(self) -> List[MicrophoneDevice]:
        """Enumerate current input devices and notify listeners."""
        devices = self.device_manager.list_input_devices(refresh=True)
        self.devices_updated.emit(devices)
        return devices

    def set_silence_threshold(self, threshold: float) -> None:
        self._silence_threshold = max(0.001, float(threshold))
        if self._worker is not None:
            self._worker.update_silence_threshold(self._silence_threshold)

    def start_recording(
        self,
        device_selection: Optional[str | int] = None,
        silence_threshold: Optional[float] = None,
    ) -> MicrophoneDevice:
        """Resolve microphone, start background processing worker, and open input stream."""
        if self.recorder.is_recording:
            assert self._active_device is not None
            return self._active_device

        if silence_threshold is not None:
            self._silence_threshold = max(0.001, float(silence_threshold))

        device = self.device_manager.resolve_device(device_selection, refresh=True)
        self.buffer.clear()
        self._drain_queue()

        self._worker = _AudioProcessingWorker(
            chunk_queue=self._chunk_queue,
            audio_buffer=self.buffer,
            preprocessor=self.preprocessor,
            silence_threshold=self._silence_threshold,
            parent=self,
        )
        self._worker.level_ready.connect(self.level_updated)
        self._worker.metrics_ready.connect(self.metrics_updated)
        self._worker.duration_ready.connect(self.recording_duration_updated)
        self._worker.silence_changed.connect(self.silence_state_changed)
        self._worker.worker_error.connect(self._handle_stream_error)
        self._worker.start()

        try:
            self.recorder.start(
                device=device,
                target_samplerate=self.target_sample_rate,
                preferred_channels=1,
                blocksize=1024,
                on_chunk=self._enqueue_chunk,
                on_error=self._handle_stream_error,
            )
        except Exception as exc:
            self._stop_worker()
            msg = str(exc)
            logger.error("Failed to start microphone recording: %s", msg)
            self.recording_error.emit(msg)
            if isinstance(exc, MicrophoneError):
                raise
            raise MicrophoneError(msg) from exc

        self._active_device = device
        return device

    def pause_recording(self) -> bool:
        """Pause audio capture and reset live level display to 0."""
        ok = self.recorder.pause()
        if ok:
            self.level_updated.emit(0.0)
        return ok

    def resume_recording(self) -> bool:
        """Resume audio capture from pause."""
        return self.recorder.resume()

    def stop_recording(self) -> Optional[RecordedAudioClip]:
        """Stop stream, drain worker, finalize 16 kHz mono clip, and retain it temporarily."""
        was_active = self.recorder.is_recording or self._worker is not None
        device_name = self._active_device.display_name if self._active_device else ""

        self.recorder.stop()
        self._stop_worker()
        self._active_device = None
        self.level_updated.emit(0.0)

        if not was_active:
            return None

        raw_16k = self.buffer.consume_all()
        processed, stats = self.preprocessor.finalize_recording(
            raw_16k,
            silence_threshold=self._silence_threshold,
        )
        clip = RecordedAudioClip(
            samples=processed,
            sample_rate=self.target_sample_rate,
            duration_seconds=float(stats["duration_seconds"]),
            rms_level=float(stats["rms_level"]),
            peak_level=float(stats["peak_level"]),
            clipped=bool(stats["clipped"]),
            speech_ratio=float(stats["speech_ratio"]),
            device_name=device_name,
        )
        self._last_recording = clip
        logger.info(
            "Recording retained temporarily: %.2fs @ %d Hz (%d samples, speech_ratio=%.2f, clipped=%s)",
            clip.duration_seconds,
            clip.sample_rate,
            clip.samples.size,
            clip.speech_ratio,
            clip.clipped,
        )
        self.recording_completed.emit(clip)
        return clip

    def clear_last_recording(self) -> None:
        """Discard the temporarily retained recording to free memory."""
        self._last_recording = None

    def cleanup(self) -> None:
        """Guarantee stream and background worker cleanup on application exit."""
        self.recorder.stop()
        self._stop_worker()
        self.buffer.clear()
        self._drain_queue()

    def _enqueue_chunk(self, chunk: np.ndarray, input_sr: float) -> None:
        try:
            self._chunk_queue.put_nowait((chunk, input_sr))
        except queue.Full:
            # Drop oldest queued chunk under extreme load rather than blocking PortAudio
            try:
                self._chunk_queue.get_nowait()
                self._chunk_queue.put_nowait((chunk, input_sr))
            except queue.Empty:
                pass

    def _handle_stream_error(self, message: str) -> None:
        logger.error("Audio capture error: %s", message)
        self.recorder.stop()
        self._stop_worker()
        self._active_device = None
        self.level_updated.emit(0.0)
        self.recording_error.emit(message)

    def _stop_worker(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.request_stop()
            worker.wait(2000)

    def _drain_queue(self) -> None:
        while not self._chunk_queue.empty():
            try:
                self._chunk_queue.get_nowait()
            except queue.Empty:
                break
