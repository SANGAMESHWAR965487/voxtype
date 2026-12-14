"""Low-level sounddevice microphone stream wrapper with safe lifecycle control."""

from __future__ import annotations

import threading
from typing import Any, Callable, Optional

import numpy as np
import sounddevice as sd

from audio.device_manager import MicrophoneDevice, MicrophoneError
from utils.logging_manager import get_logger

logger = get_logger("audio.recorder")

ChunkCallback = Callable[[np.ndarray, float], None]
ErrorCallback = Callable[[str], None]


class MicrophoneRecorder:
    """Manages an active `sounddevice.InputStream` with pause/resume and cleanup."""

    def __init__(self, backend: Any = None) -> None:
        self._sd = backend if backend is not None else sd
        self._lock = threading.Lock()
        self._stream: Any = None
        self._is_recording = False
        self._is_paused = False
        self._input_samplerate: float = 16000.0
        self._input_channels: int = 1
        self._on_chunk: Optional[ChunkCallback] = None
        self._on_error: Optional[ErrorCallback] = None
        self._active_device: Optional[MicrophoneDevice] = None

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._is_recording

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._is_paused

    @property
    def input_sample_rate(self) -> float:
        with self._lock:
            return self._input_samplerate

    @property
    def input_channels(self) -> int:
        with self._lock:
            return self._input_channels

    @property
    def active_device(self) -> Optional[MicrophoneDevice]:
        with self._lock:
            return self._active_device

    def start(
        self,
        device: MicrophoneDevice,
        target_samplerate: int = 16000,
        preferred_channels: int = 1,
        blocksize: int = 1024,
        on_chunk: Optional[ChunkCallback] = None,
        on_error: Optional[ErrorCallback] = None,
    ) -> float:
        """Open and start the microphone stream, returning the negotiated sample rate."""
        with self._lock:
            if self._is_recording:
                raise MicrophoneError("Recorder is already running.")

            self._on_chunk = on_chunk
            self._on_error = on_error

            mono_ch = max(1, min(preferred_channels, device.max_input_channels))
            stereo_ch = max(1, min(2, device.max_input_channels))
            native_sr = float(device.default_samplerate or 44100.0)

            candidates: list[tuple[float, int]] = [(float(target_samplerate), mono_ch)]
            if abs(native_sr - float(target_samplerate)) > 1.0:
                candidates.append((native_sr, mono_ch))
            if stereo_ch != mono_ch:
                candidates.append((native_sr, stereo_ch))

            last_exc: Optional[Exception] = None
            stream = None
            chosen_sr = float(target_samplerate)
            chosen_ch = mono_ch

            for cand_sr, cand_ch in candidates:
                try:
                    stream = self._sd.InputStream(
                        device=device.index,
                        samplerate=cand_sr,
                        channels=cand_ch,
                        dtype="float32",
                        blocksize=blocksize,
                        callback=self._audio_callback,
                    )
                    stream.start()
                    chosen_sr = cand_sr
                    chosen_ch = cand_ch
                    break
                except Exception as exc:
                    last_exc = exc
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
                        stream = None

            if stream is None:
                raise MicrophoneError(
                    f"Unable to open microphone '{device.display_name}': {last_exc}"
                ) from last_exc

            self._stream = stream
            self._input_samplerate = chosen_sr
            self._input_channels = chosen_ch
            self._active_device = device
            self._is_recording = True
            self._is_paused = False
            logger.info(
                "Microphone stream started: %s @ %.0f Hz (%d ch)",
                device.display_name,
                chosen_sr,
                chosen_ch,
            )
            return chosen_sr

    def pause(self) -> bool:
        """Pause capturing frames without closing the hardware stream."""
        with self._lock:
            if not self._is_recording or self._is_paused:
                return False
            self._is_paused = True
            logger.info("Microphone stream paused.")
            return True

    def resume(self) -> bool:
        """Resume capturing frames from the active stream."""
        with self._lock:
            if not self._is_recording or not self._is_paused:
                return False
            self._is_paused = False
            logger.info("Microphone stream resumed.")
            return True

    def stop(self) -> None:
        """Stop and close the microphone stream cleanly."""
        with self._lock:
            stream = self._stream
            self._stream = None
            self._is_recording = False
            self._is_paused = False
            self._active_device = None

        if stream is not None:
            try:
                stream.stop()
            except Exception as exc:
                logger.warning("Error stopping audio stream: %s", exc)
            finally:
                try:
                    stream.close()
                except Exception as exc:
                    logger.warning("Error closing audio stream: %s", exc)
            logger.info("Microphone stream stopped and closed.")

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        del frames, time_info
        with self._lock:
            if not self._is_recording or self._is_paused:
                return
            chunk_cb = self._on_chunk
            err_cb = self._on_error
            sr = self._input_samplerate

        if status:
            status_text = str(status).strip()
            if status_text:
                logger.warning("PortAudio stream status: %s", status_text)
                if "device" in status_text.lower() or "disconnect" in status_text.lower():
                    if err_cb is not None:
                        err_cb(f"Microphone stream error: {status_text}")
                    return

        if chunk_cb is not None and indata is not None and indata.size > 0:
            try:
                chunk_cb(np.array(indata, dtype=np.float32, copy=True), sr)
            except Exception as exc:
                logger.error("Audio chunk callback error: %s", exc)
                if err_cb is not None:
                    err_cb(f"Audio processing error: {exc}")
