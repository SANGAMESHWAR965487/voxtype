"""Automated pytest suite for VoxType Phase 2 (Microphone & Audio Pipeline)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional
import time

import numpy as np
from PySide6.QtWidgets import QApplication
import pytest

from app.application import VoxTypeApplication
from app.state import AppState, ApplicationStateManager
from audio.audio_buffer import AudioBuffer, RecordedAudioClip
from audio.audio_manager import AudioManager
from audio.audio_preprocessor import AudioPreprocessor, EnergyVAD
from audio.device_manager import (
    AudioDeviceManager,
    DeviceUnavailableError,
    MicrophoneDevice,
    NoMicrophoneError,
)
from audio.recorder import MicrophoneRecorder
from config.settings import SettingsManager
from utils.logging_manager import LoggingManager


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class _FakeInputStream:
    """Mock sounddevice.InputStream supporting callback injection and cleanup tracking."""

    def __init__(
        self,
        *,
        device: int,
        samplerate: float,
        channels: int,
        dtype: str,
        blocksize: int,
        callback: Callable[..., None],
    ) -> None:
        self.device = device
        self.samplerate = samplerate
        self.channels = channels
        self.dtype = dtype
        self.blocksize = blocksize
        self.callback = callback
        self.started = False
        self.stopped = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True

    def push_audio(self, data: np.ndarray, status: str = "") -> None:
        self.callback(data, len(data), None, status)


class _FakeSoundDevice:
    """Mock sounddevice module for deterministic hardware-free tests."""

    def __init__(
        self,
        devices: list[dict[str, Any]],
        hostapis: Optional[list[dict[str, Any]]] = None,
        default_in: int = 0,
        reject_samplerates: Optional[set[float]] = None,
    ) -> None:
        self._devices = devices
        self._hostapis = hostapis or [{"name": "Windows WASAPI"}]
        self.default = SimpleNamespace(device=(default_in, -1))
        self.reject_samplerates = reject_samplerates or set()
        self.created_streams: list[_FakeInputStream] = []

    def query_devices(self) -> list[dict[str, Any]]:
        return list(self._devices)

    def query_hostapis(self) -> list[dict[str, Any]]:
        return list(self._hostapis)

    def check_input_settings(self, **kwargs: Any) -> None:
        sr = float(kwargs.get("samplerate", 16000))
        if sr in self.reject_samplerates:
            raise RuntimeError(f"Unsupported sample rate: {sr}")

    def InputStream(self, **kwargs: Any) -> _FakeInputStream:  # noqa: N802
        sr = float(kwargs["samplerate"])
        if sr in self.reject_samplerates:
            raise RuntimeError(f"PortAudio rejected sample rate {sr}")
        stream = _FakeInputStream(**kwargs)
        self.created_streams.append(stream)
        return stream


def test_device_enumeration_and_default_detection() -> None:
    fake_sd = _FakeSoundDevice(
        devices=[
            {"name": "Speakers (Realtek)", "max_input_channels": 0, "hostapi": 0, "default_samplerate": 48000.0},
            {"name": "Laptop Mic Array", "max_input_channels": 2, "hostapi": 0, "default_samplerate": 48000.0},
            {"name": "USB Headset Mic", "max_input_channels": 1, "hostapi": 0, "default_samplerate": 44100.0},
        ],
        default_in=1,
    )
    dm = AudioDeviceManager(backend=fake_sd)
    devices = dm.list_input_devices()

    assert len(devices) == 2
    assert devices[0].name == "Laptop Mic Array"
    assert devices[0].is_default is True
    assert devices[1].name == "USB Headset Mic"
    assert devices[1].is_default is False

    default_dev = dm.get_default_device(refresh=False)
    assert default_dev is not None
    assert default_dev.index == 1
    assert dm.resolve_device("System Default").index == 1
    assert dm.resolve_device(devices[1].display_name).index == 2
    assert dm.validate_device(devices[0], samplerate=16000.0) is True


def test_device_enumeration_handles_non_sized_default_pair() -> None:
    class _NoLenPair:
        def __getitem__(self, idx: int) -> int:
            return 0 if idx == 0 else -1

    fake_sd = _FakeSoundDevice(
        devices=[{"name": "Array Mic", "max_input_channels": 2, "hostapi": 0, "default_samplerate": 48000.0}],
    )
    fake_sd.default = SimpleNamespace(device=_NoLenPair())
    dm = AudioDeviceManager(backend=fake_sd)
    devices = dm.list_input_devices()
    assert len(devices) == 1
    assert devices[0].is_default is True


def test_missing_and_disconnected_microphone_handling() -> None:
    empty_sd = _FakeSoundDevice(devices=[], default_in=-1)
    dm_empty = AudioDeviceManager(backend=empty_sd)
    assert dm_empty.has_available_microphone() is False
    assert dm_empty.get_default_device() is None
    with pytest.raises(NoMicrophoneError):
        dm_empty.resolve_device("System Default")

    single_sd = _FakeSoundDevice(
        devices=[{"name": "Built-in Mic", "max_input_channels": 1, "hostapi": 0, "default_samplerate": 48000.0}],
        default_in=0,
    )
    dm_single = AudioDeviceManager(backend=single_sd)
    with pytest.raises(DeviceUnavailableError):
        dm_single.resolve_device("Unplugged USB Mic (Windows WASAPI)")


def test_audio_buffer_operations_and_cap() -> None:
    buf = AudioBuffer(sample_rate=16000, max_duration_seconds=1.0)
    assert buf.is_empty is True

    chunk1 = np.full(8000, 0.25, dtype=np.float32)
    chunk2 = np.full(8000, 0.50, dtype=np.float32)
    buf.append(chunk1)
    buf.append(chunk2)
    assert buf.sample_count == 16000
    assert pytest.approx(buf.duration_seconds, abs=1e-4) == 1.0
    assert buf.peek_all().size == 16000

    # Pushing another 0.5s should trim the oldest 0.5s due to 1.0s max cap
    chunk3 = np.full(8000, 0.75, dtype=np.float32)
    buf.append(chunk3)
    assert buf.sample_count == 16000
    merged = buf.consume_all()
    assert merged.dtype == np.float32
    assert float(merged[0]) == pytest.approx(0.50, abs=1e-5)
    assert float(merged[-1]) == pytest.approx(0.75, abs=1e-5)
    assert buf.is_empty is True


def test_audio_preprocessor_resampling_vad_and_clipping() -> None:
    prep = AudioPreprocessor(target_sample_rate=16000, vad=EnergyVAD())

    # 1.0 second of 48 kHz stereo 440 Hz tone -> 16 kHz mono (16000 samples)
    t = np.linspace(0.0, 1.0, 48000, endpoint=False, dtype=np.float32)
    mono_tone = 0.3 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo_tone = np.column_stack([mono_tone, mono_tone]).astype(np.float32)

    out_16k = prep.process_chunk(stereo_tone, input_sample_rate=48000.0)
    assert out_16k.ndim == 1
    assert out_16k.dtype == np.float32
    assert abs(out_16k.size - 16000) <= 5

    active_metrics = prep.analyze_chunk(out_16k, silence_threshold=0.02)
    assert active_metrics.is_speech is True
    assert active_metrics.is_clipped is False
    assert 0.3 < active_metrics.normalized_level <= 1.0

    silent_chunk = np.zeros(1600, dtype=np.float32)
    silent_metrics = prep.analyze_chunk(silent_chunk, silence_threshold=0.02)
    assert silent_metrics.is_speech is False
    assert silent_metrics.normalized_level == 0.0

    clipped_chunk = np.full(800, 0.995, dtype=np.float32)
    clipped_metrics = prep.analyze_chunk(clipped_chunk)
    assert clipped_metrics.is_clipped is True


def test_recorder_sample_rate_fallback_pause_and_cleanup() -> None:
    fake_sd = _FakeSoundDevice(
        devices=[{"name": "48k Mic", "max_input_channels": 2, "hostapi": 0, "default_samplerate": 48000.0}],
        default_in=0,
        reject_samplerates={16000.0},
    )
    dm = AudioDeviceManager(backend=fake_sd)
    dev = dm.resolve_device("System Default")
    recorder = MicrophoneRecorder(backend=fake_sd)

    received: list[tuple[np.ndarray, float]] = []
    chosen_sr = recorder.start(
        dev,
        target_samplerate=16000,
        on_chunk=lambda arr, sr: received.append((arr, sr)),
    )
    assert chosen_sr == 48000.0
    assert recorder.is_recording is True
    stream = fake_sd.created_streams[0]
    assert stream.started is True

    # Active frame captured
    frame = np.full((1024, 1), 0.2, dtype=np.float32)
    stream.push_audio(frame)
    assert len(received) == 1

    # Paused frame ignored
    assert recorder.pause() is True
    assert recorder.is_paused is True
    stream.push_audio(frame)
    assert len(received) == 1

    # Resumed frame captured
    assert recorder.resume() is True
    assert recorder.is_paused is False
    stream.push_audio(frame)
    assert len(received) == 2

    recorder.stop()
    assert recorder.is_recording is False
    assert stream.stopped is True
    assert stream.closed is True


def test_audio_manager_end_to_end_with_ui_and_state(qapp: QApplication, tmp_path: Path) -> None:
    fake_sd = _FakeSoundDevice(
        devices=[{"name": "Studio Mic", "max_input_channels": 2, "hostapi": 0, "default_samplerate": 48000.0}],
        default_in=0,
        reject_samplerates={16000.0},
    )
    dm = AudioDeviceManager(backend=fake_sd)
    recorder = MicrophoneRecorder(backend=fake_sd)
    audio_mgr = AudioManager(device_manager=dm, recorder=recorder)

    settings_mgr = SettingsManager(config_dir=tmp_path / "cfg", data_dir=tmp_path / "data")
    log_mgr = LoggingManager(log_dir=tmp_path / "logs")
    app_ctrl = VoxTypeApplication(
        qapp,
        settings_manager=settings_mgr,
        logging_manager=log_mgr,
        audio_manager=audio_mgr,
        enable_speech=False,
    )
    app_ctrl.start()

    # Click floating microphone to start real recording pipeline
    app_ctrl.floating_widget.mic_button.click()
    assert app_ctrl.state_manager.state == AppState.LISTENING
    assert app_ctrl.floating_widget.state_label.text() == "Listening"
    assert len(fake_sd.created_streams) == 1

    # Inject 0.5s of 48 kHz speech-like tone
    stream = fake_sd.created_streams[0]
    t = np.linspace(0.0, 0.25, 12000, endpoint=False, dtype=np.float32)
    tone = (0.35 * np.sin(2.0 * np.pi * 300.0 * t)).reshape(-1, 1)
    stream.push_audio(tone)
    stream.push_audio(tone)

    # Give background QThread worker time to process queued chunks and emit UI signals
    deadline = time.monotonic() + 2.0
    while audio_mgr.buffer.sample_count < 7500 and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.02)
    qapp.processEvents()

    assert audio_mgr.buffer.sample_count >= 7500

    # Pause and resume via floating widget
    app_ctrl.floating_widget.pause_button.click()
    assert app_ctrl.state_manager.state == AppState.PAUSED
    app_ctrl.floating_widget.pause_button.click()
    assert app_ctrl.state_manager.state == AppState.LISTENING

    # Stop recording via floating widget -> retained clip & return to IDLE
    app_ctrl.floating_widget.mic_button.click()
    qapp.processEvents()
    assert app_ctrl.state_manager.state == AppState.IDLE
    clip = audio_mgr.last_recording
    assert isinstance(clip, RecordedAudioClip)
    assert clip.sample_rate == 16000
    assert clip.samples.ndim == 1
    assert clip.duration_seconds >= 0.45
    assert clip.speech_ratio > 0.5
    assert stream.stopped is True
    assert stream.closed is True

    # Test missing mic error path
    fake_sd._devices.clear()
    app_ctrl.floating_widget.mic_button.click()
    assert app_ctrl.state_manager.state == AppState.ERROR

    app_ctrl.floating_widget.close()
    app_ctrl.main_window.prepare_for_quit()
    app_ctrl.tray_manager.cleanup()
    app_ctrl.state_manager.shutdown()
    log_mgr.close()


def test_audio_manager_stream_error_disconnect_cleanup(qapp: QApplication, tmp_path: Path) -> None:
    fake_sd = _FakeSoundDevice(
        devices=[{"name": "USB Mic", "max_input_channels": 1, "hostapi": 0, "default_samplerate": 16000.0}],
        default_in=0,
    )
    dm = AudioDeviceManager(backend=fake_sd)
    recorder = MicrophoneRecorder(backend=fake_sd)
    audio_mgr = AudioManager(device_manager=dm, recorder=recorder)
    settings_manager = SettingsManager(config_dir=tmp_path / "config", data_dir=tmp_path / "data")
    sm = ApplicationStateManager(settings_manager=settings_manager, audio_manager=audio_mgr)

    assert sm.start_listening() is True
    stream = fake_sd.created_streams[0]
    stream.push_audio(np.zeros((1024, 1), dtype=np.float32), status="Input device disconnected")
    qapp.processEvents()

    assert sm.state == AppState.ERROR
    assert stream.stopped is True
    assert stream.closed is True
    sm.shutdown()
