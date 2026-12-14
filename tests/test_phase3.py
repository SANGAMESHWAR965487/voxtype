"""Automated pytest suite for VoxType Phase 3 (faster-whisper Speech Recognition)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional
import time

import numpy as np
from PySide6.QtWidgets import QApplication
import pytest

from app.application import VoxTypeApplication
from app.state import AppState
from audio.audio_buffer import RecordedAudioClip
from audio.audio_manager import AudioManager
from audio.device_manager import AudioDeviceManager
from audio.recorder import MicrophoneRecorder
from config.settings import SettingsManager
from services.speech_service import SpeechService
from speech.language_detector import LanguageDetector
from speech.model_manager import WhisperModelManager
from speech.speech_engine import (
    InvalidAudioError,
    ModelNotFoundError,
    ModelNotLoadedError,
    SpeechEngineError,
    TranscriptionCancelledError,
)
from speech.transcription_result import TranscriptionResult
from speech.whisper_engine import FasterWhisperEngine
from utils.logging_manager import LoggingManager


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class _FakeWhisperModel:
    """Mock faster_whisper.WhisperModel supporting multilingual Unicode and cancellation."""

    def __init__(
        self,
        model_size_or_path: str,
        *,
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 4,
        local_files_only: bool = True,
        responses: Optional[dict[str, tuple[str, str, float]]] = None,
        delay_per_segment: float = 0.0,
    ) -> None:
        self.model_size_or_path = model_size_or_path
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.local_files_only = local_files_only
        self.delay_per_segment = delay_per_segment
        self.calls: list[dict[str, Any]] = []
        self.responses = responses or {
            "auto": ("Hello VoxType multilingual test", "en", 0.97),
            "en": ("Hello VoxType English voice typing test", "en", 0.99),
            "te": ("హలో వోక్స్‌టైప్ తెలుగు పరీక్ష", "te", 0.95),
            "hi": ("नमस्ते वॉक्सटाइप हिंदी परीक्षण", "hi", 0.96),
            "mixed": ("Machine learning గురించి తెలుగులో explain చేయండి", "te", 0.89),
        }

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        language: Optional[str] = None,
        task: str = "transcribe",
        beam_size: int = 5,
        vad_filter: bool = False,
        condition_on_previous_text: bool = True,
    ) -> tuple[Any, Any]:
        self.calls.append(
            {
                "samples": int(audio.size),
                "language": language,
                "task": task,
                "beam_size": beam_size,
                "vad_filter": vad_filter,
                "condition_on_previous_text": condition_on_previous_text,
            }
        )
        key = language or "auto"
        text, detected_lang, prob = self.responses.get(key, self.responses["auto"])
        info = SimpleNamespace(language=detected_lang, language_probability=prob)

        def _iter_segments():
            parts = text.split(" | ") if " | " in text else [text]
            for idx, part in enumerate(parts):
                if self.delay_per_segment > 0:
                    time.sleep(self.delay_per_segment)
                yield SimpleNamespace(
                    start=float(idx),
                    end=float(idx + 1),
                    text=part,
                    avg_logprob=-0.15,
                    no_speech_prob=0.01,
                )

        return _iter_segments(), info


class _FakeModelManager(WhisperModelManager):
    """Test double for model availability, capability detection, and downloads."""

    def __init__(
        self,
        *,
        downloaded_models: Optional[set[str]] = None,
        cuda_available: bool = False,
        tmp_dir: Optional[Path] = None,
    ) -> None:
        super().__init__()
        self.downloaded = set(downloaded_models if downloaded_models is not None else {"base", "small"})
        self._cuda_available = cuda_available
        self._tmp_dir = tmp_dir

    def detect_best_device(self):
        from speech.model_manager import DeviceCapability

        if self._cuda_available:
            return DeviceCapability(
                cuda_available=True,
                cuda_device_count=1,
                recommended_device="cuda",
                recommended_compute_type="float16",
                reason="Mock CUDA GPU",
            )
        return DeviceCapability(
            cuda_available=False,
            cuda_device_count=0,
            recommended_device="cpu",
            recommended_compute_type="int8",
            reason="Mock CPU INT8",
        )

    def get_local_model_path(self, model_name: str) -> Optional[Path]:
        if model_name in self.downloaded:
            return self._tmp_dir or Path(".")
        return None

    def download_model(
        self,
        model_name: str,
        *,
        progress_callback: Optional[Callable[[int, str], None]] = None,
        cancel_event=None,
    ) -> Path:
        if progress_callback:
            progress_callback(10, f"Downloading {model_name}...")
            progress_callback(60, f"Downloading {model_name}...")
            progress_callback(100, f"Downloaded {model_name}")
        self.downloaded.add(model_name)
        return self._tmp_dir or Path(".")


def _sample_speech_audio(duration_sec: float = 1.0, sample_rate: int = 16000) -> np.ndarray:
    t = np.linspace(0.0, duration_sec, int(duration_sec * sample_rate), endpoint=False, dtype=np.float32)
    return (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)


def test_language_detector_resolution_and_formatting() -> None:
    assert LanguageDetector.resolve_task_language("auto") == (None, "auto")
    assert LanguageDetector.resolve_task_language("en") == ("en", "manual")
    assert LanguageDetector.resolve_task_language("te") == ("te", "manual")
    assert LanguageDetector.resolve_task_language("hi") == ("hi", "manual")
    assert LanguageDetector.resolve_task_language("en", override_language="te") == ("te", "override")
    assert LanguageDetector.resolve_task_language("te", override_language="auto") == (None, "auto")

    te_label = LanguageDetector.format_detected_language("te", probability=0.95, mode="auto")
    assert "Telugu" in te_label and "తెలుగు" in te_label and "95%" in te_label
    hi_label = LanguageDetector.format_detected_language("hi", probability=0.92, mode="manual")
    assert "Hindi" in hi_label and "हिन्दी" in hi_label


def test_whisper_engine_model_init_caching_and_failures() -> None:
    mgr = _FakeModelManager(downloaded_models={"base"})
    created_count = 0

    def _factory(model_arg: str, **kwargs: Any) -> _FakeWhisperModel:
        nonlocal created_count
        created_count += 1
        return _FakeWhisperModel(model_arg, **kwargs)

    engine = FasterWhisperEngine(model_manager=mgr, model_factory=_factory)
    assert engine.is_loaded is False

    with pytest.raises(ModelNotLoadedError):
        engine.transcribe(_sample_speech_audio())

    # Missing local model raises ModelNotFoundError cleanly
    with pytest.raises(ModelNotFoundError):
        engine.load_model("small", local_files_only=True)

    # First load succeeds; second load with same parameters reuses cached instance
    engine.load_model("base", local_files_only=True)
    assert engine.is_loaded is True
    assert engine.loaded_model_name == "base"
    assert created_count == 1

    engine.load_model("base", local_files_only=True)
    assert created_count == 1

    engine.unload_model()
    assert engine.is_loaded is False


def test_whisper_engine_cuda_to_cpu_fallback() -> None:
    mgr = _FakeModelManager(downloaded_models={"base"}, cuda_available=True)

    def _factory(model_arg: str, **kwargs: Any) -> _FakeWhisperModel:
        if kwargs.get("device") == "cuda":
            raise RuntimeError("cublas64_12.dll missing")
        return _FakeWhisperModel(model_arg, **kwargs)

    engine = FasterWhisperEngine(model_manager=mgr, model_factory=_factory)
    engine.load_model("base", device="auto", local_files_only=True)
    assert engine.device_used == "cpu"
    assert engine.compute_type_used == "int8"

    # Explicit CUDA selection raises instead of silent override
    engine.unload_model()
    with pytest.raises(SpeechEngineError):
        engine.load_model("base", device="cuda", local_files_only=True)


def test_multilingual_unicode_transcriptions_and_empty_invalid_audio() -> None:
    mgr = _FakeModelManager(downloaded_models={"small"})
    fake_model = _FakeWhisperModel("small")
    engine = FasterWhisperEngine(model_manager=mgr, model_factory=lambda *a, **kw: fake_model)
    engine.load_model("small", local_files_only=True)

    audio = _sample_speech_audio(1.0)

    res_en = engine.transcribe(audio, 16000, language="en", language_mode="manual")
    assert res_en.detected_language == "en"
    assert "English" in res_en.text
    assert res_en.raw_text == res_en.text

    res_te = engine.transcribe(audio, 16000, language="te", language_mode="manual")
    assert res_te.detected_language == "te"
    assert res_te.text == "హలో వోక్స్‌టైప్ తెలుగు పరీక్ష"

    res_hi = engine.transcribe(audio, 16000, language="hi", language_mode="manual")
    assert res_hi.detected_language == "hi"
    assert res_hi.text == "नमस्ते वॉक्सटाइप हिंदी परीक्षण"

    res_auto = engine.transcribe(audio, 16000, language=None, language_mode="auto")
    assert res_auto.detected_language == "en"
    assert res_auto.language_mode == "auto"

    # Empty and silent audio should return empty TranscriptionResult without calling model
    calls_before = len(fake_model.calls)
    res_empty = engine.transcribe(np.empty(0, dtype=np.float32), 16000)
    assert res_empty.is_empty is True
    res_silent = engine.transcribe(np.zeros(16000, dtype=np.float32), 16000)
    assert res_silent.is_empty is True
    assert len(fake_model.calls) == calls_before

    # Invalid audio raises InvalidAudioError
    with pytest.raises(InvalidAudioError):
        engine.transcribe(None, 16000)  # type: ignore[arg-type]
    with pytest.raises(InvalidAudioError):
        engine.transcribe(np.array([np.nan, 0.1], dtype=np.float32), 16000)
    with pytest.raises(InvalidAudioError):
        engine.transcribe(np.zeros((2, 2, 2), dtype=np.float32), 16000)
    with pytest.raises(InvalidAudioError):
        engine.transcribe(audio, 0)


def test_speech_service_worker_signals_download_and_cancellation(qapp: QApplication) -> None:
    mgr = _FakeModelManager(downloaded_models=set())
    slow_model = _FakeWhisperModel(
        "base",
        responses={
            "auto": ("seg1 | seg2 | seg3", "en", 0.95),
            "te": ("హలో వోక్స్‌టైప్", "te", 0.96),
        },
        delay_per_segment=0.08,
    )
    engine = FasterWhisperEngine(model_manager=mgr, model_factory=lambda *a, **kw: slow_model)
    svc = SpeechService(engine=engine, model_manager=mgr)

    clip = RecordedAudioClip(
        samples=_sample_speech_audio(0.8),
        sample_rate=16000,
        duration_seconds=0.8,
        rms_level=0.15,
        peak_level=0.25,
        clipped=False,
        speech_ratio=1.0,
    )

    # Attempting transcription before download emits missing-model failure
    failures: list[tuple[str, bool]] = []
    svc.transcription_failed.connect(lambda msg, missing: failures.append((msg, missing)))
    assert svc.transcribe_clip(clip, model_name="base", configured_language="auto") is True

    deadline = time.monotonic() + 2.0
    while not failures and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.02)
    assert len(failures) == 1
    assert failures[0][1] is True

    # Download model with progress signals
    progress_events: list[int] = []
    completed_models: list[str] = []
    svc.model_download_progress.connect(lambda pct, _msg: progress_events.append(pct))
    svc.model_download_completed.connect(lambda name, _p: completed_models.append(name))
    assert svc.download_model("base") is True

    deadline = time.monotonic() + 2.0
    while not completed_models and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.02)
    assert completed_models == ["base"]
    assert 100 in progress_events

    # Cancel active transcription cleanly
    cancelled_flags: list[bool] = []
    svc.transcription_cancelled.connect(lambda: cancelled_flags.append(True))
    assert svc.transcribe_clip(clip, model_name="base", configured_language="auto") is True
    time.sleep(0.03)
    svc.cancel_transcription()

    deadline = time.monotonic() + 2.0
    while not cancelled_flags and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.02)
    assert cancelled_flags == [True]

    # Retry succeeds and produces result
    results: list[TranscriptionResult] = []
    svc.transcription_completed.connect(results.append)
    slow_model.delay_per_segment = 0.0
    assert svc.retry_last_clip(model_name="base", configured_language="te") is True

    deadline = time.monotonic() + 2.0
    while not results and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.02)
    assert len(results) == 1
    assert results[0].detected_language == "te"
    svc.cleanup()


def test_end_to_end_mic_to_whisper_ui_workflow(qapp: QApplication, tmp_path: Path) -> None:
    from tests.test_phase2 import _FakeSoundDevice

    fake_sd = _FakeSoundDevice(
        devices=[{"name": "Laptop Mic", "max_input_channels": 1, "hostapi": 0, "default_samplerate": 16000.0}],
        default_in=0,
    )
    dm = AudioDeviceManager(backend=fake_sd)
    recorder = MicrophoneRecorder(backend=fake_sd)
    audio_mgr = AudioManager(device_manager=dm, recorder=recorder)

    mgr = _FakeModelManager(downloaded_models={"small"})
    fake_model = _FakeWhisperModel("small")
    engine = FasterWhisperEngine(model_manager=mgr, model_factory=lambda *a, **kw: fake_model)
    speech_svc = SpeechService(engine=engine, model_manager=mgr)

    settings_mgr = SettingsManager(config_dir=tmp_path / "cfg", data_dir=tmp_path / "data")
    log_mgr = LoggingManager(log_dir=tmp_path / "logs")
    app_ctrl = VoxTypeApplication(
        qapp,
        settings_manager=settings_mgr,
        logging_manager=log_mgr,
        audio_manager=audio_mgr,
        speech_service=speech_svc,
        enable_automation=False,
    )
    app_ctrl.start()

    # 1. Start recording via floating widget
    app_ctrl.floating_widget.mic_button.click()
    assert app_ctrl.state_manager.state == AppState.LISTENING

    # 2. Push simulated voice audio
    stream = fake_sd.created_streams[0]
    stream.push_audio(_sample_speech_audio(0.6).reshape(-1, 1))
    deadline = time.monotonic() + 2.0
    while audio_mgr.buffer.sample_count < 8000 and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.02)

    # 3. Stop recording -> PROCESSING -> IDLE with recognized Unicode text
    app_ctrl.floating_widget.mic_button.click()
    deadline = time.monotonic() + 3.0
    while app_ctrl.state_manager.state == AppState.PROCESSING and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.02)
    qapp.processEvents()

    assert app_ctrl.state_manager.state == AppState.IDLE
    assert app_ctrl.state_manager.snapshot.recent_transcription == "Hello VoxType multilingual test"
    assert "English" in app_ctrl.state_manager.snapshot.detected_language

    # Verify Dashboard & Voice Typing page updated
    dash = app_ctrl.main_window.stack.widget(0)
    voice_page = app_ctrl.main_window.stack.widget(1)
    assert dash.transcription_preview.toPlainText() == "Hello VoxType multilingual test"
    assert voice_page.editor.toPlainText() == "Hello VoxType multilingual test"
    assert voice_page.raw_editor.toPlainText() == "Hello VoxType multilingual test"

    # 4. Retry with Telugu override on Voice Typing page
    te_idx = voice_page.lang_override_combo.findData("te")
    assert te_idx >= 0
    voice_page.lang_override_combo.setCurrentIndex(te_idx)
    voice_page.retry_btn.click()

    deadline = time.monotonic() + 3.0
    while app_ctrl.state_manager.state == AppState.PROCESSING and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.02)
    qapp.processEvents()

    assert voice_page.editor.toPlainText() == "హలో వోక్స్‌టైప్ తెలుగు పరీక్ష"
    assert "Telugu" in app_ctrl.state_manager.snapshot.detected_language

    app_ctrl.floating_widget.close()
    app_ctrl.main_window.prepare_for_quit()
    app_ctrl.tray_manager.cleanup()
    app_ctrl.state_manager.shutdown()
    log_mgr.close()
