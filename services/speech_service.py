"""Background Qt speech recognition and Whisper model management service."""

from __future__ import annotations

import threading
from typing import Optional

from PySide6.QtCore import QObject, QThread, Signal

from audio.audio_buffer import RecordedAudioClip
from speech.language_detector import LanguageDetector
from speech.model_manager import DeviceCapability, ModelStatus, WhisperModelManager
from speech.speech_engine import (
    ModelNotFoundError,
    SpeechEngine,
    TranscriptionCancelledError,
)
from speech.transcription_result import TranscriptionResult
from speech.whisper_engine import FasterWhisperEngine
from utils.logging_manager import get_logger

logger = get_logger("services.speech_service")


class _TranscribeWorker(QThread):
    """Runs model loading (cached locally) and speech transcription off the UI thread."""

    completed = Signal(object)
    cancelled = Signal()
    failed = Signal(str, bool)  # (message, is_missing_model)

    def __init__(
        self,
        engine: SpeechEngine,
        clip: RecordedAudioClip,
        *,
        model_name: str,
        language: Optional[str],
        language_mode: str,
        device: str,
        low_resource_mode: bool,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._clip = clip
        self._model_name = model_name
        self._language = language
        self._language_mode = language_mode
        self._device = device
        self._low_resource_mode = low_resource_mode

    def run(self) -> None:
        try:
            self._engine.load_model(
                self._model_name,
                device=self._device,
                compute_type="auto",
                local_files_only=True,
                low_resource_mode=self._low_resource_mode,
            )
            result = self._engine.transcribe(
                self._clip.samples,
                sample_rate=self._clip.sample_rate,
                language=self._language,
                language_mode=self._language_mode,
                low_resource_mode=self._low_resource_mode,
            )
            self.completed.emit(result)
        except TranscriptionCancelledError:
            self.cancelled.emit()
        except ModelNotFoundError as exc:
            self.failed.emit(str(exc), True)
        except Exception as exc:
            logger.error("Background transcription failed: %s", exc)
            self.failed.emit(str(exc), False)


class _ModelDownloadWorker(QThread):
    """Downloads a single requested Whisper model off the UI thread."""

    progress = Signal(int, str)
    completed = Signal(str, str)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        model_manager: WhisperModelManager,
        model_name: str,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._model_manager = model_manager
        self._model_name = model_name
        self._cancel_event = threading.Event()

    def cancel_download(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            path = self._model_manager.download_model(
                self._model_name,
                progress_callback=lambda pct, msg: self.progress.emit(pct, msg),
                cancel_event=self._cancel_event,
            )
            self.completed.emit(self._model_name, str(path))
        except TranscriptionCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            logger.error("Model download worker failed: %s", exc)
            self.failed.emit(str(exc))


class _ModelLoadWorker(QThread):
    """Preloads an already-downloaded Whisper model off the UI thread."""

    completed = Signal(str, str)
    failed = Signal(str)

    def __init__(
        self,
        engine: SpeechEngine,
        model_name: str,
        *,
        device: str,
        low_resource_mode: bool,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._model_name = model_name
        self._device = device
        self._low_resource_mode = low_resource_mode

    def run(self) -> None:
        try:
            self._engine.load_model(
                self._model_name,
                device=self._device,
                compute_type="auto",
                local_files_only=True,
                low_resource_mode=self._low_resource_mode,
            )
            device_info = getattr(self._engine, "device_used", self._device)
            compute_info = getattr(self._engine, "compute_type_used", "auto")
            self.completed.emit(self._model_name, f"{device_info}/{compute_info}")
        except Exception as exc:
            logger.error("Model preload failed: %s", exc)
            self.failed.emit(str(exc))


class SpeechService(QObject):
    """Coordinates background transcription, model downloads, and language settings."""

    transcription_started = Signal(str)
    transcription_completed = Signal(object)  # TranscriptionResult
    transcription_cancelled = Signal()
    transcription_failed = Signal(str, bool)  # (message, is_missing_model)

    model_download_progress = Signal(int, str)
    model_download_completed = Signal(str, str)
    model_download_cancelled = Signal()
    model_download_failed = Signal(str)

    model_load_started = Signal(str)
    model_load_completed = Signal(str, str)
    model_load_failed = Signal(str)

    def __init__(
        self,
        engine: Optional[SpeechEngine] = None,
        model_manager: Optional[WhisperModelManager] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self.model_manager = model_manager or WhisperModelManager()
        self.engine: SpeechEngine = engine or FasterWhisperEngine(model_manager=self.model_manager)

        self._transcribe_worker: Optional[_TranscribeWorker] = None
        self._download_worker: Optional[_ModelDownloadWorker] = None
        self._load_worker: Optional[_ModelLoadWorker] = None
        self._last_clip: Optional[RecordedAudioClip] = None

    @property
    def is_transcribing(self) -> bool:
        return self._transcribe_worker is not None and self._transcribe_worker.isRunning()

    @property
    def is_downloading(self) -> bool:
        return self._download_worker is not None and self._download_worker.isRunning()

    @property
    def last_clip(self) -> Optional[RecordedAudioClip]:
        return self._last_clip

    def detect_best_device(self) -> DeviceCapability:
        return self.model_manager.detect_best_device()

    def get_model_status(self, model_name: str) -> ModelStatus:
        device_used = getattr(self.engine, "device_used", "cpu")
        compute_used = getattr(self.engine, "compute_type_used", "int8")
        return self.model_manager.get_model_status(
            model_name,
            loaded_model_name=self.engine.loaded_model_name,
            device=device_used,
            compute_type=compute_used,
        )

    def transcribe_clip(
        self,
        clip: RecordedAudioClip,
        *,
        model_name: str = "small",
        configured_language: str = "auto",
        override_language: Optional[str] = None,
        low_resource_mode: bool = False,
        device: str = "auto",
    ) -> bool:
        """Start background transcription of a `RecordedAudioClip`."""
        if self.is_transcribing:
            logger.warning("Transcription already in progress; ignoring duplicate request.")
            return False

        self._last_clip = clip
        whisper_lang, lang_mode = LanguageDetector.resolve_task_language(
            configured_language=configured_language,
            override_language=override_language,
        )

        worker = _TranscribeWorker(
            self.engine,
            clip,
            model_name=model_name,
            language=whisper_lang,
            language_mode=lang_mode,
            device=device,
            low_resource_mode=low_resource_mode,
            parent=self,
        )
        worker.completed.connect(self._on_transcribe_completed)
        worker.cancelled.connect(self._on_transcribe_cancelled)
        worker.failed.connect(self._on_transcribe_failed)
        worker.finished.connect(self._clear_transcribe_worker)

        self._transcribe_worker = worker
        lang_desc = LanguageDetector.format_detected_language(whisper_lang, mode=lang_mode) if whisper_lang else "Auto-Detect"
        self.transcription_started.emit(f"Transcribing with '{model_name}' ({lang_desc})...")
        worker.start()
        return True

    def retry_last_clip(
        self,
        *,
        model_name: str = "small",
        configured_language: str = "auto",
        override_language: Optional[str] = None,
        low_resource_mode: bool = False,
        device: str = "auto",
    ) -> bool:
        """Re-run transcription on the most recent retained recording."""
        if self._last_clip is None or self._last_clip.samples.size == 0:
            self.transcription_failed.emit("No recent recording is available to retry.", False)
            return False
        return self.transcribe_clip(
            self._last_clip,
            model_name=model_name,
            configured_language=configured_language,
            override_language=override_language,
            low_resource_mode=low_resource_mode,
            device=device,
        )

    def cancel_transcription(self) -> None:
        if self.is_transcribing:
            self.engine.cancel()

    def download_model(self, model_name: str) -> bool:
        """Explicitly download a single model in the background."""
        if self.is_downloading:
            logger.warning("A model download is already in progress.")
            return False

        worker = _ModelDownloadWorker(self.model_manager, model_name, parent=self)
        worker.progress.connect(self.model_download_progress)
        worker.completed.connect(self.model_download_completed)
        worker.cancelled.connect(self.model_download_cancelled)
        worker.failed.connect(self.model_download_failed)
        worker.finished.connect(self._clear_download_worker)

        self._download_worker = worker
        worker.start()
        return True

    def cancel_download(self) -> None:
        if self._download_worker is not None and self._download_worker.isRunning():
            self._download_worker.cancel_download()

    def preload_model(
        self,
        model_name: str,
        *,
        device: str = "auto",
        low_resource_mode: bool = False,
    ) -> bool:
        """Preload an already-downloaded Whisper model in the background."""
        if self._load_worker is not None and self._load_worker.isRunning():
            return False
        worker = _ModelLoadWorker(
            self.engine,
            model_name,
            device=device,
            low_resource_mode=low_resource_mode,
            parent=self,
        )
        worker.completed.connect(self.model_load_completed)
        worker.failed.connect(self.model_load_failed)
        worker.finished.connect(self._clear_load_worker)
        self._load_worker = worker
        self.model_load_started.emit(model_name)
        worker.start()
        return True

    def cleanup(self) -> None:
        """Cancel active workers and unload model cleanly on application exit."""
        self.cancel_transcription()
        self.cancel_download()
        for worker in (self._transcribe_worker, self._download_worker, self._load_worker):
            if worker is not None and worker.isRunning():
                worker.wait(3000)
        self.engine.unload_model()

    def _on_transcribe_completed(self, result: TranscriptionResult) -> None:
        self.transcription_completed.emit(result)

    def _on_transcribe_cancelled(self) -> None:
        self.transcription_cancelled.emit()

    def _on_transcribe_failed(self, message: str, is_missing_model: bool) -> None:
        self.transcription_failed.emit(message, is_missing_model)

    def _clear_transcribe_worker(self) -> None:
        self._transcribe_worker = None

    def _clear_download_worker(self) -> None:
        self._download_worker = None

    def _clear_load_worker(self) -> None:
        self._load_worker = None
