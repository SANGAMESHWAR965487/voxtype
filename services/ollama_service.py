"""Background Qt workers for local Ollama availability and correction."""

from __future__ import annotations

import threading
from typing import Callable, Optional

from PySide6.QtCore import QObject, QThread, Signal

from ai.ollama_client import (
    CorrectionOptions,
    OllamaClient,
)
from utils.logging_manager import get_logger

logger = get_logger("services.ollama_service")

ClientFactory = Callable[..., OllamaClient]


class _OllamaWorker(QThread):
    connection_checked = Signal(object)
    correction_completed = Signal(object)
    operation_failed = Signal(str, str)

    def __init__(
        self,
        client_factory: ClientFactory,
        operation: str,
        endpoint: str,
        timeout_seconds: float,
        *,
        text: str = "",
        model: str = "llama3.2:3b",
        options: CorrectionOptions = CorrectionOptions(),
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._client_factory = client_factory
        self._operation = operation
        self._endpoint = endpoint
        self._timeout_seconds = timeout_seconds
        self._text = text
        self._model = model
        self._options = options
        self._cancel_event = threading.Event()

    @property
    def operation(self) -> str:
        return self._operation

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            client = self._client_factory(self._endpoint, self._timeout_seconds)
            if self._operation == "check":
                self.connection_checked.emit(client.check_connection())
                return
            result = client.correct_text(
                self._text,
                model=self._model,
                options=self._options,
            )
            if self._cancel_event.is_set():
                self.operation_failed.emit("cancel", "AI correction cancelled.")
                return
            self.correction_completed.emit(result)
        except Exception as exc:
            logger.warning("Ollama %s operation failed: %s", self._operation, exc)
            self.operation_failed.emit(self._operation, str(exc))


class OllamaService(QObject):
    """Runs every Ollama request off the Qt UI thread and serializes model use."""

    connection_checked = Signal(object)  # OllamaConnectionStatus
    correction_completed = Signal(object)  # OllamaCorrectionResult
    operation_failed = Signal(str, str)  # (operation, message)
    busy_changed = Signal(bool)

    def __init__(
        self,
        client_factory: ClientFactory = OllamaClient,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._client_factory = client_factory
        self._worker: Optional[_OllamaWorker] = None
        self._workers: list[_OllamaWorker] = []

    @property
    def is_busy(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def check_connection(self, endpoint: str, timeout_seconds: float) -> bool:
        return self._start_worker(
            "check",
            endpoint,
            timeout_seconds,
        )

    def correct_text(
        self,
        text: str,
        *,
        endpoint: str,
        timeout_seconds: float,
        model: str,
        options: CorrectionOptions,
    ) -> bool:
        return self._start_worker(
            "correct",
            endpoint,
            timeout_seconds,
            text=text,
            model=model,
            options=options,
        )

    def cancel_correction(self) -> None:
        worker = self._worker
        if worker is not None and worker.operation == "correct" and worker.isRunning():
            worker.cancel()

    def cleanup(self) -> None:
        """Wait for an active request to finish within its configured timeout."""
        for worker in tuple(self._workers):
            if worker.isRunning():
                worker.requestInterruption()
                worker.wait(int((worker._timeout_seconds + 2) * 1000))
            if worker.isFinished():
                self._on_worker_finished(worker)
            else:
                logger.error("Ollama %s worker did not stop during cleanup.", worker.operation)

    def _start_worker(
        self,
        operation: str,
        endpoint: str,
        timeout_seconds: float,
        *,
        text: str = "",
        model: str = "llama3.2:3b",
        options: CorrectionOptions = CorrectionOptions(),
    ) -> bool:
        if self.is_busy:
            return False
        worker = _OllamaWorker(
            self._client_factory,
            operation,
            endpoint,
            timeout_seconds,
            text=text,
            model=model,
            options=options,
            parent=self,
        )
        worker.connection_checked.connect(self.connection_checked)
        worker.correction_completed.connect(self.correction_completed)
        worker.operation_failed.connect(self.operation_failed)
        worker.finished.connect(worker.deleteLater)
        worker.finished.connect(lambda finished_worker=worker: self._on_worker_finished(finished_worker))
        self._worker = worker
        self._workers.append(worker)
        self.busy_changed.emit(True)
        worker.start()
        return True

    def _on_worker_finished(self, worker: _OllamaWorker) -> None:
        if worker not in self._workers:
            return
        self._workers.remove(worker)
        if self._worker is worker:
            self._worker = None
            self.busy_changed.emit(False)
