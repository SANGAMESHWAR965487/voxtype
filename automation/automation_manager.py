"""Background Qt coordinator for target-window tracking and Unicode text insertion."""

from __future__ import annotations

import threading
from typing import Optional

from PySide6.QtCore import QObject, QThread, QTimer, Signal

from automation.exceptions import (
    AutomationError,
    InsertionCancelledError,
    ProtectedFieldError,
)
from automation.security_guard import SecurityGuard
from automation.text_inserter import InsertionResult, InsertionStrategy, TextInserter
from automation.window_tracker import TargetWindowInfo, WindowTracker
from utils.logging_manager import get_logger

logger = get_logger("automation.automation_manager")


class _InsertionWorker(QThread):
    """Restores target focus, verifies security guard, and inserts text off the UI thread."""

    completed = Signal(object)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        window_tracker: WindowTracker,
        security_guard: SecurityGuard,
        text_inserter: TextInserter,
        *,
        text: str,
        target: Optional[TargetWindowInfo],
        strategy: InsertionStrategy,
        preserve_clipboard: bool,
        block_password_fields: bool,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._tracker = window_tracker
        self._guard = security_guard
        self._inserter = text_inserter
        self._text = text
        self._target = target
        self._strategy = strategy
        self._preserve_clipboard = preserve_clipboard
        self._block_password_fields = block_password_fields
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            if self._cancel_event.is_set():
                self.cancelled.emit()
                return

            target = self._target or self._tracker.get_usable_target()
            restored = self._tracker.restore_focus(target)

            if self._block_password_fields:
                check = self._guard.check_target(restored)
                if not check.allowed:
                    raise ProtectedFieldError(check.reason)

            result = self._inserter.insert_text(
                self._text,
                strategy=self._strategy,
                preserve_clipboard=self._preserve_clipboard,
                cancel_event=self._cancel_event,
                target_title=restored.title,
                target_process=restored.process_name,
            )
            self.completed.emit(result)
        except InsertionCancelledError:
            self.cancelled.emit()
        except AutomationError as exc:
            logger.warning("Text automation blocked/failed: %s", exc)
            self.failed.emit(str(exc))
        except Exception as exc:
            logger.error("Unexpected text automation error: %s", exc)
            self.failed.emit(f"Unexpected text insertion error: {exc}")


class TextAutomationManager(QObject):
    """Tracks external Windows applications and inserts recognized Unicode text."""

    target_changed = Signal(object)  # Optional[TargetWindowInfo]
    insertion_started = Signal(str)
    insertion_completed = Signal(object)  # InsertionResult
    insertion_cancelled = Signal()
    insertion_failed = Signal(str)

    def __init__(
        self,
        window_tracker: Optional[WindowTracker] = None,
        security_guard: Optional[SecurityGuard] = None,
        text_inserter: Optional[TextInserter] = None,
        *,
        poll_interval_ms: int = 350,
        enable_polling: bool = True,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self.window_tracker = window_tracker or WindowTracker()
        self.security_guard = security_guard or SecurityGuard()
        self.text_inserter = text_inserter or TextInserter()
        self._worker: Optional[_InsertionWorker] = None
        self._last_emitted_hwnd: Optional[int] = None

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(max(150, poll_interval_ms))
        self._poll_timer.timeout.connect(self.poll_foreground_target)
        if enable_polling:
            self._poll_timer.start()

    @property
    def is_inserting(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    @property
    def current_target(self) -> Optional[TargetWindowInfo]:
        return self.window_tracker.last_target

    def poll_foreground_target(self) -> Optional[TargetWindowInfo]:
        """Refresh the tracked external target window without touching VoxType focus."""
        if self.is_inserting:
            return self.window_tracker.last_target
        target = self.window_tracker.capture_foreground(ignore_own_process=True)
        hwnd = target.hwnd if target is not None else None
        if hwnd != self._last_emitted_hwnd:
            self._last_emitted_hwnd = hwnd
            self.target_changed.emit(target)
        return target

    def capture_target(self) -> Optional[TargetWindowInfo]:
        """Immediately capture the active external window (if not a VoxType window)."""
        return self.poll_foreground_target()

    def insert_text(
        self,
        text: str,
        *,
        target: Optional[TargetWindowInfo] = None,
        strategy: InsertionStrategy = "auto",
        preserve_clipboard: bool = True,
        block_password_fields: bool = True,
    ) -> bool:
        """Start background focus restoration and Unicode text insertion."""
        if self.is_inserting:
            logger.warning("Text insertion already in progress.")
            return False

        cleaned = text.strip()
        if not cleaned:
            self.insertion_failed.emit("No text is available to insert.")
            return False

        resolved_target = target or self.window_tracker.last_target or self.poll_foreground_target()
        target_label = resolved_target.label if resolved_target else "target window"

        worker = _InsertionWorker(
            self.window_tracker,
            self.security_guard,
            self.text_inserter,
            text=cleaned,
            target=resolved_target,
            strategy=strategy,
            preserve_clipboard=preserve_clipboard,
            block_password_fields=block_password_fields,
            parent=self,
        )
        worker.completed.connect(self._on_completed)
        worker.cancelled.connect(self._on_cancelled)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(self._clear_worker)

        self._worker = worker
        self.insertion_started.emit(f"Inserting text into {target_label}...")
        worker.start()
        return True

    def cancel_insertion(self) -> None:
        """Request cancellation of the active text insertion."""
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()

    def cleanup(self) -> None:
        """Stop polling timer and wait for any active insertion worker."""
        self._poll_timer.stop()
        self.cancel_insertion()
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(2000)

    def _on_completed(self, result: InsertionResult) -> None:
        self.insertion_completed.emit(result)

    def _on_cancelled(self) -> None:
        self.insertion_cancelled.emit()

    def _on_failed(self, message: str) -> None:
        self.insertion_failed.emit(message)

    def _clear_worker(self) -> None:
        self._worker = None
