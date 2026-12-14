"""Unicode-safe Windows clipboard management with snapshot and restoration."""

from __future__ import annotations

import time
from typing import Any, Optional

import pyperclip
import win32clipboard
import win32con

from utils.logging_manager import get_logger

logger = get_logger("automation.clipboard_manager")


class Win32ClipboardBackend:
    """Wrapper around win32clipboard/pyperclip with transient lock retries."""

    def get_text(self) -> Optional[str]:
        for _ in range(4):
            try:
                win32clipboard.OpenClipboard()
                try:
                    if win32clipboard.IsClipboardFormatAvailable(win32con.CF_UNICODETEXT):
                        data = win32clipboard.GetClipboardData(win32con.CF_UNICODETEXT)
                        return str(data) if data is not None else ""
                    return None
                finally:
                    win32clipboard.CloseClipboard()
            except Exception:
                time.sleep(0.025)
        try:
            text = pyperclip.paste()
            return str(text) if text is not None else None
        except Exception:
            return None

    def set_text(self, text: str) -> bool:
        for _ in range(5):
            try:
                win32clipboard.OpenClipboard()
                try:
                    win32clipboard.EmptyClipboard()
                    win32clipboard.SetClipboardData(win32con.CF_UNICODETEXT, text)
                    return True
                finally:
                    win32clipboard.CloseClipboard()
            except Exception:
                time.sleep(0.025)
        try:
            pyperclip.copy(text)
            return True
        except Exception as exc:
            logger.error("Clipboard write failed: %s", exc)
            return False

    def clear(self) -> bool:
        for _ in range(4):
            try:
                win32clipboard.OpenClipboard()
                try:
                    win32clipboard.EmptyClipboard()
                    return True
                finally:
                    win32clipboard.CloseClipboard()
            except Exception:
                time.sleep(0.025)
        return False


class ClipboardManager:
    """Safely snapshots, sets, and restores Unicode clipboard contents."""

    def __init__(self, backend: Optional[Any] = None) -> None:
        self._api = backend if backend is not None else Win32ClipboardBackend()

    def snapshot_text(self) -> tuple[bool, Optional[str]]:
        """Capture existing clipboard text if available.

        Returns `(captured_ok, text_or_None)`. When `captured_ok` is False, the
        clipboard held non-text data (e.g. image/file) or could not be read.
        """
        text = self._api.get_text()
        if text is None:
            return (False, None)
        return (True, text)

    def set_text(self, text: str) -> bool:
        """Write Unicode text to the Windows clipboard."""
        return bool(self._api.set_text(text))

    def restore_text(self, captured_ok: bool, previous_text: Optional[str]) -> bool:
        """Restore previously snapshotted text if text was captured."""
        if not captured_ok or previous_text is None:
            return False
        if previous_text == "":
            return bool(self._api.clear())
        return bool(self._api.set_text(previous_text))
