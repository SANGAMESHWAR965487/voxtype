"""Unicode Windows text insertion via SendInput with clipboard paste fallback."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import threading
import time
from typing import Any, Literal, Optional

from automation.clipboard_manager import ClipboardManager
from automation.exceptions import InsertionCancelledError, TextInsertionError
from utils.logging_manager import get_logger

logger = get_logger("automation.text_inserter")

InsertionStrategy = Literal["auto", "sendinput", "clipboard"]

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
INPUT_HARDWARE = 2

KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004

VK_RETURN = 0x0D
VK_TAB = 0x09
VK_CONTROL = 0x11
VK_V = 0x56

ULONG_PTR = ctypes.c_size_t


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("_input",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("_input", _INPUT_UNION),
    ]


@dataclass(frozen=True)
class InsertionResult:
    """Outcome summary of a Windows text insertion operation."""

    success: bool
    method_used: str
    characters_inserted: int
    target_title: str = ""
    target_process: str = ""
    error_message: str = ""
    cancelled: bool = False


class Win32SendInputBackend:
    """Sends Unicode keyboard events and Ctrl+V paste via Windows user32 SendInput."""

    def __init__(self) -> None:
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
        self._user32.SendInput.restype = wintypes.UINT

    def send_inputs(self, events: list[INPUT]) -> int:
        if not events:
            return 0
        arr_type = INPUT * len(events)
        arr = arr_type(*events)
        ctypes.set_last_error(0)
        return int(self._user32.SendInput(len(events), arr, ctypes.sizeof(INPUT)))

    def get_last_error(self) -> int:
        return int(ctypes.get_last_error())

    def send_unicode_text(
        self,
        text: str,
        *,
        cancel_event: Optional[threading.Event] = None,
        chunk_size: int = 32,
    ) -> int:
        """Send Unicode text (including Telugu, Hindi, and surrogate pairs) via SendInput."""
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        events: list[INPUT] = []

        for ch in normalized:
            if ch == "\n":
                events.append(self._vk_event(VK_RETURN, keyup=False))
                events.append(self._vk_event(VK_RETURN, keyup=True))
            elif ch == "\t":
                events.append(self._vk_event(VK_TAB, keyup=False))
                events.append(self._vk_event(VK_TAB, keyup=True))
            else:
                utf16_bytes = ch.encode("utf-16-le")
                for offset in range(0, len(utf16_bytes), 2):
                    unit = int.from_bytes(utf16_bytes[offset : offset + 2], "little")
                    events.append(self._unicode_event(unit, keyup=False))
                    events.append(self._unicode_event(unit, keyup=True))

        total_sent = 0
        # Always slice at even boundaries so key-down and key-up stay paired
        pair_chunk = max(2, chunk_size - (chunk_size % 2))
        for start in range(0, len(events), pair_chunk):
            if cancel_event is not None and cancel_event.is_set():
                raise InsertionCancelledError("Text insertion cancelled by user.")
            batch = events[start : start + pair_chunk]
            sent = self.send_inputs(batch)
            total_sent += sent
            if sent != len(batch):
                err_code = self.get_last_error()
                raise TextInsertionError(
                    f"Windows SendInput sent {sent}/{len(batch)} keyboard events "
                    f"(WinError {err_code}; target window may block synthetic input)."
                )
            if start + pair_chunk < len(events):
                time.sleep(0.008)

        return total_sent

    def send_ctrl_v(self) -> bool:
        events = [
            self._vk_event(VK_CONTROL, keyup=False),
            self._vk_event(VK_V, keyup=False),
            self._vk_event(VK_V, keyup=True),
            self._vk_event(VK_CONTROL, keyup=True),
        ]
        sent = self.send_inputs(events)
        return sent == len(events)

    @staticmethod
    def _unicode_event(scan_unit: int, *, keyup: bool) -> INPUT:
        flags = KEYEVENTF_UNICODE | (KEYEVENTF_KEYUP if keyup else 0)
        evt = INPUT()
        evt.type = INPUT_KEYBOARD
        evt.ki = _KEYBDINPUT(wVk=0, wScan=scan_unit, dwFlags=flags, time=0, dwExtraInfo=0)
        return evt

    @staticmethod
    def _vk_event(vk: int, *, keyup: bool) -> INPUT:
        flags = KEYEVENTF_KEYUP if keyup else 0
        evt = INPUT()
        evt.type = INPUT_KEYBOARD
        evt.ki = _KEYBDINPUT(wVk=vk, wScan=0, dwFlags=flags, time=0, dwExtraInfo=0)
        return evt


class TextInserter:
    """Inserts Unicode text into the focused Windows field via SendInput or clipboard paste."""

    LONG_TEXT_THRESHOLD = 400

    def __init__(
        self,
        send_backend: Optional[Any] = None,
        clipboard_manager: Optional[ClipboardManager] = None,
        paste_settle_seconds: float = 0.12,
    ) -> None:
        self._sender = send_backend if send_backend is not None else Win32SendInputBackend()
        self._clipboard = clipboard_manager or ClipboardManager()
        self._paste_settle_seconds = paste_settle_seconds

    def insert_text(
        self,
        text: str,
        *,
        strategy: InsertionStrategy = "auto",
        preserve_clipboard: bool = True,
        cancel_event: Optional[threading.Event] = None,
        target_title: str = "",
        target_process: str = "",
    ) -> InsertionResult:
        """Insert Unicode `text` into the currently focused field."""
        if not text:
            return InsertionResult(
                success=True,
                method_used="none",
                characters_inserted=0,
                target_title=target_title,
                target_process=target_process,
            )

        if cancel_event is not None and cancel_event.is_set():
            raise InsertionCancelledError("Text insertion cancelled.")

        if strategy == "clipboard" or (strategy == "auto" and len(text) > self.LONG_TEXT_THRESHOLD):
            return self._insert_via_clipboard(
                text,
                method_name="clipboard" if strategy == "clipboard" else "clipboard_auto",
                preserve_clipboard=preserve_clipboard,
                cancel_event=cancel_event,
                target_title=target_title,
                target_process=target_process,
            )

        # Primary: Windows Unicode SendInput
        try:
            self._sender.send_unicode_text(text, cancel_event=cancel_event)
            logger.info(
                "Inserted %d char(s) into '%s' via SendInput.",
                len(text),
                target_title or target_process or "foreground",
            )
            return InsertionResult(
                success=True,
                method_used="sendinput",
                characters_inserted=len(text),
                target_title=target_title,
                target_process=target_process,
            )
        except InsertionCancelledError:
            raise
        except Exception as send_exc:
            if strategy == "sendinput":
                raise TextInsertionError(str(send_exc)) from send_exc
            logger.warning("SendInput failed (%s); trying clipboard paste fallback.", send_exc)
            return self._insert_via_clipboard(
                text,
                method_name="clipboard_fallback",
                preserve_clipboard=preserve_clipboard,
                cancel_event=cancel_event,
                target_title=target_title,
                target_process=target_process,
            )

    def _insert_via_clipboard(
        self,
        text: str,
        *,
        method_name: str,
        preserve_clipboard: bool,
        cancel_event: Optional[threading.Event],
        target_title: str,
        target_process: str,
    ) -> InsertionResult:
        if cancel_event is not None and cancel_event.is_set():
            raise InsertionCancelledError("Text insertion cancelled before clipboard paste.")

        captured_ok = False
        previous_text: Optional[str] = None
        if preserve_clipboard:
            captured_ok, previous_text = self._clipboard.snapshot_text()

        try:
            if not self._clipboard.set_text(text):
                raise TextInsertionError("Failed to place text on Windows clipboard.")
            time.sleep(0.025)
            if not self._sender.send_ctrl_v():
                raise TextInsertionError("Failed to send Ctrl+V paste shortcut to target window.")
            if self._paste_settle_seconds > 0:
                time.sleep(self._paste_settle_seconds)
            logger.info(
                "Inserted %d char(s) into '%s' via %s.",
                len(text),
                target_title or target_process or "foreground",
                method_name,
            )
            return InsertionResult(
                success=True,
                method_used=method_name,
                characters_inserted=len(text),
                target_title=target_title,
                target_process=target_process,
            )
        finally:
            if preserve_clipboard:
                self._clipboard.restore_text(captured_ok, previous_text)
