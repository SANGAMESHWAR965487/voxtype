"""Foreground window detection, external target tracking, and focus restoration."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import Any, Optional

import win32api
import win32con
import win32gui
import win32process

from automation.exceptions import FocusRestoreError, TargetWindowUnavailableError
from utils.logging_manager import get_logger

logger = get_logger("automation.window_tracker")

_IGNORED_SHELL_CLASSES = frozenset({
    "Shell_TrayWnd",
    "Shell_SecondaryTrayWnd",
    "NotifyIconOverflowWindow",
    "TopLevelWindowForOverflowXamlIsland",
    "Windows.UI.Core.CoreWindow",
    "Progman",
    "WorkerW",
    "TaskListThumbnailWnd",
})

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


class _GUITHREADINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("hwndActive", wintypes.HWND),
        ("hwndFocus", wintypes.HWND),
        ("hwndCapture", wintypes.HWND),
        ("hwndMenuOwner", wintypes.HWND),
        ("hwndMoveSize", wintypes.HWND),
        ("hwndCaret", wintypes.HWND),
        ("rcCaret", wintypes.RECT),
    ]


@dataclass(frozen=True)
class TargetWindowInfo:
    """Snapshot of the external Windows application & control targeted for insertion."""

    hwnd: int
    focus_hwnd: int
    title: str
    class_name: str
    process_id: int
    process_name: str
    thread_id: int
    captured_at: float

    @property
    def label(self) -> str:
        app = self.process_name or self.class_name or "Unknown App"
        short_title = (self.title[:48] + "...") if len(self.title) > 51 else self.title
        return f"{short_title} ({app})" if short_title else app


class Win32WindowBackend:
    """Thin wrapper over Win32 window/focus APIs so tests can mock cleanly."""

    def __init__(self) -> None:
        self._user32 = ctypes.windll.user32
        self._kernel32 = ctypes.windll.kernel32

    def get_foreground_window(self) -> int:
        return int(win32gui.GetForegroundWindow() or 0)

    def is_window(self, hwnd: int) -> bool:
        return bool(hwnd and win32gui.IsWindow(hwnd))

    def is_window_visible(self, hwnd: int) -> bool:
        return bool(hwnd and win32gui.IsWindowVisible(hwnd))

    def is_iconic(self, hwnd: int) -> bool:
        return bool(hwnd and win32gui.IsIconic(hwnd))

    def get_window_text(self, hwnd: int) -> str:
        try:
            return str(win32gui.GetWindowText(hwnd) or "")
        except Exception:
            return ""

    def get_class_name(self, hwnd: int) -> str:
        try:
            return str(win32gui.GetClassName(hwnd) or "")
        except Exception:
            return ""

    def get_window_thread_process_id(self, hwnd: int) -> tuple[int, int]:
        try:
            tid, pid = win32process.GetWindowThreadProcessId(hwnd)
            return int(tid), int(pid)
        except Exception:
            return (0, 0)

    def get_current_thread_id(self) -> int:
        return int(win32api.GetCurrentThreadId())

    def get_focused_child_hwnd(self, thread_id: int, fallback_hwnd: int) -> int:
        if thread_id <= 0:
            return fallback_hwnd
        info = _GUITHREADINFO()
        info.cbSize = ctypes.sizeof(_GUITHREADINFO)
        if self._user32.GetGUIThreadInfo(wintypes.DWORD(thread_id), ctypes.byref(info)):
            if info.hwndFocus:
                return int(info.hwndFocus)
            if info.hwndCaret:
                return int(info.hwndCaret)
        return fallback_hwnd

    def get_process_name(self, pid: int) -> str:
        if pid <= 0:
            return ""
        handle = self._kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, wintypes.DWORD(pid))
        if not handle:
            return ""
        try:
            buf_len = wintypes.DWORD(512)
            buf = ctypes.create_unicode_buffer(512)
            if self._kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(buf_len)):
                return Path(buf.value).name
            return ""
        finally:
            self._kernel32.CloseHandle(handle)

    def show_window_restore(self, hwnd: int) -> None:
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)

    def attach_thread_input(self, id_attach: int, id_attach_to: int, attach: bool) -> bool:
        if id_attach <= 0 or id_attach_to <= 0 or id_attach == id_attach_to:
            return False
        return bool(self._user32.AttachThreadInput(wintypes.DWORD(id_attach), wintypes.DWORD(id_attach_to), bool(attach)))

    def bring_to_top(self, hwnd: int) -> None:
        try:
            win32gui.BringWindowToTop(hwnd)
        except Exception:
            pass

    def set_foreground_window(self, hwnd: int) -> bool:
        try:
            return bool(self._user32.SetForegroundWindow(wintypes.HWND(hwnd)))
        except Exception:
            return False

    def tap_alt_key(self) -> None:
        # Pressing and releasing Alt satisfies Windows foreground lock heuristics when needed
        VK_MENU = 0x12
        KEYEVENTF_KEYUP = 0x0002
        self._user32.keybd_event(VK_MENU, 0, 0, 0)
        self._user32.keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, 0)


class WindowTracker:
    """Tracks the user's active external target window and restores focus safely."""

    def __init__(
        self,
        backend: Optional[Any] = None,
        own_pid: Optional[int] = None,
    ) -> None:
        self._api = backend if backend is not None else Win32WindowBackend()
        self._own_pid = int(own_pid if own_pid is not None else os.getpid())
        self._last_target: Optional[TargetWindowInfo] = None

    @property
    def last_target(self) -> Optional[TargetWindowInfo]:
        return self._last_target

    def set_target(self, target: Optional[TargetWindowInfo]) -> None:
        self._last_target = target

    def is_target_valid(self, target: Optional[TargetWindowInfo]) -> bool:
        if target is None or target.hwnd <= 0:
            return False
        return self._api.is_window(target.hwnd) and self._api.is_window_visible(target.hwnd)

    def capture_foreground(self, *, ignore_own_process: bool = True) -> Optional[TargetWindowInfo]:
        """Inspect current foreground window; update `last_target` if it is an external app."""
        hwnd = self._api.get_foreground_window()
        if not hwnd or not self._api.is_window(hwnd):
            return self._prune_stale_target()

        class_name = self._api.get_class_name(hwnd)
        if class_name in _IGNORED_SHELL_CLASSES:
            return self._prune_stale_target()

        tid, pid = self._api.get_window_thread_process_id(hwnd)
        if ignore_own_process and pid == self._own_pid:
            return self._prune_stale_target()

        title = self._api.get_window_text(hwnd)
        process_name = self._api.get_process_name(pid)
        focus_hwnd = self._api.get_focused_child_hwnd(tid, hwnd)

        info = TargetWindowInfo(
            hwnd=hwnd,
            focus_hwnd=focus_hwnd,
            title=title,
            class_name=class_name,
            process_id=pid,
            process_name=process_name,
            thread_id=tid,
            captured_at=time.monotonic(),
        )
        self._last_target = info
        return info

    def get_usable_target(self) -> TargetWindowInfo:
        """Return the active or most recently tracked valid external target window."""
        current = self.capture_foreground(ignore_own_process=True)
        if current is not None and self.is_target_valid(current):
            return current
        raise TargetWindowUnavailableError(
            "No valid target window is available. Click inside a text field (e.g., Notepad, Word, "
            "Chrome, VS Code) before inserting text."
        )

    def restore_focus(self, target: TargetWindowInfo, settle_seconds: float = 0.06) -> TargetWindowInfo:
        """Restore keyboard focus to `target` without failing on transient foreground locks."""
        if not self._api.is_window(target.hwnd):
            raise TargetWindowUnavailableError(
                f"Target window '{target.title or target.process_name}' was closed."
            )

        if self._api.is_iconic(target.hwnd):
            self._api.show_window_restore(target.hwnd)

        if self._api.get_foreground_window() == target.hwnd:
            return self._refresh_focus_hwnd(target)

        curr_tid = self._api.get_current_thread_id()
        fg_hwnd = self._api.get_foreground_window()
        fg_tid, _ = self._api.get_window_thread_process_id(fg_hwnd) if fg_hwnd else (0, 0)

        attached_fg = self._api.attach_thread_input(curr_tid, fg_tid, True)
        attached_target = self._api.attach_thread_input(curr_tid, target.thread_id, True)
        try:
            self._api.bring_to_top(target.hwnd)
            ok = self._api.set_foreground_window(target.hwnd)
            if not ok:
                self._api.tap_alt_key()
                self._api.bring_to_top(target.hwnd)
                ok = self._api.set_foreground_window(target.hwnd)
        finally:
            if attached_target:
                self._api.attach_thread_input(curr_tid, target.thread_id, False)
            if attached_fg:
                self._api.attach_thread_input(curr_tid, fg_tid, False)

        if settle_seconds > 0:
            time.sleep(settle_seconds)

        if self._api.get_foreground_window() != target.hwnd:
            raise FocusRestoreError(
                f"Could not restore focus to '{target.title or target.process_name}'. "
                "It may be closed, minimized, or protected by Windows."
            )

        return self._refresh_focus_hwnd(target)

    def _refresh_focus_hwnd(self, target: TargetWindowInfo) -> TargetWindowInfo:
        focus_hwnd = self._api.get_focused_child_hwnd(target.thread_id, target.hwnd)
        if focus_hwnd == target.focus_hwnd:
            return target
        refreshed = TargetWindowInfo(
            hwnd=target.hwnd,
            focus_hwnd=focus_hwnd,
            title=target.title,
            class_name=target.class_name,
            process_id=target.process_id,
            process_name=target.process_name,
            thread_id=target.thread_id,
            captured_at=time.monotonic(),
        )
        self._last_target = refreshed
        return refreshed

    def _prune_stale_target(self) -> Optional[TargetWindowInfo]:
        if self._last_target is not None and not self.is_target_valid(self._last_target):
            logger.debug("Tracked target window '%s' is no longer valid.", self._last_target.title)
            self._last_target = None
        return self._last_target
