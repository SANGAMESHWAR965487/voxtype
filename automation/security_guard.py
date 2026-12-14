"""Security guard preventing automatic text insertion into password/protected fields."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from typing import Any, Optional

from automation.window_tracker import TargetWindowInfo

GWL_STYLE = -16
ES_PASSWORD = 0x0020
EM_GETPASSWORDCHAR = 0x00D2
SMTO_ABORTIFHUNG = 0x0002

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
TOKEN_QUERY = 0x0008
TOKEN_ELEVATION = 20

_SECURE_PROCESSES = frozenset({
    "credentialuibroker.exe",
    "consent.exe",
    "lockapp.exe",
    "logonui.exe",
})

_SECURE_CLASSES = frozenset({
    "credential dialog xaml host",
    "credentialuibroker",
    "securedesktop",
})

_SECURE_TITLE_PREFIXES = (
    "windows security",
    "user account control",
)


class _TOKEN_ELEVATION(ctypes.Structure):
    _fields_ = [("TokenIsElevated", wintypes.DWORD)]


@dataclass(frozen=True)
class SecurityCheckResult:
    """Result of evaluating whether a target window/control is safe for insertion."""

    allowed: bool
    reason: str = ""


class Win32SecurityBackend:
    """Win32 probes for password edit styles, elevation/UIPI, and secure windows."""

    def __init__(self) -> None:
        self._user32 = ctypes.windll.user32
        self._kernel32 = ctypes.windll.kernel32
        self._advapi32 = ctypes.windll.advapi32

    def get_window_style(self, hwnd: int) -> int:
        if not hwnd:
            return 0
        try:
            return int(self._user32.GetWindowLongW(wintypes.HWND(hwnd), GWL_STYLE))
        except Exception:
            return 0

    def get_password_char(self, hwnd: int) -> int:
        if not hwnd:
            return 0
        result = ctypes.c_size_t(0)
        ok = self._user32.SendMessageTimeoutW(
            wintypes.HWND(hwnd),
            EM_GETPASSWORDCHAR,
            0,
            0,
            SMTO_ABORTIFHUNG,
            100,
            ctypes.byref(result),
        )
        return int(result.value) if ok else 0

    def is_process_elevated(self, pid: int) -> Optional[bool]:
        if pid <= 0:
            return None
        proc = self._kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, wintypes.DWORD(pid))
        if not proc:
            # Access denied when querying a protected/elevated process from non-elevated process
            return True
        token = wintypes.HANDLE()
        try:
            if not self._advapi32.OpenProcessToken(proc, TOKEN_QUERY, ctypes.byref(token)):
                return None
            elev = _TOKEN_ELEVATION()
            ret_len = wintypes.DWORD(0)
            ok = self._advapi32.GetTokenInformation(
                token,
                TOKEN_ELEVATION,
                ctypes.byref(elev),
                ctypes.sizeof(elev),
                ctypes.byref(ret_len),
            )
            return bool(elev.TokenIsElevated) if ok else None
        finally:
            if token:
                self._kernel32.CloseHandle(token)
            self._kernel32.CloseHandle(proc)

    def get_current_process_elevated(self) -> bool:
        pid = int(self._kernel32.GetCurrentProcessId())
        return bool(self.is_process_elevated(pid))


class SecurityGuard:
    """Blocks text insertion into reliably detected password, UAC, or UIPI-protected targets."""

    def __init__(self, backend: Optional[Any] = None) -> None:
        self._api = backend if backend is not None else Win32SecurityBackend()

    def check_target(self, target: TargetWindowInfo) -> SecurityCheckResult:
        """Return `SecurityCheckResult(allowed=False, ...)` if target is protected."""
        proc_lower = target.process_name.strip().lower()
        class_lower = target.class_name.strip().lower()
        title_lower = target.title.strip().lower()

        if proc_lower in _SECURE_PROCESSES or class_lower in _SECURE_CLASSES:
            return SecurityCheckResult(
                allowed=False,
                reason=f"Blocked insertion into protected Windows security dialog ({target.process_name or target.class_name}).",
            )

        if any(title_lower.startswith(prefix) for prefix in _SECURE_TITLE_PREFIXES):
            return SecurityCheckResult(
                allowed=False,
                reason=f"Blocked insertion into Windows security prompt ('{target.title}').",
            )

        # Check Win32 ES_PASSWORD style and EM_GETPASSWORDCHAR on focused control
        for hwnd_to_check in {h for h in (target.focus_hwnd, target.hwnd) if h > 0}:
            style = self._api.get_window_style(hwnd_to_check)
            if style & ES_PASSWORD:
                return SecurityCheckResult(
                    allowed=False,
                    reason="Blocked insertion: focused control is a Win32 password field (ES_PASSWORD).",
                )
            pw_char = self._api.get_password_char(hwnd_to_check)
            if pw_char != 0:
                return SecurityCheckResult(
                    allowed=False,
                    reason="Blocked insertion: focused control has a masked password character.",
                )

        # Check UIPI elevation mismatch
        if target.process_id > 0:
            target_elevated = self._api.is_process_elevated(target.process_id)
            own_elevated = self._api.get_current_process_elevated()
            if target_elevated is True and not own_elevated:
                return SecurityCheckResult(
                    allowed=False,
                    reason=(
                        f"Blocked insertion: '{target.process_name or target.title}' is running with "
                        "Administrator privileges (Windows UIPI blocks non-elevated input)."
                    ),
                )

        return SecurityCheckResult(allowed=True)
