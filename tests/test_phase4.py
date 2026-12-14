"""Automated pytest suite for VoxType Phase 4 (Windows Text Automation)."""

from __future__ import annotations

import ctypes
from pathlib import Path
import sys
import threading
import time
from typing import Any, Optional

from PySide6.QtWidgets import QApplication
import pytest

from app.application import VoxTypeApplication
from app.state import AppState, ApplicationStateManager
from audio.audio_manager import AudioManager
from audio.device_manager import AudioDeviceManager
from audio.recorder import MicrophoneRecorder
from automation.automation_manager import TextAutomationManager
from automation.clipboard_manager import ClipboardManager
from automation.exceptions import (
    FocusRestoreError,
    InsertionCancelledError,
    TargetWindowUnavailableError,
    TextInsertionError,
)
from automation.security_guard import ES_PASSWORD, SecurityGuard
from automation.text_inserter import (
    INPUT,
    KEYEVENTF_KEYUP,
    KEYEVENTF_UNICODE,
    VK_RETURN,
    TextInserter,
    Win32SendInputBackend,
)
from automation.window_tracker import TargetWindowInfo, WindowTracker
from config.settings import SettingsManager
from services.speech_service import SpeechService
from speech.whisper_engine import FasterWhisperEngine
from utils.logging_manager import LoggingManager


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class _FakeWindowBackend:
    def __init__(self, windows: dict[int, dict[str, Any]], foreground: int = 0) -> None:
        self.windows = windows
        self.foreground = foreground
        self.current_tid = 999
        self.restored_hwnds: list[int] = []
        self.alt_tapped = False
        self.reject_focus_once = False
        self.reject_focus_always = False

    def get_foreground_window(self) -> int:
        return self.foreground

    def is_window(self, hwnd: int) -> bool:
        return hwnd in self.windows

    def is_window_visible(self, hwnd: int) -> bool:
        return hwnd in self.windows and self.windows[hwnd].get("visible", True)

    def is_iconic(self, hwnd: int) -> bool:
        return hwnd in self.windows and self.windows[hwnd].get("iconic", False)

    def get_window_text(self, hwnd: int) -> str:
        return str(self.windows.get(hwnd, {}).get("title", ""))

    def get_class_name(self, hwnd: int) -> str:
        return str(self.windows.get(hwnd, {}).get("class_name", ""))

    def get_window_thread_process_id(self, hwnd: int) -> tuple[int, int]:
        w = self.windows.get(hwnd, {})
        return int(w.get("tid", 0)), int(w.get("pid", 0))

    def get_current_thread_id(self) -> int:
        return self.current_tid

    def get_focused_child_hwnd(self, thread_id: int, fallback_hwnd: int) -> int:
        del thread_id
        return int(self.windows.get(fallback_hwnd, {}).get("focus_hwnd", fallback_hwnd))

    def get_process_name(self, pid: int) -> str:
        for w in self.windows.values():
            if w.get("pid") == pid:
                return str(w.get("process_name", ""))
        return ""

    def show_window_restore(self, hwnd: int) -> None:
        if hwnd in self.windows:
            self.windows[hwnd]["iconic"] = False
            self.restored_hwnds.append(hwnd)

    def attach_thread_input(self, id_attach: int, id_attach_to: int, attach: bool) -> bool:
        del id_attach, id_attach_to, attach
        return True

    def bring_to_top(self, hwnd: int) -> None:
        del hwnd

    def set_foreground_window(self, hwnd: int) -> bool:
        if self.reject_focus_always:
            return False
        if self.reject_focus_once:
            self.reject_focus_once = False
            return False
        if hwnd in self.windows:
            self.foreground = hwnd
            return True
        return False

    def tap_alt_key(self) -> None:
        self.alt_tapped = True


class _FakeSecurityBackend:
    def __init__(self, *, styles=None, pw_chars=None, elevated_pids=None, own_elevated=False) -> None:
        self.styles = styles or {}
        self.pw_chars = pw_chars or {}
        self.elevated_pids = elevated_pids or {}
        self.own_elevated = own_elevated

    def get_window_style(self, hwnd: int) -> int:
        return int(self.styles.get(hwnd, 0))

    def get_password_char(self, hwnd: int) -> int:
        return int(self.pw_chars.get(hwnd, 0))

    def is_process_elevated(self, pid: int) -> Optional[bool]:
        return self.elevated_pids.get(pid, False)

    def get_current_process_elevated(self) -> bool:
        return self.own_elevated


class _FakeClipboardBackend:
    def __init__(self, initial: Optional[str] = "prior-clip") -> None:
        self.value = initial

    def get_text(self) -> Optional[str]:
        return self.value

    def set_text(self, text: str) -> bool:
        self.value = text
        return True

    def clear(self) -> bool:
        self.value = ""
        return True


class _FakeSendInputBackend(Win32SendInputBackend):
    def __init__(self, *, fail_unicode: bool = False, delay_per_batch: float = 0.0) -> None:
        # Bypass WinDLL binding in pure mock mode
        self.fail_unicode = fail_unicode
        self.delay_per_batch = delay_per_batch
        self.sent_batches: list[list[INPUT]] = []

    def send_inputs(self, events: list[INPUT]) -> int:
        if self.delay_per_batch > 0:
            time.sleep(self.delay_per_batch)
        if self.fail_unicode and any(evt.ki.dwFlags & KEYEVENTF_UNICODE for evt in events):
            return 0
        self.sent_batches.append(list(events))
        return len(events)


def test_sendinput_struct_size_and_unicode_encoding() -> None:
    if sys.platform == "win32":
        expected = 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28
        assert ctypes.sizeof(INPUT) == expected

    backend = _FakeSendInputBackend()
    # Includes ASCII, Telugu, Hindi, newline, and non-BMP emoji (surrogate pair)
    sample = "Hi\nతెలుగు\nहिन्दी🚀"
    sent = backend.send_unicode_text(sample, chunk_size=100)
    assert sent > 0

    flat = [evt for batch in backend.sent_batches for evt in batch]
    assert any(evt.ki.wVk == VK_RETURN for evt in flat)
    unicode_downs = [
        evt.ki.wScan
        for evt in flat
        if (evt.ki.dwFlags & KEYEVENTF_UNICODE) and not (evt.ki.dwFlags & KEYEVENTF_KEYUP)
    ]
    decoded = bytes(
        b for unit in unicode_downs for b in int(unit).to_bytes(2, "little")
    ).decode("utf-16-le")
    assert decoded == "Hiతెలుగుहिन्दी🚀"


def test_window_tracker_ignores_voxtype_and_restores_target() -> None:
    windows = {
        101: {"title": "Untitled - Notepad", "class_name": "Notepad", "pid": 2001, "tid": 301, "process_name": "notepad.exe", "focus_hwnd": 102, "iconic": True},
        201: {"title": "VoxType", "class_name": "Qt6QWindowIcon", "pid": 5000, "tid": 501, "process_name": "python.exe"},
        301: {"title": "", "class_name": "Shell_TrayWnd", "pid": 1000, "tid": 101, "process_name": "explorer.exe"},
    }
    api = _FakeWindowBackend(windows, foreground=101)
    api.reject_focus_once = True
    tracker = WindowTracker(backend=api, own_pid=5000)

    target = tracker.capture_foreground()
    assert target is not None
    assert target.hwnd == 101
    assert target.focus_hwnd == 102
    assert target.process_name == "notepad.exe"

    # Switching to VoxType or taskbar preserves the last external target
    api.foreground = 201
    assert tracker.capture_foreground().hwnd == 101
    api.foreground = 301
    assert tracker.capture_foreground().hwnd == 101

    # Restoring focus unminimizes Notepad and uses Alt-key fallback when needed
    api.foreground = 201
    restored = tracker.restore_focus(target, settle_seconds=0.0)
    assert restored.hwnd == 101
    assert 101 in api.restored_hwnds
    assert api.alt_tapped is True
    assert api.foreground == 101

    # Rejecting focus permanently raises FocusRestoreError
    api.foreground = 201
    api.reject_focus_always = True
    with pytest.raises(FocusRestoreError):
        tracker.restore_focus(target, settle_seconds=0.0)

    # Closing target raises TargetWindowUnavailableError
    del windows[101]
    with pytest.raises(TargetWindowUnavailableError):
        tracker.restore_focus(target, settle_seconds=0.0)


def test_security_guard_blocks_password_and_protected_targets() -> None:
    base_target = TargetWindowInfo(
        hwnd=10,
        focus_hwnd=11,
        title="Document - Notepad",
        class_name="Notepad",
        process_id=100,
        process_name="notepad.exe",
        thread_id=1,
        captured_at=0.0,
    )

    guard_ok = SecurityGuard(backend=_FakeSecurityBackend())
    assert guard_ok.check_target(base_target).allowed is True

    guard_style = SecurityGuard(backend=_FakeSecurityBackend(styles={11: ES_PASSWORD}))
    res_style = guard_style.check_target(base_target)
    assert res_style.allowed is False
    assert "ES_PASSWORD" in res_style.reason

    guard_char = SecurityGuard(backend=_FakeSecurityBackend(pw_chars={11: ord("*")}))
    assert guard_char.check_target(base_target).allowed is False

    guard_uipi = SecurityGuard(backend=_FakeSecurityBackend(elevated_pids={100: True}, own_elevated=False))
    res_uipi = guard_uipi.check_target(base_target)
    assert res_uipi.allowed is False
    assert "UIPI" in res_uipi.reason

    cred_target = TargetWindowInfo(
        hwnd=20,
        focus_hwnd=20,
        title="Windows Security",
        class_name="Credential Dialog Xaml Host",
        process_id=200,
        process_name="CredentialUIBroker.exe",
        thread_id=2,
        captured_at=0.0,
    )
    assert guard_ok.check_target(cred_target).allowed is False


def test_text_inserter_clipboard_fallback_preserves_clipboard_and_cancels() -> None:
    clip_backend = _FakeClipboardBackend(initial="Keep This Clipboard")
    clip_mgr = ClipboardManager(backend=clip_backend)

    # Primary SendInput fails -> falls back to Ctrl+V and restores previous clipboard
    sender_fallback = _FakeSendInputBackend(fail_unicode=True)
    inserter = TextInserter(
        send_backend=sender_fallback,
        clipboard_manager=clip_mgr,
        paste_settle_seconds=0.0,
    )
    res = inserter.insert_text(
        "నమస్కారం VoxType",
        strategy="auto",
        preserve_clipboard=True,
        target_title="Untitled - Notepad",
    )
    assert res.success is True
    assert res.method_used == "clipboard_fallback"
    assert clip_backend.value == "Keep This Clipboard"

    # Cancellation raises InsertionCancelledError
    cancel_ev = threading.Event()
    cancel_ev.set()
    with pytest.raises(InsertionCancelledError):
        inserter.insert_text("Cancelled text", cancel_event=cancel_ev)

    # Explicit sendinput mode fails cleanly instead of falling back
    with pytest.raises(TextInsertionError):
        inserter.insert_text("Strict", strategy="sendinput")


def test_end_to_end_phase4_auto_and_manual_insert_with_ui(qapp: QApplication, tmp_path: Path) -> None:
    from tests.test_phase2 import _FakeSoundDevice
    from tests.test_phase3 import _FakeModelManager, _FakeWhisperModel, _sample_speech_audio

    windows = {
        701: {
            "title": "Untitled - Notepad",
            "class_name": "Notepad",
            "pid": 8888,
            "tid": 77,
            "process_name": "notepad.exe",
            "focus_hwnd": 702,
        }
    }
    win_api = _FakeWindowBackend(windows, foreground=701)
    tracker = WindowTracker(backend=win_api, own_pid=999999)
    guard = SecurityGuard(backend=_FakeSecurityBackend())
    send_backend = _FakeSendInputBackend()
    clip_mgr = ClipboardManager(backend=_FakeClipboardBackend("Old"))
    inserter = TextInserter(send_backend=send_backend, clipboard_manager=clip_mgr, paste_settle_seconds=0.0)
    auto_mgr = TextAutomationManager(
        window_tracker=tracker,
        security_guard=guard,
        text_inserter=inserter,
        enable_polling=False,
    )
    auto_mgr.capture_target()

    fake_sd = _FakeSoundDevice(
        devices=[{"name": "Mic", "max_input_channels": 1, "hostapi": 0, "default_samplerate": 16000.0}],
        default_in=0,
    )
    audio_mgr = AudioManager(
        device_manager=AudioDeviceManager(backend=fake_sd),
        recorder=MicrophoneRecorder(backend=fake_sd),
    )

    mgr = _FakeModelManager(downloaded_models={"small"})
    fake_model = _FakeWhisperModel("small")
    speech_svc = SpeechService(
        engine=FasterWhisperEngine(model_manager=mgr, model_factory=lambda *a, **kw: fake_model),
        model_manager=mgr,
    )

    settings_mgr = SettingsManager(config_dir=tmp_path / "cfg", data_dir=tmp_path / "data")
    log_mgr = LoggingManager(log_dir=tmp_path / "logs")
    app_ctrl = VoxTypeApplication(
        qapp,
        settings_manager=settings_mgr,
        logging_manager=log_mgr,
        audio_manager=audio_mgr,
        speech_service=speech_svc,
        text_automation_manager=auto_mgr,
    )
    app_ctrl.start()

    # 1. Auto-insert workflow via Floating Widget: LISTENING -> PROCESSING -> INSERTING -> IDLE
    app_ctrl.floating_widget.mic_button.click()
    assert app_ctrl.state_manager.state == AppState.LISTENING
    fake_sd.created_streams[0].push_audio(_sample_speech_audio(0.6).reshape(-1, 1))
    deadline = time.monotonic() + 2.0
    while audio_mgr.buffer.sample_count < 8000 and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.02)

    app_ctrl.floating_widget.mic_button.click()
    deadline = time.monotonic() + 3.0
    while app_ctrl.state_manager.state in (AppState.PROCESSING, AppState.INSERTING) and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.02)
    qapp.processEvents()

    assert app_ctrl.state_manager.state == AppState.IDLE
    assert len(send_backend.sent_batches) >= 1
    assert "Inserted" in app_ctrl.state_manager.snapshot.last_insertion_summary

    # 2. Disable auto-insert, edit/use manual Insert button on Voice Typing page
    voice_page = app_ctrl.main_window.stack.widget(1)
    voice_page.auto_insert_chk.setChecked(False)
    assert app_ctrl.state_manager.config.auto_insert_text is False

    batches_before = len(send_backend.sent_batches)
    voice_page.editor.setPlainText("Manual Telugu: తెలుగు")
    voice_page.insert_btn.click()

    deadline = time.monotonic() + 2.0
    while app_ctrl.state_manager.state == AppState.INSERTING and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.02)
    qapp.processEvents()

    assert app_ctrl.state_manager.state == AppState.IDLE
    assert len(send_backend.sent_batches) > batches_before

    # 3. Closed target window produces clear ERROR while keeping recognized text intact
    del windows[701]
    voice_page.insert_btn.click()
    deadline = time.monotonic() + 2.0
    while app_ctrl.state_manager.state == AppState.INSERTING and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.02)
    qapp.processEvents()

    assert app_ctrl.state_manager.state == AppState.ERROR
    assert "closed" in app_ctrl.state_manager.snapshot.error_message.lower() or "target" in app_ctrl.state_manager.snapshot.error_message.lower()
    assert voice_page.editor.toPlainText() == "Manual Telugu: తెలుగు"

    app_ctrl.floating_widget.close()
    app_ctrl.main_window.prepare_for_quit()
    app_ctrl.tray_manager.cleanup()
    app_ctrl.state_manager.shutdown()
    log_mgr.close()


def test_cancel_active_insertion_from_floating_widget(qapp: QApplication, tmp_path: Path) -> None:
    windows = {
        901: {"title": "Editor", "class_name": "Chrome_WidgetWin_1", "pid": 4321, "tid": 12, "process_name": "Code.exe"}
    }
    win_api = _FakeWindowBackend(windows, foreground=901)
    tracker = WindowTracker(backend=win_api, own_pid=999999)
    slow_sender = _FakeSendInputBackend(delay_per_batch=0.06)
    inserter = TextInserter(send_backend=slow_sender, clipboard_manager=_FakeClipboardBackend())
    auto_mgr = TextAutomationManager(
        window_tracker=tracker,
        security_guard=SecurityGuard(backend=_FakeSecurityBackend()),
        text_inserter=inserter,
        enable_polling=False,
    )
    auto_mgr.capture_target()

    sm = ApplicationStateManager(
        settings_manager=SettingsManager(config_dir=tmp_path / "cfg", data_dir=tmp_path / "data"),
        text_automation_manager=auto_mgr,
    )
    from ui.floating_widget import FloatingMicWidget

    widget = FloatingMicWidget(sm)
    long_short_chunks = "A" * 200  # <= 400 so it uses chunked SendInput
    assert sm.insert_text_manually(long_short_chunks) is True
    assert sm.state == AppState.INSERTING
    assert widget.pause_button.text() == "Cancel"

    time.sleep(0.04)
    widget.pause_button.click()

    deadline = time.monotonic() + 2.0
    while sm.state == AppState.INSERTING and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.02)
    qapp.processEvents()

    assert sm.state == AppState.IDLE
    assert "cancelled" in sm.snapshot.status_message.lower()
    widget.close()
    sm.shutdown()
