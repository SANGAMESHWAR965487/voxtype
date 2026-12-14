"""Automated pytest suite for VoxType Phase 1 components."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
import pytest

from app.application import VoxTypeApplication
from app.state import AppState, ApplicationStateManager
from config.settings import AppConfig, SettingsManager
from tray.tray_manager import SystemTrayManager
from ui.floating_widget import FloatingMicWidget
from ui.main_window import MainWindow
from utils.environment import collect_environment_info
from utils.logging_manager import LoggingManager, get_logger


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_settings_manager_roundtrip_and_recovery(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    data_dir = tmp_path / "data"
    manager = SettingsManager(config_dir=cfg_dir, data_dir=data_dir)

    loaded = manager.load()
    assert loaded == AppConfig()
    assert manager.config_file.exists()

    updated = loaded.model_copy(update={"theme": "light", "selected_language": "te", "selected_model": "base"})
    manager.save(updated)
    reloaded = manager.load()
    assert reloaded.theme == "light"
    assert reloaded.selected_language == "te"
    assert reloaded.selected_model == "base"

    # Corrupt file recovery
    manager.config_file.write_text("{not valid json", encoding="utf-8")
    recovered = manager.load()
    assert recovered == AppConfig()


def test_settings_manager_direct_write_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manager = SettingsManager(config_dir=tmp_path / "cfg", data_dir=tmp_path / "data")
    cfg = AppConfig(theme="light")

    def _raise_replace(self: Path, target: Path) -> Path:
        raise PermissionError(5, "Access is denied", str(self))

    monkeypatch.setattr(Path, "replace", _raise_replace)
    manager.save(cfg)
    assert manager.load().theme == "light"


def test_logging_manager_creates_log_and_buffers(tmp_path: Path) -> None:
    log_mgr = LoggingManager(log_dir=tmp_path / "logs")
    log_file = log_mgr.configure()
    assert log_file.exists()

    test_logger = get_logger("tests.phase1")
    test_logger.info("Phase 1 test log entry")
    entries = log_mgr.buffer_handler.get_entries()
    assert any("Phase 1 test log entry" in line for line in entries)


def test_environment_info_snapshot() -> None:
    info = collect_environment_info()
    assert info.python_version
    assert info.cpu_cores >= 1
    assert info.total_ram_gb > 0


def test_state_manager_transitions_and_config(qapp: QApplication, tmp_path: Path) -> None:
    del qapp
    settings_mgr = SettingsManager(config_dir=tmp_path / "cfg", data_dir=tmp_path / "data")
    sm = ApplicationStateManager(settings_manager=settings_mgr)

    seen_states: list[AppState] = []
    sm.state_changed.connect(lambda st, _msg: seen_states.append(st))

    assert sm.state == AppState.IDLE
    # Invalid direct transitions from IDLE
    assert sm.pause_listening() is False
    assert sm.set_inserting() is False

    # Valid workflow transitions
    assert sm.start_listening() is True
    assert sm.state == AppState.LISTENING
    assert sm.pause_listening() is True
    assert sm.state == AppState.PAUSED
    assert sm.resume_listening() is True
    assert sm.state == AppState.LISTENING
    assert sm.set_processing("Processing...") is True
    assert sm.state == AppState.PROCESSING
    assert sm.set_inserting("Inserting...") is True
    assert sm.state == AppState.INSERTING
    assert sm.stop_listening() is True
    assert sm.state == AppState.IDLE

    # Error & recovery
    assert sm.set_error("Mic disconnected") is True
    assert sm.state == AppState.ERROR
    assert sm.snapshot.error_message == "Mic disconnected"
    assert sm.clear_error() is True
    assert sm.state == AppState.IDLE

    # Transcription preview & word count
    sm.set_recent_transcription("Hello VoxType world", detected_language="en")
    assert sm.snapshot.word_count == 3
    sm.clear_transcription()
    assert sm.snapshot.recent_transcription == ""
    assert sm.snapshot.word_count == 0

    # Config update persistence
    sm.update_config(theme="light", selected_language="hi")
    reloaded = json.loads(settings_mgr.config_file.read_text(encoding="utf-8"))
    assert reloaded["theme"] == "light"
    assert reloaded["selected_language"] == "hi"

    assert seen_states == [
        AppState.LISTENING,
        AppState.PAUSED,
        AppState.LISTENING,
        AppState.PROCESSING,
        AppState.INSERTING,
        AppState.IDLE,
        AppState.ERROR,
        AppState.IDLE,
    ]
    sm.shutdown()


def test_main_window_and_floating_widget_ui(qapp: QApplication, tmp_path: Path) -> None:
    del qapp
    settings_mgr = SettingsManager(config_dir=tmp_path / "cfg", data_dir=tmp_path / "data")
    sm = ApplicationStateManager(settings_manager=settings_mgr)

    window = MainWindow(sm)
    floating = FloatingMicWidget(sm)

    # Check all 9 navigation pages exist
    assert len(window.NAV_ITEMS) == 9
    assert window.stack.count() == 9
    for key, _label in window.NAV_ITEMS:
        window.navigate_to(key)

    # Check non-focus-stealing flags on floating widget
    flags = floating.windowFlags()
    assert flags & Qt.WindowType.WindowStaysOnTopHint
    assert flags & Qt.WindowType.FramelessWindowHint
    assert flags & Qt.WindowType.WindowDoesNotAcceptFocus
    assert floating.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)

    # Drive all states across both widgets
    sm.start_listening()
    assert floating.state_label.text() == "Listening"
    assert floating.pause_button.isEnabled()

    sm.pause_listening()
    assert floating.state_label.text() == "Paused"
    assert floating.pause_button.text() == "Resume"

    sm.set_processing()
    assert floating.state_label.text() == "Processing"

    sm.set_inserting()
    assert floating.state_label.text() == "Inserting"

    sm.set_error("Test error")
    assert floating.state_label.text() == "Error"

    sm.clear_error()
    assert floating.state_label.text() == "Idle"

    # Toggle theme
    window.theme_toggle_btn.click()
    assert sm.config.theme == "light"

    floating.close()
    window.prepare_for_quit()
    sm.shutdown()


def test_application_and_tray_lifecycle(qapp: QApplication, tmp_path: Path) -> None:
    settings_mgr = SettingsManager(config_dir=tmp_path / "cfg", data_dir=tmp_path / "data")
    log_mgr = LoggingManager(log_dir=tmp_path / "logs")

    app_ctrl = VoxTypeApplication(qapp, settings_manager=settings_mgr, logging_manager=log_mgr)
    assert isinstance(app_ctrl.tray_manager, SystemTrayManager)

    app_ctrl.start()
    assert app_ctrl.main_window.isVisible()
    assert app_ctrl.floating_widget.isVisible()

    # Toggle floating widget visibility
    app_ctrl.toggle_floating_widget()
    assert app_ctrl.state_manager.config.floating_widget_visible is False
    assert app_ctrl.floating_widget.isVisible() is False

    app_ctrl.toggle_floating_widget()
    assert app_ctrl.state_manager.config.floating_widget_visible is True
    assert app_ctrl.floating_widget.isVisible() is True

    # Toggle dashboard
    app_ctrl.toggle_dashboard()
    assert app_ctrl.main_window.isVisible() is False
    app_ctrl.toggle_dashboard()
    assert app_ctrl.main_window.isVisible() is True

    app_ctrl.floating_widget.close()
    app_ctrl.main_window.prepare_for_quit()
    app_ctrl.tray_manager.cleanup()
    app_ctrl.state_manager.shutdown()
