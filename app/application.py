"""Top-level VoxType application controller assembling UI, tray, and state."""

from __future__ import annotations

from typing import Optional

from PySide6.QtWidgets import QApplication

from app.state import ApplicationStateManager
from audio.audio_manager import AudioManager
from automation.automation_manager import TextAutomationManager
from config.settings import SettingsManager
from services.ollama_service import OllamaService
from services.speech_service import SpeechService
from tray.tray_manager import SystemTrayManager
from ui.floating_widget import FloatingMicWidget
from ui.icons import create_app_icon
from ui.main_window import MainWindow
from utils.logging_manager import LoggingManager, get_logger

logger = get_logger("app.application")


class VoxTypeApplication:
    """Owns and wires together VoxType's Phase 1 components."""

    def __init__(
        self,
        qt_app: QApplication,
        settings_manager: Optional[SettingsManager] = None,
        logging_manager: Optional[LoggingManager] = None,
        audio_manager: Optional[AudioManager] = None,
        speech_service: Optional[SpeechService] = None,
        ollama_service: Optional[OllamaService] = None,
        text_automation_manager: Optional[TextAutomationManager] = None,
        enable_speech: bool = True,
        enable_automation: bool = True,
    ) -> None:
        self.qt_app = qt_app
        self.logging_manager = logging_manager or LoggingManager()
        self.logging_manager.configure()

        self.qt_app.setApplicationName("VoxType")
        self.qt_app.setOrganizationName("VoxType")
        self.qt_app.setWindowIcon(create_app_icon())
        self.qt_app.setQuitOnLastWindowClosed(False)

        self.settings_manager = settings_manager or SettingsManager()
        self.audio_manager = audio_manager or AudioManager()
        self.speech_service = speech_service if speech_service is not None else (
            SpeechService() if enable_speech else None
        )
        self.ollama_service = ollama_service or OllamaService()
        self.automation_manager = text_automation_manager if text_automation_manager is not None else (
            TextAutomationManager() if enable_automation else None
        )
        self.state_manager = ApplicationStateManager(
            settings_manager=self.settings_manager,
            audio_manager=self.audio_manager,
            speech_service=self.speech_service,
            text_automation_manager=self.automation_manager,
            ollama_service=self.ollama_service,
        )

        self.main_window = MainWindow(self.state_manager)
        self.floating_widget = FloatingMicWidget(self.state_manager)
        self.tray_manager = SystemTrayManager(self.state_manager)

        self.main_window.set_tray_available(self.tray_manager.is_available)
        self._wire_signals()

    def _wire_signals(self) -> None:
        self.floating_widget.open_dashboard_requested.connect(self.show_dashboard)
        self.main_window.toggle_floating_widget_requested.connect(self.toggle_floating_widget)
        self.main_window.quit_requested.connect(self.quit)

        self.tray_manager.show_dashboard_requested.connect(self.show_dashboard)
        self.tray_manager.toggle_dashboard_requested.connect(self.toggle_dashboard)
        self.tray_manager.toggle_floating_widget_requested.connect(self.toggle_floating_widget)
        self.tray_manager.quit_requested.connect(self.quit)

        self.state_manager.config_changed.connect(self._sync_floating_widget_visibility)
        self.qt_app.aboutToQuit.connect(self._on_about_to_quit)

    def start(self) -> None:
        """Show the initial dashboard and floating microphone widget."""
        if not self.state_manager.config.start_minimized_to_tray or not self.tray_manager.is_available:
            self.main_window.show()
        if self.state_manager.config.floating_widget_visible:
            self.floating_widget.show()
        self.state_manager.check_ollama_connection()
        logger.info("VoxType started.")

    def show_dashboard(self) -> None:
        """Show and focus the main dashboard window."""
        self.main_window.showNormal()
        self.main_window.raise_()
        self.main_window.activateWindow()

    def toggle_dashboard(self) -> None:
        """Toggle main dashboard visibility from tray activation."""
        if self.main_window.isVisible() and not self.main_window.isMinimized():
            self.main_window.hide()
        else:
            self.show_dashboard()

    def toggle_floating_widget(self) -> None:
        """Toggle visibility of the floating microphone widget and persist preference."""
        new_visible = not self.floating_widget.isVisible()
        self.state_manager.update_config(floating_widget_visible=new_visible)

    def _sync_floating_widget_visibility(self, config) -> None:
        if config.floating_widget_visible and not self.floating_widget.isVisible():
            self.floating_widget.show()
        elif not config.floating_widget_visible and self.floating_widget.isVisible():
            self.floating_widget.hide()

    def quit(self) -> None:
        """Cleanly close all windows, tray, and exit Qt event loop."""
        logger.info("Quitting VoxType...")
        self.floating_widget.close()
        self.main_window.prepare_for_quit()
        self.tray_manager.cleanup()
        self.qt_app.quit()

    def _on_about_to_quit(self) -> None:
        self.state_manager.shutdown()
        self.tray_manager.cleanup()
        self.logging_manager.close()
