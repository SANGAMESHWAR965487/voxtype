"""System tray integration manager for VoxType."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

from app.state import AppSnapshot, AppState, ApplicationStateManager
from config.settings import AppConfig
from ui.icons import create_state_tray_icon
from utils.logging_manager import get_logger

logger = get_logger("tray.tray_manager")


class SystemTrayManager(QObject):
    """Manages the Windows system tray icon, menu actions, and notifications."""

    show_dashboard_requested = Signal()
    toggle_dashboard_requested = Signal()
    toggle_floating_widget_requested = Signal()
    quit_requested = Signal()

    def __init__(
        self,
        state_manager: ApplicationStateManager,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._state_manager = state_manager
        self._tray_icon: Optional[QSystemTrayIcon] = None
        self._available = QSystemTrayIcon.isSystemTrayAvailable()

        if not self._available:
            logger.warning("System tray is not available in the current environment.")
            return

        self._tray_icon = QSystemTrayIcon(create_state_tray_icon(AppState.IDLE), self)
        self._menu = QMenu()
        self._build_menu()
        self._tray_icon.setContextMenu(self._menu)

        self._tray_icon.activated.connect(self._on_activated)
        self._state_manager.snapshot_updated.connect(self._on_snapshot_updated)
        self._state_manager.config_changed.connect(self._on_config_changed)
        self._state_manager.notification_requested.connect(self.show_notification)

        self._on_snapshot_updated(self._state_manager.snapshot)
        self._on_config_changed(self._state_manager.config)
        self._tray_icon.show()
        logger.info("System tray icon initialized and shown.")

    @property
    def is_available(self) -> bool:
        return self._available and self._tray_icon is not None

    def _build_menu(self) -> None:
        self.action_show_dashboard = QAction("Open Dashboard", self._menu)
        self.action_show_dashboard.triggered.connect(self.show_dashboard_requested.emit)
        self._menu.addAction(self.action_show_dashboard)

        self.action_toggle_widget = QAction("Hide Floating Mic", self._menu)
        self.action_toggle_widget.triggered.connect(self.toggle_floating_widget_requested.emit)
        self._menu.addAction(self.action_toggle_widget)

        self._menu.addSeparator()

        self.action_toggle_listen = QAction("Start Listening", self._menu)
        self.action_toggle_listen.triggered.connect(self._state_manager.toggle_listening)
        self._menu.addAction(self.action_toggle_listen)

        self.action_toggle_pause = QAction("Pause", self._menu)
        self.action_toggle_pause.triggered.connect(self._state_manager.toggle_pause)
        self._menu.addAction(self.action_toggle_pause)

        self._menu.addSeparator()

        self.action_theme = QAction("Switch to Light Theme", self._menu)
        self.action_theme.triggered.connect(self._toggle_theme)
        self._menu.addAction(self.action_theme)

        self._menu.addSeparator()

        self.action_quit = QAction("Quit VoxType", self._menu)
        self.action_quit.triggered.connect(self.quit_requested.emit)
        self._menu.addAction(self.action_quit)

    def _toggle_theme(self) -> None:
        current = self._state_manager.config.theme
        self._state_manager.update_config(theme="light" if current == "dark" else "dark")

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.toggle_dashboard_requested.emit()

    def _on_snapshot_updated(self, snapshot: AppSnapshot) -> None:
        if not self._tray_icon:
            return
        self._tray_icon.setIcon(create_state_tray_icon(snapshot.state))
        self._tray_icon.setToolTip(f"VoxType — {snapshot.state.label}\n{snapshot.status_message}")

        is_active = snapshot.state in (AppState.LISTENING, AppState.PAUSED)
        self.action_toggle_listen.setText("Stop Listening" if is_active else "Start Listening")
        self.action_toggle_pause.setEnabled(is_active)
        self.action_toggle_pause.setText("Resume" if snapshot.state == AppState.PAUSED else "Pause")

    def _on_config_changed(self, config: AppConfig) -> None:
        if not self._tray_icon:
            return
        self.action_toggle_widget.setText(
            "Hide Floating Mic" if config.floating_widget_visible else "Show Floating Mic"
        )
        self.action_theme.setText(
            "Switch to Light Theme" if config.theme == "dark" else "Switch to Dark Theme"
        )

    def show_notification(self, title: str, message: str) -> None:
        """Display a native tray notification if tray is available."""
        if self._tray_icon and self._tray_icon.isVisible():
            self._tray_icon.showMessage(title, message, QSystemTrayIcon.MessageIcon.Information, 3000)

    def cleanup(self) -> None:
        """Hide and release the tray icon cleanly on exit."""
        if self._tray_icon:
            self._tray_icon.hide()
            self._tray_icon = None
