"""Main desktop dashboard window for VoxType."""

from __future__ import annotations

from typing import Dict, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.state import AppSnapshot, AppState, ApplicationStateManager
from config.settings import APP_VERSION, AppConfig
from ui.icons import create_app_icon, create_mic_pixmap
from ui.pages.dashboard_page import DashboardPage
from ui.pages.navigation_pages import (
    AISettingsPage,
    AboutPage,
    AudioSettingsPage,
    KeyboardShortcutsPage,
    LanguagesPage,
    PrivacyPage,
    TranscriptionHistoryPage,
    VoiceTypingPage,
)
from ui.theme import build_stylesheet, get_palette, get_state_color


class MainWindow(QMainWindow):
    """Primary VoxType desktop application window with sidebar navigation."""

    toggle_floating_widget_requested = Signal()
    quit_requested = Signal()

    NAV_ITEMS: list[tuple[str, str]] = [
        ("dashboard", "Dashboard"),
        ("voice_typing", "Voice Typing"),
        ("history", "Transcription History"),
        ("languages", "Languages"),
        ("ai_settings", "AI Settings"),
        ("audio_settings", "Audio Settings"),
        ("shortcuts", "Keyboard Shortcuts"),
        ("privacy", "Privacy"),
        ("about", "About"),
    ]

    def __init__(
        self,
        state_manager: ApplicationStateManager,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._state_manager = state_manager
        self._tray_available = False
        self._force_quit = False
        self._notified_tray_minimize = False
        self._nav_buttons: Dict[str, QPushButton] = {}
        self._page_indices: Dict[str, int] = {}

        self.setWindowTitle("VoxType — Multilingual AI Voice Typing Assistant")
        self.setMinimumSize(980, 660)
        self.resize(1120, 720)
        self.setWindowIcon(create_app_icon())

        self._build_ui()
        self._connect_signals()
        self._apply_theme(self._state_manager.config)
        self._sync_snapshot(self._state_manager.snapshot)
        self.navigate_to("dashboard")

    def set_tray_available(self, available: bool) -> None:
        """Inform the window whether a system tray icon is active for minimize-to-tray."""
        self._tray_available = available

    def prepare_for_quit(self) -> None:
        """Allow the window to close permanently without minimizing to tray."""
        self._force_quit = True
        self.close()

    def _build_ui(self) -> None:
        root = QWidget(self)
        root.setObjectName("MainRoot")
        self.setCentralWidget(root)

        main_layout = QHBoxLayout(root)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Left Sidebar
        sidebar = QFrame(root)
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(228)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(14, 18, 14, 16)
        side_layout.setSpacing(6)

        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)
        logo_label = QLabel(sidebar)
        logo_pix = create_mic_pixmap(size=32, bg_color="#2563EB", fg_color="#FFFFFF")
        logo_label.setPixmap(logo_pix)
        brand_text_col = QVBoxLayout()
        brand_text_col.setSpacing(0)
        brand_name = QLabel("VoxType", sidebar)
        brand_name.setStyleSheet("font-size: 17px; font-weight: 700;")
        brand_ver = QLabel(f"v{APP_VERSION}", sidebar)
        brand_ver.setProperty("class", "MutedText")
        brand_text_col.addWidget(brand_name)
        brand_text_col.addWidget(brand_ver)
        brand_row.addWidget(logo_label)
        brand_row.addLayout(brand_text_col)
        brand_row.addStretch(1)
        side_layout.addLayout(brand_row)
        side_layout.addSpacing(12)

        for key, label in self.NAV_ITEMS:
            btn = QPushButton(label, sidebar)
            btn.setProperty("class", "NavButton")
            btn.setProperty("active", "false")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, k=key: self.navigate_to(k))
            side_layout.addWidget(btn)
            self._nav_buttons[key] = btn

        side_layout.addStretch(1)

        footer_note = QLabel("Offline-first • Windows 11\nPhase 1 Desktop UI", sidebar)
        footer_note.setProperty("class", "MutedText")
        side_layout.addWidget(footer_note)

        main_layout.addWidget(sidebar)

        # Right Area: Header + Stacked Pages
        content_col = QVBoxLayout()
        content_col.setContentsMargins(0, 0, 0, 0)
        content_col.setSpacing(0)

        header = QFrame(root)
        header.setObjectName("HeaderBar")
        header.setFixedHeight(56)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(20, 8, 20, 8)
        header_layout.setSpacing(10)

        self.status_pill = QLabel("Idle", header)
        self.status_pill.setStyleSheet("padding: 5px 12px; border-radius: 12px; font-weight: 600;")
        header_layout.addWidget(self.status_pill)

        self.status_detail = QLabel("", header)
        self.status_detail.setProperty("class", "MutedText")
        header_layout.addWidget(self.status_detail, 1)

        self.widget_toggle_btn = QPushButton("Hide Floating Mic", header)
        self.widget_toggle_btn.setProperty("class", "SecondaryButton")
        self.widget_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        header_layout.addWidget(self.widget_toggle_btn)

        self.theme_toggle_btn = QPushButton("Light Theme", header)
        self.theme_toggle_btn.setProperty("class", "SecondaryButton")
        self.theme_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        header_layout.addWidget(self.theme_toggle_btn)

        self.close_btn = QPushButton("×", header)
        self.close_btn.setObjectName("CloseButton")
        self.close_btn.setFixedSize(34, 34)
        self.close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_btn.setAccessibleName("Close VoxType")
        self.close_btn.setToolTip("Quit VoxType")
        header_layout.addWidget(self.close_btn)

        content_col.addWidget(header)

        self.stack = QStackedWidget(root)
        pages: dict[str, QWidget] = {
            "dashboard": DashboardPage(self._state_manager, self),
            "voice_typing": VoiceTypingPage(self._state_manager, self),
            "history": TranscriptionHistoryPage(self._state_manager, self),
            "languages": LanguagesPage(self._state_manager, self),
            "ai_settings": AISettingsPage(self._state_manager, self),
            "audio_settings": AudioSettingsPage(self._state_manager, self),
            "shortcuts": KeyboardShortcutsPage(self._state_manager, self),
            "privacy": PrivacyPage(self._state_manager, self),
            "about": AboutPage(parent=self),
        }
        for key, page_widget in pages.items():
            idx = self.stack.addWidget(page_widget)
            self._page_indices[key] = idx

        content_col.addWidget(self.stack, 1)
        main_layout.addLayout(content_col, 1)

    def _connect_signals(self) -> None:
        self.widget_toggle_btn.clicked.connect(self.toggle_floating_widget_requested.emit)
        self.theme_toggle_btn.clicked.connect(self._toggle_theme)
        self.close_btn.clicked.connect(self.quit_requested.emit)
        self._state_manager.snapshot_updated.connect(self._sync_snapshot)
        self._state_manager.config_changed.connect(self._apply_theme)

    def navigate_to(self, page_key: str) -> None:
        """Switch the active stacked page and highlight its sidebar button."""
        if page_key not in self._page_indices:
            return
        self.stack.setCurrentIndex(self._page_indices[page_key])
        for key, btn in self._nav_buttons.items():
            btn.setProperty("active", "true" if key == page_key else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _toggle_theme(self) -> None:
        current = self._state_manager.config.theme
        self._state_manager.update_config(theme="light" if current == "dark" else "dark")

    def _apply_theme(self, config: AppConfig) -> None:
        palette = get_palette(config.theme)
        self.setStyleSheet(build_stylesheet(palette))
        self.theme_toggle_btn.setText("Light Theme" if config.theme == "dark" else "Dark Theme")
        self.widget_toggle_btn.setText(
            "Hide Floating Mic" if config.floating_widget_visible else "Show Floating Mic"
        )
        self._sync_snapshot(self._state_manager.snapshot)

    def _sync_snapshot(self, snapshot: AppSnapshot) -> None:
        palette = get_palette(self._state_manager.config.theme)
        color = get_state_color(snapshot.state, palette)
        self.status_pill.setText(f"● {snapshot.state.label}")
        self.status_pill.setStyleSheet(
            f"background-color: {palette.bg_surface_alt}; "
            f"color: {color}; "
            f"border: 1px solid {color}; "
            f"padding: 4px 12px; border-radius: 12px; font-weight: 700;"
        )
        self.status_detail.setText(snapshot.status_message)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if (
            not self._force_quit
            and self._tray_available
            and self._state_manager.config.minimize_to_tray_on_close
        ):
            event.ignore()
            self.hide()
            if not self._notified_tray_minimize:
                self._notified_tray_minimize = True
                self._state_manager.notification_requested.emit(
                    "VoxType Minimized",
                    "VoxType is still running in the system tray.",
                )
            return
        super().closeEvent(event)
