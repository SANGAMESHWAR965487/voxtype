"""Always-on-top, draggable, non-focus-stealing floating microphone widget."""

from __future__ import annotations

from collections import deque
import math
from typing import Optional

from PySide6.QtCore import QPoint, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QContextMenuEvent, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QWidget,
)

from app.state import AppSnapshot, AppState, ApplicationStateManager
from audio.audio_preprocessor import AudioMetrics
from config.settings import AppConfig, LanguageCode
from ui.icons import create_mic_pixmap
from ui.theme import get_palette, get_state_color


class StatusWaveformIndicator(QWidget):
    """Compact visual indicator showing real-time waveform, loading pulse, or status dot."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedSize(54, 28)
        self._state = AppState.IDLE
        self._level = 0.0
        self._bar_levels: deque[float] = deque([0.12] * 7, maxlen=7)
        self._speech_active = False
        self._clipped = False
        self._phase = 0.0
        self._accent_color = QColor("#64748B")

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(70)
        self._anim_timer.timeout.connect(self._advance_animation)

    def set_state(self, state: AppState, color_hex: str) -> None:
        self._state = state
        self._accent_color = QColor(color_hex)
        if state != AppState.LISTENING:
            self._level = 0.0
            self._speech_active = False
            self._clipped = False
            self._bar_levels = deque([0.12] * 7, maxlen=7)
        if state in (AppState.PROCESSING, AppState.INSERTING):
            if not self._anim_timer.isActive():
                self._anim_timer.start()
        elif state == AppState.LISTENING:
            if not self._anim_timer.isActive():
                self._anim_timer.start()
        else:
            self._anim_timer.stop()
        self.update()

    def set_level(self, level: float) -> None:
        clamped = max(0.0, min(1.0, float(level)))
        # Fast attack, smooth decay so speech peaks feel crisp
        self._level = clamped if clamped >= self._level else (0.65 * self._level + 0.35 * clamped)
        if self._state == AppState.LISTENING:
            self._bar_levels.append(max(0.14, self._level))
            self.update()

    def set_activity(self, is_speech: bool, is_clipped: bool) -> None:
        self._speech_active = is_speech
        self._clipped = is_clipped
        if self._state == AppState.LISTENING:
            self.update()

    def _advance_animation(self) -> None:
        self._phase += 0.35
        if self._state == AppState.LISTENING:
            # Gentle decay when quiet between audio frames
            self._level *= 0.90
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = self.width()
        h = self.height()
        cy = h / 2.0

        if self._state == AppState.LISTENING:
            bar_count = 7
            bar_w = 4.0
            gap = 3.5
            total_w = bar_count * bar_w + (bar_count - 1) * gap
            start_x = (w - total_w) / 2.0
            painter.setPen(Qt.PenStyle.NoPen)
            bar_color = QColor("#EF4444") if self._clipped else QColor(self._accent_color)
            if not self._speech_active and not self._clipped:
                bar_color.setAlphaF(0.65)
            painter.setBrush(bar_color)
            levels = list(self._bar_levels)
            for idx in range(bar_count):
                amp = max(0.14, min(1.0, levels[idx]))
                bh = max(4.0, (h - 6.0) * amp)
                x = start_x + idx * (bar_w + gap)
                y = cy - bh / 2.0
                painter.drawRoundedRect(QRectF(x, y, bar_w, bh), 2.0, 2.0)

        elif self._state in (AppState.PROCESSING, AppState.INSERTING):
            dot_count = 3
            dot_r = 4.0
            gap = 8.0
            total_w = dot_count * (dot_r * 2) + (dot_count - 1) * gap
            start_x = (w - total_w) / 2.0
            painter.setPen(Qt.PenStyle.NoPen)
            for idx in range(dot_count):
                pulse = 0.5 + 0.5 * math.sin(self._phase * 1.4 - idx * 0.9)
                color = QColor(self._accent_color)
                color.setAlphaF(0.35 + 0.65 * pulse)
                painter.setBrush(color)
                x = start_x + idx * (dot_r * 2 + gap)
                y = cy - dot_r - pulse * 2.5
                painter.drawEllipse(QRectF(x, y, dot_r * 2, dot_r * 2))

        elif self._state == AppState.PAUSED:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(self._accent_color)
            bar_w = 5.0
            bar_h = 14.0
            painter.drawRoundedRect(QRectF(w / 2.0 - 7.0, cy - bar_h / 2.0, bar_w, bar_h), 2.0, 2.0)
            painter.drawRoundedRect(QRectF(w / 2.0 + 2.0, cy - bar_h / 2.0, bar_w, bar_h), 2.0, 2.0)

        elif self._state == AppState.ERROR:
            pen = QPen(self._accent_color, 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            cx = w / 2.0
            painter.drawLine(int(cx - 5), int(cy - 5), int(cx + 5), int(cy + 5))
            painter.drawLine(int(cx + 5), int(cy - 5), int(cx - 5), int(cy + 5))

        else:  # IDLE
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(self._accent_color)
            bar_count = 5
            bar_w = 4.0
            gap = 4.0
            total_w = bar_count * bar_w + (bar_count - 1) * gap
            start_x = (w - total_w) / 2.0
            for idx in range(bar_count):
                x = start_x + idx * (bar_w + gap)
                painter.drawRoundedRect(QRectF(x, cy - 2.5, bar_w, 5.0), 2.0, 2.0)

        painter.end()


class FloatingMicWidget(QWidget):
    """Compact floating microphone pill that stays on top without stealing focus."""

    open_dashboard_requested = Signal()

    def __init__(
        self,
        state_manager: ApplicationStateManager,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._state_manager = state_manager
        self._drag_origin: Optional[QPoint] = None
        self._window_origin: Optional[QPoint] = None
        self._dragging = False

        self.setWindowTitle("VoxType Floating Mic")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._build_ui()
        self._connect_signals()
        self._apply_theme(self._state_manager.config)
        self._sync_from_snapshot(self._state_manager.snapshot)
        self._restore_position()

    def _build_ui(self) -> None:
        root_layout = QHBoxLayout(self)
        root_layout.setContentsMargins(6, 6, 6, 6)

        self._pill = QFrame(self)
        self._pill.setObjectName("FloatingPill")
        pill_layout = QHBoxLayout(self._pill)
        pill_layout.setContentsMargins(10, 8, 10, 8)
        pill_layout.setSpacing(8)

        # Primary Mic button
        self.mic_button = QPushButton(self._pill)
        self.mic_button.setObjectName("FloatingMicBtn")
        self.mic_button.setFixedSize(36, 36)
        self.mic_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.mic_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.mic_button.setAccessibleName("Toggle Microphone")
        self.mic_button.setToolTip("Start or stop listening")
        pill_layout.addWidget(self.mic_button)

        # Waveform / State Indicator
        self.waveform = StatusWaveformIndicator(self._pill)
        pill_layout.addWidget(self.waveform)

        # Compact status label
        self.state_label = QLabel("Idle", self._pill)
        self.state_label.setMinimumWidth(68)
        self.state_label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        pill_layout.addWidget(self.state_label)

        # Pause / Resume button
        self.pause_button = QPushButton("Pause", self._pill)
        self.pause_button.setObjectName("FloatingActionBtn")
        self.pause_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.pause_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.pause_button.setToolTip("Pause or resume active session")
        pill_layout.addWidget(self.pause_button)

        # Dashboard button
        self.dashboard_button = QPushButton("Dash", self._pill)
        self.dashboard_button.setObjectName("FloatingActionBtn")
        self.dashboard_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.dashboard_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.dashboard_button.setToolTip("Open VoxType Dashboard")
        pill_layout.addWidget(self.dashboard_button)

        # Quick settings menu button
        self.menu_button = QPushButton("...", self._pill)
        self.menu_button.setObjectName("FloatingActionBtn")
        self.menu_button.setFixedWidth(30)
        self.menu_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.menu_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.menu_button.setToolTip("Quick Settings")
        pill_layout.addWidget(self.menu_button)

        # Close button hides the floating widget and remembers the preference.
        self.close_button = QPushButton("×", self._pill)
        self.close_button.setObjectName("FloatingCloseBtn")
        self.close_button.setFixedSize(28, 28)
        self.close_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.close_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_button.setAccessibleName("Close Floating Widget")
        self.close_button.setToolTip("Hide Floating Mic")
        pill_layout.addWidget(self.close_button)

        root_layout.addWidget(self._pill)
        self.adjustSize()

    def _connect_signals(self) -> None:
        self.mic_button.clicked.connect(self._on_mic_clicked)
        self.pause_button.clicked.connect(self._on_pause_or_cancel_clicked)
        self.dashboard_button.clicked.connect(self.open_dashboard_requested.emit)
        self.menu_button.clicked.connect(self._show_quick_menu)
        self.close_button.clicked.connect(self._hide_widget)

        self._state_manager.snapshot_updated.connect(self._sync_from_snapshot)
        self._state_manager.config_changed.connect(self._apply_theme)
        self._state_manager.audio_level_changed.connect(self.waveform.set_level)
        self._state_manager.audio_metrics_changed.connect(self._on_audio_metrics)

    def _on_audio_metrics(self, metrics: AudioMetrics) -> None:
        self.waveform.set_activity(metrics.is_speech, metrics.is_clipped)

    def _on_pause_or_cancel_clicked(self) -> None:
        if self._state_manager.state in (AppState.PROCESSING, AppState.INSERTING):
            self._state_manager.cancel_transcription()
            return
        self._state_manager.toggle_pause()

    def _on_mic_clicked(self) -> None:
        if self._state_manager.state == AppState.ERROR:
            self._state_manager.clear_error()
            return
        self._state_manager.toggle_listening()

    def _sync_from_snapshot(self, snapshot: AppSnapshot) -> None:
        palette = get_palette(self._state_manager.config.theme)
        color = get_state_color(snapshot.state, palette)

        self.waveform.set_state(snapshot.state, color)
        self.state_label.setText(snapshot.state.label)
        self.state_label.setStyleSheet(f"color: {color}; font-weight: 700; font-size: 12px;")

        mic_pixmap = create_mic_pixmap(size=28, bg_color=color, fg_color="#FFFFFF")
        self.mic_button.setIcon(mic_pixmap)
        self.mic_button.setIconSize(mic_pixmap.size())

        if snapshot.state == AppState.LISTENING:
            self.mic_button.setToolTip("Stop listening")
            self.pause_button.setText("Pause")
            self.pause_button.setEnabled(True)
        elif snapshot.state == AppState.PAUSED:
            self.mic_button.setToolTip("Stop listening")
            self.pause_button.setText("Resume")
            self.pause_button.setEnabled(True)
        elif snapshot.state in (AppState.PROCESSING, AppState.INSERTING):
            self.mic_button.setToolTip("Stop / Cancel active operation")
            self.pause_button.setText("Cancel")
            self.pause_button.setEnabled(True)
        elif snapshot.state == AppState.ERROR:
            self.mic_button.setToolTip(f"Error: {snapshot.error_message} (click to reset)")
            self.pause_button.setText("Pause")
            self.pause_button.setEnabled(False)
        else:
            self.mic_button.setToolTip("Start listening")
            self.pause_button.setText("Pause")
            self.pause_button.setEnabled(False)

        self.setToolTip(f"VoxType — {snapshot.state.label}: {snapshot.status_message}")

    def _apply_theme(self, config: AppConfig) -> None:
        palette = get_palette(config.theme)
        self._pill.setStyleSheet(
            f"""
            QFrame#FloatingPill {{
                background-color: {palette.bg_surface};
                border: 1.5px solid {palette.border};
                border-radius: 26px;
            }}
            QPushButton#FloatingMicBtn {{
                background-color: {palette.bg_surface_alt};
                border: 1px solid {palette.border};
                border-radius: 18px;
            }}
            QPushButton#FloatingMicBtn:hover {{
                background-color: {palette.hover_surface};
            }}
            QPushButton#FloatingActionBtn {{
                background-color: {palette.bg_surface_alt};
                color: {palette.text_primary};
                border: 1px solid {palette.border};
                border-radius: 10px;
                padding: 5px 9px;
                font-size: 11px;
                font-weight: 600;
            }}
            QPushButton#FloatingActionBtn:hover {{
                background-color: {palette.hover_surface};
            }}
            QPushButton#FloatingActionBtn:disabled {{
                color: {palette.text_muted};
            }}
            QPushButton#FloatingCloseBtn {{
                background-color: transparent;
                color: {palette.text_muted};
                border: none;
                border-radius: 14px;
                padding: 0px;
                font-size: 16px;
                font-weight: 600;
            }}
            QPushButton#FloatingCloseBtn:hover {{
                background-color: {palette.danger};
                color: #FFFFFF;
            }}
            """
        )
        self._sync_from_snapshot(self._state_manager.snapshot)

    def _build_quick_menu(self) -> QMenu:
        menu = QMenu(self)
        cfg = self._state_manager.config

        open_dash = QAction("Open Dashboard", menu)
        open_dash.triggered.connect(self.open_dashboard_requested.emit)
        menu.addAction(open_dash)

        toggle_theme = QAction(
            f"Switch to {'Light' if cfg.theme == 'dark' else 'Dark'} Theme",
            menu,
        )
        toggle_theme.triggered.connect(
            lambda: self._state_manager.update_config(theme="light" if cfg.theme == "dark" else "dark")
        )
        menu.addAction(toggle_theme)

        lang_menu = menu.addMenu("Language")
        languages: list[tuple[str, LanguageCode]] = [
            ("Auto-Detect", "auto"),
            ("English", "en"),
            ("Telugu (తెలుగు)", "te"),
            ("Hindi (हिन्दी)", "hi"),
        ]
        for label, code in languages:
            act = QAction(label, lang_menu)
            act.setCheckable(True)
            act.setChecked(cfg.selected_language == code)
            act.triggered.connect(lambda _checked=False, c=code: self._state_manager.update_config(selected_language=c))
            lang_menu.addAction(act)

        menu.addSeparator()

        hide_act = QAction("Hide Floating Widget", menu)
        hide_act.triggered.connect(self._hide_widget)
        menu.addAction(hide_act)
        return menu

    def _show_quick_menu(self) -> None:
        menu = self._build_quick_menu()
        pos = self.menu_button.mapToGlobal(QPoint(0, self.menu_button.height() + 4))
        menu.exec(pos)

    def _hide_widget(self) -> None:
        self._state_manager.update_config(floating_widget_visible=False)
        self.hide()

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:  # noqa: N802
        self._build_quick_menu().exec(event.globalPos())

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_origin = event.globalPosition().toPoint()
            self._window_origin = self.pos()
            self._dragging = True
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._dragging and self._drag_origin is not None and self._window_origin is not None:
            delta = event.globalPosition().toPoint() - self._drag_origin
            self.move(self._window_origin + delta)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            pos = self.pos()
            self._state_manager.update_config(floating_widget_x=pos.x(), floating_widget_y=pos.y())
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _restore_position(self) -> None:
        cfg = self._state_manager.config
        if cfg.floating_widget_x is not None and cfg.floating_widget_y is not None:
            self.move(cfg.floating_widget_x, cfg.floating_widget_y)
            return
        screen = QApplication.primaryScreen()
        if screen is not None:
            geom = screen.availableGeometry()
            x = geom.right() - self.width() - 28
            y = geom.bottom() - self.height() - 28
            self.move(max(geom.left(), x), max(geom.top(), y))
