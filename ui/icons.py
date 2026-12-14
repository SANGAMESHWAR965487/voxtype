"""Programmatic vector icon generation for VoxType UI and system tray."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap

from app.state import AppState


def create_mic_pixmap(
    size: int = 64,
    bg_color: str = "#2563EB",
    fg_color: str = "#FFFFFF",
    badge_color: str | None = None,
) -> QPixmap:
    """Render a crisp circular microphone pixmap using QPainter."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    # Background circle
    margin = size * 0.06
    bg_rect = QRectF(margin, margin, size - 2 * margin, size - 2 * margin)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(bg_color))
    painter.drawEllipse(bg_rect)

    # Microphone capsule
    pen_width = max(2.0, size * 0.065)
    fg = QColor(fg_color)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(fg)
    cap_w = size * 0.24
    cap_h = size * 0.36
    cap_x = (size - cap_w) / 2.0
    cap_y = size * 0.21
    painter.drawRoundedRect(QRectF(cap_x, cap_y, cap_w, cap_h), cap_w / 2.0, cap_w / 2.0)

    # Microphone cradle arc + stem
    pen = QPen(fg, pen_width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    arc_w = size * 0.42
    arc_h = size * 0.34
    arc_x = (size - arc_w) / 2.0
    arc_y = size * 0.32
    painter.drawArc(QRectF(arc_x, arc_y, arc_w, arc_h), 180 * 16, 180 * 16)

    center_x = size / 2.0
    stem_top = arc_y + arc_h
    stem_bottom = size * 0.78
    painter.drawLine(QPointF(center_x, stem_top), QPointF(center_x, stem_bottom))
    painter.drawLine(
        QPointF(center_x - size * 0.13, stem_bottom),
        QPointF(center_x + size * 0.13, stem_bottom),
    )

    # Optional status dot in bottom-right corner
    if badge_color:
        dot_size = size * 0.28
        dot_x = size - dot_size - margin * 0.5
        dot_y = size - dot_size - margin * 0.5
        painter.setPen(QPen(QColor("#0F141B"), max(1.5, size * 0.04)))
        painter.setBrush(QColor(badge_color))
        painter.drawEllipse(QRectF(dot_x, dot_y, dot_size, dot_size))

    painter.end()
    return pixmap


def create_app_icon() -> QIcon:
    """Create the primary multi-size VoxType application icon."""
    icon = QIcon()
    for sz in (16, 24, 32, 48, 64, 128):
        icon.addPixmap(create_mic_pixmap(size=sz, bg_color="#2563EB", fg_color="#FFFFFF"))
    return icon


def create_state_tray_icon(state: AppState) -> QIcon:
    """Create a tray icon reflecting the active `AppState`."""
    state_bg = {
        AppState.IDLE: "#475569",
        AppState.LISTENING: "#10B981",
        AppState.PROCESSING: "#0EA5E9",
        AppState.INSERTING: "#3B82F6",
        AppState.PAUSED: "#F59E0B",
        AppState.ERROR: "#EF4444",
    }[state]

    badge = {
        AppState.IDLE: None,
        AppState.LISTENING: "#34D399",
        AppState.PROCESSING: "#38BDF8",
        AppState.INSERTING: "#60A5FA",
        AppState.PAUSED: "#FBBF24",
        AppState.ERROR: "#F87171",
    }[state]

    icon = QIcon()
    for sz in (16, 24, 32, 48):
        icon.addPixmap(create_mic_pixmap(size=sz, bg_color=state_bg, fg_color="#FFFFFF", badge_color=badge))
    return icon
