"""Light and dark themes and state color tokens for VoxType."""

from __future__ import annotations

from dataclasses import dataclass

from app.state import AppState
from config.settings import ThemeMode


@dataclass(frozen=True)
class ThemePalette:
    """Semantic color palette used across the desktop dashboard and floating widget."""

    mode: ThemeMode
    bg_window: str
    bg_sidebar: str
    bg_surface: str
    bg_surface_alt: str
    border: str
    text_primary: str
    text_secondary: str
    text_muted: str
    accent: str
    accent_hover: str
    accent_text: str
    hover_surface: str
    danger: str
    warning: str
    success: str
    info: str
    idle: str


DARK_PALETTE = ThemePalette(
    mode="dark",
    bg_window="#0F141B",
    bg_sidebar="#151C26",
    bg_surface="#1B2431",
    bg_surface_alt="#222D3D",
    border="#2B3749",
    text_primary="#F1F5F9",
    text_secondary="#CBD5E1",
    text_muted="#94A3B8",
    accent="#3B82F6",
    accent_hover="#2563EB",
    accent_text="#FFFFFF",
    hover_surface="#263345",
    danger="#EF4444",
    warning="#F59E0B",
    success="#10B981",
    info="#38BDF8",
    idle="#64748B",
)

LIGHT_PALETTE = ThemePalette(
    mode="light",
    bg_window="#F4F6FA",
    bg_sidebar="#FFFFFF",
    bg_surface="#FFFFFF",
    bg_surface_alt="#F8FAFC",
    border="#E2E8F0",
    text_primary="#0F172A",
    text_secondary="#334155",
    text_muted="#64748B",
    accent="#2563EB",
    accent_hover="#1D4ED8",
    accent_text="#FFFFFF",
    hover_surface="#EFF6FF",
    danger="#DC2626",
    warning="#D97706",
    success="#059669",
    info="#0284C7",
    idle="#94A3B8",
)


def get_palette(mode: ThemeMode) -> ThemePalette:
    """Return the palette for the requested theme mode."""
    return DARK_PALETTE if mode == "dark" else LIGHT_PALETTE


def get_state_color(state: AppState, palette: ThemePalette) -> str:
    """Map an `AppState` to its semantic indicator color."""
    return {
        AppState.IDLE: palette.idle,
        AppState.LISTENING: palette.success,
        AppState.PROCESSING: palette.info,
        AppState.INSERTING: palette.accent,
        AppState.PAUSED: palette.warning,
        AppState.ERROR: palette.danger,
    }[state]


def build_stylesheet(palette: ThemePalette) -> str:
    """Build the global Qt stylesheet for the main VoxType window."""
    return f"""
    QMainWindow, QWidget#MainRoot {{
        background-color: {palette.bg_window};
        color: {palette.text_primary};
        font-family: "Segoe UI", "Inter", sans-serif;
        font-size: 13px;
    }}

    QFrame#Sidebar {{
        background-color: {palette.bg_sidebar};
        border-right: 1px solid {palette.border};
    }}

    QFrame#HeaderBar {{
        background-color: {palette.bg_sidebar};
        border-bottom: 1px solid {palette.border};
    }}

    QFrame.Card {{
        background-color: {palette.bg_surface};
        border: 1px solid {palette.border};
        border-radius: 12px;
    }}

    QFrame.SubCard {{
        background-color: {palette.bg_surface_alt};
        border: 1px solid {palette.border};
        border-radius: 10px;
    }}

    QLabel.PageTitle {{
        font-size: 22px;
        font-weight: 700;
        color: {palette.text_primary};
    }}

    QLabel.SectionTitle {{
        font-size: 15px;
        font-weight: 600;
        color: {palette.text_primary};
    }}

    QLabel.CardLabel {{
        font-size: 11px;
        font-weight: 600;
        color: {palette.text_muted};
        text-transform: uppercase;
        letter-spacing: 0.6px;
    }}

    QLabel.CardValue {{
        font-size: 15px;
        font-weight: 600;
        color: {palette.text_primary};
    }}

    QLabel.MutedText {{
        color: {palette.text_muted};
        font-size: 12px;
    }}

    QPushButton.NavButton {{
        text-align: left;
        padding: 10px 14px;
        border-radius: 8px;
        border: none;
        background-color: transparent;
        color: {palette.text_secondary};
        font-weight: 500;
        font-size: 13px;
    }}

    QPushButton.NavButton:hover {{
        background-color: {palette.hover_surface};
        color: {palette.text_primary};
    }}

    QPushButton.NavButton[active="true"] {{
        background-color: {palette.accent};
        color: {palette.accent_text};
        font-weight: 600;
    }}

    QPushButton.PrimaryButton {{
        background-color: {palette.accent};
        color: {palette.accent_text};
        border: none;
        border-radius: 8px;
        padding: 9px 16px;
        font-weight: 600;
    }}

    QPushButton.PrimaryButton:hover {{
        background-color: {palette.accent_hover};
    }}

    QPushButton.PrimaryButton:disabled {{
        background-color: {palette.border};
        color: {palette.text_muted};
    }}

    QPushButton.SecondaryButton {{
        background-color: {palette.bg_surface_alt};
        color: {palette.text_primary};
        border: 1px solid {palette.border};
        border-radius: 8px;
        padding: 8px 14px;
        font-weight: 500;
    }}

    QPushButton.SecondaryButton:hover {{
        background-color: {palette.hover_surface};
    }}

    QPushButton.SecondaryButton:disabled {{
        color: {palette.text_muted};
    }}

    QPushButton#CloseButton {{
        background-color: transparent;
        color: {palette.text_muted};
        border: none;
        border-radius: 17px;
        padding: 0px;
        font-size: 20px;
        font-weight: 500;
    }}

    QPushButton#CloseButton:hover {{
        background-color: {palette.danger};
        color: #FFFFFF;
    }}

    QPushButton.DangerButton {{
        background-color: {palette.danger};
        color: #FFFFFF;
        border: none;
        border-radius: 8px;
        padding: 9px 16px;
        font-weight: 600;
    }}

    QComboBox, QLineEdit, QPlainTextEdit, QDoubleSpinBox {{
        background-color: {palette.bg_surface_alt};
        color: {palette.text_primary};
        border: 1px solid {palette.border};
        border-radius: 8px;
        padding: 7px 10px;
        selection-background-color: {palette.accent};
    }}

    QComboBox:focus, QLineEdit:focus, QPlainTextEdit:focus {{
        border: 1px solid {palette.accent};
    }}

    QComboBox QAbstractItemView {{
        background-color: {palette.bg_surface};
        color: {palette.text_primary};
        border: 1px solid {palette.border};
        selection-background-color: {palette.accent};
    }}

    QCheckBox {{
        spacing: 8px;
        color: {palette.text_primary};
    }}

    QProgressBar {{
        background-color: {palette.bg_surface_alt};
        color: {palette.text_primary};
        border: 1px solid {palette.border};
        border-radius: 6px;
        text-align: center;
        font-size: 11px;
        font-weight: 600;
    }}

    QProgressBar::chunk {{
        background-color: {palette.success};
        border-radius: 5px;
    }}

    QScrollArea {{
        border: none;
        background-color: transparent;
    }}

    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 2px;
    }}

    QScrollBar::handle:vertical {{
        background: {palette.border};
        border-radius: 4px;
        min-height: 24px;
    }}

    QMenu {{
        background-color: {palette.bg_surface};
        color: {palette.text_primary};
        border: 1px solid {palette.border};
        border-radius: 8px;
        padding: 4px;
    }}

    QMenu::item {{
        padding: 7px 18px;
        border-radius: 5px;
    }}

    QMenu::item:selected {{
        background-color: {palette.accent};
        color: {palette.accent_text};
    }}
    """
