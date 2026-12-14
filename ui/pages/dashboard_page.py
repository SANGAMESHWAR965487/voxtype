"""Main Dashboard page for VoxType Phase 1."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app.state import AppSnapshot, AppState, ApplicationStateManager
from config.settings import AppConfig, LanguageCode, WhisperModelName
from ui.theme import get_palette, get_state_color

LANGUAGE_OPTIONS: list[tuple[str, LanguageCode]] = [
    ("Auto-Detect", "auto"),
    ("English", "en"),
    ("Telugu (తెలుగు)", "te"),
    ("Hindi (हिन्दी)", "hi"),
]

MODEL_OPTIONS: list[WhisperModelName] = ["tiny", "base", "small", "medium", "large-v3"]


def _format_duration(seconds: int) -> str:
    hrs, rem = divmod(max(0, seconds), 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


class StatCard(QFrame):
    """Compact metric card used on the Dashboard."""

    def __init__(self, label_text: str, value_text: str = "-", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setProperty("class", "Card")
        self.setObjectName("Card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(6)

        self.title_label = QLabel(label_text, self)
        self.title_label.setProperty("class", "CardLabel")
        layout.addWidget(self.title_label)

        self.value_label = QLabel(value_text, self)
        self.value_label.setProperty("class", "CardValue")
        self.value_label.setWordWrap(True)
        layout.addWidget(self.value_label)

    def set_value(self, text: str, color_hex: Optional[str] = None) -> None:
        self.value_label.setText(text)
        if color_hex:
            self.value_label.setStyleSheet(f"color: {color_hex}; font-size: 15px; font-weight: 700;")
        else:
            self.value_label.setStyleSheet("")


class DashboardPage(QWidget):
    """Primary overview page displaying status cards, controls, and recent transcription."""

    def __init__(
        self,
        state_manager: ApplicationStateManager,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._state_manager = state_manager
        self._syncing_controls = False
        self._build_ui()
        self._connect_signals()
        self._sync_config(self._state_manager.config)
        self._sync_snapshot(self._state_manager.snapshot)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)

        container = QWidget(scroll)
        scroll.setWidget(container)

        root = QVBoxLayout(container)
        root.setContentsMargins(24, 20, 24, 24)
        root.setSpacing(18)

        # Page Header
        header_row = QHBoxLayout()
        title_col = QVBoxLayout()
        title_col.setSpacing(4)
        title = QLabel("Dashboard", container)
        title.setProperty("class", "PageTitle")
        subtitle = QLabel(
            "Phase 4 Windows Text Automation — Speech recognition with automatic Unicode insertion into focused Windows apps.",
            container,
        )
        subtitle.setProperty("class", "MutedText")
        title_col.addWidget(title)
        title_col.addWidget(subtitle)
        header_row.addLayout(title_col)
        header_row.addStretch(1)
        root.addLayout(header_row)

        # Status Metric Cards Grid (2x3)
        grid = QGridLayout()
        grid.setSpacing(14)

        self.card_status = StatCard("Application Status", "Idle", container)
        self.card_duration = StatCard("Session Duration", "00:00:00", container)
        self.card_mic = StatCard("Current Microphone", "-", container)
        self.card_language = StatCard("Selected Language", "Auto-Detect", container)
        self.card_model = StatCard("Selected Whisper Model", "small", container)
        self.card_ollama = StatCard("Ollama Availability", "Not Connected (Phase 5)", container)

        grid.addWidget(self.card_status, 0, 0)
        grid.addWidget(self.card_duration, 0, 1)
        grid.addWidget(self.card_mic, 0, 2)
        grid.addWidget(self.card_language, 1, 0)
        grid.addWidget(self.card_model, 1, 1)
        grid.addWidget(self.card_ollama, 1, 2)
        root.addLayout(grid)

        # Controls + Quick Selection Card
        controls_card = QFrame(container)
        controls_card.setProperty("class", "Card")
        controls_layout = QVBoxLayout(controls_card)
        controls_layout.setContentsMargins(18, 16, 18, 16)
        controls_layout.setSpacing(14)

        controls_title = QLabel("Dictation Controls & Quick Configuration", controls_card)
        controls_title.setProperty("class", "SectionTitle")
        controls_layout.addWidget(controls_title)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self.start_stop_btn = QPushButton("Start Listening", controls_card)
        self.start_stop_btn.setProperty("class", "PrimaryButton")
        self.start_stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_stop_btn.setToolTip("Activate or stop voice typing state")
        btn_row.addWidget(self.start_stop_btn)

        self.pause_resume_btn = QPushButton("Pause", controls_card)
        self.pause_resume_btn.setProperty("class", "SecondaryButton")
        self.pause_resume_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_row.addWidget(self.pause_resume_btn)

        self.clear_error_btn = QPushButton("Clear Error", controls_card)
        self.clear_error_btn.setProperty("class", "SecondaryButton")
        self.clear_error_btn.setVisible(False)
        btn_row.addWidget(self.clear_error_btn)

        btn_row.addStretch(1)

        lang_label = QLabel("Language:", controls_card)
        lang_label.setProperty("class", "MutedText")
        self.language_combo = QComboBox(controls_card)
        for label, code in LANGUAGE_OPTIONS:
            self.language_combo.addItem(label, code)
        self.language_combo.setToolTip("Select preferred dictation language")

        model_label = QLabel("Whisper Model:", controls_card)
        model_label.setProperty("class", "MutedText")
        self.model_combo = QComboBox(controls_card)
        for model_name in MODEL_OPTIONS:
            self.model_combo.addItem(model_name, model_name)
        self.model_combo.setToolTip("Select local faster-whisper model size (used in Phase 3)")

        btn_row.addWidget(lang_label)
        btn_row.addWidget(self.language_combo)
        btn_row.addWidget(model_label)
        btn_row.addWidget(self.model_combo)
        controls_layout.addLayout(btn_row)

        # Live Microphone Level & Retained Clip Summary (Phase 2)
        mic_meter_row = QHBoxLayout()
        mic_meter_row.setSpacing(10)
        self.mic_level_bar = QProgressBar(controls_card)
        self.mic_level_bar.setRange(0, 100)
        self.mic_level_bar.setValue(0)
        self.mic_level_bar.setFormat("Mic Level: %p%")
        self.mic_level_bar.setMaximumHeight(18)
        self.speech_badge = QLabel("Silence", controls_card)
        self.speech_badge.setProperty("class", "MutedText")
        self.speech_badge.setMinimumWidth(110)
        self.speech_badge.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        mic_meter_row.addWidget(self.mic_level_bar, 1)
        mic_meter_row.addWidget(self.speech_badge)
        controls_layout.addLayout(mic_meter_row)

        self.retained_clip_label = QLabel("Last Recording: No recording captured yet", controls_card)
        self.retained_clip_label.setProperty("class", "MutedText")
        self.retained_clip_label.setWordWrap(True)
        controls_layout.addWidget(self.retained_clip_label)

        self.target_window_label = QLabel("Target Window: No external target window detected", controls_card)
        self.target_window_label.setProperty("class", "MutedText")
        self.target_window_label.setWordWrap(True)
        controls_layout.addWidget(self.target_window_label)

        # Phase 1 interactive state verification bar
        sim_frame = QFrame(controls_card)
        sim_frame.setProperty("class", "SubCard")
        sim_layout = QHBoxLayout(sim_frame)
        sim_layout.setContentsMargins(12, 10, 12, 10)
        sim_layout.setSpacing(8)

        sim_label = QLabel("Phase 1 UI State Test:", sim_frame)
        sim_label.setProperty("class", "MutedText")
        sim_layout.addWidget(sim_label)

        self.sim_processing_btn = QPushButton("Simulate Processing", sim_frame)
        self.sim_processing_btn.setProperty("class", "SecondaryButton")
        self.sim_inserting_btn = QPushButton("Simulate Inserting", sim_frame)
        self.sim_inserting_btn.setProperty("class", "SecondaryButton")
        self.sim_error_btn = QPushButton("Simulate Error", sim_frame)
        self.sim_error_btn.setProperty("class", "SecondaryButton")
        self.sim_reset_btn = QPushButton("Reset to Idle", sim_frame)
        self.sim_reset_btn.setProperty("class", "SecondaryButton")

        for b in (
            self.sim_processing_btn,
            self.sim_inserting_btn,
            self.sim_error_btn,
            self.sim_reset_btn,
        ):
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            sim_layout.addWidget(b)
        sim_layout.addStretch(1)
        controls_layout.addWidget(sim_frame)

        root.addWidget(controls_card)

        # Recent Transcription Card
        trans_card = QFrame(container)
        trans_card.setProperty("class", "Card")
        trans_layout = QVBoxLayout(trans_card)
        trans_layout.setContentsMargins(18, 16, 18, 16)
        trans_layout.setSpacing(10)

        trans_header = QHBoxLayout()
        trans_title = QLabel("Recent Transcription", trans_card)
        trans_title.setProperty("class", "SectionTitle")
        self.detected_lang_badge = QLabel("Detected: Not detected yet", trans_card)
        self.detected_lang_badge.setProperty("class", "MutedText")
        self.word_count_label = QLabel("0 words", trans_card)
        self.word_count_label.setProperty("class", "MutedText")
        trans_header.addWidget(trans_title)
        trans_header.addStretch(1)
        trans_header.addWidget(self.detected_lang_badge)
        trans_header.addSpacing(12)
        trans_header.addWidget(self.word_count_label)
        trans_layout.addLayout(trans_header)

        self.transcription_preview = QPlainTextEdit(trans_card)
        self.transcription_preview.setReadOnly(True)
        self.transcription_preview.setMinimumHeight(130)
        self.transcription_preview.setPlaceholderText(
            "Click Start Listening (or the floating mic), speak in English, Telugu, or Hindi, and click Stop to transcribe locally..."
        )
        trans_layout.addWidget(self.transcription_preview)

        trans_actions = QHBoxLayout()
        self.insert_btn = QPushButton("Insert Text", trans_card)
        self.insert_btn.setProperty("class", "PrimaryButton")
        self.insert_btn.setToolTip("Insert recognized text into the tracked external Windows application")
        self.copy_btn = QPushButton("Copy Text", trans_card)
        self.copy_btn.setProperty("class", "SecondaryButton")
        self.clear_btn = QPushButton("Clear", trans_card)
        self.clear_btn.setProperty("class", "SecondaryButton")
        self.retry_btn = QPushButton("Retry", trans_card)
        self.retry_btn.setProperty("class", "SecondaryButton")
        trans_actions.addWidget(self.insert_btn)
        trans_actions.addWidget(self.copy_btn)
        trans_actions.addWidget(self.clear_btn)
        trans_actions.addWidget(self.retry_btn)
        trans_actions.addStretch(1)
        trans_layout.addLayout(trans_actions)

        root.addWidget(trans_card)
        root.addStretch(1)

    def _connect_signals(self) -> None:
        self.start_stop_btn.clicked.connect(self._state_manager.toggle_listening)
        self.pause_resume_btn.clicked.connect(self._state_manager.toggle_pause)
        self.clear_error_btn.clicked.connect(self._state_manager.clear_error)

        self.language_combo.currentIndexChanged.connect(self._on_language_changed)
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)

        self.sim_processing_btn.clicked.connect(lambda: self._state_manager.set_processing())
        self.sim_inserting_btn.clicked.connect(self._simulate_inserting)
        self.sim_error_btn.clicked.connect(
            lambda: self._state_manager.set_error("Simulated microphone disconnection (Phase 1 test)")
        )
        self.sim_reset_btn.clicked.connect(self._reset_to_idle)

        self.insert_btn.clicked.connect(lambda: self._state_manager.insert_text_manually())
        self.copy_btn.clicked.connect(self._copy_transcription)
        self.clear_btn.clicked.connect(self._state_manager.clear_transcription)
        self.retry_btn.clicked.connect(lambda: self._state_manager.retry_transcription())

        self._state_manager.snapshot_updated.connect(self._sync_snapshot)
        self._state_manager.config_changed.connect(self._sync_config)
        self._state_manager.audio_level_changed.connect(self._on_audio_level)

    def _on_audio_level(self, level: float) -> None:
        self.mic_level_bar.setValue(int(round(max(0.0, min(1.0, level)) * 100)))

    def _simulate_inserting(self) -> None:
        if self._state_manager.state != AppState.PROCESSING:
            self._state_manager.set_processing("Preparing sample text...")
        self._state_manager.set_inserting()

    def _reset_to_idle(self) -> None:
        if self._state_manager.state == AppState.ERROR:
            self._state_manager.clear_error()
        else:
            self._state_manager.stop_listening()

    def _on_language_changed(self, idx: int) -> None:
        if self._syncing_controls:
            return
        code = self.language_combo.itemData(idx)
        if code:
            self._state_manager.update_config(selected_language=code)

    def _on_model_changed(self, idx: int) -> None:
        if self._syncing_controls:
            return
        model_name = self.model_combo.itemData(idx)
        if model_name:
            self._state_manager.update_config(selected_model=model_name)

    def _copy_transcription(self) -> None:
        text = self.transcription_preview.toPlainText()
        if text:
            QApplication.clipboard().setText(text)

    def _sync_config(self, config: AppConfig) -> None:
        self._syncing_controls = True
        try:
            self.card_mic.set_value(config.selected_microphone)
            lang_label = dict((code, label) for label, code in LANGUAGE_OPTIONS).get(
                config.selected_language, config.selected_language
            )
            self.card_language.set_value(lang_label)
            self.card_model.set_value(config.selected_model)
            self.card_ollama.set_value(
                f"Enabled ({config.ollama_model}) — {self._state_manager.snapshot.ollama_status}"
                if config.ollama_enabled
                else f"Disabled — {self._state_manager.snapshot.ollama_status}"
            )

            lang_idx = self.language_combo.findData(config.selected_language)
            if lang_idx >= 0:
                self.language_combo.setCurrentIndex(lang_idx)

            model_idx = self.model_combo.findData(config.selected_model)
            if model_idx >= 0:
                self.model_combo.setCurrentIndex(model_idx)
        finally:
            self._syncing_controls = False

    def _sync_snapshot(self, snapshot: AppSnapshot) -> None:
        palette = get_palette(self._state_manager.config.theme)
        color = get_state_color(snapshot.state, palette)

        self.card_status.set_value(f"{snapshot.state.label}", color)
        self.card_duration.set_value(_format_duration(snapshot.session_seconds))
        self.card_mic.set_value(snapshot.active_microphone or self._state_manager.config.selected_microphone)
        self.card_ollama.set_value(
            f"{'Enabled' if self._state_manager.config.ollama_enabled else 'Disabled'} — {snapshot.ollama_status}"
        )

        if snapshot.state == AppState.LISTENING:
            if snapshot.audio_clipped:
                self.speech_badge.setText("CLIPPING!")
                self.speech_badge.setStyleSheet("color: #EF4444; font-weight: 700;")
            elif snapshot.speech_detected:
                self.speech_badge.setText("Speech Active")
                self.speech_badge.setStyleSheet(f"color: {palette.success}; font-weight: 700;")
            else:
                self.speech_badge.setText("Listening (Quiet)")
                self.speech_badge.setStyleSheet("")
        else:
            self.mic_level_bar.setValue(0)
            self.speech_badge.setText(snapshot.state.label)
            self.speech_badge.setStyleSheet("")

        self.retained_clip_label.setText(f"Last Recording: {snapshot.last_recording_summary}")
        self.target_window_label.setText(
            f"Target Window: {snapshot.target_window_label}   |   {snapshot.last_insertion_summary}"
        )

        if snapshot.state in (AppState.LISTENING, AppState.PAUSED):
            self.start_stop_btn.setText("Stop Listening")
            self.start_stop_btn.setProperty("class", "DangerButton")
            self.pause_resume_btn.setEnabled(True)
            self.pause_resume_btn.setText("Resume" if snapshot.state == AppState.PAUSED else "Pause")
            self.clear_error_btn.setVisible(False)
        elif snapshot.state in (AppState.PROCESSING, AppState.INSERTING):
            self.start_stop_btn.setText(
                "Stop / Cancel Insertion" if snapshot.state == AppState.INSERTING else "Cancel Processing"
            )
            self.start_stop_btn.setProperty("class", "SecondaryButton")
            self.pause_resume_btn.setEnabled(False)
            self.pause_resume_btn.setText("Pause")
            self.clear_error_btn.setVisible(False)
        elif snapshot.state == AppState.ERROR:
            self.start_stop_btn.setText("Start Listening")
            self.start_stop_btn.setProperty("class", "PrimaryButton")
            self.pause_resume_btn.setEnabled(False)
            self.pause_resume_btn.setText("Pause")
            self.clear_error_btn.setVisible(True)
        else:
            self.start_stop_btn.setText("Start Listening")
            self.start_stop_btn.setProperty("class", "PrimaryButton")
            self.pause_resume_btn.setEnabled(False)
            self.pause_resume_btn.setText("Pause")
            self.clear_error_btn.setVisible(False)

        # Refresh button QSS class styling dynamically
        self.start_stop_btn.style().unpolish(self.start_stop_btn)
        self.start_stop_btn.style().polish(self.start_stop_btn)

        self.transcription_preview.setPlainText(snapshot.recent_transcription)
        self.detected_lang_badge.setText(
            f"Detected: {snapshot.detected_language} ({snapshot.transcription_duration_seconds:.2f}s)"
        )
        self.word_count_label.setText(f"{snapshot.word_count} words")
        busy = snapshot.state in (AppState.LISTENING, AppState.PAUSED, AppState.PROCESSING, AppState.INSERTING)
        self.insert_btn.setEnabled(
            bool(snapshot.recent_transcription)
            and not busy
            and self._state_manager.automation_manager is not None
        )
        self.copy_btn.setEnabled(bool(snapshot.recent_transcription))
        self.clear_btn.setEnabled(bool(snapshot.recent_transcription))
        self.retry_btn.setEnabled(
            snapshot.can_retry_transcription and not busy
        )
