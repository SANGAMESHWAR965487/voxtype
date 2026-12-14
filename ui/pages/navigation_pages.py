"""Secondary navigation pages for VoxType Phase 1 (aligned with Specification Section 8)."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.state import AppSnapshot, AppState, ApplicationStateManager
from audio.audio_preprocessor import AudioMetrics
from config.settings import (
    APP_VERSION,
    AppConfig,
    InsertionMethodMode,
    LanguageCode,
    SpeechDeviceMode,
    WhisperModelName,
)
from speech.language_detector import LanguageDetector
from utils.environment import EnvironmentInfo, collect_environment_info


def _make_scrollable_page(title_text: str, subtitle_text: str) -> tuple[QWidget, QVBoxLayout, QWidget]:
    page = QWidget()
    outer = QVBoxLayout(page)
    outer.setContentsMargins(0, 0, 0, 0)

    scroll = QScrollArea(page)
    scroll.setWidgetResizable(True)
    outer.addWidget(scroll)

    container = QWidget(scroll)
    scroll.setWidget(container)

    layout = QVBoxLayout(container)
    layout.setContentsMargins(24, 20, 24, 24)
    layout.setSpacing(16)

    title = QLabel(title_text, container)
    title.setProperty("class", "PageTitle")
    subtitle = QLabel(subtitle_text, container)
    subtitle.setProperty("class", "MutedText")
    subtitle.setWordWrap(True)

    layout.addWidget(title)
    layout.addWidget(subtitle)
    return page, layout, container


def _make_card(parent: QWidget, heading: str, body: str) -> tuple[QFrame, QVBoxLayout]:
    card = QFrame(parent)
    card.setProperty("class", "Card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(18, 16, 18, 16)
    layout.setSpacing(10)

    title = QLabel(heading, card)
    title.setProperty("class", "SectionTitle")
    layout.addWidget(title)

    if body:
        desc = QLabel(body, card)
        desc.setProperty("class", "MutedText")
        desc.setWordWrap(True)
        layout.addWidget(desc)

    return card, layout


class VoiceTypingPage(QWidget):
    """Live voice typing & multilingual transcription interface."""

    def __init__(self, state_manager: ApplicationStateManager, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._state_manager = state_manager
        self._last_snapshot_text = ""

        page, layout, container = _make_scrollable_page(
            "Voice Typing",
            "Speak in English, Telugu (తెలుగు), or Hindi (हिन्दी). Transcribed text can be inserted into your active Windows app.",
        )
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(page)

        # Status & Language Override Card
        card, card_layout = _make_card(
            container,
            "Dictation, Target Window & Transcription Status",
            "Use the floating microphone so your target text field stays focused, or click Insert Text manually.",
        )
        meta_row = QHBoxLayout()
        meta_row.setSpacing(14)
        self.status_banner = QLabel("Status: Idle", card)
        self.status_banner.setProperty("class", "CardValue")
        self.detected_lang_label = QLabel("Detected Language: Not detected yet", card)
        self.detected_lang_label.setProperty("class", "MutedText")
        self.duration_label = QLabel("Transcription Time: 0.00s", card)
        self.duration_label.setProperty("class", "MutedText")
        meta_row.addWidget(self.status_banner, 1)
        meta_row.addWidget(self.detected_lang_label)
        meta_row.addWidget(self.duration_label)
        card_layout.addLayout(meta_row)

        target_row = QHBoxLayout()
        target_row.setSpacing(12)
        self.target_window_label = QLabel("Target Window: No external target window detected", card)
        self.target_window_label.setProperty("class", "MutedText")
        self.target_window_label.setWordWrap(True)
        self.auto_insert_chk = QCheckBox("Auto-insert after transcription", card)
        self.auto_insert_chk.setChecked(self._state_manager.config.auto_insert_text)
        target_row.addWidget(self.target_window_label, 1)
        target_row.addWidget(self.auto_insert_chk)
        card_layout.addLayout(target_row)

        self.insertion_status_label = QLabel("Last Insertion: No text inserted yet", card)
        self.insertion_status_label.setProperty("class", "MutedText")
        self.insertion_status_label.setWordWrap(True)
        card_layout.addWidget(self.insertion_status_label)

        self.ai_correction_status_label = QLabel("AI Correction: Not run", card)
        self.ai_correction_status_label.setProperty("class", "MutedText")
        self.ai_correction_status_label.setWordWrap(True)
        card_layout.addWidget(self.ai_correction_status_label)

        self.loading_bar = QProgressBar(card)
        self.loading_bar.setRange(0, 100)
        self.loading_bar.setValue(0)
        self.loading_bar.setVisible(False)
        card_layout.addWidget(self.loading_bar)

        self.error_banner = QLabel("", card)
        self.error_banner.setStyleSheet("color: #EF4444; font-weight: 600;")
        self.error_banner.setWordWrap(True)
        self.error_banner.setVisible(False)
        card_layout.addWidget(self.error_banner)

        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)
        self.toggle_btn = QPushButton("Start Listening", card)
        self.toggle_btn.setProperty("class", "PrimaryButton")
        self.pause_btn = QPushButton("Pause", card)
        self.pause_btn.setProperty("class", "SecondaryButton")
        self.cancel_btn = QPushButton("Cancel", card)
        self.cancel_btn.setProperty("class", "SecondaryButton")
        self.cancel_btn.setVisible(False)

        override_lbl = QLabel("Language Override:", card)
        override_lbl.setProperty("class", "MutedText")
        self.lang_override_combo = QComboBox(card)
        self.lang_override_combo.addItem("Use Configured Setting", "")
        self.lang_override_combo.addItem("Auto-Detect", "auto")
        for lang in LanguageDetector.list_supported_languages():
            self.lang_override_combo.addItem(lang.display_label, lang.code)

        self.download_model_btn = QPushButton("Download Model", card)
        self.download_model_btn.setProperty("class", "SecondaryButton")
        self.download_model_btn.setVisible(False)

        ctrl_row.addWidget(self.toggle_btn)
        ctrl_row.addWidget(self.pause_btn)
        ctrl_row.addWidget(self.cancel_btn)
        ctrl_row.addStretch(1)
        ctrl_row.addWidget(override_lbl)
        ctrl_row.addWidget(self.lang_override_combo)
        ctrl_row.addWidget(self.download_model_btn)
        card_layout.addLayout(ctrl_row)
        layout.addWidget(card)

        # Recognized Text Card
        rec_card, rec_layout = _make_card(
            container,
            "Transcribed / Corrected Text",
            "Review or edit the text before manual insertion. AI correction keeps the original below.",
        )
        self.editor = QPlainTextEdit(rec_card)
        self.editor.setMinimumHeight(180)
        self.editor.setPlaceholderText(
            "Recognized English, Telugu (తెలుగు), and Hindi (हिन्दी) text will appear here..."
        )
        rec_layout.addWidget(self.editor)

        action_row = QHBoxLayout()
        self.insert_btn = QPushButton("Insert Text into Target", rec_card)
        self.insert_btn.setProperty("class", "PrimaryButton")
        self.insert_btn.setToolTip("Restore focus to the tracked Windows app and insert the text above")
        self.copy_btn = QPushButton("Copy Text", rec_card)
        self.copy_btn.setProperty("class", "SecondaryButton")
        self.clear_btn = QPushButton("Clear", rec_card)
        self.clear_btn.setProperty("class", "SecondaryButton")
        self.retry_btn = QPushButton("Retry Transcription", rec_card)
        self.retry_btn.setProperty("class", "SecondaryButton")
        action_row.addWidget(self.insert_btn)
        action_row.addWidget(self.copy_btn)
        action_row.addWidget(self.clear_btn)
        action_row.addWidget(self.retry_btn)
        action_row.addStretch(1)
        rec_layout.addLayout(action_row)
        review_row = QHBoxLayout()
        self.use_corrected_btn = QPushButton("Use Corrected Text", rec_card)
        self.use_corrected_btn.setProperty("class", "SecondaryButton")
        self.use_corrected_btn.setVisible(False)
        self.restore_original_btn = QPushButton("Restore Original", rec_card)
        self.restore_original_btn.setProperty("class", "SecondaryButton")
        self.restore_original_btn.setVisible(False)
        review_row.addWidget(self.use_corrected_btn)
        review_row.addWidget(self.restore_original_btn)
        review_row.addStretch(1)
        rec_layout.addLayout(review_row)
        layout.addWidget(rec_card)

        # Original Transcription Card
        orig_card, orig_layout = _make_card(
            container,
            "Original Transcription",
            "Unmodified raw output from faster-whisper (preserved for Phase 5 comparison).",
        )
        self.raw_editor = QPlainTextEdit(orig_card)
        self.raw_editor.setReadOnly(True)
        self.raw_editor.setMinimumHeight(90)
        self.raw_editor.setPlaceholderText("Raw Whisper output will appear here...")
        orig_layout.addWidget(self.raw_editor)
        layout.addWidget(orig_card)
        layout.addStretch(1)

        self.toggle_btn.clicked.connect(self._state_manager.toggle_listening)
        self.pause_btn.clicked.connect(self._state_manager.toggle_pause)
        self.cancel_btn.clicked.connect(self._state_manager.cancel_transcription)
        self.insert_btn.clicked.connect(self._on_manual_insert)
        self.copy_btn.clicked.connect(self._copy_text)
        self.clear_btn.clicked.connect(self._clear_text)
        self.retry_btn.clicked.connect(self._on_retry)
        self.use_corrected_btn.clicked.connect(self._use_corrected_text)
        self.restore_original_btn.clicked.connect(self._state_manager.restore_original_transcription)
        self.lang_override_combo.currentIndexChanged.connect(self._on_override_changed)
        self.download_model_btn.clicked.connect(self._on_download_model)
        self.auto_insert_chk.toggled.connect(
            lambda checked: self._state_manager.update_config(auto_insert_text=checked)
        )
        self.editor.textChanged.connect(self._sync_editor_buttons)

        self._state_manager.snapshot_updated.connect(self._on_snapshot)
        self._state_manager.config_changed.connect(self._on_config_changed)
        if self._state_manager.speech_service is not None:
            svc = self._state_manager.speech_service
            svc.model_download_progress.connect(self._on_download_progress)
            svc.model_download_completed.connect(self._on_download_completed)
            svc.model_download_failed.connect(self._on_download_failed)

        self._on_config_changed(self._state_manager.config)
        self._on_snapshot(self._state_manager.snapshot)

    def _on_override_changed(self, idx: int) -> None:
        code = self.lang_override_combo.itemData(idx)
        self._state_manager.set_language_override(str(code) if code else None)

    def _on_retry(self) -> None:
        override = self.lang_override_combo.currentData()
        self._state_manager.retry_transcription(str(override) if override else None)

    def _copy_text(self) -> None:
        text = self.editor.toPlainText()
        if text:
            QApplication.clipboard().setText(text)

    def _clear_text(self) -> None:
        self.editor.clear()
        self.raw_editor.clear()
        self._state_manager.clear_transcription()

    def _on_download_model(self) -> None:
        svc = self._state_manager.speech_service
        if svc is None:
            return
        model_name = self._state_manager.config.selected_model
        self.download_model_btn.setEnabled(False)
        self.loading_bar.setVisible(True)
        self.loading_bar.setRange(0, 100)
        self.loading_bar.setValue(0)
        self.loading_bar.setFormat(f"Downloading {model_name}: %p%")
        svc.download_model(model_name)

    def _on_download_progress(self, pct: int, msg: str) -> None:
        self.loading_bar.setVisible(True)
        self.loading_bar.setRange(0, 100)
        self.loading_bar.setValue(pct)
        self.loading_bar.setFormat(msg)

    def _on_download_completed(self, model_name: str, _path: str) -> None:
        self.loading_bar.setVisible(False)
        self.download_model_btn.setEnabled(True)
        self.download_model_btn.setVisible(False)
        self.error_banner.setVisible(False)
        self.status_banner.setText(f"Status: Model '{model_name}' downloaded and ready")
        if self._state_manager.state == AppState.ERROR:
            self._state_manager.clear_error()

    def _on_download_failed(self, message: str) -> None:
        self.loading_bar.setVisible(False)
        self.download_model_btn.setEnabled(True)
        self.error_banner.setText(message)
        self.error_banner.setVisible(True)

    def _on_manual_insert(self) -> None:
        self._state_manager.insert_text_manually(self.editor.toPlainText())

    def _use_corrected_text(self) -> None:
        self._state_manager.accept_transcription_text(
            self._state_manager.snapshot.corrected_transcription
        )

    def _sync_editor_buttons(self) -> None:
        has_text = bool(self.editor.toPlainText().strip())
        busy = self._state_manager.state in (AppState.LISTENING, AppState.PAUSED, AppState.PROCESSING, AppState.INSERTING)
        self.insert_btn.setEnabled(has_text and not busy and self._state_manager.automation_manager is not None)
        self.copy_btn.setEnabled(has_text)
        self.clear_btn.setEnabled(has_text)

    def _on_config_changed(self, config: AppConfig) -> None:
        self.auto_insert_chk.blockSignals(True)
        self.auto_insert_chk.setChecked(config.auto_insert_text)
        self.auto_insert_chk.blockSignals(False)
        svc = self._state_manager.speech_service
        if svc is not None:
            downloaded = svc.get_model_status(config.selected_model).is_downloaded
            self.download_model_btn.setVisible(not downloaded)
            self.download_model_btn.setText(f"Download '{config.selected_model}'")

    def _on_snapshot(self, snapshot: AppSnapshot) -> None:
        self.status_banner.setText(f"Status: {snapshot.state.label} — {snapshot.status_message}")
        self.detected_lang_label.setText(f"Detected Language: {snapshot.detected_language}")
        self.duration_label.setText(
            f"Transcription: {snapshot.transcription_duration_seconds:.2f}s ({snapshot.inference_device})"
        )
        self.target_window_label.setText(f"Target Window: {snapshot.target_window_label}")
        self.insertion_status_label.setText(f"Last Insertion: {snapshot.last_insertion_summary}")
        self.ai_correction_status_label.setText(f"AI Correction: {snapshot.ai_correction_status}")

        is_listening = snapshot.state in (AppState.LISTENING, AppState.PAUSED)
        is_busy_worker = snapshot.state in (AppState.PROCESSING, AppState.INSERTING)

        self.toggle_btn.setText("Stop Listening" if is_listening else "Start Listening")
        self.toggle_btn.setEnabled(not is_busy_worker)
        self.pause_btn.setEnabled(is_listening)
        self.pause_btn.setText("Resume" if snapshot.state == AppState.PAUSED else "Pause")
        self.cancel_btn.setVisible(is_busy_worker)
        self.cancel_btn.setText("Stop / Cancel")

        if is_busy_worker:
            self.loading_bar.setVisible(True)
            self.loading_bar.setRange(0, 0)  # Indeterminate loading indicator
        elif self._state_manager.speech_service is None or not self._state_manager.speech_service.is_downloading:
            self.loading_bar.setVisible(False)

        if snapshot.state == AppState.ERROR and snapshot.error_message:
            self.error_banner.setText(snapshot.error_message)
            self.error_banner.setVisible(True)
        else:
            self.error_banner.setVisible(False)

        if snapshot.recent_transcription != self._last_snapshot_text:
            self._last_snapshot_text = snapshot.recent_transcription
            if snapshot.recent_transcription != self.editor.toPlainText():
                self.editor.setPlainText(snapshot.recent_transcription)
        if snapshot.raw_transcription != self.raw_editor.toPlainText():
            self.raw_editor.setPlainText(snapshot.raw_transcription)

        self.use_corrected_btn.setVisible(bool(snapshot.corrected_transcription))
        self.restore_original_btn.setVisible(bool(snapshot.raw_transcription))
        self._sync_editor_buttons()
        self.retry_btn.setEnabled(snapshot.can_retry_transcription and not is_busy_worker)


class TranscriptionHistoryPage(QWidget):
    """Placeholder view for Phase 7 SQLite transcription history and export."""

    def __init__(self, state_manager: ApplicationStateManager, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._state_manager = state_manager
        self._last_snapshot_text = ""
        page, layout, container = _make_scrollable_page(
            "Transcription History",
            "Optional local SQLite transcription history and TXT/PDF export will be implemented in Phase 7.",
        )
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(page)

        card, card_layout = _make_card(
            container,
            "History Storage Policy",
            "History storage is disabled by default for privacy. Raw microphone audio is never saved by default.",
        )
        self.save_history_chk = QCheckBox("Enable optional transcription history (Phase 7)", card)
        self.save_history_chk.setChecked(self._state_manager.config.save_transcription_history)
        self.save_history_chk.toggled.connect(
            lambda checked: self._state_manager.update_config(save_transcription_history=checked)
        )
        card_layout.addWidget(self.save_history_chk)
        layout.addWidget(card)
        layout.addStretch(1)


class LanguagesPage(QWidget):
    """Language preferences view (English, Telugu, Hindi, and Auto-Detect)."""

    def __init__(self, state_manager: ApplicationStateManager, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._state_manager = state_manager
        self._last_snapshot_text = ""
        page, layout, container = _make_scrollable_page(
            "Languages",
            "Configure automatic language detection or select a priority spoken language.",
        )
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(page)

        card, card_layout = _make_card(
            container,
            "Priority Languages (Phase 3 Recognition)",
            "VoxType preserves the original spoken language and avoids forced English translation.",
        )
        self.lang_combo = QComboBox(card)
        self.lang_combo.addItem("Auto-Detect Language", "auto")
        for lang in LanguageDetector.list_supported_languages():
            self.lang_combo.addItem(lang.display_label, lang.code)

        idx = self.lang_combo.findData(self._state_manager.config.selected_language)
        if idx >= 0:
            self.lang_combo.setCurrentIndex(idx)

        self.lang_combo.currentIndexChanged.connect(self._on_lang_changed)
        card_layout.addWidget(self.lang_combo)
        layout.addWidget(card)
        layout.addStretch(1)

        self._state_manager.config_changed.connect(self._on_config_changed)

    def _on_lang_changed(self, idx: int) -> None:
        code = self.lang_combo.itemData(idx)
        if code and code != self._state_manager.config.selected_language:
            self._state_manager.update_config(selected_language=code)

    def _on_config_changed(self, config: AppConfig) -> None:
        idx = self.lang_combo.findData(config.selected_language)
        if idx >= 0 and self.lang_combo.currentIndex() != idx:
            self.lang_combo.blockSignals(True)
            self.lang_combo.setCurrentIndex(idx)
            self.lang_combo.blockSignals(False)


class AISettingsPage(QWidget):
    """Whisper model management, hardware device selection, and optional Ollama settings."""

    def __init__(self, state_manager: ApplicationStateManager, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._state_manager = state_manager
        self._last_snapshot_text = ""
        self._syncing = False
        self._ollama_model_items: tuple[tuple[str, str], ...] = ()
        page, layout, container = _make_scrollable_page(
            "AI Settings",
            "Manage local faster-whisper speech models, inference device, and optional Ollama enhancement.",
        )
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(page)

        whisper_card, whisper_layout = _make_card(
            container,
            "Speech Recognition Engine (faster-whisper)",
            "Select a Whisper model size and download it once locally. Models are cached in memory after loading.",
        )

        sel_row = QHBoxLayout()
        sel_row.setSpacing(10)
        self.model_combo = QComboBox(whisper_card)
        for name in ("tiny", "base", "small", "medium", "large-v3"):
            self.model_combo.addItem(name, name)

        self.device_combo = QComboBox(whisper_card)
        for label, dev in (
            ("Auto Device (Recommended)", "auto"),
            ("CPU (INT8)", "cpu"),
            ("NVIDIA CUDA GPU", "cuda"),
        ):
            self.device_combo.addItem(label, dev)

        sel_row.addWidget(QLabel("Model:", whisper_card))
        sel_row.addWidget(self.model_combo, 1)
        sel_row.addWidget(QLabel("Device:", whisper_card))
        sel_row.addWidget(self.device_combo, 1)
        whisper_layout.addLayout(sel_row)

        self.model_status_label = QLabel("Model status: Checking...", whisper_card)
        self.model_status_label.setProperty("class", "CardValue")
        self.model_status_label.setWordWrap(True)
        whisper_layout.addWidget(self.model_status_label)

        self.hardware_cap_label = QLabel("", whisper_card)
        self.hardware_cap_label.setProperty("class", "MutedText")
        self.hardware_cap_label.setWordWrap(True)
        whisper_layout.addWidget(self.hardware_cap_label)

        self.download_progress = QProgressBar(whisper_card)
        self.download_progress.setRange(0, 100)
        self.download_progress.setValue(0)
        self.download_progress.setVisible(False)
        whisper_layout.addWidget(self.download_progress)

        btn_row = QHBoxLayout()
        self.download_btn = QPushButton("Download Model", whisper_card)
        self.download_btn.setProperty("class", "PrimaryButton")
        self.cancel_download_btn = QPushButton("Cancel Download", whisper_card)
        self.cancel_download_btn.setProperty("class", "SecondaryButton")
        self.cancel_download_btn.setVisible(False)
        self.preload_btn = QPushButton("Load into Memory", whisper_card)
        self.preload_btn.setProperty("class", "SecondaryButton")
        btn_row.addWidget(self.download_btn)
        btn_row.addWidget(self.cancel_download_btn)
        btn_row.addWidget(self.preload_btn)
        btn_row.addStretch(1)
        whisper_layout.addLayout(btn_row)

        self.low_res_chk = QCheckBox("Low-resource mode (fewer CPU threads, beam size 1)", whisper_card)
        self.low_res_chk.setChecked(self._state_manager.config.low_resource_mode)
        self.low_res_chk.toggled.connect(
            lambda checked: self._state_manager.update_config(low_resource_mode=checked)
        )
        whisper_layout.addWidget(self.low_res_chk)
        layout.addWidget(whisper_card)

        ollama_card, ollama_layout = _make_card(
            container,
            "Optional Local LLM Enhancement (Phase 5 — Ollama)",
            "VoxType continues to work when Ollama is not installed or stopped.",
        )
        self.ollama_chk = QCheckBox("Enable optional Ollama grammar & punctuation correction", ollama_card)
        self.ollama_chk.setChecked(self._state_manager.config.ollama_enabled)
        self.ollama_chk.toggled.connect(
            lambda checked: self._state_manager.update_config(ollama_enabled=checked)
        )
        ollama_layout.addWidget(self.ollama_chk)

        self.ollama_status_label = QLabel(
            f"Connection: {self._state_manager.snapshot.ollama_status}",
            ollama_card,
        )
        self.ollama_status_label.setProperty("class", "CardValue")
        self.ollama_status_label.setWordWrap(True)
        ollama_layout.addWidget(self.ollama_status_label)

        endpoint_row = QHBoxLayout()
        endpoint_row.addWidget(QLabel("Local endpoint:", ollama_card))
        self.ollama_endpoint_label = QLabel(self._state_manager.config.ollama_endpoint, ollama_card)
        self.ollama_endpoint_label.setProperty("class", "MutedText")
        endpoint_row.addWidget(self.ollama_endpoint_label, 1)
        self.test_ollama_btn = QPushButton("Test Connection", ollama_card)
        self.test_ollama_btn.setProperty("class", "SecondaryButton")
        endpoint_row.addWidget(self.test_ollama_btn)
        ollama_layout.addLayout(endpoint_row)

        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Local model:", ollama_card))
        self.ollama_model_combo = QComboBox(ollama_card)
        model_row.addWidget(self.ollama_model_combo, 1)
        self.ollama_timeout_spin = QSpinBox(ollama_card)
        self.ollama_timeout_spin.setRange(1, 120)
        self.ollama_timeout_spin.setSuffix(" s timeout")
        self.ollama_timeout_spin.setValue(self._state_manager.config.ollama_timeout_seconds)
        model_row.addWidget(self.ollama_timeout_spin)
        ollama_layout.addLayout(model_row)

        self.ollama_model_status_label = QLabel("", ollama_card)
        self.ollama_model_status_label.setProperty("class", "MutedText")
        self.ollama_model_status_label.setWordWrap(True)
        ollama_layout.addWidget(self.ollama_model_status_label)

        self.ollama_grammar_chk = QCheckBox("Correct grammar", ollama_card)
        self.ollama_grammar_chk.setChecked(self._state_manager.config.ollama_correct_grammar)
        self.ollama_punctuation_chk = QCheckBox("Correct punctuation", ollama_card)
        self.ollama_punctuation_chk.setChecked(self._state_manager.config.ollama_correct_punctuation)
        self.ollama_format_chk = QCheckBox("Format sentence capitalization and spacing", ollama_card)
        self.ollama_format_chk.setChecked(self._state_manager.config.ollama_format_sentences)
        self.ollama_fillers_chk = QCheckBox("Optionally remove hesitation filler words", ollama_card)
        self.ollama_fillers_chk.setChecked(self._state_manager.config.ollama_remove_filler_words)
        for checkbox in (
            self.ollama_grammar_chk,
            self.ollama_punctuation_chk,
            self.ollama_format_chk,
            self.ollama_fillers_chk,
        ):
            ollama_layout.addWidget(checkbox)
        privacy_note = QLabel(
            "Only recognized text is sent to the local Ollama API; audio is never sent. "
            "Corrections remain optional and the original transcript is preserved.",
            ollama_card,
        )
        privacy_note.setProperty("class", "MutedText")
        privacy_note.setWordWrap(True)
        ollama_layout.addWidget(privacy_note)
        layout.addWidget(ollama_card)

        auto_card, auto_layout = _make_card(
            container,
            "Windows Text Insertion (Phase 4)",
            "Configure how VoxType restores target window focus and inserts recognized Unicode text.",
        )
        self.auto_insert_chk = QCheckBox(
            "Automatically insert recognized text into the target Windows field",
            auto_card,
        )
        self.auto_insert_chk.setChecked(self._state_manager.config.auto_insert_text)
        self.auto_insert_chk.toggled.connect(
            lambda checked: self._state_manager.update_config(auto_insert_text=checked)
        )
        auto_layout.addWidget(self.auto_insert_chk)

        method_row = QHBoxLayout()
        method_row.addWidget(QLabel("Insertion Method:", auto_card))
        self.insertion_method_combo = QComboBox(auto_card)
        for label, mode in (
            ("Auto (SendInput + Clipboard Fallback)", "auto"),
            ("Windows SendInput (Unicode)", "sendinput"),
            ("Clipboard Paste (Ctrl+V)", "clipboard"),
        ):
            self.insertion_method_combo.addItem(label, mode)
        method_row.addWidget(self.insertion_method_combo, 1)
        auto_layout.addLayout(method_row)

        self.preserve_clip_chk = QCheckBox(
            "Preserve previous clipboard text when using clipboard paste fallback",
            auto_card,
        )
        self.preserve_clip_chk.setChecked(self._state_manager.config.preserve_clipboard)
        self.preserve_clip_chk.toggled.connect(
            lambda checked: self._state_manager.update_config(preserve_clipboard=checked)
        )
        auto_layout.addWidget(self.preserve_clip_chk)

        self.block_pw_chk = QCheckBox(
            "Block insertion into password and protected security fields",
            auto_card,
        )
        self.block_pw_chk.setChecked(self._state_manager.config.block_password_fields)
        self.block_pw_chk.toggled.connect(
            lambda checked: self._state_manager.update_config(block_password_fields=checked)
        )
        auto_layout.addWidget(self.block_pw_chk)

        layout.addWidget(auto_card)
        layout.addStretch(1)

        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        self.device_combo.currentIndexChanged.connect(self._on_device_changed)
        self.insertion_method_combo.currentIndexChanged.connect(self._on_insertion_method_changed)
        self.download_btn.clicked.connect(self._on_download_clicked)
        self.cancel_download_btn.clicked.connect(self._on_cancel_download)
        self.preload_btn.clicked.connect(self._on_preload_clicked)
        self.test_ollama_btn.clicked.connect(self._state_manager.check_ollama_connection)
        self.ollama_model_combo.currentIndexChanged.connect(self._on_ollama_model_changed)
        self.ollama_timeout_spin.valueChanged.connect(
            lambda value: self._state_manager.update_config(ollama_timeout_seconds=value)
        )
        self.ollama_chk.toggled.connect(
            lambda checked: self._state_manager.update_config(ollama_enabled=checked)
        )
        self.ollama_grammar_chk.toggled.connect(
            lambda checked: self._state_manager.update_config(ollama_correct_grammar=checked)
        )
        self.ollama_punctuation_chk.toggled.connect(
            lambda checked: self._state_manager.update_config(ollama_correct_punctuation=checked)
        )
        self.ollama_format_chk.toggled.connect(
            lambda checked: self._state_manager.update_config(ollama_format_sentences=checked)
        )
        self.ollama_fillers_chk.toggled.connect(
            lambda checked: self._state_manager.update_config(ollama_remove_filler_words=checked)
        )
        self._state_manager.config_changed.connect(self._on_config_changed)
        self._state_manager.snapshot_updated.connect(self._on_snapshot)
        if self._state_manager.ollama_service is not None:
            self._state_manager.ollama_service.busy_changed.connect(self._on_ollama_busy_changed)

        if self._state_manager.speech_service is not None:
            svc = self._state_manager.speech_service
            svc.model_download_progress.connect(self._on_download_progress)
            svc.model_download_completed.connect(self._on_download_completed)
            svc.model_download_cancelled.connect(self._on_download_cancelled)
            svc.model_download_failed.connect(self._on_download_failed)
            svc.model_load_started.connect(self._on_load_started)
            svc.model_load_completed.connect(self._on_load_completed)
            svc.model_load_failed.connect(self._on_load_failed)

        self._on_config_changed(self._state_manager.config)
        self._on_snapshot(self._state_manager.snapshot)
        self.refresh_model_status()

    def _on_ollama_model_changed(self, idx: int) -> None:
        if self._syncing:
            return
        model = self.ollama_model_combo.itemData(idx)
        if model and model != self._state_manager.config.ollama_model:
            self._state_manager.update_config(ollama_model=str(model))

    def _on_ollama_busy_changed(self, busy: bool) -> None:
        self.test_ollama_btn.setEnabled(not busy)

    def _on_snapshot(self, snapshot: AppSnapshot) -> None:
        self.ollama_status_label.setText(f"Connection: {snapshot.ollama_status}")
        current_model = self._state_manager.config.ollama_model
        connected = snapshot.ollama_status.startswith("Connected")
        model_options = tuple(
            (
                name,
                f"{name} (not downloaded)" if connected and name not in snapshot.ollama_models else name,
            )
            for name in sorted(set(snapshot.ollama_models) | {current_model, "llama3.2:3b"})
        )
        if model_options != self._ollama_model_items:
            self._syncing = True
            self.ollama_model_combo.blockSignals(True)
            try:
                self.ollama_model_combo.clear()
                for name, label in model_options:
                    self.ollama_model_combo.addItem(label, name)
                model_idx = self.ollama_model_combo.findData(current_model)
                if model_idx >= 0:
                    self.ollama_model_combo.setCurrentIndex(model_idx)
                self._ollama_model_items = model_options
            finally:
                self.ollama_model_combo.blockSignals(False)
                self._syncing = False
        else:
            model_idx = self.ollama_model_combo.findData(current_model)
            if model_idx >= 0 and self.ollama_model_combo.currentIndex() != model_idx:
                self.ollama_model_combo.blockSignals(True)
                self.ollama_model_combo.setCurrentIndex(model_idx)
                self.ollama_model_combo.blockSignals(False)
        if connected and current_model not in snapshot.ollama_models:
            self.ollama_model_status_label.setText(
                f"'{current_model}' is not downloaded locally. Pull it with `ollama pull {current_model}`."
            )
        elif connected:
            self.ollama_model_status_label.setText(f"'{current_model}' is available locally.")
        else:
            self.ollama_model_status_label.setText(
                "The model list will appear after a successful local connection test."
            )

    def refresh_model_status(self) -> None:
        svc = self._state_manager.speech_service
        model_name = self._state_manager.config.selected_model
        if svc is None:
            self.model_status_label.setText("Speech service not attached.")
            self.download_btn.setEnabled(False)
            self.preload_btn.setEnabled(False)
            return

        cap = svc.detect_best_device()
        self.hardware_cap_label.setText(f"Hardware Detection: {cap.reason}")

        status = svc.get_model_status(model_name)
        if status.is_loaded:
            self.model_status_label.setText(
                f"Model '{status.model_name}': Downloaded & Loaded ({status.device}/{status.compute_type})"
            )
            self.download_btn.setEnabled(False)
            self.download_btn.setText("Downloaded")
            self.preload_btn.setEnabled(False)
        elif status.is_downloaded:
            self.model_status_label.setText(
                f"Model '{status.model_name}': Downloaded (~{status.approx_size_mb} MB) — Ready to load"
            )
            self.download_btn.setEnabled(False)
            self.download_btn.setText("Downloaded")
            self.preload_btn.setEnabled(True)
        else:
            self.model_status_label.setText(
                f"Model '{status.model_name}': Not Downloaded (~{status.approx_size_mb} MB required)"
            )
            self.download_btn.setEnabled(not svc.is_downloading)
            self.download_btn.setText(f"Download '{status.model_name}'")
            self.preload_btn.setEnabled(False)

    def _on_model_changed(self, idx: int) -> None:
        if self._syncing:
            return
        model_name: Optional[WhisperModelName] = self.model_combo.itemData(idx)
        if model_name and model_name != self._state_manager.config.selected_model:
            self._state_manager.update_config(selected_model=model_name)
        self.refresh_model_status()

    def _on_device_changed(self, idx: int) -> None:
        if self._syncing:
            return
        device: Optional[SpeechDeviceMode] = self.device_combo.itemData(idx)
        if device and device != self._state_manager.config.speech_device:
            self._state_manager.update_config(speech_device=device)

    def _on_insertion_method_changed(self, idx: int) -> None:
        if self._syncing:
            return
        method: Optional[InsertionMethodMode] = self.insertion_method_combo.itemData(idx)
        if method and method != self._state_manager.config.insertion_method:
            self._state_manager.update_config(insertion_method=method)

    def _on_download_clicked(self) -> None:
        svc = self._state_manager.speech_service
        if svc is None:
            return
        model_name = self._state_manager.config.selected_model
        self.download_btn.setEnabled(False)
        self.cancel_download_btn.setVisible(True)
        self.download_progress.setVisible(True)
        self.download_progress.setValue(0)
        self.download_progress.setFormat(f"Downloading '{model_name}': %p%")
        svc.download_model(model_name)

    def _on_cancel_download(self) -> None:
        if self._state_manager.speech_service is not None:
            self._state_manager.speech_service.cancel_download()

    def _on_preload_clicked(self) -> None:
        svc = self._state_manager.speech_service
        if svc is None:
            return
        cfg = self._state_manager.config
        svc.preload_model(
            cfg.selected_model,
            device=cfg.speech_device,
            low_resource_mode=cfg.low_resource_mode,
        )

    def _on_download_progress(self, pct: int, msg: str) -> None:
        self.download_progress.setVisible(True)
        self.download_progress.setValue(pct)
        self.download_progress.setFormat(msg)

    def _on_download_completed(self, model_name: str, _path: str) -> None:
        self.download_progress.setVisible(False)
        self.cancel_download_btn.setVisible(False)
        self.model_status_label.setText(f"Model '{model_name}' downloaded successfully.")
        self.refresh_model_status()

    def _on_download_cancelled(self) -> None:
        self.download_progress.setVisible(False)
        self.cancel_download_btn.setVisible(False)
        self.model_status_label.setText("Download cancelled.")
        self.refresh_model_status()

    def _on_download_failed(self, msg: str) -> None:
        self.download_progress.setVisible(False)
        self.cancel_download_btn.setVisible(False)
        self.model_status_label.setText(f"Download failed: {msg}")
        self.refresh_model_status()

    def _on_load_started(self, model_name: str) -> None:
        self.preload_btn.setEnabled(False)
        self.model_status_label.setText(f"Loading '{model_name}' into memory...")

    def _on_load_completed(self, model_name: str, backend_desc: str) -> None:
        self.model_status_label.setText(f"Model '{model_name}' loaded ({backend_desc}).")
        self.refresh_model_status()

    def _on_load_failed(self, msg: str) -> None:
        self.model_status_label.setText(f"Model load failed: {msg}")
        self.refresh_model_status()

    def _on_config_changed(self, config: AppConfig) -> None:
        self._syncing = True
        try:
            m_idx = self.model_combo.findData(config.selected_model)
            if m_idx >= 0 and self.model_combo.currentIndex() != m_idx:
                self.model_combo.setCurrentIndex(m_idx)
            d_idx = self.device_combo.findData(config.speech_device)
            if d_idx >= 0 and self.device_combo.currentIndex() != d_idx:
                self.device_combo.setCurrentIndex(d_idx)
            im_idx = self.insertion_method_combo.findData(config.insertion_method)
            if im_idx >= 0 and self.insertion_method_combo.currentIndex() != im_idx:
                self.insertion_method_combo.setCurrentIndex(im_idx)
            self.auto_insert_chk.setChecked(config.auto_insert_text)
            self.preserve_clip_chk.setChecked(config.preserve_clipboard)
            self.block_pw_chk.setChecked(config.block_password_fields)
            self.ollama_chk.setChecked(config.ollama_enabled)
            self.ollama_timeout_spin.setValue(config.ollama_timeout_seconds)
            self.ollama_grammar_chk.setChecked(config.ollama_correct_grammar)
            self.ollama_punctuation_chk.setChecked(config.ollama_correct_punctuation)
            self.ollama_format_chk.setChecked(config.ollama_format_sentences)
            self.ollama_fillers_chk.setChecked(config.ollama_remove_filler_words)
            model_idx = self.ollama_model_combo.findData(config.ollama_model)
            if model_idx >= 0:
                self.ollama_model_combo.setCurrentIndex(model_idx)
        finally:
            self._syncing = False
        self.refresh_model_status()


class AudioSettingsPage(QWidget):
    """Microphone selection, live level monitoring, and VAD threshold settings."""

    def __init__(self, state_manager: ApplicationStateManager, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._state_manager = state_manager
        self._last_snapshot_text = ""
        self._syncing = False
        page, layout, container = _make_scrollable_page(
            "Audio Settings",
            "Select your microphone input device, monitor live audio levels, and tune silence detection.",
        )
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(page)

        # Input device card
        dev_card, dev_layout = _make_card(
            container,
            "Microphone Input Device",
            "Target recognition format: 16,000 Hz Mono (auto-resampled from device native rate if needed).",
        )
        sel_row = QHBoxLayout()
        sel_row.setSpacing(10)
        self.mic_combo = QComboBox(dev_card)
        self.mic_combo.setToolTip("Select microphone device for recording")
        self.refresh_btn = QPushButton("Refresh Devices", dev_card)
        self.refresh_btn.setProperty("class", "SecondaryButton")
        self.refresh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        sel_row.addWidget(self.mic_combo, 1)
        sel_row.addWidget(self.refresh_btn)
        dev_layout.addLayout(sel_row)

        self.default_device_label = QLabel("Default microphone: Checking...", dev_card)
        self.default_device_label.setProperty("class", "MutedText")
        self.default_device_label.setWordWrap(True)
        dev_layout.addWidget(self.default_device_label)

        self.device_warning_label = QLabel("", dev_card)
        self.device_warning_label.setStyleSheet("color: #EF4444; font-weight: 600;")
        self.device_warning_label.setWordWrap(True)
        self.device_warning_label.setVisible(False)
        dev_layout.addWidget(self.device_warning_label)
        layout.addWidget(dev_card)

        # Live level & VAD card
        meter_card, meter_layout = _make_card(
            container,
            "Live Microphone Monitor & Silence Detection",
            "Click Test Microphone to verify real-time input amplitude, speech detection, and clipping.",
        )
        self.level_bar = QProgressBar(meter_card)
        self.level_bar.setRange(0, 100)
        self.level_bar.setValue(0)
        self.level_bar.setTextVisible(True)
        self.level_bar.setFormat("Input Level: %p%")
        meter_layout.addWidget(self.level_bar)

        info_row = QHBoxLayout()
        self.activity_label = QLabel("Activity: Idle", meter_card)
        self.activity_label.setProperty("class", "MutedText")
        self.clipping_label = QLabel("Clipping: OK", meter_card)
        self.clipping_label.setProperty("class", "MutedText")
        info_row.addWidget(self.activity_label)
        info_row.addStretch(1)
        info_row.addWidget(self.clipping_label)
        meter_layout.addLayout(info_row)

        vad_row = QHBoxLayout()
        vad_lbl = QLabel("Silence / Speech Threshold (RMS):", meter_card)
        vad_lbl.setProperty("class", "MutedText")
        self.threshold_spin = QDoubleSpinBox(meter_card)
        self.threshold_spin.setRange(0.001, 0.500)
        self.threshold_spin.setSingleStep(0.005)
        self.threshold_spin.setDecimals(3)
        self.threshold_spin.setValue(self._state_manager.config.silence_threshold)
        self.test_mic_btn = QPushButton("Test Microphone", meter_card)
        self.test_mic_btn.setProperty("class", "PrimaryButton")
        self.test_mic_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        vad_row.addWidget(vad_lbl)
        vad_row.addWidget(self.threshold_spin)
        vad_row.addStretch(1)
        vad_row.addWidget(self.test_mic_btn)
        meter_layout.addLayout(vad_row)

        layout.addWidget(meter_card)
        layout.addStretch(1)

        self.refresh_btn.clicked.connect(self.refresh_devices)
        self.mic_combo.currentIndexChanged.connect(self._on_mic_selected)
        self.threshold_spin.valueChanged.connect(self._on_threshold_changed)
        self.test_mic_btn.clicked.connect(self._state_manager.toggle_listening)

        self._state_manager.audio_level_changed.connect(self._on_level_changed)
        self._state_manager.audio_metrics_changed.connect(self._on_metrics_changed)
        self._state_manager.snapshot_updated.connect(self._on_snapshot)
        self._state_manager.config_changed.connect(self._on_config_changed)

        self.refresh_devices()
        self._on_snapshot(self._state_manager.snapshot)

    def refresh_devices(self) -> None:
        """Reload available microphone devices from AudioManager."""
        self._syncing = True
        try:
            self.mic_combo.clear()
            self.mic_combo.addItem("System Default", "System Default")

            audio_mgr = self._state_manager.audio_manager
            if audio_mgr is None:
                self.default_device_label.setText("Default microphone: Audio service not attached")
                self.device_warning_label.setVisible(False)
                return

            devices = audio_mgr.refresh_devices()
            default_dev = audio_mgr.device_manager.get_default_device(refresh=False)

            if not devices:
                self.default_device_label.setText("Default microphone: None detected")
                self.device_warning_label.setText(
                    "No microphone input devices detected. Connect a microphone and click Refresh Devices."
                )
                self.device_warning_label.setVisible(True)
            else:
                self.device_warning_label.setVisible(False)
                self.default_device_label.setText(
                    f"Default microphone: {default_dev.display_name if default_dev else devices[0].display_name} "
                    f"(native {int(default_dev.default_samplerate if default_dev else devices[0].default_samplerate)} Hz)"
                )
                for dev in devices:
                    self.mic_combo.addItem(dev.display_name, dev.display_name)

            self._select_configured_mic(self._state_manager.config.selected_microphone)
        finally:
            self._syncing = False

    def _select_configured_mic(self, selection: str) -> None:
        if selection.lower().startswith("system default"):
            self.mic_combo.setCurrentIndex(0)
            return
        idx = self.mic_combo.findData(selection)
        if idx >= 0:
            self.mic_combo.setCurrentIndex(idx)
            return
        stripped = selection.replace(" [Default]", "").strip()
        for i in range(self.mic_combo.count()):
            data = str(self.mic_combo.itemData(i) or "")
            if data.replace(" [Default]", "").strip() == stripped:
                self.mic_combo.setCurrentIndex(i)
                return
        # Selected device is missing/disconnected: preserve visibility with warning
        self.device_warning_label.setText(
            f"Saved microphone '{selection}' is currently disconnected. Falling back or select another device."
        )
        self.device_warning_label.setVisible(True)
        self.mic_combo.setCurrentIndex(0)

    def _on_mic_selected(self, idx: int) -> None:
        if self._syncing or idx < 0:
            return
        chosen = self.mic_combo.itemData(idx)
        if chosen and chosen != self._state_manager.config.selected_microphone:
            self._state_manager.update_config(selected_microphone=str(chosen))

    def _on_threshold_changed(self, value: float) -> None:
        if self._syncing:
            return
        self._state_manager.update_config(silence_threshold=round(float(value), 3))

    def _on_level_changed(self, level: float) -> None:
        self.level_bar.setValue(int(round(max(0.0, min(1.0, level)) * 100)))

    def _on_metrics_changed(self, metrics: AudioMetrics) -> None:
        if self._state_manager.state != AppState.LISTENING:
            return
        self.activity_label.setText(
            f"Activity: {'Speech Detected' if metrics.is_speech else 'Silence'} (RMS {metrics.rms:.4f})"
        )
        self.clipping_label.setText("Clipping: HIGH INPUT!" if metrics.is_clipped else "Clipping: OK")

    def _on_snapshot(self, snapshot: AppSnapshot) -> None:
        is_active = snapshot.state in (AppState.LISTENING, AppState.PAUSED)
        self.test_mic_btn.setText("Stop Test" if is_active else "Test Microphone")
        if snapshot.state != AppState.LISTENING:
            self.level_bar.setValue(0)
            self.activity_label.setText(f"Activity: {snapshot.state.label}")
            self.clipping_label.setText("Clipping: OK")

    def _on_config_changed(self, config: AppConfig) -> None:
        self._syncing = True
        try:
            self._select_configured_mic(config.selected_microphone)
            if abs(self.threshold_spin.value() - config.silence_threshold) > 1e-4:
                self.threshold_spin.setValue(config.silence_threshold)
        finally:
            self._syncing = False


class KeyboardShortcutsPage(QWidget):
    """Global hotkey configuration preview (Windows hotkey hook added in Phase 4)."""

    def __init__(self, state_manager: ApplicationStateManager, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._state_manager = state_manager
        self._last_snapshot_text = ""
        page, layout, container = _make_scrollable_page(
            "Keyboard Shortcuts",
            "Configure the global keyboard shortcut (floating mouse widget remains usable without a keyboard).",
        )
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(page)

        card, card_layout = _make_card(
            container,
            "Global Activation Hotkey (Registered in Phase 4)",
            "Prefer a shortcut that does not conflict with Windows system hotkeys.",
        )
        row = QHBoxLayout()
        self.hotkey_input = QLineEdit(self._state_manager.config.global_hotkey, card)
        save_btn = QPushButton("Save Shortcut", card)
        save_btn.setProperty("class", "PrimaryButton")
        save_btn.clicked.connect(
            lambda: self._state_manager.update_config(
                global_hotkey=self.hotkey_input.text().strip() or "Ctrl+Shift+Space"
            )
        )
        row.addWidget(self.hotkey_input, 1)
        row.addWidget(save_btn)
        card_layout.addLayout(row)
        layout.addWidget(card)
        layout.addStretch(1)


class PrivacyPage(QWidget):
    """Privacy & tray behavior controls."""

    def __init__(self, state_manager: ApplicationStateManager, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._state_manager = state_manager
        self._last_snapshot_text = ""
        page, layout, container = _make_scrollable_page(
            "Privacy & Behavior",
            "VoxType is offline-first: no cloud APIs, no mandatory account, and no audio recording storage by default.",
        )
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(page)

        card, card_layout = _make_card(
            container,
            "Privacy & Tray Preferences",
            "Control local history storage and window close behavior.",
        )
        self.privacy_chk = QCheckBox("Strict Privacy Mode (disable all history logging)", card)
        self.privacy_chk.setChecked(self._state_manager.config.privacy_mode)
        self.privacy_chk.toggled.connect(
            lambda checked: self._state_manager.update_config(
                privacy_mode=checked,
                save_transcription_history=False if checked else self._state_manager.config.save_transcription_history,
            )
        )
        card_layout.addWidget(self.privacy_chk)

        self.tray_close_chk = QCheckBox("Minimize to system tray when closing Dashboard", card)
        self.tray_close_chk.setChecked(self._state_manager.config.minimize_to_tray_on_close)
        self.tray_close_chk.toggled.connect(
            lambda checked: self._state_manager.update_config(minimize_to_tray_on_close=checked)
        )
        card_layout.addWidget(self.tray_close_chk)

        self.widget_vis_chk = QCheckBox("Show floating microphone widget", card)
        self.widget_vis_chk.setChecked(self._state_manager.config.floating_widget_visible)
        self.widget_vis_chk.toggled.connect(
            lambda checked: self._state_manager.update_config(floating_widget_visible=checked)
        )
        card_layout.addWidget(self.widget_vis_chk)

        layout.addWidget(card)
        layout.addStretch(1)

        self._state_manager.config_changed.connect(self._on_config_changed)

    def _on_config_changed(self, config: AppConfig) -> None:
        self.widget_vis_chk.blockSignals(True)
        self.widget_vis_chk.setChecked(config.floating_widget_visible)
        self.widget_vis_chk.blockSignals(False)


class AboutPage(QWidget):
    """Application metadata and local Windows environment diagnostics."""

    def __init__(self, env_info: Optional[EnvironmentInfo] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._env = env_info or collect_environment_info()
        page, layout, container = _make_scrollable_page(
            "About VoxType",
            "Offline-first, multilingual AI-powered Windows desktop voice typing assistant.",
        )
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(page)

        info_card, info_layout = _make_card(
            container,
            f"VoxType v{APP_VERSION}",
            "Phase 4: Windows-Wide Unicode Text Automation, Local faster-whisper Speech Recognition, Live Microphone Capture, Floating Widget & System Tray.",
        )

        grid = QGridLayout()
        grid.setHorizontalSpacing(20)
        grid.setVerticalSpacing(8)
        rows = [
            ("Operating System", f"{self._env.os_name} ({self._env.architecture})"),
            ("Python Version", self._env.python_version),
            ("PySide6 Version", self._env.pyside6_version),
            ("Processor", f"{self._env.cpu_name} ({self._env.cpu_cores} logical cores)"),
            ("System RAM", f"{self._env.total_ram_gb:.2f} GB total ({self._env.available_ram_gb:.2f} GB available)"),
            ("GPU Adapter", self._env.gpu_name),
            ("Ollama CLI", "Detected" if self._env.ollama_cli_found else "Not installed (Optional — Phase 5)"),
        ]
        for row_idx, (k, v) in enumerate(rows):
            k_lbl = QLabel(k, info_card)
            k_lbl.setProperty("class", "MutedText")
            v_lbl = QLabel(v, info_card)
            v_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            grid.addWidget(k_lbl, row_idx, 0)
            grid.addWidget(v_lbl, row_idx, 1)
        info_layout.addLayout(grid)
        layout.addWidget(info_card)
        layout.addStretch(1)
