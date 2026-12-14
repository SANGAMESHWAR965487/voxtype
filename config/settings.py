"""Application configuration models and local settings persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

from platformdirs import user_config_dir, user_data_dir
from pydantic import BaseModel, Field, ValidationError

from utils.logging_manager import get_logger

logger = get_logger("config.settings")

APP_NAME = "VoxType"
APP_VERSION = "0.5.0-phase5"

ThemeMode = Literal["dark", "light"]
WhisperModelName = Literal["tiny", "base", "small", "medium", "large-v3"]
SpeechDeviceMode = Literal["auto", "cpu", "cuda"]
InsertionMethodMode = Literal["auto", "sendinput", "clipboard"]
LanguageCode = str


class AppConfig(BaseModel):
    """User-configurable VoxType preferences persisted between launches."""

    theme: ThemeMode = "dark"
    selected_language: LanguageCode = "auto"
    selected_model: WhisperModelName = "small"
    speech_device: SpeechDeviceMode = "auto"
    selected_microphone: str = "System Default"
    target_sample_rate: int = Field(default=16000, ge=8000, le=48000)
    global_hotkey: str = "Ctrl+Shift+Space"
    auto_insert_text: bool = True
    insertion_method: InsertionMethodMode = "auto"
    preserve_clipboard: bool = True
    block_password_fields: bool = True
    ollama_enabled: bool = False
    ollama_model: str = "llama3.2:3b"
    ollama_endpoint: str = "http://localhost:11434"
    ollama_timeout_seconds: int = Field(default=45, ge=1, le=120)
    ollama_correct_grammar: bool = True
    ollama_correct_punctuation: bool = True
    ollama_format_sentences: bool = True
    ollama_remove_filler_words: bool = False
    floating_widget_visible: bool = True
    floating_widget_x: Optional[int] = None
    floating_widget_y: Optional[int] = None
    start_minimized_to_tray: bool = False
    minimize_to_tray_on_close: bool = True
    privacy_mode: bool = False
    save_transcription_history: bool = False
    low_resource_mode: bool = False
    silence_threshold: float = Field(default=0.02, ge=0.001, le=0.5)


class SettingsManager:
    """Loads and saves `AppConfig` to the user's configuration directory."""

    def __init__(self, config_dir: Optional[Path] = None, data_dir: Optional[Path] = None) -> None:
        self.config_dir = Path(config_dir) if config_dir else Path(user_config_dir(APP_NAME, APP_NAME))
        self.data_dir = Path(data_dir) if data_dir else Path(user_data_dir(APP_NAME, APP_NAME))
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.config_file = self.config_dir / "settings.json"

    def load(self) -> AppConfig:
        """Load settings from disk, returning defaults if missing or invalid."""
        if not self.config_file.exists():
            config = AppConfig()
            self.save(config)
            return config

        try:
            raw_text = self.config_file.read_text(encoding="utf-8")
            data = json.loads(raw_text)
            config = AppConfig.model_validate(data)
            logger.info("Loaded settings from %s", self.config_file)
            return config
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            logger.warning("Failed to load settings (%s); reverting to defaults.", exc)
            config = AppConfig()
            self.save(config)
            return config

    def save(self, config: AppConfig) -> None:
        """Persist the given `AppConfig` to JSON, with direct-write fallback on Windows."""
        payload = config.model_dump_json(indent=2)
        tmp_file = self.config_file.with_suffix(".tmp")
        try:
            self.config_dir.mkdir(parents=True, exist_ok=True)
            tmp_file.write_text(payload, encoding="utf-8")
            tmp_file.replace(self.config_file)
            return
        except OSError as exc:
            logger.warning("Atomic replace failed for %s (%s); trying direct write.", self.config_file, exc)
            try:
                if tmp_file.exists():
                    tmp_file.unlink()
            except OSError:
                pass

        try:
            self.config_file.write_text(payload, encoding="utf-8")
        except OSError as exc:
            logger.error("Failed to save settings to %s: %s", self.config_file, exc)
            raise
