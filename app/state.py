"""Application state machine and reactive state manager for VoxType."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import math
from typing import TYPE_CHECKING, Dict, Optional, Set

from PySide6.QtCore import QObject, QTimer, Signal

from ai.ollama_client import (
    CorrectionOptions,
    OllamaConnectionStatus,
    OllamaCorrectionResult,
)
from audio.audio_buffer import RecordedAudioClip
from audio.audio_preprocessor import AudioMetrics
from audio.device_manager import MicrophoneError
from automation.text_inserter import InsertionResult
from automation.window_tracker import TargetWindowInfo
from config.settings import AppConfig, SettingsManager
from speech.language_detector import LanguageDetector
from speech.transcription_result import TranscriptionResult
from utils.logging_manager import get_logger

if TYPE_CHECKING:
    from audio.audio_manager import AudioManager
    from automation.automation_manager import TextAutomationManager
    from services.ollama_service import OllamaService
    from services.speech_service import SpeechService

logger = get_logger("app.state")


class AppState(str, Enum):
    """Primary operational states reflected across dashboard, widget, and tray."""

    IDLE = "IDLE"
    LISTENING = "LISTENING"
    PROCESSING = "PROCESSING"
    INSERTING = "INSERTING"
    PAUSED = "PAUSED"
    ERROR = "ERROR"

    @property
    def label(self) -> str:
        """Human-friendly display label for the state."""
        return {
            AppState.IDLE: "Idle",
            AppState.LISTENING: "Listening",
            AppState.PROCESSING: "Processing",
            AppState.INSERTING: "Inserting",
            AppState.PAUSED: "Paused",
            AppState.ERROR: "Error",
        }[self]


VALID_TRANSITIONS: Dict[AppState, Set[AppState]] = {
    AppState.IDLE: {AppState.LISTENING, AppState.PROCESSING, AppState.ERROR},
    AppState.LISTENING: {AppState.PAUSED, AppState.PROCESSING, AppState.IDLE, AppState.ERROR},
    AppState.PAUSED: {AppState.LISTENING, AppState.PROCESSING, AppState.IDLE, AppState.ERROR},
    AppState.PROCESSING: {AppState.INSERTING, AppState.LISTENING, AppState.IDLE, AppState.ERROR},
    AppState.INSERTING: {AppState.IDLE, AppState.LISTENING, AppState.ERROR},
    AppState.ERROR: {AppState.IDLE, AppState.LISTENING, AppState.PROCESSING},
}


@dataclass(frozen=True)
class AppSnapshot:
    """Immutable view of current runtime status for UI presentation."""

    state: AppState = AppState.IDLE
    status_message: str = "Ready"
    error_message: str = ""
    session_seconds: int = 0
    recent_transcription: str = ""
    raw_transcription: str = ""
    detected_language: str = "Not detected yet"
    ollama_status: str = "Not checked"
    ollama_models: tuple[str, ...] = ()
    ai_correction_status: str = "Not run"
    corrected_transcription: str = ""
    word_count: int = 0
    active_microphone: str = ""
    speech_detected: bool = False
    audio_clipped: bool = False
    last_recording_summary: str = "No recording captured yet"
    transcription_duration_seconds: float = 0.0
    inference_device: str = "cpu/int8"
    can_retry_transcription: bool = False
    last_transcription_result: Optional[TranscriptionResult] = None
    target_window_label: str = "No external target window detected"
    last_insertion_summary: str = "No text inserted yet"


class ApplicationStateManager(QObject):
    """Coordinates VoxType state, audio, speech recognition, and Windows text automation."""

    state_changed = Signal(object, str)
    snapshot_updated = Signal(object)
    config_changed = Signal(object)
    session_tick = Signal(int)
    audio_level_changed = Signal(float)
    audio_metrics_changed = Signal(object)
    recording_ready = Signal(object)
    transcription_ready = Signal(object)
    insertion_ready = Signal(object)
    error_occurred = Signal(str)
    notification_requested = Signal(str, str)

    def __init__(
        self,
        settings_manager: Optional[SettingsManager] = None,
        audio_manager: Optional["AudioManager"] = None,
        speech_service: Optional["SpeechService"] = None,
        text_automation_manager: Optional["TextAutomationManager"] = None,
        ollama_service: Optional["OllamaService"] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._settings_manager = settings_manager or SettingsManager()
        self._audio_manager = audio_manager
        self._speech_service = speech_service
        self._automation_manager = text_automation_manager
        self._ollama_service = ollama_service
        self._config: AppConfig = self._settings_manager.load()
        self._snapshot = AppSnapshot()
        self._wave_phase: float = 0.0
        self._language_override: Optional[str] = None
        self._pending_ai_result: Optional[TranscriptionResult] = None
        self._pending_ai_original = ""

        self._session_timer = QTimer(self)
        self._session_timer.setInterval(1000)
        self._session_timer.timeout.connect(self._on_session_timer)

        # Fallback visual wave timer only used when running without an attached AudioManager
        self._visual_wave_timer = QTimer(self)
        self._visual_wave_timer.setInterval(75)
        self._visual_wave_timer.timeout.connect(self._on_visual_wave_tick)

        if self._audio_manager is not None:
            self._wire_audio_manager(self._audio_manager)
        if self._speech_service is not None:
            self._wire_speech_service(self._speech_service)
        if self._automation_manager is not None:
            self._wire_automation_manager(self._automation_manager)
        if self._ollama_service is not None:
            self._wire_ollama_service(self._ollama_service)

    @property
    def audio_manager(self) -> Optional["AudioManager"]:
        return self._audio_manager

    @property
    def speech_service(self) -> Optional["SpeechService"]:
        return self._speech_service

    @property
    def automation_manager(self) -> Optional["TextAutomationManager"]:
        return self._automation_manager

    @property
    def ollama_service(self) -> Optional["OllamaService"]:
        return self._ollama_service

    @property
    def language_override(self) -> Optional[str]:
        return self._language_override

    @property
    def state(self) -> AppState:
        return self._snapshot.state

    @property
    def snapshot(self) -> AppSnapshot:
        return self._snapshot

    @property
    def config(self) -> AppConfig:
        return self._config

    def _wire_audio_manager(self, audio_mgr: "AudioManager") -> None:
        audio_mgr.set_silence_threshold(self._config.silence_threshold)
        audio_mgr.level_updated.connect(self._on_audio_level)
        audio_mgr.metrics_updated.connect(self._on_audio_metrics)
        audio_mgr.silence_state_changed.connect(self._on_silence_state_changed)
        audio_mgr.recording_completed.connect(self._on_recording_completed)
        audio_mgr.recording_error.connect(self._on_audio_error)

    def _wire_speech_service(self, speech_svc: "SpeechService") -> None:
        speech_svc.transcription_started.connect(self._on_transcription_started)
        speech_svc.transcription_completed.connect(self._on_transcription_completed)
        speech_svc.transcription_cancelled.connect(self._on_transcription_cancelled)
        speech_svc.transcription_failed.connect(self._on_transcription_failed)

    def _wire_automation_manager(self, auto_mgr: "TextAutomationManager") -> None:
        auto_mgr.target_changed.connect(self._on_target_changed)
        auto_mgr.insertion_started.connect(self._on_insertion_started)
        auto_mgr.insertion_completed.connect(self._on_insertion_completed)
        auto_mgr.insertion_cancelled.connect(self._on_insertion_cancelled)
        auto_mgr.insertion_failed.connect(self._on_insertion_failed)
        if auto_mgr.current_target is not None:
            self._on_target_changed(auto_mgr.current_target)

    def _wire_ollama_service(self, ollama_svc: "OllamaService") -> None:
        ollama_svc.connection_checked.connect(self._on_ollama_connection_checked)
        ollama_svc.correction_completed.connect(self._on_ollama_correction_completed)
        ollama_svc.operation_failed.connect(self._on_ollama_operation_failed)

    def set_language_override(self, language_code: Optional[str]) -> None:
        """Set a session-level language override (None uses configured language)."""
        cleaned = language_code.strip() if language_code else None
        self._language_override = cleaned or None

    def can_transition(self, target: AppState) -> bool:
        """Return True if transitioning from current state to `target` is valid."""
        if target == self._snapshot.state:
            return True
        return target in VALID_TRANSITIONS.get(self._snapshot.state, set())

    def transition_to(
        self,
        target: AppState,
        message: Optional[str] = None,
        *,
        error_message: str = "",
    ) -> bool:
        """Attempt a state transition, updating timers and notifying listeners."""
        current = self._snapshot.state
        if not self.can_transition(target):
            logger.warning("Blocked invalid state transition: %s -> %s", current.value, target.value)
            return False

        default_messages = {
            AppState.IDLE: "Ready",
            AppState.LISTENING: "Listening",
            AppState.PROCESSING: "Transcribing speech...",
            AppState.INSERTING: "Inserting Unicode text...",
            AppState.PAUSED: "Listening paused",
            AppState.ERROR: error_message or "An unexpected error occurred",
        }
        resolved_message = message if message is not None else default_messages[target]

        next_session_seconds = self._snapshot.session_seconds
        if current in (AppState.IDLE, AppState.ERROR) and target == AppState.LISTENING:
            next_session_seconds = 0

        self._snapshot = replace(
            self._snapshot,
            state=target,
            status_message=resolved_message,
            error_message=error_message if target == AppState.ERROR else "",
            session_seconds=next_session_seconds,
            speech_detected=False if target != AppState.LISTENING else self._snapshot.speech_detected,
        )

        self._sync_timers_for_state(target)
        logger.info("State changed: %s -> %s (%s)", current.value, target.value, resolved_message)
        self.state_changed.emit(target, resolved_message)
        self.snapshot_updated.emit(self._snapshot)

        if target == AppState.ERROR and error_message:
            self.error_occurred.emit(error_message)
        return True

    def start_listening(self) -> bool:
        """Capture external target window, verify mic, and enter LISTENING."""
        if self._snapshot.state == AppState.PAUSED:
            return self.resume_listening()
        if self._snapshot.state == AppState.LISTENING:
            return True
        if self._snapshot.state in (AppState.PROCESSING, AppState.INSERTING):
            logger.warning("Cannot start listening while %s is active.", self._snapshot.state.value)
            return False

        if self._automation_manager is not None:
            self._automation_manager.capture_target()

        status_msg = "Listening (UI preview)"
        if self._audio_manager is not None:
            try:
                device = self._audio_manager.start_recording(
                    device_selection=self._config.selected_microphone,
                    silence_threshold=self._config.silence_threshold,
                )
                self._snapshot = replace(
                    self._snapshot,
                    active_microphone=device.display_name,
                    audio_clipped=False,
                    speech_detected=False,
                )
                status_msg = f"Listening on {device.name}"
            except MicrophoneError as exc:
                self.set_error(str(exc))
                return False
            except Exception as exc:
                self.set_error(f"Unexpected microphone error: {exc}")
                return False

        return self.transition_to(AppState.LISTENING, status_msg)

    def stop_listening(self) -> bool:
        """Stop microphone recording and trigger speech recognition if SpeechService is wired."""
        if self._snapshot.state == AppState.IDLE:
            return True

        clip: Optional[RecordedAudioClip] = None
        if self._audio_manager is not None and (
            self._audio_manager.is_recording or self._audio_manager.is_paused
        ):
            clip = self._audio_manager.stop_recording()

        self._snapshot = replace(
            self._snapshot,
            speech_detected=False,
            audio_clipped=False,
        )

        if clip is not None and clip.samples.size > 0 and self._speech_service is not None:
            self._snapshot = replace(self._snapshot, can_retry_transcription=True)
            self.transition_to(
                AppState.PROCESSING,
                f"Transcribing {clip.duration_seconds:.1f}s with '{self._config.selected_model}'...",
            )
            started = self._speech_service.transcribe_clip(
                clip,
                model_name=self._config.selected_model,
                configured_language=self._config.selected_language,
                override_language=self._language_override,
                low_resource_mode=self._config.low_resource_mode,
                device=self._config.speech_device,
            )
            if not started:
                return self.transition_to(AppState.IDLE, "Transcription busy — Ready")
            return True

        if clip is not None and clip.samples.size > 0:
            msg = (
                f"Captured {clip.duration_seconds:.1f}s @ {clip.sample_rate // 1000} kHz mono "
                f"(speech {clip.speech_ratio * 100:.0f}%)"
            )
        elif clip is not None:
            msg = "Stopped — No audio samples captured"
        else:
            msg = "Stopped — Ready"

        return self.transition_to(AppState.IDLE, msg)

    def retry_transcription(self, override_language: Optional[str] = None) -> bool:
        """Re-run transcription on the most recent audio clip."""
        if self._speech_service is None:
            return False
        if override_language is not None:
            self.set_language_override(override_language)
        if not self.transition_to(
            AppState.PROCESSING,
            f"Retrying transcription with '{self._config.selected_model}'...",
        ):
            return False
        return self._speech_service.retry_last_clip(
            model_name=self._config.selected_model,
            configured_language=self._config.selected_language,
            override_language=self._language_override,
            low_resource_mode=self._config.low_resource_mode,
            device=self._config.speech_device,
        )

    def insert_text_manually(self, text: Optional[str] = None) -> bool:
        """Manually insert provided or recent transcription text into the target window."""
        if self._automation_manager is None:
            self.set_error("Windows text automation service is not enabled.")
            return False
        payload = (text if text is not None else self._snapshot.recent_transcription).strip()
        if not payload:
            self.set_error("No recognized text is available to insert.")
            return False
        if self._snapshot.state in (AppState.LISTENING, AppState.PAUSED, AppState.PROCESSING, AppState.INSERTING):
            logger.warning("Cannot manually insert text while %s is active.", self._snapshot.state.value)
            return False
        if payload != self._snapshot.recent_transcription:
            self._snapshot = replace(
                self._snapshot,
                recent_transcription=payload,
                word_count=len(payload.split()),
            )
            self.snapshot_updated.emit(self._snapshot)
        if not self.transition_to(AppState.PROCESSING, "Preparing text for insertion..."):
            return False
        if not self.transition_to(AppState.INSERTING, "Inserting text into target window..."):
            return False
        return self._automation_manager.insert_text(
            payload,
            strategy=self._config.insertion_method,
            preserve_clipboard=self._config.preserve_clipboard,
            block_password_fields=self._config.block_password_fields,
        )

    def cancel_transcription(self) -> None:
        """Cancel active transcription or active text insertion."""
        if self._snapshot.state == AppState.INSERTING:
            self.cancel_insertion()
            return
        if self._pending_ai_result is not None:
            original = self._pending_ai_original
            self._pending_ai_result = None
            self._pending_ai_original = ""
            if self._ollama_service is not None:
                self._ollama_service.cancel_correction()
            self._snapshot = replace(
                self._snapshot,
                recent_transcription=original,
                corrected_transcription="",
                word_count=len(original.split()),
                ai_correction_status="AI correction cancelled; original retained",
            )
            self.snapshot_updated.emit(self._snapshot)
            self.transition_to(AppState.IDLE, "AI correction cancelled — original transcription retained")
            return
        if self._speech_service is not None:
            self._speech_service.cancel_transcription()

    def cancel_insertion(self) -> None:
        """Cancel an active Windows text insertion operation."""
        if self._automation_manager is not None:
            self._automation_manager.cancel_insertion()

    def pause_listening(self) -> bool:
        """Pause an active listening session."""
        if self._snapshot.state != AppState.LISTENING:
            return False
        if self._audio_manager is not None:
            self._audio_manager.pause_recording()
        return self.transition_to(AppState.PAUSED)

    def resume_listening(self) -> bool:
        """Resume from PAUSED back to LISTENING."""
        if self._snapshot.state != AppState.PAUSED:
            return False
        if self._audio_manager is not None:
            self._audio_manager.resume_recording()
            msg = (
                f"Listening on {self._audio_manager.active_device.name}"
                if self._audio_manager.active_device
                else "Listening resumed"
            )
        else:
            msg = "Listening resumed"
        return self.transition_to(AppState.LISTENING, msg)

    def toggle_listening(self) -> bool:
        """Toggle between active/paused listening, cancellation, and IDLE."""
        if self._snapshot.state in (AppState.IDLE, AppState.ERROR):
            return self.start_listening()
        if self._snapshot.state == AppState.PROCESSING:
            self.cancel_transcription()
            return True
        if self._snapshot.state == AppState.INSERTING:
            self.cancel_insertion()
            return True
        return self.stop_listening()

    def toggle_pause(self) -> bool:
        """Toggle between LISTENING and PAUSED."""
        if self._snapshot.state == AppState.LISTENING:
            return self.pause_listening()
        if self._snapshot.state == AppState.PAUSED:
            return self.resume_listening()
        return False

    def set_processing(self, message: str = "Processing transcription...") -> bool:
        """Transition to PROCESSING state."""
        return self.transition_to(AppState.PROCESSING, message)

    def set_inserting(self, message: str = "Inserting Unicode text...") -> bool:
        """Transition to INSERTING state."""
        return self.transition_to(AppState.INSERTING, message)

    def set_error(self, error_message: str) -> bool:
        """Transition to ERROR state and notify listeners."""
        if self._audio_manager is not None and self._audio_manager.is_recording:
            self._audio_manager.cleanup()
        clean_msg = error_message.strip() or "Unknown application error"
        ok = self.transition_to(AppState.ERROR, clean_msg, error_message=clean_msg)
        if ok:
            self.notification_requested.emit("VoxType Error", clean_msg)
        return ok

    def clear_error(self) -> bool:
        """Recover from ERROR state back to IDLE."""
        if self._snapshot.state != AppState.ERROR:
            return True
        return self.transition_to(AppState.IDLE, "Recovered — Ready")

    def set_recent_transcription(self, text: str, detected_language: Optional[str] = None) -> None:
        """Update the recent transcription preview and word count."""
        cleaned = text.strip()
        words = len(cleaned.split()) if cleaned else 0
        self._snapshot = replace(
            self._snapshot,
            recent_transcription=cleaned,
            raw_transcription=cleaned,
            corrected_transcription="",
            ai_correction_status="Not run",
            word_count=words,
            detected_language=detected_language or self._snapshot.detected_language,
        )
        self.snapshot_updated.emit(self._snapshot)

    def accept_transcription_text(self, text: str) -> bool:
        """Store the edited or accepted text while preserving the original transcript."""
        cleaned = text.strip()
        if not cleaned:
            return False
        self._snapshot = replace(
            self._snapshot,
            recent_transcription=cleaned,
            word_count=len(cleaned.split()),
            ai_correction_status=(
                "Corrected text accepted for insertion"
                if self._snapshot.corrected_transcription
                else self._snapshot.ai_correction_status
            ),
        )
        self.snapshot_updated.emit(self._snapshot)
        return True

    def restore_original_transcription(self) -> bool:
        """Restore the unmodified Whisper transcript in the editable preview."""
        original = self._snapshot.raw_transcription.strip()
        if not original:
            return False
        self._snapshot = replace(
            self._snapshot,
            recent_transcription=original,
            word_count=len(original.split()),
            ai_correction_status="Original transcription restored",
        )
        self.snapshot_updated.emit(self._snapshot)
        return True

    def clear_transcription(self) -> None:
        """Clear the recent and raw transcription previews."""
        self._snapshot = replace(
            self._snapshot,
            recent_transcription="",
            raw_transcription="",
            corrected_transcription="",
            ai_correction_status="Not run",
            word_count=0,
            transcription_duration_seconds=0.0,
        )
        self.snapshot_updated.emit(self._snapshot)

    def check_ollama_connection(self) -> bool:
        """Check Ollama asynchronously and update the status visible in the UI."""
        if self._ollama_service is None:
            self._snapshot = replace(self._snapshot, ollama_status="Ollama service is unavailable.")
            self.snapshot_updated.emit(self._snapshot)
            return False
        self._snapshot = replace(self._snapshot, ollama_status="Checking local Ollama API...")
        self.snapshot_updated.emit(self._snapshot)
        started = self._ollama_service.check_connection(
            self._config.ollama_endpoint,
            self._config.ollama_timeout_seconds,
        )
        if not started:
            self._snapshot = replace(self._snapshot, ollama_status="Another Ollama request is in progress.")
            self.snapshot_updated.emit(self._snapshot)
        return started

    def update_config(self, **changes: object) -> AppConfig:
        """Validate, persist, and broadcast configuration updates."""
        updated = self._config.model_copy(update=changes)
        validated = AppConfig.model_validate(updated.model_dump())
        self._settings_manager.save(validated)
        self._config = validated
        if self._audio_manager is not None and "silence_threshold" in changes:
            self._audio_manager.set_silence_threshold(validated.silence_threshold)
        logger.info("Configuration updated: %s", ", ".join(changes.keys()))
        self.config_changed.emit(validated)
        return validated

    def shutdown(self) -> None:
        """Stop timers, audio streams, speech workers, and automation workers cleanly."""
        self._session_timer.stop()
        self._visual_wave_timer.stop()
        if self._audio_manager is not None:
            self._audio_manager.cleanup()
        if self._speech_service is not None:
            self._speech_service.cleanup()
        if self._automation_manager is not None:
            self._automation_manager.cleanup()
        if self._ollama_service is not None:
            self._ollama_service.cleanup()
        logger.info("ApplicationStateManager shut down cleanly.")

    def _sync_timers_for_state(self, state: AppState) -> None:
        if state == AppState.LISTENING:
            if not self._session_timer.isActive():
                self._session_timer.start()
            if self._audio_manager is None and not self._visual_wave_timer.isActive():
                self._visual_wave_timer.start()
        else:
            self._session_timer.stop()
            self._visual_wave_timer.stop()
            self.audio_level_changed.emit(0.0)

    def _on_session_timer(self) -> None:
        next_seconds = self._snapshot.session_seconds + 1
        self._snapshot = replace(self._snapshot, session_seconds=next_seconds)
        self.session_tick.emit(next_seconds)
        self.snapshot_updated.emit(self._snapshot)

    def _on_visual_wave_tick(self) -> None:
        self._wave_phase += 0.35
        level = 0.45 + 0.35 * math.sin(self._wave_phase) + 0.15 * math.sin(self._wave_phase * 2.3)
        level = max(0.08, min(1.0, level))
        self.audio_level_changed.emit(level)

    def _on_audio_level(self, level: float) -> None:
        if self._snapshot.state == AppState.LISTENING:
            self.audio_level_changed.emit(level)
        else:
            self.audio_level_changed.emit(0.0)

    def _on_audio_metrics(self, metrics: AudioMetrics) -> None:
        self.audio_metrics_changed.emit(metrics)
        if metrics.is_clipped != self._snapshot.audio_clipped:
            self._snapshot = replace(self._snapshot, audio_clipped=metrics.is_clipped)
            self.snapshot_updated.emit(self._snapshot)

    def _on_silence_state_changed(self, is_speech: bool) -> None:
        if self._snapshot.state == AppState.LISTENING and is_speech != self._snapshot.speech_detected:
            self._snapshot = replace(self._snapshot, speech_detected=is_speech)
            self.snapshot_updated.emit(self._snapshot)

    def _on_recording_completed(self, clip: RecordedAudioClip) -> None:
        summary = (
            f"{clip.duration_seconds:.2f}s | {clip.sample_rate} Hz mono | "
            f"{clip.samples.size} samples | RMS {clip.rms_level:.3f} | "
            f"Peak {clip.peak_level:.2f} | Speech {clip.speech_ratio * 100:.0f}%"
            + (" | CLIPPED" if clip.clipped else "")
        )
        self._snapshot = replace(self._snapshot, last_recording_summary=summary)
        self.snapshot_updated.emit(self._snapshot)
        self.recording_ready.emit(clip)

    def _on_audio_error(self, message: str) -> None:
        if self._snapshot.state != AppState.ERROR:
            self.set_error(message)

    def _on_transcription_started(self, status_msg: str) -> None:
        if self._snapshot.state == AppState.PROCESSING:
            self._snapshot = replace(self._snapshot, status_message=status_msg)
            self.snapshot_updated.emit(self._snapshot)

    def _on_transcription_completed(self, result: TranscriptionResult) -> None:
        lang_label = LanguageDetector.format_detected_language(
            result.detected_language,
            probability=result.language_probability,
            mode=result.language_mode,
        )
        self._snapshot = replace(
            self._snapshot,
            recent_transcription=result.text,
            raw_transcription=result.raw_text,
            detected_language=lang_label,
            word_count=result.word_count,
            transcription_duration_seconds=result.processing_time_seconds,
            inference_device=f"{result.device_used}/{result.compute_type}",
            last_transcription_result=result,
            can_retry_transcription=True,
        )
        self.transcription_ready.emit(result)

        if self._config.ollama_enabled and not result.is_empty:
            self._pending_ai_result = result
            self._pending_ai_original = result.text
            if self._ollama_service is None:
                self._on_ollama_correction_failed("Ollama service is unavailable.")
                return
            self._snapshot = replace(
                self._snapshot,
                ai_correction_status=f"Correcting with {self._config.ollama_model}...",
                corrected_transcription="",
            )
            self.snapshot_updated.emit(self._snapshot)
            self.transition_to(
                AppState.PROCESSING,
                f"Correcting transcription with local model '{self._config.ollama_model}'...",
            )
            started = self._ollama_service.correct_text(
                result.text,
                endpoint=self._config.ollama_endpoint,
                timeout_seconds=self._config.ollama_timeout_seconds,
                model=self._config.ollama_model,
                options=CorrectionOptions(
                    correct_grammar=self._config.ollama_correct_grammar,
                    correct_punctuation=self._config.ollama_correct_punctuation,
                    format_sentences=self._config.ollama_format_sentences,
                    remove_filler_words=self._config.ollama_remove_filler_words,
                ),
            )
            if started:
                return
            self._on_ollama_correction_failed("Another Ollama request is in progress.")
            return

        self._finish_transcription(result, result.text, lang_label)

    def _finish_transcription(
        self,
        result: TranscriptionResult,
        text_to_use: str,
        lang_label: str,
    ) -> None:
        if (
            self._automation_manager is not None
            and self._config.auto_insert_text
            and text_to_use.strip()
        ):
            target = self._automation_manager.current_target
            target_label = target.label if target else "target window"
            self.transition_to(AppState.INSERTING, f"Inserting into {target_label}...")
            self._automation_manager.insert_text(
                text_to_use,
                strategy=self._config.insertion_method,
                preserve_clipboard=self._config.preserve_clipboard,
                block_password_fields=self._config.block_password_fields,
            )
            return

        if result.is_empty:
            idle_msg = f"No speech detected ({result.processing_time_seconds:.2f}s)"
        else:
            idle_msg = (
                f"Transcribed {result.word_count} word(s) in {result.processing_time_seconds:.2f}s "
                f"({lang_label})"
            )
            if self._snapshot.ai_correction_status.startswith("Correction ready"):
                idle_msg = f"AI correction ready — {idle_msg}"
        self.transition_to(AppState.IDLE, idle_msg)

    def _on_ollama_connection_checked(self, status: OllamaConnectionStatus) -> None:
        self._snapshot = replace(
            self._snapshot,
            ollama_status=status.message,
            ollama_models=status.models,
        )
        self.snapshot_updated.emit(self._snapshot)

    def _on_ollama_correction_completed(self, result: OllamaCorrectionResult) -> None:
        transcription = self._pending_ai_result
        if transcription is None:
            logger.warning("Ignoring Ollama correction without a pending transcription.")
            return
        if result.original_text.strip() != self._pending_ai_original.strip():
            self._on_ollama_correction_failed("Ollama response did not match the pending transcription.")
            return

        lang_label = LanguageDetector.format_detected_language(
            transcription.detected_language,
            probability=transcription.language_probability,
            mode=transcription.language_mode,
        )
        self._snapshot = replace(
            self._snapshot,
            recent_transcription=result.corrected_text,
            corrected_transcription=result.corrected_text,
            word_count=len(result.corrected_text.split()),
            ai_correction_status=(
                f"Correction ready ({result.processing_time_seconds:.1f}s, {result.model})"
            ),
        )
        self.snapshot_updated.emit(self._snapshot)
        self._pending_ai_result = None
        self._pending_ai_original = ""
        self._finish_transcription(transcription, result.corrected_text, lang_label)

    def _on_ollama_operation_failed(self, operation: str, message: str) -> None:
        if operation == "cancel":
            return
        if operation == "check":
            self._snapshot = replace(
                self._snapshot,
                ollama_status=message,
                ollama_models=(),
            )
            self.snapshot_updated.emit(self._snapshot)
            return
        if self._pending_ai_result is None:
            return
        self._on_ollama_correction_failed(message)

    def _on_ollama_correction_failed(self, message: str) -> None:
        transcription = self._pending_ai_result
        original = self._pending_ai_original
        self._pending_ai_result = None
        self._pending_ai_original = ""
        self._snapshot = replace(
            self._snapshot,
            recent_transcription=original or self._snapshot.recent_transcription,
            corrected_transcription="",
            word_count=len((original or self._snapshot.recent_transcription).split()),
            ai_correction_status=f"Correction unavailable; original retained: {message}",
        )
        self.snapshot_updated.emit(self._snapshot)
        if transcription is not None:
            lang_label = LanguageDetector.format_detected_language(
                transcription.detected_language,
                probability=transcription.language_probability,
                mode=transcription.language_mode,
            )
            self._finish_transcription(
                transcription,
                original or transcription.text,
                lang_label,
            )

    def _on_transcription_cancelled(self) -> None:
        self.transition_to(AppState.IDLE, "Transcription cancelled")

    def _on_transcription_failed(self, message: str, is_missing_model: bool) -> None:
        del is_missing_model
        self.set_error(message)

    def _on_target_changed(self, target: Optional[TargetWindowInfo]) -> None:
        label = target.label if target is not None else "No external target window detected"
        if label != self._snapshot.target_window_label:
            self._snapshot = replace(self._snapshot, target_window_label=label)
            self.snapshot_updated.emit(self._snapshot)

    def _on_insertion_started(self, status_msg: str) -> None:
        if self._snapshot.state == AppState.INSERTING:
            self._snapshot = replace(self._snapshot, status_message=status_msg)
            self.snapshot_updated.emit(self._snapshot)

    def _on_insertion_completed(self, result: InsertionResult) -> None:
        target_name = result.target_title or result.target_process or "target window"
        summary = f"Inserted {result.characters_inserted} chars into '{target_name}' ({result.method_used})"
        self._snapshot = replace(self._snapshot, last_insertion_summary=summary)
        self.insertion_ready.emit(result)
        self.transition_to(AppState.IDLE, summary)

    def _on_insertion_cancelled(self) -> None:
        self.transition_to(AppState.IDLE, "Text insertion cancelled")

    def _on_insertion_failed(self, message: str) -> None:
        self._snapshot = replace(self._snapshot, last_insertion_summary=f"Failed: {message}")
        self.set_error(message)
