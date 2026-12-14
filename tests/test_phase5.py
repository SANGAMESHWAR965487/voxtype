"""Automated tests for Phase 5 local Ollama text correction."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any
from urllib.error import URLError
from urllib.parse import urlsplit

from PySide6.QtWidgets import QApplication
import pytest

from ai.ollama_client import (
    CorrectionOptions,
    OllamaClient,
    OllamaModelUnavailableError,
    OllamaResponseError,
    OllamaTimeoutError,
    OllamaCorrectionResult,
)
from app.state import AppState, ApplicationStateManager
from config.settings import SettingsManager
from services.ollama_service import OllamaService
from speech.transcription_result import TranscriptionResult


MODEL_TAG = {"models": [{"name": "llama3.2:3b"}]}


class _FakeResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        return self._body if size < 0 else self._body[:size]


def _client(
    responses: dict[str, dict[str, object]],
    calls: list[tuple[str, dict[str, Any] | None]] | None = None,
) -> OllamaClient:
    request_log = calls if calls is not None else []

    def opener(request: Any, *, timeout: float) -> _FakeResponse:
        del timeout
        path = urlsplit(request.full_url).path
        body = json.loads(request.data.decode("utf-8")) if request.data else None
        request_log.append((path, body))
        return _FakeResponse(responses[path])

    return OllamaClient(opener=opener)


def _transcription(text: str) -> TranscriptionResult:
    return TranscriptionResult(
        text=text,
        raw_text=text,
        detected_language="en",
        language_probability=0.98,
        language_mode="manual",
        segments=(),
        audio_duration_seconds=1.0,
        processing_time_seconds=0.2,
        model_name="base",
        device_used="cpu",
        compute_type="int8",
    )


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_ollama_connection_status_and_local_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(OllamaClient, "is_installed", staticmethod(lambda: True))
    client = _client(
        {
            "/api/version": {"version": "0.5.0"},
            "/api/tags": MODEL_TAG,
        }
    )

    status = client.check_connection()

    assert status.connected is True
    assert status.installed is True
    assert status.version == "0.5.0"
    assert status.models == ("llama3.2:3b",)


def test_ollama_unavailable_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(OllamaClient, "is_installed", staticmethod(lambda: False))

    def opener(_request: Any, *, timeout: float) -> _FakeResponse:
        del timeout
        raise URLError(ConnectionRefusedError("connection refused"))

    status = OllamaClient(opener=opener).check_connection()

    assert status.connected is False
    assert status.installed is False
    assert "not running or is not installed" in status.message


def test_ollama_rejects_non_loopback_endpoint() -> None:
    with pytest.raises(ValueError, match="loopback"):
        OllamaClient(endpoint="http://example.com:11434")


def test_ollama_model_unavailable_is_explicit() -> None:
    client = _client(
        {
            "/api/tags": {"models": [{"name": "other-model:latest"}]},
        }
    )

    with pytest.raises(OllamaModelUnavailableError, match="not downloaded"):
        client.correct_text("Fix this sentence", model="llama3.2:3b")


def test_ollama_english_correction_is_text_only_and_memory_limited() -> None:
    calls: list[tuple[str, dict[str, Any] | None]] = []
    client = _client(
        {
            "/api/tags": MODEL_TAG,
            "/api/generate": {
                "response": json.dumps({"corrected_text": "I went to the store."})
            },
        },
        calls,
    )

    result = client.correct_text("i went to the store")

    assert result.original_text == "i went to the store"
    assert result.corrected_text == "I went to the store."
    assert calls[0][0] == "/api/tags"
    assert calls[1][0] == "/api/generate"
    generation = calls[1][1]
    assert generation is not None
    assert "audio" not in generation
    assert generation["stream"] is False
    assert generation["keep_alive"] == "1m"
    assert generation["options"] == {
        "temperature": 0.0,
        "num_ctx": 2048,
        "num_predict": 512,
    }


@pytest.mark.parametrize(
    ("original", "corrected"),
    [
        ("ఇది తెలుగు వాక్యం", "ఇది తెలుగు వాక్యం."),
        ("यह हिंदी वाक्य है", "यह हिंदी वाक्य है।"),
    ],
)
def test_ollama_preserves_telugu_and_hindi_scripts(original: str, corrected: str) -> None:
    client = _client(
        {
            "/api/tags": MODEL_TAG,
            "/api/generate": {
                "response": json.dumps({"corrected_text": corrected}, ensure_ascii=False)
            },
        }
    )

    assert client.correct_text(original).corrected_text == corrected


@pytest.mark.parametrize(
    "original",
    ["ఇది తెలుగు వాక్యం", "यह हिंदी वाक्य है"],
)
def test_ollama_rejects_translation_that_drops_the_original_script(original: str) -> None:
    client = _client(
        {
            "/api/tags": MODEL_TAG,
            "/api/generate": {
                "response": json.dumps({"corrected_text": "This is a sentence."})
            },
        }
    )

    with pytest.raises(OllamaResponseError, match="translated"):
        client.correct_text(original)


def test_ollama_timeout_is_reported() -> None:
    def opener(_request: Any, *, timeout: float) -> _FakeResponse:
        del timeout
        raise TimeoutError("timed out")

    with pytest.raises(OllamaTimeoutError, match="timeout"):
        OllamaClient(opener=opener).correct_text("Text")


@pytest.mark.parametrize(
    "model_response",
    [
        "not json",
        json.dumps({"wrong_field": "No correction"}),
        json.dumps({"corrected_text": ""}),
    ],
)
def test_ollama_invalid_response_is_rejected(model_response: str) -> None:
    client = _client(
        {
            "/api/tags": MODEL_TAG,
            "/api/generate": {"response": model_response},
        }
    )

    with pytest.raises(OllamaResponseError):
        client.correct_text("Original text")


def test_background_worker_returns_correction_without_blocking(qapp: QApplication) -> None:
    class SlowClient:
        def __init__(self, _endpoint: str, _timeout: float) -> None:
            pass

        def correct_text(
            self,
            text: str,
            *,
            model: str,
            options: CorrectionOptions,
        ) -> OllamaCorrectionResult:
            del options
            time.sleep(0.1)
            return OllamaCorrectionResult(text, f"{text}.", model, 0.1)

    service = OllamaService(client_factory=SlowClient)  # type: ignore[arg-type]
    completed: list[OllamaCorrectionResult] = []
    service.correction_completed.connect(completed.append)

    assert service.correct_text(
        "Hello",
        endpoint="http://localhost:11434",
        timeout_seconds=2,
        model="llama3.2:3b",
        options=CorrectionOptions(),
    )
    assert service.is_busy
    assert not service.check_connection("http://localhost:11434", 2)

    deadline = time.monotonic() + 2
    while not completed and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)

    assert len(completed) == 1
    assert completed[0].corrected_text == "Hello."
    service.cleanup()


def test_correction_failure_keeps_original_transcription(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = OllamaService()
    monkeypatch.setattr(service, "correct_text", lambda *_args, **_kwargs: True)
    settings = SettingsManager(config_dir=tmp_path / "config", data_dir=tmp_path / "data")
    manager = ApplicationStateManager(settings_manager=settings, ollama_service=service)
    manager.update_config(ollama_enabled=True)

    manager._on_transcription_completed(_transcription("Original words remain intact"))
    assert manager.state == AppState.PROCESSING
    service.operation_failed.emit("correct", "Ollama timed out")

    assert manager.state == AppState.IDLE
    assert manager.snapshot.recent_transcription == "Original words remain intact"
    assert manager.snapshot.raw_transcription == "Original words remain intact"
    assert manager.snapshot.corrected_transcription == ""
    assert "original retained" in manager.snapshot.ai_correction_status
    assert not service.is_busy
    manager.shutdown()
