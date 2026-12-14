"""Whisper model availability checking, explicit download, and hardware detection."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
import sys
import threading
from typing import Any, Callable, Dict, List, Optional

import ctranslate2
from huggingface_hub import snapshot_download
from tqdm.auto import tqdm

from speech.speech_engine import ModelNotFoundError, SpeechEngineError, TranscriptionCancelledError
from utils.logging_manager import get_logger

logger = get_logger("speech.model_manager")

SUPPORTED_MODELS: tuple[str, ...] = ("tiny", "base", "small", "medium", "large-v3")

MODEL_REPOS: Dict[str, str] = {
    "tiny": "Systran/faster-whisper-tiny",
    "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
    "large-v3": "Systran/faster-whisper-large-v3",
}

MODEL_APPROX_SIZE_MB: Dict[str, int] = {
    "tiny": 75,
    "base": 145,
    "small": 466,
    "medium": 1500,
    "large-v3": 3000,
}

ProgressCallback = Callable[[int, str], None]


@dataclass(frozen=True)
class DeviceCapability:
    """Detected compute backend capability for CTranslate2 / faster-whisper."""

    cuda_available: bool
    cuda_device_count: int
    recommended_device: str
    recommended_compute_type: str
    reason: str


@dataclass(frozen=True)
class ModelStatus:
    """Local cache and runtime loading status for a Whisper model."""

    model_name: str
    repo_id: str
    approx_size_mb: int
    is_downloaded: bool
    local_path: Optional[Path]
    is_loaded: bool = False
    device: str = "cpu"
    compute_type: str = "int8"


def _can_load_windows_dll(dll_name: str) -> bool:
    if sys.platform != "win32":
        return True
    try:
        ctypes.WinDLL(dll_name)
        return True
    except OSError:
        return False


class WhisperModelManager:
    """Inspects hardware capabilities, local model cache, and manages explicit downloads."""

    def __init__(
        self,
        *,
        ct2_backend: Any = None,
        snapshot_fn: Any = None,
    ) -> None:
        self._ct2 = ct2_backend if ct2_backend is not None else ctranslate2
        self._snapshot_download = snapshot_fn if snapshot_fn is not None else snapshot_download

    @staticmethod
    def list_models() -> List[str]:
        return list(SUPPORTED_MODELS)

    @staticmethod
    def get_repo_id(model_name: str) -> str:
        if model_name not in MODEL_REPOS:
            raise SpeechEngineError(f"Unsupported Whisper model: '{model_name}'")
        return MODEL_REPOS[model_name]

    def detect_best_device(self) -> DeviceCapability:
        """Check CUDA + cuBLAS/cuDNN compatibility, defaulting safely to CPU INT8."""
        try:
            cuda_count = int(self._ct2.get_cuda_device_count())
        except Exception:
            cuda_count = 0

        if cuda_count > 0:
            has_cublas = _can_load_windows_dll("cublas64_12.dll")
            has_cudnn = _can_load_windows_dll("cudnn_ops64_9.dll") or _can_load_windows_dll(
                "cudnn_ops_infer64_8.dll"
            )
            if has_cublas and has_cudnn:
                return DeviceCapability(
                    cuda_available=True,
                    cuda_device_count=cuda_count,
                    recommended_device="cuda",
                    recommended_compute_type="float16",
                    reason="CUDA GPU with compatible cuBLAS 12 and cuDNN runtime detected.",
                )
            missing = []
            if not has_cublas:
                missing.append("cublas64_12.dll")
            if not has_cudnn:
                missing.append("cudnn_ops64_9.dll")
            return DeviceCapability(
                cuda_available=False,
                cuda_device_count=cuda_count,
                recommended_device="cpu",
                recommended_compute_type="int8",
                reason=(
                    f"NVIDIA GPU detected, but required CUDA/cuDNN libraries ({', '.join(missing)}) "
                    "are unavailable on PATH; using CPU INT8."
                ),
            )

        return DeviceCapability(
            cuda_available=False,
            cuda_device_count=0,
            recommended_device="cpu",
            recommended_compute_type="int8",
            reason="Using CPU INT8 inference.",
        )

    def get_local_model_path(self, model_name: str) -> Optional[Path]:
        """Return local HuggingFace cache directory for `model_name`, or None if not cached."""
        repo_id = self.get_repo_id(model_name)
        try:
            cached_dir = self._snapshot_download(repo_id=repo_id, local_files_only=True)
            path = Path(cached_dir)
            if path.exists() and (path / "model.bin").exists():
                return path
        except Exception:
            return None
        return None

    def is_model_downloaded(self, model_name: str) -> bool:
        """Return True if the requested Whisper model is already cached locally."""
        return self.get_local_model_path(model_name) is not None

    def get_model_status(
        self,
        model_name: str,
        *,
        loaded_model_name: Optional[str] = None,
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> ModelStatus:
        """Build a `ModelStatus` summary without triggering any network downloads."""
        repo_id = self.get_repo_id(model_name)
        local_path = self.get_local_model_path(model_name)
        return ModelStatus(
            model_name=model_name,
            repo_id=repo_id,
            approx_size_mb=MODEL_APPROX_SIZE_MB.get(model_name, 0),
            is_downloaded=local_path is not None,
            local_path=local_path,
            is_loaded=(loaded_model_name == model_name),
            device=device,
            compute_type=compute_type,
        )

    def download_model(
        self,
        model_name: str,
        *,
        progress_callback: Optional[ProgressCallback] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Path:
        """Explicitly download a single Whisper model from HuggingFace with progress updates."""
        repo_id = self.get_repo_id(model_name)
        existing = self.get_local_model_path(model_name)
        if existing is not None:
            if progress_callback:
                progress_callback(100, f"Model '{model_name}' already available locally.")
            return existing

        logger.info("Starting explicit download for Whisper model '%s' (%s)...", model_name, repo_id)
        if progress_callback:
            progress_callback(0, f"Preparing download for '{model_name}' (~{MODEL_APPROX_SIZE_MB.get(model_name, 0)} MB)...")

        class _ProgressTqdm(tqdm):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                self._last_pct = -1

            def update(self, n: float = 1) -> Optional[bool]:
                if cancel_event is not None and cancel_event.is_set():
                    raise TranscriptionCancelledError("Model download cancelled by user.")
                res = super().update(n)
                if progress_callback and self.total and self.total > 0:
                    pct = max(0, min(99, int((self.n / self.total) * 100)))
                    if pct != self._last_pct:
                        self._last_pct = pct
                        progress_callback(pct, f"Downloading '{model_name}'... {pct}%")
                return res

        try:
            local_dir = self._snapshot_download(
                repo_id=repo_id,
                local_files_only=False,
                tqdm_class=_ProgressTqdm,
            )
            path = Path(local_dir)
            if not path.exists():
                raise ModelNotFoundError(f"Download finished but directory is missing: {path}")
            if progress_callback:
                progress_callback(100, f"Model '{model_name}' downloaded successfully.")
            logger.info("Whisper model '%s' cached at %s", model_name, path)
            return path
        except TranscriptionCancelledError:
            raise
        except Exception as exc:
            logger.error("Failed to download model '%s': %s", model_name, exc)
            raise SpeechEngineError(
                f"Failed to download Whisper model '{model_name}': {exc}"
            ) from exc
