"""Microphone device discovery, selection, and availability checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional

import sounddevice as sd

from utils.logging_manager import get_logger

logger = get_logger("audio.device_manager")

DEFAULT_DEVICE_SENTINEL = "System Default"


class MicrophoneError(RuntimeError):
    """Base error for microphone discovery or stream initialization failures."""


class NoMicrophoneError(MicrophoneError):
    """Raised when no usable microphone input device is available."""


class DeviceUnavailableError(MicrophoneError):
    """Raised when the selected microphone is missing or disconnected."""


@dataclass(frozen=True)
class MicrophoneDevice:
    """Metadata describing a Windows audio input device."""

    index: int
    name: str
    hostapi_name: str
    max_input_channels: int
    default_samplerate: float
    is_default: bool

    @property
    def display_name(self) -> str:
        """Human-friendly name disambiguated by host API."""
        suffix = f" ({self.hostapi_name})" if self.hostapi_name else ""
        default_tag = " [Default]" if self.is_default else ""
        return f"{self.name}{suffix}{default_tag}"


class AudioDeviceManager:
    """Enumerates and validates audio input devices via sounddevice."""

    def __init__(self, backend: Any = None) -> None:
        self._sd = backend if backend is not None else sd
        self._cached_devices: List[MicrophoneDevice] = []

    def list_input_devices(self, refresh: bool = True) -> List[MicrophoneDevice]:
        """Return all available input devices, marking the system default device."""
        if not refresh and self._cached_devices:
            return list(self._cached_devices)

        try:
            raw_devices = self._sd.query_devices()
            raw_hostapis = self._sd.query_hostapis()
            default_pair = getattr(self._sd.default, "device", (-1, -1))
            try:
                default_in_idx = int(default_pair[0])
            except (TypeError, IndexError, ValueError):
                default_in_idx = -1
        except Exception as exc:
            logger.error("Failed to query audio devices: %s", exc)
            self._cached_devices = []
            return []

        hostapi_names: dict[int, str] = {}
        for idx, api in enumerate(raw_hostapis):
            hostapi_names[idx] = str(api.get("name", "")).strip()

        devices: List[MicrophoneDevice] = []
        for idx, dev in enumerate(raw_devices):
            max_in = int(dev.get("max_input_channels", 0) or 0)
            if max_in <= 0:
                continue
            name = str(dev.get("name", f"Input Device {idx}")).strip()
            hostapi_idx = int(dev.get("hostapi", -1))
            hostapi_name = hostapi_names.get(hostapi_idx, "")
            default_sr = float(dev.get("default_samplerate", 16000.0) or 16000.0)
            devices.append(
                MicrophoneDevice(
                    index=idx,
                    name=name,
                    hostapi_name=hostapi_name,
                    max_input_channels=max_in,
                    default_samplerate=default_sr,
                    is_default=(idx == default_in_idx),
                )
            )

        self._cached_devices = devices
        logger.debug("Enumerated %d input device(s).", len(devices))
        return list(devices)

    def get_default_device(self, refresh: bool = True) -> Optional[MicrophoneDevice]:
        """Return the system default input device, or first available input device."""
        devices = self.list_input_devices(refresh=refresh)
        if not devices:
            return None
        for dev in devices:
            if dev.is_default:
                return dev
        return devices[0]

    def has_available_microphone(self, refresh: bool = True) -> bool:
        """Return True if at least one input device is present."""
        return len(self.list_input_devices(refresh=refresh)) > 0

    def resolve_device(
        self,
        selection: Optional[str | int] = None,
        *,
        refresh: bool = True,
    ) -> MicrophoneDevice:
        """Resolve a user selection (`System Default`, display name, name, or index) to a device."""
        devices = self.list_input_devices(refresh=refresh)
        if not devices:
            raise NoMicrophoneError("No microphone input devices were detected on this system.")

        if selection is None:
            default_dev = self.get_default_device(refresh=False)
            assert default_dev is not None
            return default_dev

        if isinstance(selection, int):
            for dev in devices:
                if dev.index == selection:
                    return dev
            raise DeviceUnavailableError(f"Microphone device index {selection} is not available.")

        sel_text = str(selection).strip()
        if not sel_text or sel_text.lower().startswith("system default"):
            default_dev = self.get_default_device(refresh=False)
            assert default_dev is not None
            return default_dev

        # Exact display_name or exact raw name match
        for dev in devices:
            if dev.display_name == sel_text or dev.name == sel_text:
                return dev

        # Match without [Default] tag in case default changed between runs
        stripped_sel = sel_text.replace(" [Default]", "").strip()
        for dev in devices:
            if dev.display_name.replace(" [Default]", "").strip() == stripped_sel:
                return dev

        # Numeric index passed as string
        if sel_text.isdigit():
            idx_val = int(sel_text)
            for dev in devices:
                if dev.index == idx_val:
                    return dev

        raise DeviceUnavailableError(
            f"Selected microphone '{sel_text}' is disconnected or unavailable."
        )

    def validate_device(
        self,
        device: MicrophoneDevice,
        samplerate: Optional[float] = None,
        channels: int = 1,
    ) -> bool:
        """Check whether the device supports input capture with the requested parameters."""
        target_sr = samplerate or device.default_samplerate or 16000.0
        target_ch = max(1, min(channels, device.max_input_channels))
        try:
            self._sd.check_input_settings(
                device=device.index,
                channels=target_ch,
                samplerate=target_sr,
                dtype="float32",
            )
            return True
        except Exception as exc:
            logger.debug(
                "Input settings check failed for device %s (%s Hz, %d ch): %s",
                device.display_name,
                target_sr,
                target_ch,
                exc,
            )
            return False
