"""VoxType audio capture, device management, buffering, and preprocessing package."""

from audio.audio_buffer import AudioBuffer, RecordedAudioClip
from audio.audio_manager import AudioManager
from audio.audio_preprocessor import AudioMetrics, AudioPreprocessor, EnergyVAD, VoiceActivityDetector
from audio.device_manager import (
    AudioDeviceManager,
    DeviceUnavailableError,
    MicrophoneDevice,
    MicrophoneError,
    NoMicrophoneError,
)
from audio.recorder import MicrophoneRecorder

__all__ = [
    "AudioBuffer",
    "AudioDeviceManager",
    "AudioManager",
    "AudioMetrics",
    "AudioPreprocessor",
    "DeviceUnavailableError",
    "EnergyVAD",
    "MicrophoneDevice",
    "MicrophoneError",
    "MicrophoneRecorder",
    "NoMicrophoneError",
    "RecordedAudioClip",
    "VoiceActivityDetector",
]
