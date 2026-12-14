"""Lightweight system and runtime environment inspection helpers."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
import platform
import shutil
import sys
from typing import Optional


@dataclass(frozen=True)
class EnvironmentInfo:
    """Snapshot of the local Windows development and runtime environment."""

    os_name: str
    architecture: str
    python_version: str
    cpu_name: str
    cpu_cores: int
    total_ram_gb: float
    available_ram_gb: float
    gpu_name: str
    ollama_cli_found: bool
    pyside6_version: str


def _read_windows_cpu_name() -> str:
    """Read the Windows processor name from the registry when available."""
    if sys.platform != "win32":
        return platform.processor() or "Unknown CPU"
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as key:
            value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return str(value).strip()
    except OSError:
        return os.environ.get("PROCESSOR_IDENTIFIER", "Unknown CPU")


def _read_memory_gb() -> tuple[float, float]:
    """Return (total_ram_gb, available_ram_gb) via Win32 GlobalMemoryStatusEx."""
    if sys.platform != "win32":
        return (0.0, 0.0)

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return (0.0, 0.0)
    gib = 1024 ** 3
    return (round(status.ullTotalPhys / gib, 2), round(status.ullAvailPhys / gib, 2))


def _read_pyside6_version() -> str:
    """Return installed PySide6 version without importing GUI widgets."""
    try:
        import PySide6

        return str(getattr(PySide6, "__version__", "Installed"))
    except Exception:
        return "Not installed"


def _read_gpu_hint() -> str:
    """Read primary display adapter name from Windows registry without spawning processes."""
    if sys.platform != "win32":
        return "Unknown GPU"
    try:
        import winreg

        base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        names: list[str] = []
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as class_key:
            for idx in range(10):
                try:
                    sub_name = winreg.EnumKey(class_key, idx)
                except OSError:
                    break
                if not sub_name.isdigit():
                    continue
                try:
                    with winreg.OpenKey(class_key, sub_name) as adapter_key:
                        desc, _ = winreg.QueryValueEx(adapter_key, "DriverDesc")
                        if desc:
                            names.append(str(desc).strip())
                except OSError:
                    continue
        if names:
            # Prefer discrete NVIDIA/AMD GPU over integrated graphics if present
            for gpu in names:
                if "NVIDIA" in gpu.upper() or "AMD" in gpu.upper():
                    return gpu
            return names[0]
    except OSError:
        pass
    return "Unknown GPU"


def collect_environment_info(gpu_override: Optional[str] = None) -> EnvironmentInfo:
    """Collect a safe, fast snapshot of local hardware and software versions."""
    total_ram, avail_ram = _read_memory_gb()
    return EnvironmentInfo(
        os_name=platform.platform(),
        architecture=platform.machine(),
        python_version=platform.python_version(),
        cpu_name=_read_windows_cpu_name(),
        cpu_cores=os.cpu_count() or 0,
        total_ram_gb=total_ram,
        available_ram_gb=avail_ram,
        gpu_name=gpu_override or _read_gpu_hint(),
        ollama_cli_found=shutil.which("ollama") is not None,
        pyside6_version=_read_pyside6_version(),
    )
