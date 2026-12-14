"""Centralized logging and error tracking manager for VoxType."""

from __future__ import annotations

from collections import deque
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Deque, List, Optional

from platformdirs import user_log_dir

APP_NAME = "VoxType"
APP_AUTHOR = "VoxType"

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


class RecentLogBufferHandler(logging.Handler):
    """Keeps the most recent log records in memory for UI diagnostics."""

    def __init__(self, maxlen: int = 200) -> None:
        super().__init__()
        self._records: Deque[str] = deque(maxlen=maxlen)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._records.append(self.format(record))
        except Exception:
            self.handleError(record)

    def get_entries(self) -> List[str]:
        """Return a snapshot list of buffered formatted log lines."""
        return list(self._records)


class LoggingManager:
    """Configures rotating file, console, and in-memory logging for VoxType."""

    def __init__(self, log_dir: Optional[Path] = None, level: int = logging.INFO) -> None:
        self.log_dir = Path(log_dir) if log_dir else Path(user_log_dir(APP_NAME, APP_AUTHOR))
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.log_dir / "voxtype.log"
        self.level = level
        self.buffer_handler = RecentLogBufferHandler(maxlen=200)
        self._configured = False

    def configure(self) -> Path:
        """Initialize the root `voxtype` logger once and return the log file path."""
        logger = logging.getLogger("voxtype")
        if self._configured:
            return self.log_file

        logger.setLevel(self.level)
        logger.propagate = False
        formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

        # Clear stale handlers if re-instantiated in tests
        logger.handlers.clear()

        file_handler = RotatingFileHandler(
            self.log_file,
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(self.level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        console_handler = logging.StreamHandler()
        console_handler.setLevel(self.level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        self.buffer_handler.setLevel(self.level)
        self.buffer_handler.setFormatter(formatter)
        logger.addHandler(self.buffer_handler)

        self._configured = True
        logger.info("Logging initialized at %s", self.log_file)
        return self.log_file

    def close(self) -> None:
        """Flush and close all handlers attached to the `voxtype` logger."""
        logger = logging.getLogger("voxtype")
        for handler in list(logger.handlers):
            try:
                handler.flush()
                handler.close()
            finally:
                logger.removeHandler(handler)
        self._configured = False


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the `voxtype` namespace."""
    if name.startswith("voxtype"):
        return logging.getLogger(name)
    return logging.getLogger(f"voxtype.{name}")
