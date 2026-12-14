"""Exceptions for Windows target tracking, focus restoration, and text insertion."""

from __future__ import annotations


class AutomationError(RuntimeError):
    """Base exception for Windows text automation failures."""


class TargetWindowUnavailableError(AutomationError):
    """Raised when no target window exists or the tracked window has closed."""


class FocusRestoreError(AutomationError):
    """Raised when VoxType cannot restore focus to the target window."""


class ProtectedFieldError(AutomationError):
    """Raised when insertion is blocked due to a password, secure, or elevated field."""


class TextInsertionError(AutomationError):
    """Raised when Unicode SendInput and clipboard fallback fail."""


class InsertionCancelledError(AutomationError):
    """Raised when an in-progress text insertion is cancelled by the user."""
