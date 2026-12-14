"""VoxType Windows target tracking, focus management, and Unicode text insertion."""

from automation.automation_manager import TextAutomationManager
from automation.clipboard_manager import ClipboardManager
from automation.exceptions import (
    AutomationError,
    FocusRestoreError,
    InsertionCancelledError,
    ProtectedFieldError,
    TargetWindowUnavailableError,
    TextInsertionError,
)
from automation.security_guard import SecurityCheckResult, SecurityGuard
from automation.text_inserter import InsertionResult, InsertionStrategy, TextInserter
from automation.window_tracker import TargetWindowInfo, WindowTracker

__all__ = [
    "AutomationError",
    "ClipboardManager",
    "FocusRestoreError",
    "InsertionCancelledError",
    "InsertionResult",
    "InsertionStrategy",
    "ProtectedFieldError",
    "SecurityCheckResult",
    "SecurityGuard",
    "TargetWindowInfo",
    "TargetWindowUnavailableError",
    "TextAutomationManager",
    "TextInserter",
    "TextInsertionError",
    "WindowTracker",
]
