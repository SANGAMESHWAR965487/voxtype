"""Entry point for the VoxType Windows desktop application."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from app.application import VoxTypeApplication


def main() -> int:
    """Initialize and run the VoxType desktop application."""
    qt_app = QApplication(sys.argv)
    voxtype = VoxTypeApplication(qt_app)
    voxtype.start()
    return qt_app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
