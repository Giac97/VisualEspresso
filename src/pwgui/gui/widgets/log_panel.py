# SPDX-License-Identifier: GPL-3.0-or-later
"""Log dock: shows Python ``logging`` records from the whole application."""

from __future__ import annotations

import contextlib
import logging

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QPlainTextEdit, QVBoxLayout, QWidget

from pwgui.gui.theme import monospace_font


class _Bridge(QObject):
    message = Signal(str)


class QtLogHandler(logging.Handler):
    """Thread-safe: records are forwarded to the GUI thread through a queued signal."""

    def __init__(self) -> None:
        super().__init__()
        self.bridge = _Bridge()
        self.setFormatter(
            logging.Formatter("%(asctime)s  %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")
        )

    def emit(self, record: logging.LogRecord) -> None:
        with contextlib.suppress(RuntimeError):  # bridge already deleted at shutdown
            self.bridge.message.emit(self.format(record))


class LogPanel(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.view = QPlainTextEdit(self)
        self.view.setReadOnly(True)
        self.view.setFont(monospace_font())
        self.view.setMaximumBlockCount(5000)
        self.view.setAccessibleName("Application log")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view)

        self.handler = QtLogHandler()
        self.handler.bridge.message.connect(self.view.appendPlainText)

    def install(self, logger: logging.Logger | None = None, level: int = logging.INFO) -> None:
        target = logger or logging.getLogger("pwgui")
        target.addHandler(self.handler)
        target.setLevel(level)

    def uninstall(self, logger: logging.Logger | None = None) -> None:
        (logger or logging.getLogger("pwgui")).removeHandler(self.handler)
