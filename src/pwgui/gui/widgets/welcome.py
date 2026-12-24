# SPDX-License-Identifier: GPL-3.0-or-later
"""Welcome page shown in the document area when nothing else is open."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QLabel,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from pwgui import __version__


def _action_button(action: QAction, parent: QWidget) -> QToolButton:
    button = QToolButton(parent)
    button.setDefaultAction(action)
    button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    button.setAutoRaise(True)
    button.setMinimumHeight(32)
    return button


class WelcomePage(QWidget):
    def __init__(
        self,
        start_actions: list[QAction],
        example_actions: list[QAction],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        title = QLabel("PWGui", self)
        title.setProperty("role", "title")
        subtitle = QLabel(
            f"A graphical environment for Quantum ESPRESSO · version {__version__} (pre-alpha)",
            self,
        )
        subtitle.setProperty("role", "muted")

        start = QLabel("Start", self)
        start.setProperty("role", "heading")
        examples = QLabel("Examples", self)
        examples.setProperty("role", "heading")

        grid = QGridLayout()
        grid.setHorizontalSpacing(32)
        grid.setVerticalSpacing(2)
        grid.addWidget(start, 0, 0)
        grid.addWidget(examples, 0, 1)
        for row, action in enumerate(start_actions, start=1):
            grid.addWidget(_action_button(action, self), row, 0, Qt.AlignmentFlag.AlignLeft)
        for row, action in enumerate(example_actions, start=1):
            grid.addWidget(_action_button(action, self), row, 1, Qt.AlignmentFlag.AlignLeft)

        hint = QLabel(
            "Tip: drop a CIF, POSCAR, XYZ or QE input file anywhere on the window to import it.",
            self,
        )
        hint.setProperty("role", "muted")

        line = QFrame(self)
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)

        column = QVBoxLayout()
        column.setSpacing(8)
        column.addWidget(title)
        column.addWidget(subtitle)
        column.addSpacing(12)
        column.addWidget(line)
        column.addSpacing(8)
        column.addLayout(grid)
        column.addSpacing(16)
        column.addWidget(hint)

        container = QWidget(self)
        container.setLayout(column)
        container.setMaximumWidth(720)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(48, 48, 48, 48)
        outer.addWidget(container, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        outer.addStretch(1)

    def shown_actions(self) -> list[QAction]:
        return [b.defaultAction() for b in self.findChildren(QToolButton)]
