# SPDX-License-Identifier: GPL-3.0-or-later
"""A program's output as it grows: follows its end until the user scrolls up, and marks lines
that report a warning or an error (core ``line_level``; their words say so too)."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtGui import QColor, QFont, QSyntaxHighlighter, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import QPlainTextEdit, QWidget

from pwgui.core.qe.progress import line_level
from pwgui.gui.theme import monospace_font, tokens


class _Marker(QSyntaxHighlighter):
    def highlightBlock(self, text: str) -> None:
        level = line_level(text)
        if level is None:
            return
        style = QTextCharFormat()
        style.setForeground(QColor(tokens().error if level == "error" else tokens().warning))
        if level == "error":
            style.setFontWeight(QFont.Weight.Bold)
        self.setFormat(0, len(text), style)


class OutputView(QPlainTextEdit):
    def __init__(self, max_lines: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setFont(monospace_font())
        self.setMaximumBlockCount(max_lines)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self._marker = _Marker(self.document())
        # The range also grows when the layout settles or lines arrive: stay at its end then.
        self._following = True
        bar = self.verticalScrollBar()
        bar.valueChanged.connect(self._on_scrolled)
        bar.rangeChanged.connect(self._on_range)

    def set_lines(self, lines: Sequence[str]) -> None:
        self.setPlainText("\n".join(lines))
        self.moveCursor(QTextCursor.MoveOperation.End)
        self._following = True  # moving there scrolled a layout that is not final

    def _on_scrolled(self, value: int) -> None:
        self._following = value >= self.verticalScrollBar().maximum()

    def _on_range(self, _low: int, high: int) -> None:
        if self._following:
            self.verticalScrollBar().setValue(high)

    # ------------------------------------------------------------------ warnings and errors
    def issue_lines(self) -> list[tuple[int, str]]:
        """(line number, "warning" or "error") of the lines that report a problem."""
        found: list[tuple[int, str]] = []
        block = self.document().begin()
        while block.isValid():
            if (level := line_level(block.text())) is not None:
                found.append((block.blockNumber(), level))
            block = block.next()
        return found

    def show_next_issue(self) -> int | None:
        """Select the next such line after the cursor (from the top again after the last)."""
        lines = [n for n, _ in self.issue_lines()]
        if not lines:
            return None
        cursor = self.textCursor()
        here = cursor.blockNumber() if cursor.hasSelection() else -1
        target = next((n for n in lines if n > here), lines[0])
        cursor = QTextCursor(self.document().findBlockByNumber(target))
        cursor.movePosition(QTextCursor.MoveOperation.EndOfBlock, QTextCursor.MoveMode.KeepAnchor)
        self.setTextCursor(cursor)
        self.centerCursor()
        self._following = False
        return target

    def restyle(self) -> None:
        self._marker.rehighlight()


def issue_text(view: OutputView) -> str:
    """``1 error, 3 warnings`` (empty if there are none)."""
    levels = [level for _, level in view.issue_lines()]
    parts = []
    for name in ("error", "warning"):
        if n := levels.count(name):
            parts.append(f"{n} {name}" + ("s" if n > 1 else ""))
    return ", ".join(parts)


__all__ = ["OutputView", "issue_text"]
