# SPDX-License-Identifier: GPL-3.0-or-later
"""The documentation, shown without a network connection.

The pages are the Markdown files of ``gui/resources/help``, the only copy of the text: GitHub
shows the same files. ``index.md`` lists them, and its links give the order of the page list.
In the pages, **bold** marks a label of the GUI and nothing else (``tests/gui/test_help.py``
checks that each one exists).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QAction, QImage, QKeySequence, QShortcut, QTextDocument
from PySide6.QtWidgets import (
    QDialog,
    QListWidget,
    QListWidgetItem,
    QSplitter,
    QTextBrowser,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

HELP_DIR = Path(__file__).parent / "resources" / "help"
#: pages that the GUI opens by itself
CONTENTS = "index.md"
TUTORIAL = "silicon-band-structure.md"
SETUP = "calculation-setup.md"

_LINK = re.compile(r"(?<!!)\[[^\]]+\]\(([\w-]+\.md)\)")
IMAGE_WIDTH = 720  # px; wider pictures are scaled down


def page_title(name: str) -> str:
    """The first heading of a page."""
    with (HELP_DIR / name).open(encoding="utf-8") as file:
        return file.readline().lstrip("#").strip()


def page_order() -> list[str]:
    """The contents page, then every page in the order it links to them."""
    text = (HELP_DIR / CONTENTS).read_text(encoding="utf-8")
    return list(dict.fromkeys([CONTENTS, *_LINK.findall(text)]))


def leave_help_usable(dialog: QDialog) -> None:
    """Let the user read and scroll the help window while ``dialog`` is open: it then blocks
    only the windows it belongs to. (On macOS such a dialog becomes a sheet that cannot be
    moved, so there it goes on blocking every window.)"""
    if sys.platform != "darwin":
        dialog.setWindowModality(Qt.WindowModality.WindowModal)


class HelpBrowser(QTextBrowser):
    """Markdown pages with pictures no wider than the text; web links open in the browser."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setOpenExternalLinks(True)
        self.setAccessibleName("Help page")
        self.document().setDocumentMargin(16)

    def loadResource(self, kind: int, name: QUrl | str) -> Any:
        if kind == QTextDocument.ResourceType.ImageResource.value:
            url = self.source().resolved(QUrl(name))
            image = QImage(url.toLocalFile())
            if image.width() > IMAGE_WIDTH:
                image = image.scaledToWidth(IMAGE_WIDTH, Qt.TransformationMode.SmoothTransformation)
            if not image.isNull():
                return image
        return super().loadResource(kind, name)


class HelpWindow(QWidget):
    """A page list beside the page, with Back and Forward."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("PWGui Help")
        self.resize(1040, 800)
        self.browser = HelpBrowser(self)
        self.pages = QListWidget(self)
        self.pages.setAccessibleName("Help pages")
        self.pages.setProperty("role", "nav")
        self.pages.ensurePolished()  # the role's padding, before the items are laid out
        self.pages.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        for name in page_order():
            item = QListWidgetItem(page_title(name), self.pages)
            item.setData(Qt.ItemDataRole.UserRole, name)
            item.setToolTip(item.text())
        bar = QToolBar(self)
        self.act_back = self._tool(bar, "Back", QKeySequence.StandardKey.Back)
        self.act_forward = self._tool(bar, "Forward", QKeySequence.StandardKey.Forward)
        self.act_contents = self._tool(bar, "Contents")
        self.act_back.triggered.connect(self.browser.backward)
        self.act_forward.triggered.connect(self.browser.forward)
        self.act_contents.triggered.connect(lambda: self.show_page(CONTENTS))
        self.act_back.setEnabled(False)
        self.act_forward.setEnabled(False)
        self.browser.backwardAvailable.connect(self.act_back.setEnabled)
        self.browser.forwardAvailable.connect(self.act_forward.setEnabled)
        self.browser.sourceChanged.connect(self._mark_page)
        self.pages.currentItemChanged.connect(self._on_page_chosen)
        QShortcut(QKeySequence(QKeySequence.StandardKey.Close), self, self.close)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(self.pages)
        splitter.addWidget(self.browser)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([250, 790])
        splitter.setChildrenCollapsible(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(bar)
        layout.addWidget(splitter, 1)

    def _tool(
        self, bar: QToolBar, text: str, key: QKeySequence.StandardKey | None = None
    ) -> QAction:
        action = bar.addAction(text)
        if key is not None:
            action.setShortcut(QKeySequence(key))
        return action

    def open_page(self, name: str) -> None:
        """Load a page (a file name of :data:`HELP_DIR`)."""
        self.browser.setSource(QUrl.fromLocalFile(str(HELP_DIR / name)))

    def show_page(self, name: str = CONTENTS) -> None:
        """Load a page and bring the window to the front."""
        self.open_page(name)
        self.show()
        self.raise_()
        self.activateWindow()

    def current_page(self) -> str:
        return self.browser.source().fileName()

    def _on_page_chosen(self, item: QListWidgetItem | None) -> None:
        if item is not None and (name := item.data(Qt.ItemDataRole.UserRole)) != (
            self.current_page()
        ):
            self.open_page(name)

    def _mark_page(self, url: QUrl) -> None:
        """Keep the list on the page shown, however it was reached."""
        for row in range(self.pages.count()):
            if self.pages.item(row).data(Qt.ItemDataRole.UserRole) == url.fileName():
                self.pages.setCurrentRow(row)


__all__ = [
    "CONTENTS",
    "HELP_DIR",
    "SETUP",
    "TUTORIAL",
    "HelpBrowser",
    "HelpWindow",
    "leave_help_usable",
    "page_order",
    "page_title",
]
