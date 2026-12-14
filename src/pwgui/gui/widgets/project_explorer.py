# SPDX-License-Identifier: GPL-3.0-or-later
"""Project explorer dock: Structures → Calculations → Results.

Until the project store exists (M0 WP9) the tree only reflects the current session.
"""

from __future__ import annotations

from PySide6.QtCore import QModelIndex, Qt, Signal
from PySide6.QtGui import QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QAbstractItemView, QTreeView, QVBoxLayout, QWidget

DOC_ID_ROLE = Qt.ItemDataRole.UserRole + 1


class ProjectExplorer(QWidget):
    #: Emitted with the document id when a structure node is activated (double-click / Enter).
    structure_activated = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = QStandardItemModel(self)
        self.model.setHorizontalHeaderLabels(["Session"])
        self.structures = self._root("Structures")
        self.calculations = self._root("Calculations")
        self.tree = QTreeView(self)
        self.tree.setModel(self.model)
        self.tree.setHeaderHidden(True)
        self.tree.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tree.setAccessibleName("Project explorer")
        self.tree.expandAll()
        self.tree.activated.connect(self._on_activated)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.tree)

    def _root(self, title: str) -> QStandardItem:
        item = QStandardItem(title)
        item.setSelectable(False)
        font = item.font()
        font.setBold(True)
        item.setFont(font)
        self.model.appendRow(item)
        return item

    def add_structure(self, doc_id: str, label: str, tooltip: str = "") -> None:
        item = QStandardItem(label)
        item.setData(doc_id, DOC_ID_ROLE)
        item.setToolTip(tooltip)
        self.structures.appendRow(item)
        self.tree.expand(self.structures.index())

    def remove_structure(self, doc_id: str) -> None:
        for row in range(self.structures.rowCount()):
            if self.structures.child(row).data(DOC_ID_ROLE) == doc_id:
                self.structures.removeRow(row)
                return

    def _on_activated(self, index: QModelIndex) -> None:
        doc_id = index.data(DOC_ID_ROLE)
        if doc_id:
            self.structure_activated.emit(str(doc_id))
