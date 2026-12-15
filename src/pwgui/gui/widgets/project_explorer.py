# SPDX-License-Identifier: GPL-3.0-or-later
"""Project explorer dock: Structures and Calculations.

Without a project the tree lists the open documents (session mode). With a project it shows the
project's structures (derived ones under their parent) and calculations, and the main window
rebuilds it with :meth:`ProjectExplorer.show_project` after every change.
"""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QModelIndex, Qt, Signal
from PySide6.QtGui import QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QAbstractItemView, QTreeView, QVBoxLayout, QWidget

from pwgui.core.project.store import CalculationRecord, StructureRecord

DOC_ID_ROLE = Qt.ItemDataRole.UserRole + 1
STRUCTURE_ID_ROLE = Qt.ItemDataRole.UserRole + 2
CALC_ID_ROLE = Qt.ItemDataRole.UserRole + 3

STATUS_TEXT = {
    "draft": "not run",
    "queued": "queued",
    "running": "running",
    "finished": "done",
    "failed": "failed",
    "cancelled": "cancelled",
}


def calculation_text(calc: CalculationRecord) -> str:
    text = f"{calc.label}  ·  {STATUS_TEXT.get(calc.status, calc.status)}"
    if calc.energy_ev is not None:
        text += f"  ·  E = {calc.energy_ev:.4f} eV"
    return text


class ProjectExplorer(QWidget):
    #: Emitted with the document id when a structure node is activated (double-click / Enter).
    structure_activated = Signal(str)
    #: Emitted with the structure id when a project structure is activated.
    project_structure_activated = Signal(str)
    #: Emitted with the calculation id when a project calculation is activated.
    calculation_activated = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = QStandardItemModel(self)
        self.model.setHorizontalHeaderLabels(["Session"])
        self.project_name: str | None = None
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

    # ------------------------------------------------------------------ project mode
    def show_session(self) -> None:
        """Back to session mode (no project): an empty tree that open documents fill."""
        self.project_name = None
        self.model.setHorizontalHeaderLabels(["Session"])
        self.structures.removeRows(0, self.structures.rowCount())
        self.calculations.removeRows(0, self.calculations.rowCount())

    def show_project(
        self,
        name: str,
        structures: Sequence[StructureRecord],
        calculations: Sequence[CalculationRecord],
    ) -> None:
        self.project_name = name
        self.model.setHorizontalHeaderLabels([name])
        self.structures.removeRows(0, self.structures.rowCount())
        self.calculations.removeRows(0, self.calculations.rowCount())
        items: dict[str, QStandardItem] = {}
        for record in structures:  # oldest first, so parents come before children
            item = QStandardItem(f"{record.label or record.formula}  ·  {record.formula}")
            item.setData(record.id, STRUCTURE_ID_ROLE)
            item.setToolTip(f"{record.nat} atoms, added {record.created_at}\nid {record.id[:12]}")
            parent = items.get(record.parent_id or "")
            (parent or self.structures).appendRow(item)
            items[record.id] = item
        for calc in calculations:
            item = QStandardItem(calculation_text(calc))
            item.setData(calc.id, CALC_ID_ROLE)
            item.setData(calc.structure_id, STRUCTURE_ID_ROLE)
            summary = (calc.results or {}).get("summary", "")
            item.setToolTip(f"{calc.program} · {summary or calc.status}\n{calc.workdir}")
            self.calculations.appendRow(item)
        self.tree.expandAll()

    def item_texts(self, root: QStandardItem) -> list[str]:
        """Texts of all items under ``root``, depth first (for tests and accessibility)."""
        out: list[str] = []
        for row in range(root.rowCount()):
            child = root.child(row)
            out.append(child.text())
            out.extend("  " + t for t in self.item_texts(child))
        return out

    def _on_activated(self, index: QModelIndex) -> None:
        doc_id = index.data(DOC_ID_ROLE)
        calc_id = index.data(CALC_ID_ROLE)
        structure_id = index.data(STRUCTURE_ID_ROLE)
        if doc_id:
            self.structure_activated.emit(str(doc_id))
        elif calc_id:
            self.calculation_activated.emit(str(calc_id))
        elif structure_id:
            self.project_structure_activated.emit(str(structure_id))
