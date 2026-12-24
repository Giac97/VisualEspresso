# SPDX-License-Identifier: GPL-3.0-or-later
"""The energy and the work function of a molecule or slab in an implicit solvent (M6 WP6), as core
``load_solvation`` read them. Tests read ``table``, ``summary`` and ``notes``."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.workflow.solvation_data import (
    SolvationData,
    solvation_csv,
    solvation_rows,
    solvation_summary,
)
from pwgui.gui.workers import run_in_background


class SolvationDocument(QWidget):
    """The solvation results of one workflow."""

    def __init__(self, data: SolvationData, workdir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data = data
        self.workdir = Path(workdir)
        title = QLabel(data.name, self)
        title.setProperty("role", "heading")
        self.summary = QLabel(solvation_summary(data), self)
        self.summary.setWordWrap(True)
        rows = solvation_rows(data)
        self.table = QTableWidget(len(rows), 2, self)
        self.table.setAccessibleName("Solvation results")
        self.table.setHorizontalHeaderLabels(["Quantity", "Value"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for i, row in enumerate(rows):
            for column, text in enumerate(row):
                self.table.setItem(i, column, QTableWidgetItem(text))
        self.notes = QLabel("\n".join(f"Note: {n}" for n in data.notes), self)
        self.notes.setWordWrap(True)
        self.notes.setVisible(bool(data.notes))
        self.status = QLabel("", self)
        self.status.setProperty("role", "muted")
        self.export_button = QPushButton("Export CSV…", self)
        self.export_button.setAutoDefault(False)
        self.export_button.clicked.connect(self._export)
        buttons = QHBoxLayout()
        buttons.addWidget(self.status, 1)
        buttons.addWidget(self.export_button)
        column_layout = QVBoxLayout(self)
        column_layout.addWidget(title)
        column_layout.addWidget(self.summary)
        column_layout.addWidget(self.table, 1)
        column_layout.addWidget(self.notes)
        column_layout.addLayout(buttons)

    def ask_csv_path(self) -> str:
        """Where to save (tests patch this)."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", str(self.workdir / "solvation.csv"), "CSV files (*.csv)"
        )
        return path

    def _export(self) -> None:
        if not (path := self.ask_csv_path()):
            return
        target, text = Path(path), solvation_csv(self.data)
        run_in_background(
            lambda: target.write_text(text, encoding="utf-8"),
            lambda _: self.status.setText(f"Wrote {target}"),
            lambda exc: self.status.setText(f"Error: cannot write {target}: {exc}"),
            self,
        )


__all__ = ["SolvationDocument"]
