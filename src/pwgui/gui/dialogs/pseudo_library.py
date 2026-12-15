# SPDX-License-Identifier: GPL-3.0-or-later
"""Tools → Pseudopotential Library: browse the indexed UPF files and rescan the directories."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.qe.pseudos import PseudoInfo, PseudoLibrary, RefreshReport
from pwgui.gui.workers import run_in_background

COLUMNS = (
    "Element",
    "File",
    "Type",
    "Functional",
    "Relativistic",
    "Valence",
    "Cutoffs (Ry)",
    "Family",
)


def _row(info: PseudoInfo) -> list[str]:
    cutoffs = ""
    if info.wfc_cutoff_ry:
        cutoffs = f"{info.wfc_cutoff_ry:.0f}"
        if info.rho_cutoff_ry:
            cutoffs += f" / {info.rho_cutoff_ry:.0f}"
    relativistic: str = info.relativistic or "?"
    if info.has_so:
        relativistic += " (SO)"
    return [
        info.element,
        info.filename,
        info.pseudo_type,
        info.functional or f"? ({info.functional_raw})",
        relativistic,
        f"{info.z_valence:g}",
        cutoffs or "—",
        info.library_hint or "",
    ]


class PseudoLibraryDialog(QDialog):
    def __init__(self, library: PseudoLibrary, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.library = library
        self.setWindowTitle("Pseudopotential Library")
        self.resize(1000, 600)
        self.filter = QLineEdit(self)
        self.filter.setPlaceholderText("Filter by element (e.g. Fe) or file name…")
        self.filter.setClearButtonEnabled(True)
        self.filter.setAccessibleName("Filter pseudopotentials")
        self.rescan_button = QPushButton("Rescan", self)
        self.rescan_button.setToolTip(
            "Re-read new or changed files in the pseudopotential directories"
        )
        self.table = QTableWidget(0, len(COLUMNS), self)
        self.table.setHorizontalHeaderLabels(list(COLUMNS))
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSortingEnabled(True)
        self.table.setAccessibleName("Pseudopotentials")
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.status = QLabel(self)
        self.status.setWordWrap(True)
        self.errors = QLabel(self)
        self.errors.setWordWrap(True)
        self.errors.setProperty("role", "issue-warning")
        self.errors.hide()
        dirs = QLabel("Directories: " + (", ".join(str(d) for d in library.dirs) or "none"), self)
        dirs.setProperty("role", "muted")
        dirs.setWordWrap(True)
        dirs.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        top = QHBoxLayout()
        top.addWidget(self.filter, 1)
        top.addWidget(self.rescan_button)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.status)
        layout.addWidget(self.errors)
        layout.addWidget(dirs)

        self.filter.textChanged.connect(self.apply_filter)
        self.rescan_button.clicked.connect(self.rescan)
        self.populate()

    def populate(self, report: RefreshReport | None = None) -> None:
        self.table.setSortingEnabled(False)
        infos = self.library.all()
        self.table.setRowCount(len(infos))
        for r, info in enumerate(infos):
            for c, text in enumerate(_row(info)):
                item = QTableWidgetItem(text)
                item.setToolTip(str(info.path))
                self.table.setItem(r, c, item)
        self.table.setSortingEnabled(True)
        if report is None:  # first fill: element order (Qt's default indicator is descending)
            self.table.sortByColumn(0, Qt.SortOrder.AscendingOrder)
        n_el = len({p.element for p in infos})
        text = f"{len(infos)} files for {n_el} elements."
        if report is not None:
            text += f" Rescan: {report.summary()}."
        self.status.setText(text)
        if report is not None and report.errors:
            lines = [f"Warning: {path.name}: {msg}" for path, msg in report.errors[:10]]
            if len(report.errors) > 10:
                lines.append(f"… and {len(report.errors) - 10} more")
            self.errors.setText("\n".join(lines))
            self.errors.show()
        else:
            self.errors.hide()
        self.apply_filter()

    def apply_filter(self) -> None:
        needle = self.filter.text().strip().lower()
        for r in range(self.table.rowCount()):
            element = (self.table.item(r, 0) or QTableWidgetItem()).text().lower()
            name = (self.table.item(r, 1) or QTableWidgetItem()).text().lower()
            match = not needle or element == needle or needle in name
            self.table.setRowHidden(r, not match)

    def rescan(self) -> None:
        self.rescan_button.setEnabled(False)
        self.status.setText("Scanning…")

        def done(report: RefreshReport) -> None:
            self.rescan_button.setEnabled(True)
            self.populate(report)

        def failed(exc: BaseException) -> None:
            self.rescan_button.setEnabled(True)
            self.status.setText(f"Error: rescan failed: {exc}")

        run_in_background(self.library.refresh, done, failed, owner=self)

    def visible_files(self) -> list[str]:
        return [
            (self.table.item(r, 1) or QTableWidgetItem()).text()
            for r in range(self.table.rowCount())
            if not self.table.isRowHidden(r)
        ]


__all__ = ["PseudoLibraryDialog"]
