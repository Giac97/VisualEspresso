# SPDX-License-Identifier: GPL-3.0-or-later
"""The Fermi surface of a workflow (M9 WP4): the 3D view, its bands in a table, and the energy and
interpolation it is computed with. Computing runs in the background. Tests read ``data``,
``table``, ``notes`` and ``view.drawn``. The document owns a 3D view: dispose it."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.workflow.fermi_data import FermiData, load_fermi, surface_csv
from pwgui.gui.viewer3d.fermi_view import FermiView
from pwgui.gui.workers import run_in_background

COLUMNS = [
    "Band",
    "Spin",
    "Pieces",
    "Area (Å⁻²)",
    "Mean speed (10⁵ m/s)",
    "Density of states (1/(eV cell))",
    "Shape",
]


def fermi_summary(data: FermiData) -> str:
    where = "at the Fermi level" if data.offset_ev == 0 else f"{data.offset_ev:+.3f} eV from E_F"
    return (
        f"E_F = {data.fermi_ev:.3f} eV  ·  surface {where}  ·  density of states "
        f"{data.dos:.3f} /(eV cell)  ·  {data.electrons:.2f} electrons below it, "
        f"{data.nelec:g} in the cell"
    )


class FermiDocument(QWidget):
    def __init__(
        self,
        data: FermiData,
        workdir: Path,
        parent: QWidget | None = None,
        load: Callable[..., FermiData] = load_fermi,
    ) -> None:
        super().__init__(parent)
        self.data = data
        self.workdir = Path(workdir)
        self._load = load
        self.busy = False
        title = QLabel(data.name, self)
        title.setProperty("role", "heading")
        self.summary = QLabel(self)
        self.summary.setWordWrap(True)
        self.color = QComboBox(self)
        self.color.addItem("Speed", "speed")
        self.color.addItem("Band", "band")
        if data.nspin == 2:
            self.color.addItem("Spin", "spin")
        self.energy = QDoubleSpinBox(self)
        self.energy.setRange(-20, 20)
        self.energy.setDecimals(3)
        self.energy.setSingleStep(0.05)
        self.energy.setSuffix(" eV")
        self.energy.setValue(data.offset_ev)
        self.energy.setToolTip("Of the surface, from the Fermi level: doping moves it")
        self.interpolation = QDoubleSpinBox(self)
        self.interpolation.setRange(1, 50)
        self.interpolation.setDecimals(0)
        self.interpolation.setValue(data.interpolation)
        self.interpolation.setToolTip("Interpolated k-points per calculated one")
        self.compute_button = QPushButton("Compute", self)
        self.compute_button.clicked.connect(self.recompute)
        self.csv_button = QPushButton("Export CSV…", self)
        self.csv_button.clicked.connect(self.export_csv)
        row = QHBoxLayout()
        for text, widget in (
            ("Color", self.color),
            ("Energy", self.energy),
            ("Interpolation factor", self.interpolation),
        ):
            row.addWidget(QLabel(text, self))
            row.addWidget(widget)
        row.addWidget(self.compute_button)
        row.addStretch(1)
        row.addWidget(self.csv_button)
        self.view = FermiView(self)
        self.table = QTableWidget(0, len(COLUMNS), self)
        self.table.setAccessibleName("Bands of the Fermi surface")
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setMaximumHeight(170)
        self.table.itemChanged.connect(self._draw)
        self.notes = QLabel(self)
        self.notes.setWordWrap(True)
        self.notes.setProperty("role", "issue-warning")
        column = QVBoxLayout(self)
        column.addWidget(title)
        column.addWidget(self.summary)
        column.addLayout(row)
        column.addWidget(self.view, 1)
        column.addWidget(self.table)
        column.addWidget(self.notes)
        self.color.currentIndexChanged.connect(self._draw)
        self.show_data(data)

    def show_data(self, data: FermiData) -> None:
        self.data = data
        self.summary.setText(fermi_summary(data))
        self.notes.setText("\n".join(f"Warning: {n}" for n in data.notes))
        self.notes.setVisible(bool(data.notes))
        rows = data.bands()
        self.table.blockSignals(True)
        self.table.setRowCount(len(rows))
        for r, b in enumerate(rows):
            spin = "–" if data.nspin == 1 else ("up" if b.spin == 0 else "down")
            cells = [
                str(b.band),
                spin,
                str(b.pieces),
                f"{b.area:.3f}",
                f"{b.speed / 1e5:.2f}",
                f"{b.dos:.3f}",
                b.topology,
            ]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c == 0:
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    item.setCheckState(Qt.CheckState.Checked)
                    item.setToolTip("Show this band")
                self.table.setItem(r, c, item)
        self.table.blockSignals(False)
        self._draw()

    def _hidden(self) -> set[tuple[int, int]]:
        hidden = set()
        for r, b in enumerate(self.data.bands()):
            item = self.table.item(r, 0)
            if item is not None and item.checkState() == Qt.CheckState.Unchecked:
                hidden.add((b.spin, b.band))
        return hidden

    def _draw(self, *_args: object) -> None:
        self.view.show_surface(self.data, str(self.color.currentData()), self._hidden())

    def recompute(self) -> None:
        """The surface at the energy and interpolation of the fields, in the background."""
        if self.busy:
            return
        self._set_busy(True)
        offset, factor = self.energy.value(), self.interpolation.value()

        def done(data: FermiData) -> None:
            self._set_busy(False)
            self.show_data(data)

        def failed(exc: BaseException) -> None:
            self._set_busy(False)
            self.summary.setText(str(exc))

        run_in_background(lambda: self._load(self.workdir, offset, factor), done, failed, self)

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.compute_button.setEnabled(not busy)
        self.compute_button.setText("Computing…" if busy else "Compute")

    def ask_csv(self) -> str:
        """Where to write the table (tests patch this)."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Export the Fermi surface", "fermi-surface.csv", "CSV (*.csv)"
        )
        return path

    def export_csv(self) -> None:
        path = self.ask_csv()
        if not path:
            return
        try:
            Path(path).write_text(surface_csv(self.data), encoding="utf-8")
        except OSError as exc:
            QMessageBox.warning(self, "Cannot write the file", str(exc))

    def restyle(self) -> None:
        self.view.restyle()

    def dispose(self) -> None:
        self.view.dispose()


__all__ = ["FermiDocument", "fermi_summary"]
