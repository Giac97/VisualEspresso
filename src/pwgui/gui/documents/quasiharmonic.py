# SPDX-License-Identifier: GPL-3.0-or-later
"""Thermal expansion (M9 WP1): a view of core ``QhaData``, the quasi-harmonic properties against
temperature, and the volumes they come from. The document reads nothing itself."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.workflow.quasiharmonic import QhaData, qha_csv
from pwgui.gui.plots import Curve, CurvesPlot
from pwgui.gui.workers import run_in_background

ROOM_TEMPERATURE = 300.0
#: attribute of QuasiHarmonic, label, factor, decimals
QUANTITIES: list[tuple[str, str, float, int]] = [
    ("expansion", "Volumetric expansion α (10⁻⁶/K)", 1e6, 3),
    ("volume", "Volume V (Å³/cell)", 1.0, 4),
    ("bulk_modulus", "Isothermal bulk modulus B (GPa)", 1.0, 2),
    ("heat_capacity_p", "Heat capacity C_p (meV/K/cell)", 1e3, 4),
    ("heat_capacity_v", "Heat capacity C_v (meV/K/cell)", 1e3, 4),
    ("free_energy", "Free energy F (eV/cell)", 1.0, 5),
]
VOLUME_COLUMNS = ("Run", "V (Å³/cell)", "E (eV/cell)", "Zero-point (meV)", "Highest mode (cm⁻¹)")


def qha_summary(data: QhaData) -> str:
    cells = "×".join(map(str, data.supercell))
    parts = [f"phonons at {len(data.points)} volumes, {cells} cells (phonopy)"]
    r = data.result
    if r is None:
        parts.append(f"No thermal expansion: {data.error}")
        return "  ·  ".join(parts)
    i = r.at(ROOM_TEMPERATURE)
    parts.append(
        f"at {r.temperatures[i]:g} K: V = {r.volume[i]:.4f} Å³, "
        f"α = {1e6 * r.expansion[i]:.2f}·10⁻⁶/K, B = {r.bulk_modulus[i]:.1f} GPa"
    )
    change = 100 * (r.volume[0] / r.static_volume - 1)
    parts.append(f"zero-point motion changes the volume by {change:+.2f} %")
    return "  ·  ".join(parts)


def _table(columns: list[str], rows: list[list[str]], parent: QWidget) -> QTableWidget:
    table = QTableWidget(len(rows), len(columns), parent)
    table.setHorizontalHeaderLabels(columns)
    table.verticalHeader().setVisible(False)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    for r, cells in enumerate(rows):
        for c, text in enumerate(cells):
            table.setItem(r, c, QTableWidgetItem(text))
    return table


class QuasiHarmonicDocument(QWidget):
    """The thermal expansion of one study."""

    def __init__(self, data: QhaData, workdir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data = data
        self.workdir = Path(workdir)
        title = QLabel(data.name, self)
        title.setProperty("role", "heading")
        self.summary = QLabel(qha_summary(data), self)
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.notes = QLabel("\n".join(f"Note: {n}" for n in data.notes), self)
        self.notes.setWordWrap(True)
        self.notes.setProperty("role", "muted")
        self.notes.setVisible(bool(data.notes))
        self.quantity = QComboBox(self)
        for key, text, _, _ in QUANTITIES:
            self.quantity.addItem(text, key)
        self.plot = CurvesPlot("Thermal expansion", "Temperature (K)", "", self, legend=False)
        result = data.result
        rows = []
        if result is not None:
            columns = [getattr(result, key) * factor for key, _, factor, _ in QUANTITIES]
            rows = [
                [f"{t:g}", *(f"{c[i]:.{q[3]}f}" for c, q in zip(columns, QUANTITIES, strict=True))]
                for i, t in enumerate(result.temperatures)
            ]
        self.table = _table(["T (K)", *(text for _, text, _, _ in QUANTITIES)], rows, self)
        self.volume_table = _table(
            list(VOLUME_COLUMNS),
            [
                [
                    p.step,
                    f"{p.volume:.4f}",
                    f"{p.energy_ev:.5f}",
                    "—" if p.thermo is None else f"{1000 * p.thermo.zero_point:.2f}",
                    f"{p.max_frequency_cm1:.1f}",
                ]
                for p in data.points
            ],
            self,
        )
        self.export_button = QPushButton("Export CSV…", self)
        self.export_button.setAutoDefault(False)
        self.export_button.setEnabled(result is not None)
        self.export_button.clicked.connect(self._export)
        self.export_note = QLabel("", self)
        self.export_note.setProperty("role", "muted")

        shown = QWidget(self)
        column = QVBoxLayout(shown)
        row = QHBoxLayout()
        row.addWidget(QLabel("Show", self))
        row.addWidget(self.quantity)
        row.addStretch(1)
        row.addWidget(self.export_note)
        row.addWidget(self.export_button)
        column.addLayout(row)
        column.addWidget(self.plot, 1)
        column.addWidget(self.table, 1)
        self.tabs = QTabWidget(self)
        self.tabs.addTab(shown, "Against Temperature")
        self.tabs.addTab(self.volume_table, "Volumes")
        column = QVBoxLayout(self)
        column.addWidget(title)
        column.addWidget(self.summary)
        column.addWidget(self.notes)
        column.addWidget(self.tabs, 1)
        self.quantity.currentIndexChanged.connect(self._draw)
        self._draw()

    def _draw(self) -> None:
        result = self.data.result
        if result is None:
            self.plot.set_curves([])
            return
        key, text, factor, _ = QUANTITIES[self.quantity.currentIndex()]
        self.plot.getPlotItem().setLabel("left", text)
        values = np.asarray(getattr(result, key)) * factor
        self.plot.set_curves([Curve(text, result.temperatures, values)])

    def ask_csv_path(self, name: str) -> str:
        """Where to save (tests patch this)."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", str(self.workdir / name), "CSV files (*.csv)"
        )
        return path

    def _export(self) -> None:
        if self.data.result is None:
            return
        text = qha_csv(self.data.result)
        path = self.ask_csv_path("thermal-expansion.csv")
        if not path:
            return
        target = Path(path)
        run_in_background(
            lambda: target.write_text(text, encoding="utf-8"),
            lambda _: self.export_note.setText(f"Wrote {target}"),
            lambda exc: self.export_note.setText(f"Error: cannot write {target}: {exc}"),
            self,
        )

    def restyle(self) -> None:
        self.plot.restyle()


__all__ = ["QUANTITIES", "QuasiHarmonicDocument", "qha_summary"]
