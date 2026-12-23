# SPDX-License-Identifier: GPL-3.0-or-later
"""Phonons of a workflow (M6 WP1): dispersion beside the DOS, and harmonic thermodynamics, as core
``load_phonons`` read them. Imaginary modes are shown below zero, and the header says so. Tests
read ``band_plot.curves()``, ``dos_plot.curves()``, ``thermo_plot.curves()`` and the tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.qe.phonon import CM1_EV
from pwgui.core.workflow.phonon_data import PhononData, dispersion_csv, thermo_csv
from pwgui.gui.plots import Curve, CurvesPlot
from pwgui.gui.workers import run_in_background
from pwgui.units import C_SI

#: unit → (label, cm⁻¹ to it)
UNITS = {
    "cm-1": ("cm⁻¹", 1.0),
    "THz": ("THz", C_SI * 1e-10),
    "meV": ("meV", 1000 * CM1_EV),
}
THERMO = [
    ("free_energy", "Free energy F (meV/cell)"),
    ("energy", "Energy U (meV/cell)"),
    ("entropy", "Entropy S (meV/K/cell)"),
    ("heat_capacity", "Heat capacity C_v (meV/K/cell)"),
]


def phonon_summary(data: PhononData) -> str:
    parts: list[str] = []
    if data.q_mesh:
        parts.append(f"DFPT on {'×'.join(map(str, data.q_mesh))} q-points")
    if data.dispersion is not None:
        low, high = data.dispersion.range_cm1
        parts.append(f"highest frequency {high:.1f} cm⁻¹")
        parts.append(
            f"Warning: imaginary modes down to {low:.1f} cm⁻¹ (shown below zero): the structure "
            "is not at a minimum"
            if data.dispersion.imaginary
            else "no imaginary modes"
        )
        if data.dispersion.epsilon is not None:
            parts.append(f"ε∞ = {float(np.trace(data.dispersion.epsilon)) / 3:.3f}")
    if data.thermo is not None:
        parts.append(f"zero-point energy {1000 * data.thermo.zero_point:.1f} meV/cell")
    if data.error:
        parts.append(data.error)
    return "  ·  ".join(parts)


def _table(columns: list[str], parent: QWidget) -> QTableWidget:
    table = QTableWidget(0, len(columns), parent)
    table.setHorizontalHeaderLabels(columns)
    table.verticalHeader().setVisible(False)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    return table


class PhononDocument(QWidget):
    """The phonons of one workflow."""

    def __init__(self, data: PhononData, workdir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data = data
        self.workdir = Path(workdir)
        title = QLabel(data.name, self)
        title.setProperty("role", "heading")
        self.summary = QLabel(phonon_summary(data), self)
        self.summary.setWordWrap(True)
        self.unit = QComboBox(self)
        for key, (label, _) in UNITS.items():
            self.unit.addItem(label, key)
        self.band_plot = CurvesPlot("Phonon dispersion", "", "Frequency (cm⁻¹)", self, legend=False)
        self.dos_plot = CurvesPlot("Phonon DOS", "States/cm⁻¹", "Frequency (cm⁻¹)", self)
        plots = QSplitter(self)
        plots.addWidget(self.band_plot)
        plots.addWidget(self.dos_plot)
        plots.setStretchFactor(0, 3)
        plots.setStretchFactor(1, 1)
        self.frequency_table = _table([], self)
        self.quantity = QComboBox(self)
        for key, text in THERMO:
            self.quantity.addItem(text, key)
        self.thermo_plot = CurvesPlot("Thermodynamics", "Temperature (K)", "", self, legend=False)
        self.thermo_table = _table(["T (K)", *(text for _, text in THERMO)], self)
        self.export_button = QPushButton("Export CSV…", self)
        self.export_button.setToolTip("Save the frequencies, or the thermodynamics on that tab")
        self.export_button.setAutoDefault(False)
        self.export_button.clicked.connect(self._export)

        thermo = QWidget(self)
        column = QVBoxLayout(thermo)
        row = QHBoxLayout()
        row.addWidget(QLabel("Show", self))
        row.addWidget(self.quantity)
        row.addStretch(1)
        column.addLayout(row)
        self.thermo_note = QLabel(
            data.thermo_note
            or "Harmonic approximation at the calculated volume: no thermal expansion.",
            self,
        )
        self.thermo_note.setWordWrap(True)
        self.thermo_note.setProperty("role", "muted")
        column.addWidget(self.thermo_note)
        column.addWidget(self.thermo_plot, 1)
        column.addWidget(self.thermo_table, 1)
        self.tabs = QTabWidget(self)
        self.tabs.addTab(plots, "Dispersion and DOS")
        self.tabs.addTab(self.frequency_table, "Frequencies")
        self.tabs.addTab(thermo, "Thermodynamics")

        row = QHBoxLayout()
        row.addWidget(QLabel("Unit", self))
        row.addWidget(self.unit)
        row.addStretch(1)
        self.export_note = QLabel("", self)
        self.export_note.setProperty("role", "muted")
        row.addWidget(self.export_note)
        row.addWidget(self.export_button)
        column = QVBoxLayout(self)
        column.addWidget(title)
        column.addWidget(self.summary)
        column.addLayout(row)
        column.addWidget(self.tabs, 1)
        self.unit.currentIndexChanged.connect(self._draw)
        self.quantity.currentIndexChanged.connect(self._draw_thermo)
        self._fill_thermo_table()
        self._draw()
        self._draw_thermo()

    # ------------------------------------------------------------------ frequencies
    def _draw(self) -> None:
        label, factor = UNITS[str(self.unit.currentData())]
        bands, dos = self.data.dispersion, self.data.dos
        for plot in (self.band_plot, self.dos_plot):
            plot.getPlotItem().setLabel("left", f"Frequency ({label})")
            plot.set_line("zero", 0.0)
        self.dos_plot.getPlotItem().setLabel("bottom", f"States/{label}")
        extremes: list[float] = [0.0]
        if bands is not None:
            self.band_plot.set_curves(
                [
                    Curve(f"mode {i + 1}", x, y * factor, color=0)
                    for i, (x, y) in enumerate(bands.branches())
                ]
            )
            self.band_plot.set_x_ticks(bands.ticks)
            extremes += [v * factor for v in bands.range_cm1]
        if dos is not None:
            y = dos.frequencies * factor
            curves = [Curve("Total", dos.total / factor, y, color=None)]
            parts = self.data.partial_by_kind()
            if len(parts) > 1:
                curves += [
                    Curve(kind, values / factor, y, color=i)
                    for i, (kind, values) in enumerate(parts.items())
                ]
            self.dos_plot.set_curves(curves)
            extremes += [float(y[0]), float(y[-1])]
        margin = 0.03 * (max(extremes) - min(extremes)) or 1.0
        for plot in (self.band_plot, self.dos_plot):  # one frequency axis
            plot.set_ranges(y=(min(extremes) - margin, max(extremes) + margin))
        self._fill_frequency_table(label, factor)

    def _fill_frequency_table(self, label: str, factor: float) -> None:
        bands = self.data.dispersion
        if bands is None:
            return
        n = bands.frequencies_cm1.shape[1]
        self.frequency_table.setColumnCount(1 + n)
        self.frequency_table.setHorizontalHeaderLabels(
            ["q (crystal)", *(f"{i + 1} ({label})" for i in range(n))]
        )
        self.frequency_table.setRowCount(len(bands.q))
        for r, (q, row) in enumerate(zip(bands.q, bands.frequencies_cm1 * factor, strict=True)):
            cells = [" ".join(f"{v:.4f}" for v in q), *(f"{v:.3f}" for v in row)]
            for c, text in enumerate(cells):
                self.frequency_table.setItem(r, c, QTableWidgetItem(text))

    # ------------------------------------------------------------------ thermodynamics
    def _draw_thermo(self) -> None:
        thermo = self.data.thermo
        if thermo is None:
            self.thermo_plot.set_curves([])
            return
        key = str(self.quantity.currentData())
        self.thermo_plot.getPlotItem().setLabel("left", self.quantity.currentText())
        values = 1000 * getattr(thermo, key)
        self.thermo_plot.set_curves(
            [Curve(self.quantity.currentText(), thermo.temperatures, values)]
        )

    def _fill_thermo_table(self) -> None:
        thermo = self.data.thermo
        if thermo is None:
            return
        self.thermo_table.setRowCount(len(thermo.temperatures))
        for r, temperature in enumerate(thermo.temperatures):
            cells = [f"{temperature:g}"]
            cells += [f"{1000 * getattr(thermo, key)[r]:.4f}" for key, _ in THERMO]
            for c, text in enumerate(cells):
                self.thermo_table.setItem(r, c, QTableWidgetItem(text))

    # ------------------------------------------------------------------ export
    def csv_text(self) -> tuple[str, str] | None:
        """(suggested file name, CSV) of the shown tab; None when it has no data."""
        if self.tabs.currentIndex() == 2:
            thermo = self.data.thermo
            return None if thermo is None else ("phonon-thermodynamics.csv", thermo_csv(thermo))
        bands = self.data.dispersion
        return None if bands is None else ("phonon-dispersion.csv", dispersion_csv(bands))

    def ask_csv_path(self, name: str) -> str:
        """Where to save (tests patch this)."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", str(self.workdir / name), "CSV files (*.csv)"
        )
        return path

    def _export(self) -> None:
        content = self.csv_text()
        if content is None:
            self.export_note.setText("This tab has no data to export.")
            return
        name, text = content
        path = self.ask_csv_path(name)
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
        for plot in (self.band_plot, self.dos_plot, self.thermo_plot):
            plot.restyle()


__all__ = ["PhononDocument", "phonon_summary"]
