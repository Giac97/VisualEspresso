# SPDX-License-Identifier: GPL-3.0-or-later
"""The vibrations of a molecule (M6 WP3): the modes' table, the infrared spectrum and the
selected mode animated, as core ``load_vibrations`` read them. Tests read ``table``,
``plot.curves()`` and ``mode_view``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.qe.vibrations import MAX_RIGID_CM1, infrared_spectrum
from pwgui.core.structure.modes import mode_animation
from pwgui.core.workflow.vibration_data import VibrationData, vibrations_csv
from pwgui.gui.plots import Curve, CurvesPlot
from pwgui.gui.widgets.mode_view import ModeView
from pwgui.gui.workers import run_in_background


def vibration_summary(data: VibrationData) -> str:
    modes = data.modes
    if modes is None:
        return data.error
    parts = [
        f"{len(modes.frequencies_cm1)} vibrations",
        f"zero-point energy {1000 * modes.zero_point_ev:.1f} meV",
    ]
    if modes.imaginary:
        parts.append(
            f"Warning: imaginary modes down to {modes.frequencies_cm1[0]:.1f} cm⁻¹: the "
            "structure is not at a minimum"
        )
    rigid = float(np.max(np.abs(modes.rigid_cm1)))
    text = f"translations and rotations (removed) at up to {rigid:.0f} cm⁻¹"
    if rigid > MAX_RIGID_CM1:
        text = f"Warning: {text}: raise the cutoffs for reliable soft modes"
    return "  ·  ".join([*parts, text])


class VibrationDocument(QWidget):
    """The vibrations of one workflow. Call :meth:`dispose` before discarding it."""

    def __init__(self, data: VibrationData, workdir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data = data
        self.workdir = Path(workdir)
        title = QLabel(data.name, self)
        title.setProperty("role", "heading")
        self.summary = QLabel(vibration_summary(data), self)
        self.summary.setWordWrap(True)
        self.table = QTableWidget(0, 3, self)
        self.table.setHorizontalHeaderLabels(["Mode", "Frequency (cm⁻¹)", "IR (km/mol)"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.plot = CurvesPlot(
            "Infrared spectrum", "Wavenumber (cm⁻¹)", "Absorption (km/mol·cm)", self, legend=False
        )
        self.line_width = QDoubleSpinBox(self)
        self.line_width.setRange(1.0, 200.0)
        self.line_width.setValue(10.0)
        self.line_width.setSuffix(" cm⁻¹")
        self.line_width.setToolTip("Full width at half maximum of the Lorentzian of each mode")
        self.infrared_note = QLabel("", self)
        self.infrared_note.setProperty("role", "muted")
        self.infrared_note.setWordWrap(True)
        self.mode_view = ModeView(self)
        self.export_button = QPushButton("Export CSV…", self)
        self.export_button.setAutoDefault(False)
        self.export_button.clicked.connect(self._export)

        left = QWidget(self)
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.table, 1)
        row = QHBoxLayout()
        row.addWidget(QLabel("Line width", self))
        row.addWidget(self.line_width)
        row.addWidget(self.infrared_note, 1)
        row.addWidget(self.export_button)
        column.addLayout(row)
        column.addWidget(self.plot, 1)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(left)
        splitter.addWidget(self.mode_view)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        column = QVBoxLayout(self)
        column.addWidget(title)
        column.addWidget(self.summary)
        column.addWidget(splitter, 1)
        self.line_width.valueChanged.connect(self._draw)
        self.table.itemSelectionChanged.connect(self._show_mode)
        self._fill()
        self._draw()

    def _fill(self) -> None:
        modes = self.data.modes
        if modes is None:
            return
        self.table.setRowCount(len(modes.frequencies_cm1))
        for i, f in enumerate(modes.frequencies_cm1):
            ir = "—" if modes.infrared is None else f"{modes.infrared[i]:.2f}"
            for c, text in enumerate((str(i + 1), f"{f:.1f}", ir)):
                self.table.setItem(i, c, QTableWidgetItem(text))
        self.table.selectRow(0)

    def _draw(self) -> None:
        modes = self.data.modes
        if modes is None or modes.infrared is None:
            self.infrared_note.setText("No infrared intensities: ph.x computed no Born charges.")
            self.line_width.setEnabled(False)
            return
        x, y = infrared_spectrum(modes, self.line_width.value())
        self.plot.set_curves([Curve("Infrared", x, y)])

    def _show_mode(self) -> None:
        modes, structure = self.data.modes, self.data.structure
        row = self.table.currentRow()
        if modes is None or structure is None or row < 0:
            return
        f = modes.frequencies_cm1[row]
        self.mode_view.set_mode(
            mode_animation(structure, (0, 0, 0), modes.displacements[row]),
            f"Mode {row + 1}, {f:.1f} cm⁻¹" + (" (imaginary)" if f < 0 else ""),
        )
        if modes.infrared is not None:
            self.plot.set_line("mode", float(f), angle=90, label=f"{f:.0f}")

    def ask_csv_path(self) -> str:
        """Where to save (tests patch this)."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", str(self.workdir / "vibrations.csv"), "CSV files (*.csv)"
        )
        return path

    def _export(self) -> None:
        if self.data.modes is None or not (path := self.ask_csv_path()):
            return
        target, text = Path(path), vibrations_csv(self.data.modes)
        run_in_background(
            lambda: target.write_text(text, encoding="utf-8"),
            lambda _: self.infrared_note.setText(f"Wrote {target}"),
            lambda exc: self.infrared_note.setText(f"Error: cannot write {target}: {exc}"),
            self,
        )

    def restyle(self) -> None:
        self.plot.restyle()
        self.mode_view.restyle()

    def dispose(self) -> None:
        self.mode_view.dispose()


__all__ = ["VibrationDocument", "vibration_summary"]
