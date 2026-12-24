# SPDX-License-Identifier: GPL-3.0-or-later
"""Optical spectra from epsilon.x (M5 WP8): ε₁, ε₂, the loss function or the integrated ε₂ along
x, y and z, as core ``load_optics`` read them. Tests read ``plot.curves()`` and ``table``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.workflow.optics_data import OpticsData
from pwgui.gui.plots import Curve, CurvesPlot

QUANTITIES = [
    ("eps1", "ε₁: real part"),
    ("eps2", "ε₂: imaginary part (absorption)"),
    ("loss", "Loss function −Im(1/ε)"),
    ("ieps", "ε₁ on the imaginary axis"),
]
AXES = ("x", "y", "z")


def optics_summary(data: OpticsData) -> str:
    if data.energies_ev is None or data.static is None:
        return data.error
    mean = float(data.static.mean())
    kind = "metal (intraband terms included)" if data.metal else "insulator"
    return (
        f"Independent-particle spectra, {kind}  ·  ε₁(0) = {mean:.3f}  ·  "
        f"0–{data.energies_ev[-1]:g} eV"
    )


class OpticsDocument(QWidget):
    """ε(ω) of one workflow."""

    def __init__(self, data: OpticsData, workdir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data = data
        self.workdir = Path(workdir)
        title = QLabel(data.name, self)
        title.setProperty("role", "heading")
        self.summary = QLabel(optics_summary(data), self)
        self.summary.setWordWrap(True)
        self.note = QLabel(data.note, self)
        self.note.setWordWrap(True)
        self.note.setProperty("role", "muted")
        self.note.setVisible(bool(data.note))
        self.quantity = QComboBox(self)
        for key, text in QUANTITIES:
            self.quantity.addItem(text, key)
        self.plot = CurvesPlot("Spectrum", "Energy (eV)", "", self)
        self.table = QTableWidget(0, 4, self)
        self.table.setHorizontalHeaderLabels(["", "x", "y", "z"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._fill_table()
        self.quantity.currentIndexChanged.connect(self._draw)
        row = QHBoxLayout()
        row.addWidget(QLabel("Show", self))
        row.addWidget(self.quantity)
        row.addStretch(1)
        column = QVBoxLayout(self)
        column.addWidget(title)
        column.addWidget(self.summary)
        column.addWidget(self.note)
        column.addLayout(row)
        column.addWidget(self.plot, 1)
        column.addWidget(self.table)
        self._draw()

    def _fill_table(self) -> None:
        data = self.data
        if data.eps1 is None or data.eps2 is None or data.energies_ev is None:
            return
        rows = [("ε₁(0)", data.eps1[0])]
        peak = [int(np.argmax(data.eps2[:, a])) for a in range(3)]
        rows.append(("ε₂ peak (eV)", [float(data.energies_ev[i]) for i in peak]))
        rows.append(("ε₂ at the peak", [float(data.eps2[i, a]) for a, i in enumerate(peak)]))
        self.table.setRowCount(len(rows))
        for r, (name, values) in enumerate(rows):
            self.table.setItem(r, 0, QTableWidgetItem(name))
            for c, v in enumerate(values):
                self.table.setItem(r, c + 1, QTableWidgetItem(f"{float(v):.4f}"))

    def current_key(self) -> str:
        return str(self.quantity.currentData())

    def _draw(self) -> None:
        data = self.data
        key = self.current_key()
        values = getattr(data, key)
        if data.energies_ev is None or values is None:
            self.plot.set_curves([])
            return
        self.plot.set_curves(
            [Curve(a, data.energies_ev, values[:, i], color=i) for i, a in enumerate(AXES)]
        )

    def restyle(self) -> None:
        self.plot.restyle()


__all__ = ["OpticsDocument", "optics_summary"]
