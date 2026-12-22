# SPDX-License-Identifier: GPL-3.0-or-later
"""Wannier functions from Wannier90 (M5 WP7): the functions' centres and spreads (table and 3D
view), the spread's convergence, and the interpolated bands over the DFT bands with their
deviation, as core ``load_wannier`` read them. Tests read ``band_plot.curves()`` and
``spread_plot.series()``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.workflow.wannier_data import WannierData
from pwgui.gui.plots import Curve, CurvesPlot, SeriesPlot
from pwgui.gui.viewer3d.structure_view import StructureView

RIGHT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter


def wannier_summary(data: WannierData) -> str:
    s = data.summary
    omega = s.get("omega", {})
    parts = [
        f"{s['n_wann']} Wannier functions",
        f"total spread {s['total_spread']:.3f} Å²",
        f"largest {s['max_spread']:.3f} Å²",
        f"{s['iterations']} iterations",
    ]
    if omega:
        parts.append(
            "Ω = "
            + " + ".join(f"{omega[k]:.3f} ({k.upper()})" for k in ("i", "d", "od") if k in omega)
        )
    return "  ·  ".join(parts)


def deviation_text(data: WannierData) -> str:
    dev = data.deviation
    if dev is None:
        return data.deviation_error
    window = (
        "all bands"
        if dev.window_max_ev is None
        else f"bands below the frozen window's top, {dev.window_max_ev:.2f} eV"
    )
    return (
        f"Interpolated vs DFT bands ({window}, {dev.bands} bands): largest deviation "
        f"{dev.max_ev * 1000:.1f} meV, rms {dev.rms_ev * 1000:.1f} meV"
    )


class WannierDocument(QWidget):
    """The Wannier functions of one workflow. Call :meth:`dispose` before discarding it."""

    def __init__(self, data: WannierData, workdir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data = data
        self.workdir = Path(workdir)
        title = QLabel(data.name, self)
        title.setProperty("role", "heading")
        self.summary = QLabel(wannier_summary(data), self)
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.deviation = QLabel(deviation_text(data), self)
        self.deviation.setWordWrap(True)
        self.deviation.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        if data.deviation is None and data.deviation_error:
            self.deviation.setText(f"Warning: {data.deviation_error}")
            self.deviation.setProperty("role", "issue-warning")

        self.table = QTableWidget(0, 5, self)
        self.table.setHorizontalHeaderLabels(["#", "x (Å)", "y (Å)", "z (Å)", "Spread (Å²)"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        centres, spreads = data.centres, data.spreads
        self.table.setRowCount(len(spreads))
        for r, (c, s) in enumerate(zip(centres, spreads, strict=True)):
            for col, text in enumerate([str(r + 1), *(f"{x:.4f}" for x in c), f"{s:.4f}"]):
                item = QTableWidgetItem(text)
                item.setTextAlignment(RIGHT)
                self.table.setItem(r, col, item)

        self.spread_plot = SeriesPlot("Spread", "Iteration", "Total spread (Å²)", parent=self)
        arrays = data.arrays or {}
        self.spread_plot.set_series(
            [float(i) for i in arrays.get("iterations", [])],
            [float(v) for v in arrays.get("omega_history", [])],
        )

        self.band_plot = CurvesPlot("Bands", "", "Energy (eV)", self)
        self._draw_bands()

        self.view = StructureView(data.structure.to_ase(), self)
        self.view.setAccessibleName("Wannier centres")
        self.view.set_centres(centres if len(centres) else None)

        right = QSplitter(Qt.Orientation.Vertical, self)
        right.addWidget(self.band_plot)
        right.addWidget(self.spread_plot)
        left = QSplitter(Qt.Orientation.Vertical, self)
        left.addWidget(self.view)
        left.addWidget(self.table)
        body = QSplitter(Qt.Orientation.Horizontal, self)
        body.addWidget(left)
        body.addWidget(right)
        body.setStretchFactor(1, 1)
        column = QVBoxLayout(self)
        column.addWidget(title)
        column.addWidget(self.summary)
        column.addWidget(self.deviation)
        column.addWidget(body, 1)

    def _draw_bands(self) -> None:
        arrays = self.data.arrays or {}
        energies = np.asarray(arrays.get("band_energies_ev", []), dtype=float)
        if energies.size == 0:
            self.band_plot.set_curves([])
            return
        x = np.asarray(arrays["band_distances"], dtype=float)
        curves = [
            Curve("Wannier", x, energies[:, i], color=0, legend=(i == 0))
            for i in range(energies.shape[1])
        ]
        dft = self.data.dft_energies_ev
        if dft is not None and dft.shape[0] == len(x):
            curves += [
                Curve("DFT", x, dft[:, i], color=1, dashed=True, legend=(i == 0))
                for i in range(min(dft.shape[1], energies.shape[1]))
            ]
        self.band_plot.set_curves(curves)
        ticks = [(float(d), str(name)) for name, d in arrays.get("band_ticks", [])]
        self.band_plot.set_x_ticks(ticks)

    def restyle(self) -> None:
        self.spread_plot.restyle()
        self.band_plot.restyle()

    def dispose(self) -> None:
        self.view.dispose()


__all__ = ["WannierDocument", "deviation_text", "wannier_summary"]
