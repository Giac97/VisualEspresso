# SPDX-License-Identifier: GPL-3.0-or-later
"""Transport coefficients from BoltzTraP2 (M5 WP10): Seebeck coefficient, σ/τ, κe/τ and the power
factor against the chemical potential, one curve per temperature. Everything is per relaxation
time, and the document says so. Tests read ``plot.curves()`` and ``table``."""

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

from pwgui.core.workflow.transport_data import TransportData
from pwgui.gui.plots import Curve, CurvesPlot

QUANTITIES = [
    ("seebeck", "Seebeck coefficient S (µV/K)"),
    ("sigma", "Conductivity σ/τ (1/(Ω m s))"),
    ("kappa", "Electronic thermal conductivity κe/τ (W/(m K s))"),
    ("power", "Power factor S²σ/τ (W/(m K² s))"),
    ("n", "Carriers N (e/cell, positive: holes)"),
]
DIRECTIONS = [("mean", "Average"), ("0", "xx"), ("1", "yy"), ("2", "zz")]
COLUMNS = ["T (K)", "μ − E_F (eV)", "S (µV/K)", "σ/τ (1/(Ω m s))", "κe/τ (W/(m K s))"]


def transport_summary(data: TransportData) -> str:
    if data.mu_ev is None or data.temperatures is None:
        return data.error
    temps = ", ".join(f"{t:g}" for t in data.temperatures)
    return (
        f"Constant relaxation-time approximation: σ and κe are per τ, which BoltzTraP2 does not "
        f"compute  ·  T = {temps} K  ·  E_F = {data.fermi_ev:.3f} eV  ·  "
        f"μ from {data.mu_ev[0]:.2f} to {data.mu_ev[-1]:.2f} eV from E_F"
    )


class TransportDocument(QWidget):
    """The coefficients of one workflow."""

    def __init__(self, data: TransportData, workdir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data = data
        self.workdir = Path(workdir)
        title = QLabel(data.name, self)
        title.setProperty("role", "heading")
        self.summary = QLabel(transport_summary(data), self)
        self.summary.setWordWrap(True)
        self.quantity = QComboBox(self)
        for key, text in QUANTITIES:
            self.quantity.addItem(text, key)
        self.direction = QComboBox(self)
        for key, text in DIRECTIONS:
            self.direction.addItem(text, key)
        self.plot = CurvesPlot("Transport", "μ − E_F (eV)", "", self)
        self.table = QTableWidget(0, len(COLUMNS), self)
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setMaximumHeight(140)
        self._fill_table()
        self.quantity.currentIndexChanged.connect(self._draw)
        self.direction.currentIndexChanged.connect(self._draw)
        row = QHBoxLayout()
        row.addWidget(QLabel("Show", self))
        row.addWidget(self.quantity)
        row.addWidget(QLabel("Direction", self))
        row.addWidget(self.direction)
        row.addStretch(1)
        note = QLabel(
            "The table lists the values at charge neutrality (intrinsic μ); dope the material "
            "by reading the curves at the μ with the carrier count N you want.",
            self,
        )
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        column = QVBoxLayout(self)
        column.addWidget(title)
        column.addWidget(self.summary)
        column.addLayout(row)
        column.addWidget(self.plot, 1)
        column.addWidget(self.table)
        column.addWidget(note)
        self._draw()

    def current_key(self) -> str:
        return str(self.quantity.currentData())

    def values(self, key: str) -> np.ndarray | None:
        """(temperature, μ) array of ``key`` in the chosen direction (None: no data)."""
        d = self.data
        raw = {
            "seebeck": None if d.seebeck is None else d.seebeck * 1e6,
            "sigma": d.sigma,
            "kappa": d.kappa,
            "power": d.power_factor(),
        }
        if key == "n":
            return d.n
        array = raw.get(key)
        if array is None:
            return None
        axis = str(self.direction.currentData())
        return array.mean(axis=-1) if axis == "mean" else array[..., int(axis)]

    def _fill_table(self) -> None:
        d = self.data
        if d.temperatures is None or d.mu_ev is None or d.n is None:
            return
        assert d.seebeck is not None
        assert d.sigma is not None
        assert d.kappa is not None
        self.table.setRowCount(len(d.temperatures))
        for t, temperature in enumerate(d.temperatures):
            i = int(np.argmin(np.abs(d.n[t])))
            cells = [
                f"{temperature:g}",
                f"{d.mu_ev[i]:.3f}",
                f"{d.seebeck[t, i].mean() * 1e6:+.1f}",
                f"{d.sigma[t, i].mean():.3e}",
                f"{d.kappa[t, i].mean():.3e}",
            ]
            for c, text in enumerate(cells):
                self.table.setItem(t, c, QTableWidgetItem(text))

    def _draw(self) -> None:
        d = self.data
        values = self.values(self.current_key())
        if d.mu_ev is None or d.temperatures is None or values is None:
            self.plot.set_curves([])
            return
        self.plot.set_curves(
            [
                Curve(f"{temperature:g} K", d.mu_ev, values[t], color=t)
                for t, temperature in enumerate(d.temperatures)
            ]
        )

    def restyle(self) -> None:
        self.plot.restyle()


__all__ = ["TransportDocument", "transport_summary"]
