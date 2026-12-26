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
    QDoubleSpinBox,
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

from pwgui.core.workflow.conductivity import ConductivityData
from pwgui.core.workflow.figure_of_merit import figure_of_merit, lattice_at, load_lattice
from pwgui.core.workflow.transport_data import TransportData
from pwgui.gui.plots import Curve, CurvesPlot
from pwgui.gui.workers import run_in_background

QUANTITIES = [
    ("seebeck", "Seebeck coefficient S (µV/K)"),
    ("sigma", "Conductivity σ/τ (1/(Ω m s))"),
    ("kappa", "Electronic thermal conductivity κe/τ (W/(m K s))"),
    ("power", "Power factor S²σ/τ (W/(m K² s))"),
    ("n", "Carriers N (e/cell, positive: holes)"),
    ("zt", "Figure of merit ZT"),
]
#: assumptions that ZT starts from; both are the user's to replace
DEFAULT_TAU_FS = 10.0
DEFAULT_LATTICE = 1.0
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
        self.study: np.ndarray | None = None  # lattice conductivity (temperature, 3)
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
        self.tau = QDoubleSpinBox(self)
        self.tau.setRange(0.01, 100000)
        self.tau.setDecimals(2)
        self.tau.setValue(DEFAULT_TAU_FS)
        self.tau.setSuffix(" fs")
        self.tau.setToolTip("Relaxation time of the carriers: an assumption, for ZT only")
        self.lattice = QDoubleSpinBox(self)
        self.lattice.setRange(0, 10000)
        self.lattice.setDecimals(3)
        self.lattice.setValue(DEFAULT_LATTICE)
        self.lattice.setSuffix(" W/(m·K)")
        self.lattice_button = QPushButton("From Study…", self)
        self.lattice_button.setToolTip(
            "Take the lattice conductivity at each temperature from a finished thermal "
            "conductivity study"
        )
        self.lattice_text = QLabel(self)
        self.lattice_text.setProperty("role", "muted")
        self.zt_row = QWidget(self)
        merit = QHBoxLayout(self.zt_row)
        merit.setContentsMargins(0, 0, 0, 0)
        for widget in (
            QLabel("Relaxation time", self),
            self.tau,
            QLabel("Lattice conductivity", self),
            self.lattice,
            self.lattice_button,
            self.lattice_text,
        ):
            merit.addWidget(widget)
        merit.addStretch(1)
        self.tau.valueChanged.connect(self._draw)
        self.lattice.valueChanged.connect(self._use_number)
        self.lattice_button.clicked.connect(self.use_study)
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
        column.addWidget(self.zt_row)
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
        if key == "zt" and d.sigma is not None:
            fixed = self.lattice.value()
            raw["zt"] = figure_of_merit(
                d, self.tau.value() * 1e-15, fixed if self.study is None else self.study
            )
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

    def _use_number(self) -> None:
        self.study = None
        self.lattice_text.setText("")
        self._draw()

    def ask_study(self) -> str:
        """The directory of a thermal conductivity study (tests patch this)."""
        return QFileDialog.getExistingDirectory(
            self, "Folder of a thermal conductivity study", str(self.workdir.parent)
        )

    def use_study(self) -> None:
        folder = self.ask_study()
        temperatures = self.data.temperatures
        if not folder or temperatures is None:
            return
        self.lattice_button.setEnabled(False)
        self.lattice_text.setText("Reading…")

        def done(data: ConductivityData) -> None:
            self.lattice_button.setEnabled(True)
            assert data.result is not None
            self.study = lattice_at(data.result, temperatures)
            self.lattice_text.setText(f"from {data.name}")
            self._draw()

        def failed(exc: BaseException) -> None:
            self.lattice_button.setEnabled(True)
            self.lattice_text.setText(str(exc))

        run_in_background(lambda: load_lattice(folder, self.workdir), done, failed, self)

    def _draw(self) -> None:
        self.zt_row.setVisible(self.current_key() == "zt")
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
