# SPDX-License-Identifier: GPL-3.0-or-later
"""TDDFPT spectra (M5 WP8): the absorption of a molecule (oscillator-strength density and the
polarizability's imaginary part along x, y, z) or the loss function and dielectric function of a
solid at q (EELS), as core ``load_tddfpt`` read them. Tests read ``plot.curves()``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from pwgui.core.workflow.tddfpt_data import TddfptData
from pwgui.gui.plots import Curve, CurvesPlot
from pwgui.units import HA_EV

MOLECULE = [
    ("strength", "Oscillator strength S(ω)"),
    ("alpha", "Im α(ω) (bohr³), mean of x, y, z"),
    ("alpha_re", "Re α(ω) (bohr³), mean of x, y, z"),
]
EELS = [
    ("loss", "Loss function −Im(1/ε)"),
    ("eps1", "ε₁: real part"),
    ("eps2", "ε₂: imaginary part"),
]


def tddfpt_summary(data: TddfptData) -> str:
    if data.energies_ev is None:
        return data.error
    span = f"0–{data.energies_ev[-1]:g} eV"
    if data.mode == "eels" and data.q is not None:
        q = ", ".join(f"{x:g}" for x in data.q)
        return f"Electron energy loss at q = ({q}) 2π/a  ·  {span}"
    return f"Linear-response (Lanczos) absorption  ·  {span}"


class TddfptDocument(QWidget):
    """The spectra of one workflow."""

    def __init__(self, data: TddfptData, workdir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data = data
        self.workdir = Path(workdir)
        title = QLabel(data.name, self)
        title.setProperty("role", "heading")
        self.summary = QLabel(tddfpt_summary(data), self)
        self.summary.setWordWrap(True)
        self.quantity = QComboBox(self)
        for key, text in EELS if data.mode == "eels" else MOLECULE:
            self.quantity.addItem(text, key)
        self.plot = CurvesPlot("Spectrum", "Energy (eV)", "", self)
        self.quantity.currentIndexChanged.connect(self._draw)
        row = QHBoxLayout()
        row.addWidget(QLabel("Show", self))
        row.addWidget(self.quantity)
        row.addStretch(1)
        column = QVBoxLayout(self)
        column.addWidget(title)
        column.addWidget(self.summary)
        column.addLayout(row)
        column.addWidget(self.plot, 1)
        self._draw()

    def current_key(self) -> str:
        return str(self.quantity.currentData())

    def values(self, key: str) -> dict[str, np.ndarray]:
        """The curves of ``key`` by label."""
        d = self.data
        if d.energies_ev is None:
            return {}
        if key == "strength" and d.strength is not None:
            return {"S": d.strength}
        if key in ("alpha", "alpha_re") and d.chi_re is not None and d.chi_im is not None:
            chi = d.chi_im if key == "alpha" else d.chi_re
            diag = np.einsum("wii->wi", chi) * HA_EV  # e²a₀²/eV → bohr³
            return {"mean": diag.mean(axis=1), **{a: diag[:, i] for i, a in enumerate("xyz")}}
        for name in ("loss", "eps1", "eps2"):
            if key == name and (v := getattr(d, name)) is not None:
                return {name: v}
        return {}

    def _draw(self) -> None:
        energies = self.data.energies_ev
        curves = self.values(self.current_key())
        if energies is None or not curves:
            self.plot.set_curves([])
            return
        self.plot.set_curves(
            [Curve(label, energies, v, color=i) for i, (label, v) in enumerate(curves.items())]
        )

    def restyle(self) -> None:
        self.plot.restyle()


__all__ = ["TddfptDocument", "tddfpt_summary"]
