# SPDX-License-Identifier: GPL-3.0-or-later
"""Absorption with excitons from Yambo (M6 WP8): the spectrum with and without the electron-hole
interaction, the excitons and their binding energy. A view of ``core.workflow.bse_data``; tests
read ``plot`` and ``table``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Signal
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
    QVBoxLayout,
    QWidget,
)

from pwgui.core.qe.bse import BRIGHT
from pwgui.core.workflow.bse_data import BseData, bse_csv
from pwgui.gui.plots import Curve, CurvesPlot
from pwgui.gui.workers import run_in_background

#: excitons listed in the table
MAX_ROWS = 50


def bse_summary(data: BseData) -> str:
    if data.spectrum is None:
        return data.error
    parts = [f"Strongest absorption at {data.peak_ev:.2f} eV (without excitons "
             f"{data.peak_ip_ev:.2f} eV)"]  # fmt: skip
    if data.excitons is not None:
        parts.append(f"lowest exciton {data.excitons.lowest:.2f} eV")
        if data.excitons.lowest_bright is not None:
            parts.append(f"lowest bright one {data.excitons.lowest_bright:.2f} eV")
    if data.direct_gap_ev is not None:
        parts.append(f"direct G₀W₀ gap {data.direct_gap_ev:.2f} eV")
    if data.binding_ev is not None:
        parts.append(f"binding energy {1000 * data.binding_ev:.0f} meV")
    return "  ·  ".join(parts)


class BseDocument(QWidget):
    """The absorption spectrum of one workflow."""

    #: look at this exciton (1-based, by energy)
    exciton_requested = Signal(int)

    def __init__(self, data: BseData, workdir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data = data
        self.workdir = Path(workdir)
        title = QLabel(data.name, self)
        title.setProperty("role", "heading")
        self.summary = QLabel(bse_summary(data), self)
        self.summary.setWordWrap(True)
        slab = data.spectrum is not None and data.spectrum.quantity == "alpha"
        symbol, unit = ("α₂D", " (bohr)") if slab else ("ε", "")
        self.part = QComboBox(self)
        self.part.addItem(f"Im {symbol}{unit}: absorption", "imaginary")
        self.part.addItem(f"Re {symbol}{unit}", "real")
        self.part.currentIndexChanged.connect(self._draw)
        self.plot = CurvesPlot("Absorption", "Energy (eV)", f"{symbol}{unit}", self)
        self.table = QTableWidget(0, 3, self)
        self.table.setHorizontalHeaderLabels(["Exciton (eV)", "Relative strength", ""])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setMaximumHeight(200)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.cellDoubleClicked.connect(lambda row, _c: self.exciton_requested.emit(row + 1))
        note = QLabel(
            "Both curves use the G₀W₀ energies; “without excitons” leaves out the electron-hole "
            "interaction. Binding energies need a dense k-mesh: compare two before you trust one.",
            self,
        )
        note.setProperty("role", "muted")
        note.setWordWrap(True)
        self.notes = QLabel("\n".join(data.notes), self)
        self.notes.setProperty("role", "muted")
        self.notes.setWordWrap(True)
        self.notes.setVisible(bool(data.notes))
        self.export_button = QPushButton("Export CSV…", self)
        self.export_button.setEnabled(data.spectrum is not None)
        self.export_button.clicked.connect(self._export)
        self.exciton_button = QPushButton("Look at Exciton", self)
        self.exciton_button.setToolTip(
            "The bands and k-points the selected exciton is made of, and its electron around a hole"
        )
        self.exciton_button.setVisible(data.excitons is not None)
        self.exciton_button.clicked.connect(
            lambda: self.exciton_requested.emit(max(self.table.currentRow(), 0) + 1)
        )
        self.export_note = QLabel("", self)
        self.export_note.setProperty("role", "muted")
        show = QHBoxLayout()
        show.addWidget(QLabel("Show", self))
        show.addWidget(self.part)
        show.addStretch(1)
        row = QHBoxLayout()
        row.addWidget(self.exciton_button)
        row.addWidget(self.export_button)
        row.addWidget(self.export_note, 1)
        layout = QVBoxLayout(self)
        layout.addWidget(title)
        layout.addWidget(self.summary)
        layout.addLayout(show)
        layout.addWidget(self.plot, 1)
        layout.addWidget(note)
        layout.addWidget(self.table)
        layout.addWidget(self.notes)
        layout.addLayout(row)
        self._fill_table()
        self._draw()

    def _fill_table(self) -> None:
        excitons = self.data.excitons
        self.table.setVisible(excitons is not None)
        if excitons is None:
            return
        for energy, strength in list(zip(excitons.energies_ev, excitons.strengths, strict=True))[
            :MAX_ROWS
        ]:
            row = self.table.rowCount()
            self.table.insertRow(row)
            kind = "bright" if strength >= BRIGHT else "dark"
            for c, text in enumerate((f"{energy:.3f}", f"{strength:.2g}", kind)):
                self.table.setItem(row, c, QTableWidgetItem(text))

    def _draw(self) -> None:
        s = self.data.spectrum
        if s is None:
            self.plot.set_curves([])
            return
        part = str(self.part.currentData())
        full, plain = (s.imaginary, s.imaginary_ip) if part == "imaginary" else (s.real, s.real_ip)
        self.plot.set_curves(
            [
                Curve("With excitons", s.energies_ev, full, color=0),
                Curve("Without excitons", s.energies_ev, plain, color=None, dashed=True),
            ]
        )
        lowest = min(0.0, float(min(np.min(full), np.min(plain))))
        highest = float(max(np.max(full), np.max(plain)))
        self.plot.set_ranges(
            x=(float(s.energies_ev[0]), float(s.energies_ev[-1])),
            y=(1.05 * lowest, 1.05 * highest),
        )
        gap = self.data.direct_gap_ev
        self.plot.set_line("gap", gap, 90, "direct G₀W₀ gap")
        if gap is not None:
            self.plot.set_line_label_position("gap", 0.95)

    def ask_csv_path(self, name: str) -> str:
        """Where to save (tests patch this)."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", str(self.workdir / name), "CSV files (*.csv)"
        )
        return path

    def _export(self) -> None:
        path = self.ask_csv_path("absorption.csv")
        if not path:
            return
        target, text = Path(path), bse_csv(self.data)
        run_in_background(
            lambda: target.write_text(text, encoding="utf-8"),
            lambda _: self.export_note.setText(f"Wrote {target}"),
            lambda exc: self.export_note.setText(f"Error: cannot write {target}: {exc}"),
            self,
        )

    def restyle(self) -> None:
        self.plot.restyle()


__all__ = ["BseDocument", "bse_summary"]
