# SPDX-License-Identifier: GPL-3.0-or-later
"""Carrier mobilities from EPW (M6 WP9) against temperature. A view of
``core.workflow.mobility_data``; tests read ``plot`` and ``table``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (
    QAbstractItemView,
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

from pwgui.core.workflow.mobility_data import MobilityData, mobility_csv
from pwgui.gui.plots import Curve, CurvesPlot
from pwgui.gui.workers import run_in_background

_NAMES = {"electrons": "Electrons", "holes": "Holes"}


_LABELLED = 3


def _number(value: float) -> str:
    return f"{value:.0f}" if abs(value) >= 1000 else f"{value:.4g}"


def mobility_summary(data: MobilityData) -> str:
    if not data.carriers:
        return data.error
    parts = [
        f"{_NAMES[m.carrier]} {_number(m.average[0])} cm²/Vs at {m.temperatures[0]:g} K"
        for m in data.carriers
    ]
    if data.impurities_cm3:
        parts.append(f"with {data.impurities_cm3:.3g} ionized impurities per cm³")
    if data.fine_mesh is not None:
        parts.append("fine mesh " + "×".join(str(n) for n in data.fine_mesh))
    return "  ·  ".join(parts)


class MobilityDocument(QWidget):
    """The mobilities of one workflow."""

    def __init__(self, data: MobilityData, workdir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data = data
        self.workdir = Path(workdir)
        title = QLabel(data.name, self)
        title.setProperty("role", "heading")
        self.summary = QLabel(mobility_summary(data), self)
        self.summary.setWordWrap(True)
        self.plot = CurvesPlot("Mobility", "Temperature (K)", "Mobility (cm²/Vs)", self)
        self.hall = any(m.hall_factor is not None for m in data.carriers)
        headers = ["Carrier", "T (K)", "Mobility", "SERTA", "xx", "yy", "zz"]
        if self.hall:
            headers += ["Hall factor", "Hall mobility"]
        self.table = QTableWidget(0, len(headers), self)
        self.table.setHorizontalHeaderLabels(headers)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setMaximumHeight(240)
        limits = "limited by phonons only: defects and impurities lower real mobilities."
        if data.impurities_cm3:
            limits = "limited by phonons and ionized impurities."
        note = QLabel(
            f"In cm²/Vs, averaged over directions, {limits} SERTA is the relaxation time "
            "approximation. "
            "Mobilities converge slowly with the fine mesh: compare two before you trust one.",
            self,
        )
        note.setProperty("role", "muted")
        note.setWordWrap(True)
        self.notes = QLabel("\n".join(f"Warning: {note}" for note in data.notes), self)
        self.notes.setProperty("role", "issue-warning")
        self.notes.setWordWrap(True)
        self.notes.setVisible(bool(data.notes))
        self.export_button = QPushButton("Export CSV…", self)
        self.export_button.setEnabled(bool(data.carriers))
        self.export_button.clicked.connect(self._export)
        self.export_note = QLabel("", self)
        self.export_note.setProperty("role", "muted")
        row = QHBoxLayout()
        row.addWidget(self.export_button)
        row.addWidget(self.export_note, 1)
        layout = QVBoxLayout(self)
        layout.addWidget(title)
        layout.addWidget(self.summary)
        layout.addWidget(self.plot, 1)
        layout.addWidget(note)
        layout.addWidget(self.table)
        layout.addWidget(self.notes)
        layout.addLayout(row)
        self._fill_table()
        self._draw()

    def _fill_table(self) -> None:
        for m in self.data.carriers:
            for i, t in enumerate(m.temperatures):
                row = self.table.rowCount()
                self.table.insertRow(row)
                values = [m.average[i], m.average_serta[i], *np.diag(m.bte[i])]
                texts = [_NAMES[m.carrier], f"{t:g}", *(_number(v) for v in values)]
                if m.hall_factor is not None and m.hall_mobility is not None:
                    texts += [f"{m.hall_factor[i]:.3g}", _number(m.hall_mobility[i])]
                for c, text in enumerate(texts):
                    self.table.setItem(row, c, QTableWidgetItem(text))

    def _draw(self) -> None:
        curves = []
        for color, m in enumerate(self.data.carriers):
            name = _NAMES[m.carrier]
            curves.append(Curve(name, m.temperatures, m.average, color=color))
            curves.append(
                Curve(f"{name} (SERTA)", m.temperatures, m.average_serta, color=color, dashed=True)
            )
            if m.hall_mobility is not None:
                curves.append(
                    Curve(f"{name} (Hall)", m.temperatures, m.hall_mobility, color=color + 2)
                )
        self.plot.set_curves(curves)
        if curves:
            # the numbers of a scan are in the table: beside its points they would overlap
            few = max(len(m.temperatures) for m in self.data.carriers) <= _LABELLED
            for m in self.data.carriers:  # one temperature is no line
                spots = [(float(t), float(v)) for t, v in
                         zip(m.temperatures, m.average, strict=True)]  # fmt: skip
                self.plot.set_points(
                    m.carrier, spots, [_number(v) if few else "" for _, v in spots]
                )
            ts = [float(t) for m in self.data.carriers for t in m.temperatures]
            top = max(float(np.max(c.ys)) for c in curves)
            pad = max(20.0, 0.05 * (max(ts) - min(ts)))
            self.plot.set_ranges(x=(min(ts) - pad, max(ts) + pad), y=(0.0, 1.1 * top))

    def ask_csv_path(self, name: str) -> str:
        """Where to save (tests patch this)."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", str(self.workdir / name), "CSV files (*.csv)"
        )
        return path

    def _export(self) -> None:
        path = self.ask_csv_path("mobility.csv")
        if not path:
            return
        target, text = Path(path), mobility_csv(self.data)
        run_in_background(
            lambda: target.write_text(text, encoding="utf-8"),
            lambda _: self.export_note.setText(f"Wrote {target}"),
            lambda exc: self.export_note.setText(f"Error: cannot write {target}: {exc}"),
            self,
        )

    def restyle(self) -> None:
        self.plot.restyle()


__all__ = ["MobilityDocument", "mobility_summary"]
