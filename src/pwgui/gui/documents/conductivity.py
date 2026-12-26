# SPDX-License-Identifier: GPL-3.0-or-later
"""Lattice thermal conductivity (M9 WP2): a view of core ``ConductivityData``. Other meshes and
methods are computed in the background, in a process of their own. Tests read ``data``, ``plot``,
``path_plot``, ``table``, ``notes``."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.workflow.conductivity import (
    ConductivityData,
    ConductivitySettings,
    conductivity_csv,
    load_apart,
)
from pwgui.gui.plots import Curve, CurvesPlot
from pwgui.gui.workers import run_in_background

COLUMNS = ["T (K)", "Average", "xx", "yy", "zz", "yz", "xz", "xy"]
ROOM_TEMPERATURE = 300.0
METHODS = [
    ("Relaxation-time approximation", "rta"),
    ("Exact solution (slower)", "exact"),
]


def conductivity_summary(data: ConductivityData) -> str:
    cells = "×".join(map(str, data.supercell))
    parts = [f"{data.runs} runs of {cells} cells (phono3py)"]
    r = data.result
    if r is None:
        return "  ·  ".join([*parts, f"No conductivity: {data.error}"])
    i = r.at(ROOM_TEMPERATURE)
    parts.append(f"at {r.temperatures[i]:g} K: κ = {r.average[i]:.4g} W/(m·K)")
    parts.append(f"{'×'.join(map(str, r.mesh))} q-points")
    return "  ·  ".join(parts)


class ConductivityDocument(QWidget):
    def __init__(
        self,
        data: ConductivityData,
        workdir: Path,
        parent: QWidget | None = None,
        load: Callable[..., ConductivityData] = load_apart,
    ) -> None:
        super().__init__(parent)
        self.data = data
        self.workdir = Path(workdir)
        self._load = load
        self.busy = False
        self._closed = False
        title = QLabel(data.name, self)
        title.setProperty("role", "heading")
        self.summary = QLabel(self)
        self.summary.setWordWrap(True)
        self.notes = QLabel(self)
        self.notes.setWordWrap(True)
        self.notes.setProperty("role", "issue-warning")
        self.mesh = tuple(QSpinBox(self) for _ in range(3))
        self.method = QComboBox(self)
        for text, key in METHODS:
            self.method.addItem(text, key)
        self.isotopes = QCheckBox("Isotopes", self)
        self.isotopes.setToolTip("Scattering by the natural mixture of isotopes")
        self.compute_button = QPushButton("Compute", self)
        self.compute_button.clicked.connect(self.recompute)
        self.csv_button = QPushButton("Export CSV…", self)
        self.csv_button.clicked.connect(self.export_csv)
        row = QHBoxLayout()
        row.addWidget(QLabel("q-points", self))
        for axis, box in zip("abc", self.mesh, strict=True):
            box.setRange(1, 99)
            box.setAccessibleName(f"q-points along {axis}")
            row.addWidget(box)
        row.addWidget(self.method)
        row.addWidget(self.isotopes)
        row.addWidget(self.compute_button)
        row.addStretch(1)
        row.addWidget(self.csv_button)
        self.plot = CurvesPlot(
            "Lattice thermal conductivity", "Temperature (K)", "κ (W/(m·K))", self
        )
        self.path_plot = CurvesPlot(
            "Conductivity of the phonons with mean free paths up to a length",
            "log₁₀ of the mean free path (nm)",
            "κ (W/(m·K))",
            self,
        )
        self.table = QTableWidget(0, len(COLUMNS), self)
        self.table.setAccessibleName("Conductivity against temperature, W/(m·K)")
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        first = QWidget(self)
        column = QVBoxLayout(first)
        column.addWidget(self.plot, 1)
        column.addWidget(self.table, 1)
        self.tabs = QTabWidget(self)
        self.tabs.addTab(first, "Against Temperature")
        self.tabs.addTab(self.path_plot, "Mean Free Paths")
        column = QVBoxLayout(self)
        column.addWidget(title)
        column.addWidget(self.summary)
        column.addWidget(self.notes)
        column.addLayout(row)
        column.addWidget(self.tabs, 1)
        self.show_data(data)

    def show_data(self, data: ConductivityData) -> None:
        self.data = data
        self.summary.setText(conductivity_summary(data))
        self.notes.setText("\n".join(f"Warning: {n}" for n in data.notes))
        self.notes.setVisible(bool(data.notes))
        self.method.setCurrentIndex(self.method.findData(data.settings.method))
        self.isotopes.setChecked(data.settings.isotopes)
        result = data.result
        self.csv_button.setEnabled(result is not None)
        self.table.setRowCount(0 if result is None else len(result.temperatures))
        if result is None:
            self.plot.set_curves([])
            self.path_plot.set_curves([])
            return
        for box, n in zip(self.mesh, result.mesh, strict=True):
            box.setValue(n)
        t = result.temperatures
        curves = [Curve("average", t, result.average)]
        spread = float(np.max(np.ptp(result.tensor[:, :3], axis=1)))
        if spread > 0.01 * float(np.max(result.average)):
            curves += [Curve(n, t, result.tensor[:, k]) for k, n in enumerate(("xx", "yy", "zz"))]
        self.plot.set_curves(curves)
        shown = []
        for wanted in (ROOM_TEMPERATURE, 600.0):
            i = result.at(wanted)
            paths, total = result.cumulative(i)
            if len(paths):
                shown.append(Curve(f"{t[i]:g} K", np.log10(paths), total))
        self.path_plot.set_curves(shown)
        for r, (temperature, mean, row) in enumerate(
            zip(t, result.average, result.tensor, strict=True)
        ):
            cells = [f"{temperature:g}", *(f"{x:.4g}" for x in (mean, *row.round(6)))]
            for c, text in enumerate(cells):
                self.table.setItem(r, c, QTableWidgetItem(text))

    def settings(self) -> ConductivitySettings:
        a, b, c = (box.value() for box in self.mesh)
        exact = self.method.currentData() == "exact"
        return ConductivitySettings(
            (a, b, c), "exact" if exact else "rta", self.isotopes.isChecked()
        )

    def recompute(self) -> None:
        """The conductivity with the settings of the fields, in the background."""
        if self.busy:
            return
        self._set_busy(True)
        settings = self.settings()

        def done(data: ConductivityData) -> None:
            self._set_busy(False)
            self.show_data(data)

        def failed(exc: BaseException) -> None:
            self._set_busy(False)
            self.summary.setText(str(exc))

        run_in_background(
            lambda: self._load(self.workdir, settings, lambda: self._closed), done, failed, self
        )

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.compute_button.setEnabled(not busy)
        self.compute_button.setText("Computing…" if busy else "Compute")

    def _stop(self) -> None:
        self._closed = True  # ends a computation nobody waits for

    def dispose(self) -> None:
        self._stop()

    def ask_csv(self) -> str:
        """Where to write the table (tests patch this)."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", str(self.workdir / "conductivity.csv"), "CSV files (*.csv)"
        )
        return path

    def export_csv(self) -> None:
        path = self.ask_csv() if self.data.result is not None else ""
        if not path or self.data.result is None:
            return
        try:
            Path(path).write_text(conductivity_csv(self.data.result), encoding="utf-8")
        except OSError as exc:
            self.summary.setText(f"Error: cannot write {path}: {exc}")

    def restyle(self) -> None:
        self.plot.restyle()
        self.path_plot.restyle()


__all__ = ["ConductivityDocument", "conductivity_summary"]
