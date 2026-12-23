# SPDX-License-Identifier: GPL-3.0-or-later
"""Superconductivity from EPW (M6 WP13): α²F, λ and Tc for a chosen μ*, and the gap against
temperature. A view of ``core.workflow.supercond_data``; tests read ``spectrum_plot``, ``gap_plot``,
``table`` and ``summary``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (
    QAbstractItemView,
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

from pwgui.core.workflow.supercond_data import SupercondData, supercond_csv
from pwgui.gui.plots import Curve, CurvesPlot
from pwgui.gui.workers import run_in_background

#: of the plots above their curves, for the legend
_HEADROOM = 1.45


def supercond_summary(data: SupercondData) -> str:
    """What does not depend on the μ* chosen in the document."""
    if data.spectrum is None:
        return data.error
    parts = [f"λ = {data.spectrum.coupling:.3f}", f"N(E_F) = {data.dos:.3g} states/spin/eV/cell"]
    if data.tc:
        parts.append(f"Tc = {data.tc:.3g} K (isotropic Eliashberg equation, μ* = {data.muc:g})")
    if data.closing is not None:
        low, high = data.closing
        where = f"between {low:.3g} and {high:.3g} K" if high is not None else f"above {low:.3g} K"
        parts.append(f"the {data.mode} gap closes {where}")
    if data.gap_ratio is not None:
        parts.append(f"2Δ/k_BTc = {data.gap_ratio:.3g} (weak coupling: 3.53)")
    if data.k_mesh is not None and data.q_mesh is not None:
        k, q = ("×".join(str(n) for n in mesh) for mesh in (data.k_mesh, data.q_mesh))
        parts.append(f"fine meshes {k} k, {q} q")
    return "  ·  ".join(parts)


class SupercondDocument(QWidget):
    """The Eliashberg function and the gap of one workflow."""

    def __init__(self, data: SupercondData, workdir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data = data
        self.workdir = Path(workdir)
        title = QLabel(data.name, self)
        title.setProperty("role", "heading")
        self.summary = QLabel(supercond_summary(data), self)
        self.summary.setWordWrap(True)
        self.muc = QDoubleSpinBox(self)
        self.muc.setRange(0.0, 0.5)
        self.muc.setSingleStep(0.01)
        self.muc.setDecimals(3)
        self.muc.setValue(data.muc)
        self.muc.setAccessibleName("Coulomb pseudopotential")
        self.muc.setToolTip(
            "Applied to α²F at once. The equations below keep the μ* they were solved with: retry "
            "the workflow with another one to solve them again."
        )
        self.estimate = QLabel("", self)
        self.spectrum_plot = CurvesPlot("Eliashberg function", "Energy (meV)", "α²F, λ", self)
        self.gap_plot = CurvesPlot("Gap", "Temperature (K)", "Gap (meV)", self)
        self.table = QTableWidget(0, 6, self)
        self.table.setHorizontalHeaderLabels(
            ["T (K)", "Eigenvalue", "Gap (meV)", "Lowest", "Highest", "Free energy (meV)"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setMaximumHeight(220)
        note = QLabel(
            "λ(ω) sums α²F up to ω. Tc is where the largest eigenvalue of the linearized equation "
            "is 1. μ* is an assumption (usually 0.10 to 0.16), and Tc depends strongly on it. λ "
            "converges slowly with the fine meshes: compare two before you trust one.",
            self,
        )
        note.setProperty("role", "muted")
        note.setWordWrap(True)
        self.notes = QLabel("\n".join(f"Warning: {text}" for text in data.notes), self)
        self.notes.setProperty("role", "issue-warning")
        self.notes.setWordWrap(True)
        self.notes.setVisible(bool(data.notes))
        self.export_button = QPushButton("Export CSV…", self)
        self.export_button.setEnabled(data.spectrum is not None)
        self.export_button.clicked.connect(self._export)
        self.export_note = QLabel("", self)
        self.export_note.setProperty("role", "muted")
        estimate = QHBoxLayout()
        label = QLabel("Coulomb pseudopotential &μ*", self)
        label.setBuddy(self.muc)
        estimate.addWidget(label)
        estimate.addWidget(self.muc)
        estimate.addWidget(self.estimate, 1)
        plots = QHBoxLayout()
        plots.addWidget(self.spectrum_plot, 1)
        plots.addWidget(self.gap_plot, 1)
        row = QHBoxLayout()
        row.addWidget(self.export_button)
        row.addWidget(self.export_note, 1)
        layout = QVBoxLayout(self)
        layout.addWidget(title)
        layout.addWidget(self.summary)
        layout.addLayout(estimate)
        layout.addLayout(plots, 1)
        layout.addWidget(note)
        layout.addWidget(self.table)
        layout.addWidget(self.notes)
        layout.addLayout(row)
        self._fill_table()
        self._draw()
        self.muc.valueChanged.connect(self._show_estimate)
        self._show_estimate()

    def _show_estimate(self) -> None:
        found = self.data.estimate(self.muc.value())
        if found is None:
            self.estimate.setText("")
        elif found.allen_dynes <= 0:
            self.estimate.setText("No superconductivity: μ* outweighs λ.")
        else:
            self.estimate.setText(
                f"Tc = {found.allen_dynes:.3g} K (Allen–Dynes), {found.mcmillan:.3g} K (McMillan)"
                f"  ·  ω_log = {found.omega_log_mev:.3g} meV"
            )

    def _fill_table(self) -> None:
        """The gaps, then the eigenvalues."""
        rows: list[tuple[float, list[str]]] = []
        for g in self.data.gaps:
            mark = "" if g.converged else " (not converged)"
            values = [f"{v:.4g}" for v in (g.lowest, g.highest)]
            rows.append((g.temperature, ["", f"{g.gap:.4g}{mark}", *values, f"{g.free_energy:g}"]))
        if self.data.eigenvalues is not None:
            found = self.data.eigenvalues
            for t, value in zip(found.temperatures, found.values, strict=True):
                rows.append((float(t), [f"{value:.4f}", "", "", "", ""]))
        for t, texts in rows:
            row = self.table.rowCount()
            self.table.insertRow(row)
            for c, text in enumerate([f"{t:.4g}", *texts]):
                self.table.setItem(row, c, QTableWidgetItem(text))

    def _draw(self) -> None:
        s = self.data.spectrum
        if s is not None:
            self.spectrum_plot.set_curves(
                [
                    Curve("α²F", s.energies_mev, s.a2f, color=0),
                    Curve("λ(ω)", s.energies_mev, s.cumulative, color=1, dashed=True),
                ]
            )
            top = max(float(np.max(s.a2f)), float(np.max(s.cumulative)), 1e-3)
            self.spectrum_plot.set_ranges(
                x=(0.0, float(s.energies_mev[-1])), y=(0.0, _HEADROOM * top)
            )
        gaps = [g for g in self.data.gaps if g.converged]
        self.gap_plot.setVisible(bool(gaps))
        if not gaps:
            return
        ts = [g.temperature for g in gaps]
        if self.data.mode == "anisotropic":
            curves = [
                Curve("Highest", ts, [g.highest for g in gaps], color=0),
                Curve("Average", ts, [g.gap for g in gaps], color=1, dashed=True),
                Curve("Lowest", ts, [g.lowest for g in gaps], color=2),
            ]
        else:
            curves = [Curve("Gap", ts, [g.gap for g in gaps], color=0)]
        self.gap_plot.set_curves(curves)
        for curve in curves:  # one temperature is no line
            points = [(float(t), float(v)) for t, v in zip(curve.xs, curve.ys, strict=True)]
            self.gap_plot.set_points(curve.name, points, [""] * len(points))
        right = max(*ts, self.data.tc or 0.0)
        if self.data.tc:
            self.gap_plot.set_line("tc", self.data.tc, 90, "Tc (isotropic)")
        self.gap_plot.set_ranges(
            x=(0.0, 1.05 * right), y=(0.0, _HEADROOM * max(g.highest for g in gaps))
        )

    def ask_csv_path(self, name: str) -> str:
        """Where to save (tests patch this)."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", str(self.workdir / name), "CSV files (*.csv)"
        )
        return path

    def _export(self) -> None:
        path = self.ask_csv_path("superconductivity.csv")
        if not path:
            return
        target, text = Path(path), supercond_csv(self.data)
        run_in_background(
            lambda: target.write_text(text, encoding="utf-8"),
            lambda _: self.export_note.setText(f"Wrote {target}"),
            lambda exc: self.export_note.setText(f"Error: cannot write {target}: {exc}"),
            self,
        )

    def restyle(self) -> None:
        self.spectrum_plot.restyle()
        self.gap_plot.restyle()


__all__ = ["SupercondDocument", "supercond_summary"]
