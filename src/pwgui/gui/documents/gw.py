# SPDX-License-Identifier: GPL-3.0-or-later
"""Quasiparticle energies from Yambo (M6 WP7): DFT and G₀W₀ bands along the path, the correction
of every state, the gaps and the convergence check. A view of ``core.workflow.gw_data``; tests
read ``band_plot``, ``correction_plot``, ``gap_table`` and ``check_table``."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.qe.gw import Gap
from pwgui.core.workflow.electronic_data import with_breaks
from pwgui.core.workflow.gw_data import CONVERGED_EV, SPINS, GwData, gw_csv, k_text
from pwgui.gui.plots import Curve, CurvesPlot
from pwgui.gui.workers import run_in_background

GAP_COLUMNS = ["", "DFT (eV)", "G₀W₀ (eV)", "From", "To"]
CHECK_COLUMNS = ["Varied", "Bands", "Matrix (Ry)", "Matrix (G-vectors)", "Gap (eV)"]


def gw_summary(data: GwData) -> str:
    qp = data.energies
    if qp is None or data.qp_gap is None or data.dft_gap is None:
        return data.error
    mesh = "×".join(str(n) for n in qp.mesh)
    gap = data.bands.qp_gap if data.bands is not None else data.qp_gap
    dft = data.bands.dft_gap if data.bands is not None else data.dft_gap
    return (
        f"Gap {gap.gap_ev:.2f} eV (DFT {dft.gap_ev:.2f} eV)  ·  direct {gap.direct_ev:.2f} eV "
        f"(DFT {dft.direct_ev:.2f} eV)  ·  G₀W₀, plasmon-pole model, {mesh} k-points, "
        f"{data.nbnd} bands, {data.block_ry:g} Ry matrix"
    )


def convergence_text(data: GwData) -> tuple[str, str]:
    """(role, text) of the verdict under the convergence table."""
    if not data.checks:
        return "muted", (
            "No convergence check: tick “Check the convergence of the gap” to see how the gap "
            "depends on the bands and on the dielectric matrix."
        )
    changes = data.convergence()
    named = {"bands": "bands", "block": "dielectric matrix"}
    parts = [f"{named[p]} {1000 * change:+.0f} meV" for p, change in changes.items()]
    missing = [named[p] for p in named if p not in changes]
    text = f"Change of the gap at the last increase: {', '.join(parts)}." if parts else ""
    if missing:
        text += f" No smaller run to compare with for the {' and the '.join(missing)}."
    if any(abs(c) > CONVERGED_EV for c in changes.values()):
        return "issue-warning", f"Warning: not converged. {text}"
    return "muted", f"{text} The k-mesh is not part of this check.".strip()


class GwDocument(QWidget):
    """The quasiparticle energies of one workflow."""

    def __init__(self, data: GwData, workdir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data = data
        self.workdir = Path(workdir)
        title = QLabel(data.name, self)
        title.setProperty("role", "heading")
        self.summary = QLabel(gw_summary(data), self)
        self.summary.setWordWrap(True)
        self.band_plot = CurvesPlot("Bands", "", "E − E(DFT valence maximum) (eV)", self)
        self.correction_plot = CurvesPlot(
            "Corrections", "DFT energy (eV)", "E(G₀W₀) − E(DFT) (eV)", self
        )
        self.gap_table = self._table(GAP_COLUMNS)
        self.gap_table.setMaximumHeight(150)
        self.check_table = self._table(CHECK_COLUMNS)
        role, text = convergence_text(data)
        self.check_note = QLabel(text, self)
        self.check_note.setProperty("role", role)
        self.check_note.setWordWrap(True)
        self.tabs = QTabWidget(self)
        bands = QWidget(self)
        column = QVBoxLayout(bands)
        column.addWidget(self.band_plot, 1)
        note = QLabel(
            "Bands along the path are pw.x's plus the G₀W₀ corrections interpolated from the "
            "mesh; only the corrected bands are shown.",
            self,
        )
        note.setProperty("role", "muted")
        note.setWordWrap(True)
        column.addWidget(note)
        self.tabs.addTab(bands, "Bands")
        self.tabs.addTab(self.correction_plot, "Corrections")
        check = QWidget(self)
        column = QVBoxLayout(check)
        column.addWidget(self.check_table, 1)
        column.addWidget(self.check_note)
        self.tabs.addTab(check, "Convergence")
        self.export_button = QPushButton("Export CSV…", self)
        self.export_button.setToolTip("Every corrected state on the mesh")
        self.export_button.setEnabled(data.energies is not None)
        self.export_button.clicked.connect(self._export)
        self.export_note = QLabel("", self)
        self.export_note.setProperty("role", "muted")
        row = QHBoxLayout()
        row.addWidget(self.export_button)
        row.addWidget(self.export_note, 1)
        self.notes = QLabel("\n".join(data.notes), self)
        self.notes.setProperty("role", "muted")
        self.notes.setWordWrap(True)
        self.notes.setVisible(bool(data.notes))
        layout = QVBoxLayout(self)
        layout.addWidget(title)
        layout.addWidget(self.summary)
        layout.addWidget(self.gap_table)
        layout.addWidget(self.tabs, 1)
        layout.addWidget(self.notes)
        layout.addLayout(row)
        self._fill_gaps()
        self._fill_checks()
        self._draw_bands()
        self._draw_corrections()

    def _table(self, columns: Sequence[str]) -> QTableWidget:
        table = QTableWidget(0, len(columns), self)
        table.setHorizontalHeaderLabels(list(columns))
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        return table

    @staticmethod
    def _add_row(table: QTableWidget, cells: Sequence[str]) -> None:
        row = table.rowCount()
        table.insertRow(row)
        for c, text in enumerate(cells):
            table.setItem(row, c, QTableWidgetItem(text))

    def _fill_gaps(self) -> None:
        d = self.data
        if d.energies is None or d.dft_gap is None or d.qp_gap is None:
            return
        kpoints = d.energies.kpoints
        polarized = d.energies.down is not None

        def at(name: str, spin: int) -> str:
            return f"{name}, spin {SPINS[spin]}" if polarized else name

        def rows(where: str, dft: Gap, qp: Gap, name: Sequence[str]) -> None:
            self._add_row(
                self.gap_table,
                [
                    f"Gap, {where}",
                    f"{dft.gap_ev:.3f}",
                    f"{qp.gap_ev:.3f}",
                    at(name[qp.vbm_k], qp.vbm_spin),
                    at(name[qp.cbm_k], qp.cbm_spin),
                ],
            )
            direct = at(name[qp.direct_k], qp.direct_spin)
            self._add_row(
                self.gap_table,
                [
                    f"Direct gap, {where}",
                    f"{dft.direct_ev:.3f}",
                    f"{qp.direct_ev:.3f}",
                    direct,
                    direct,
                ],
            )

        rows("on the mesh", d.dft_gap, d.qp_gap, [k_text(k) for k in kpoints])
        if d.bands is not None:
            labels = [x or "between vertices" for x in d.bands.labels]
            rows("along the path", d.bands.dft_gap, d.bands.qp_gap, labels)

    def _fill_checks(self) -> None:
        named = {"bands": "Bands", "block": "Dielectric matrix"}
        for c in self.data.checks:
            self._add_row(
                self.check_table,
                [
                    named[c.parameter],
                    str(c.bands),
                    f"{c.block_ry:g}",
                    str(c.block_size),
                    f"{c.gap_ev:.3f}",
                ],
            )

    def _draw_bands(self) -> None:
        bands = self.data.bands
        if bands is None:
            self.band_plot.set_curves([])
            return
        curves: list[Curve] = []
        sets: list[tuple[str, NDArray[np.float64], int | None, bool]] = []
        for i, part in enumerate(bands.channels()):
            spin = f", spin {SPINS[i]}" if bands.down is not None else ""
            sets.append((f"DFT{spin}", part.dft_ev, 1 if i else None, True))
            sets.append((f"G₀W₀{spin}", part.qp_ev, i, False))
        for name, energies, color, dashed in sets:
            for b in range(energies.shape[1]):
                x, y = with_breaks(bands.distances, energies[:, b])
                label = name if b == 0 else f"{name} {b + 1}"
                curves.append(Curve(label, x, y, color=color, dashed=dashed, legend=b == 0))
        self.band_plot.set_curves(curves)
        self.band_plot.set_x_ticks(bands.ticks)
        low, high = bands.qp_gap.vbm_ev, bands.qp_gap.cbm_ev
        everything = np.concatenate([energies.ravel() for _, energies, _, _ in sets])
        self.band_plot.set_ranges(
            x=(float(bands.distances[0]), float(bands.distances[-1])),
            y=(
                max(float(everything.min()) - 0.5, low - 8.0),
                min(float(everything.max()) + 0.5, high + 8.0),
            ),
        )
        if bands.qp_gap.gap_ev > 0:
            self.band_plot.set_points(
                "edges",
                [
                    (float(bands.distances[bands.qp_gap.vbm_k]), low),
                    (float(bands.distances[bands.qp_gap.cbm_k]), high),
                ],
            )

    def _draw_corrections(self) -> None:
        qp = self.data.energies
        if qp is None:
            return
        self.correction_plot.set_points(
            "corrections",
            [
                (float(e), float(c))
                for part in qp.channels()
                for e, c in zip(part.dft_ev.ravel(), part.correction_ev.ravel(), strict=True)
            ],
        )
        self.correction_plot.set_line("valence maximum", 0.0, 90)

    def ask_csv_path(self, name: str) -> str:
        """Where to save (tests patch this)."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", str(self.workdir / name), "CSV files (*.csv)"
        )
        return path

    def _export(self) -> None:
        path = self.ask_csv_path("quasiparticles.csv")
        if not path:
            return
        target, text = Path(path), gw_csv(self.data)
        run_in_background(
            lambda: target.write_text(text, encoding="utf-8"),
            lambda _: self.export_note.setText(f"Wrote {target}"),
            lambda exc: self.export_note.setText(f"Error: cannot write {target}: {exc}"),
            self,
        )

    def restyle(self) -> None:
        self.band_plot.restyle()
        self.correction_plot.restyle()


__all__ = ["GwDocument", "convergence_text", "gw_summary"]
