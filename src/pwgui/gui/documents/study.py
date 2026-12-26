# SPDX-License-Identifier: GPL-3.0-or-later
"""Results of a study (M5): one document per workflow.

An equation of state (WP3, :class:`EosDocument`) shows E(V) and P(V) per atom with the
Birch–Murnaghan fit, the fitted V₀, B₀ and B′ with the fit's warnings, and a table of every run;
"Open Structure at V₀" asks for the scaled structure (core ``eos_structure``).

Elastic constants (WP4, :class:`ElasticDocument`): the C_ij matrix with standard errors, the
Voigt/Reuss/Hill moduli and Born stability, stress–strain plots per strain pattern and every
run's stress, all in the standardized conventional frame (stated in the header).

A convergence test (WP2) shows, for each scanned parameter, how far each run is from the
best-converged one: |ΔE| per atom on a log scale with the precision level's threshold and the
suggested value marked, and a table with every run (energy, pressure and force differences).
"Use These Values" asks for a new calculation with the suggestions
(:func:`~pwgui.core.workflow.studies.suggested_options`). The document reads nothing itself:
:func:`~pwgui.core.workflow.studies.load_convergence` runs in the background.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.analysis.convergence import ScanResult
from pwgui.core.analysis.elastic import PATTERN_NAMES, ElasticFit
from pwgui.core.qe.options import ScanParameter
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.studies import ConvergenceData, ElasticData, EosData, eos_structure
from pwgui.errors import PwguiError
from pwgui.gui.documents.conductivity import ConductivityDocument
from pwgui.gui.documents.neb import NebDocument
from pwgui.gui.documents.quasiharmonic import QuasiHarmonicDocument
from pwgui.gui.plots import Curve, CurvesPlot, SeriesPlot

#: a reference run has ΔE = 0: on the log axis it sits at this floor (meV/atom)
LOG_FLOOR = 1e-4
PARAMETER_TEXT: dict[ScanParameter, tuple[str, str]] = {
    "ecutwfc": ("Cutoff", "ecutwfc (Ry)"),
    "ecutrho": ("Dual", "ecutrho / ecutwfc"),
    "kspacing": ("k-points", "k-spacing (Å⁻¹)"),
}
COLUMNS = ("Value", "Run", "|ΔE| (meV/atom)", "|ΔP| (GPa)", "|ΔF| (meV/Å)", "Within")


def _number(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


class ScanView(QWidget):
    """One scanned parameter: the plot, the table and the verdict."""

    def __init__(self, result: ScanResult, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.result = result
        title, x_label = PARAMETER_TEXT[result.parameter]
        self.plot = SeriesPlot(
            f"{title}: distance from the best-converged run",
            x_label,
            "|ΔE| (meV/atom)",
            log_y=True,
            parent=self,
            integer_x=False,
        )
        # better converged to the right in every scan (smaller spacing = denser mesh)
        self.plot.set_x_inverted(result.parameter == "kspacing")
        others = [d for d in result.deltas if d.point is not result.reference]
        self.plot.set_series(
            [d.point.value for d in others],
            [max(d.energy_mev_per_atom, LOG_FLOOR) for d in others],
        )
        threshold = result.thresholds.energy_mev_per_atom
        self.plot.set_threshold("energy", threshold, f"{threshold:g} meV/atom")
        suggested = result.suggested if result.converged else None
        self.plot.set_marker(suggested.value if suggested is not None else None)
        self.table = QTableWidget(len(result.deltas), len(COLUMNS), self)
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        for row, d in enumerate(result.deltas):
            p = d.point
            value = f"{p.value:g}" if result.parameter != "kspacing" else f"{p.value:.3g}"
            cells = [
                f"{value}  ({p.label})" if result.parameter != "ecutwfc" else value,
                p.step + ("  (reference)" if p is result.reference else ""),
                _number(d.energy_mev_per_atom),
                _number(d.pressure_gpa),
                _number(d.force_mev_ang, 1),
                "yes" if d.within else "no",
            ]
            for col, text in enumerate(cells):
                self.table.setItem(row, col, QTableWidgetItem(text))
        self.verdict = QLabel(result.message, self)
        self.verdict.setWordWrap(True)
        self.verdict.setProperty("role", "" if result.converged else "issue-warning")
        if not result.converged:
            self.verdict.setText("Warning: " + result.message)
        column = QVBoxLayout(self)
        column.addWidget(self.verdict)
        column.addWidget(self.plot, 3)
        column.addWidget(self.table, 2)


class StudyDocument(QWidget):
    """A convergence test's results, one tab per scanned parameter."""

    #: a new calculation with the suggested values is wanted (the document's data)
    use_requested = Signal(object)

    def __init__(self, data: ConvergenceData, workdir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data = data
        self.workdir = Path(workdir)
        self.title = QLabel(data.name, self)
        self.title.setProperty("role", "heading")
        self.summary = QLabel(self.summary_text(), self)
        self.summary.setWordWrap(True)
        self.summary.setProperty("role", "muted")
        self.use_button = QPushButton("Use These Values…", self)
        self.use_button.setToolTip(
            "Open a new calculation of this structure with the suggested cutoffs and k-spacing"
        )
        self.use_button.setEnabled(any(r.converged for r in data.scans.values()))
        self.use_button.clicked.connect(lambda: self.use_requested.emit(self.data))
        self.tabs = QTabWidget(self)
        self.views: dict[ScanParameter, ScanView] = {}
        for parameter, result in data.scans.items():
            view = ScanView(result, self.tabs)
            self.views[parameter] = view
            self.tabs.addTab(view, PARAMETER_TEXT[parameter][0])
        self.notes = QLabel("\n".join(data.notes), self)
        self.notes.setWordWrap(True)
        self.notes.setProperty("role", "muted")
        self.notes.setVisible(bool(data.notes))
        header = QHBoxLayout()
        header.addWidget(self.title)
        header.addStretch(1)
        header.addWidget(self.use_button)
        column = QVBoxLayout(self)
        column.addLayout(header)
        column.addWidget(self.summary)
        column.addWidget(self.tabs, 1)
        column.addWidget(self.notes)

    def summary_text(self) -> str:
        level = self.data.precision.capitalize()
        verdicts = [
            f"{PARAMETER_TEXT[p][0]}: {'converged' if r.converged else 'not converged'}"
            for p, r in self.data.scans.items()
        ]
        if not verdicts:
            return "No run has finished yet."
        return f"Thresholds of the {level} precision level  ·  " + "  ·  ".join(verdicts)


EOS_COLUMNS = (
    "Run",
    "V / V_ref",
    "V (Å³/atom)",
    "E − E₀ (meV/atom)",
    "P (GPa)",
    "Fit residual (meV/atom)",
)


def eos_summary(data: EosData) -> str:
    """The header line: V₀, the scale of the cell, B₀ and B′ (or why there is no fit)."""
    fit = data.fit
    if fit is None:
        return f"No fit: {data.fit_error}"
    nat = data.nat
    v_ref = float(abs(np.linalg.det(data.base.cell)))
    scaled = np.linalg.norm(data.base.cell, axis=1) * fit.scale(v_ref)
    lengths = ", ".join(f"{x:.4f}" for x in scaled)
    return (
        f"V₀ = {fit.v0 / nat:.4f} Å³/atom (cell lengths {lengths} Å, × {fit.scale(v_ref):.4f})"
        f"  ·  B₀ = {fit.b0_gpa:.1f} GPa  ·  B′ = {fit.b_prime:.2f}"
        f"  ·  fit RMS {fit.rms_mev_per_atom:.3f} meV/atom"
    )


class EosDocument(QWidget):
    """An equation of state: E(V) and P(V) with the Birch–Murnaghan fit, and the runs."""

    #: the structure at V₀ is wanted (a Structure)
    structure_requested = Signal(object)

    def __init__(self, data: EosData, workdir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data = data
        self.workdir = Path(workdir)
        nat = data.nat
        fit = data.fit
        self.title = QLabel(data.name, self)
        self.title.setProperty("role", "heading")
        self.summary = QLabel(eos_summary(data), self)
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        warnings = [f"Warning: {i.message}" for i in (fit.issues if fit else ())]
        self.warnings = QLabel("\n".join(warnings), self)
        self.warnings.setWordWrap(True)
        self.warnings.setProperty("role", "issue-warning")
        self.warnings.setVisible(bool(warnings))
        self.structure_button = QPushButton("Open Structure at V₀", self)
        self.structure_button.setToolTip(
            "The scanned structure scaled to the fitted equilibrium volume, as a new structure"
            + (" (fractional positions of the run nearest V₀)" if data.relax_ions else "")
        )
        self.structure_button.setEnabled(fit is not None)
        self.structure_button.clicked.connect(self._request_structure)

        e0 = fit.e0 if fit is not None else min((p.energy_ev for p in data.points), default=0.0)
        runs_e = [(p.volume / nat, (p.energy_ev - e0) * 1000 / nat) for p in data.points]
        runs_p = [
            (p.volume / nat, p.pressure_gpa) for p in data.points if p.pressure_gpa is not None
        ]
        # one fit and one set of runs: the titles say which is which (no legend over the data)
        self.energy_plot = CurvesPlot(
            "Energy: runs (circles), Birch–Murnaghan fit (line)",
            "V (Å³/atom)",
            "E − E₀ (meV/atom)",
            self,
            legend=False,
        )
        self.pressure_plot = CurvesPlot(
            "Pressure: runs (circles), −dE/dV of the fit (line)",
            "V (Å³/atom)",
            "P (GPa)",
            self,
            legend=False,
        )
        for plot in (self.energy_plot, self.pressure_plot):
            plot.set_title(plot.title)
            plot.setMinimumHeight(240)
        if fit is not None:
            lo, hi = fit.volume_range
            lo, hi = min(lo, fit.v0), max(hi, fit.v0)
            pad = 0.03 * (hi - lo)
            vs = np.linspace(lo - pad, hi + pad, 200)
            self.energy_plot.set_curves(
                [Curve("Birch–Murnaghan fit", vs / nat, (fit.energy(vs) - e0) * 1000 / nat)]
            )
            self.pressure_plot.set_curves(
                [Curve("Birch–Murnaghan fit", vs / nat, fit.pressure_gpa(vs))]
            )
            for plot in (self.energy_plot, self.pressure_plot):
                plot.set_line("v0", fit.v0 / nat, angle=90, label="V₀")
            self.pressure_plot.set_line("zero", 0.0, label="P = 0")
        self.energy_plot.set_points("Runs", runs_e)
        self.pressure_plot.set_points("Runs", [(v, float(p)) for v, p in runs_p])

        self.table = QTableWidget(len(data.points), len(EOS_COLUMNS), self)
        self.table.setHorizontalHeaderLabels(EOS_COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)
        for row, p in enumerate(data.points):
            residual = (
                f"{(p.energy_ev - float(fit.energy([p.volume])[0])) * 1000 / nat:+.3f}"
                if fit is not None
                else "—"
            )
            cells = [
                p.step,
                f"{p.scale:.3f}",
                f"{p.volume / nat:.4f}",
                f"{(p.energy_ev - e0) * 1000 / nat:.3f}",
                "—" if p.pressure_gpa is None else f"{p.pressure_gpa:.3f}",
                residual,
            ]
            for col, text in enumerate(cells):
                self.table.setItem(row, col, QTableWidgetItem(text))
        self.notes = QLabel("\n".join(data.notes), self)
        self.notes.setWordWrap(True)
        self.notes.setProperty("role", "muted")
        self.notes.setVisible(bool(data.notes))

        plots = QSplitter(Qt.Orientation.Horizontal, self)
        plots.addWidget(self.energy_plot)
        plots.addWidget(self.pressure_plot)
        body = QSplitter(Qt.Orientation.Vertical, self)
        body.addWidget(plots)
        body.addWidget(self.table)
        body.setStretchFactor(0, 3)
        body.setStretchFactor(1, 2)
        body.setSizes([600, 400])  # proportions: the table's size hint would take the most
        top = QHBoxLayout()
        top.addWidget(self.title)
        top.addStretch(1)
        top.addWidget(self.structure_button)
        column = QVBoxLayout(self)
        column.addLayout(top)
        column.addWidget(self.summary)
        column.addWidget(self.warnings)
        column.addWidget(body, 1)
        column.addWidget(self.notes)

    def structure_at_v0(self) -> Structure | None:
        try:
            return eos_structure(self.data)
        except PwguiError:
            return None

    def _request_structure(self) -> None:
        structure = self.structure_at_v0()
        if structure is not None:
            self.structure_requested.emit(structure)


RIGHT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
STRESS_NAMES = ("σ_xx", "σ_yy", "σ_zz", "σ_yz", "σ_xz", "σ_xy")
#: a stress component is plotted when the strain changes it by more than this (GPa)
VISIBLE_STRESS_GPA = 0.05


def elastic_summary(data: ElasticData) -> str:
    frame = f"{data.space_group}, Laue class {data.laue_class}, standardized conventional frame"
    fit = data.fit
    if fit is None:
        return f"{frame}  ·  No fit: {data.fit_error}"
    m = fit.moduli
    stability = "mechanically stable" if m.stable else "mechanically UNSTABLE"
    return (
        f"{frame}  ·  {fit.independent} independent constants  ·  K_H {m.bulk_hill:.1f} GPa"
        f"  ·  G_H {m.shear_hill:.1f} GPa  ·  E {m.young_hill:.1f} GPa"
        f"  ·  ν {m.poisson_hill:.3f}  ·  {stability}"
    )


def _cell(value: float, error: float) -> str:
    if abs(value) < 5e-3 and not error > 5e-3:
        return "0"
    if math.isnan(error):
        return f"{value:.1f}"
    return f"{value:.1f} ± {error:.1f}"


class ElasticDocument(QWidget):
    """Elastic constants: C_ij, moduli, stress–strain plots and the runs."""

    def __init__(self, data: ElasticData, workdir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data = data
        self.workdir = Path(workdir)
        fit = data.fit
        self.title = QLabel(data.name, self)
        self.title.setProperty("role", "heading")
        self.summary = QLabel(elastic_summary(data), self)
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        warnings = [f"Warning: {i.message}" for i in (fit.issues if fit else ())]
        self.warnings = QLabel("\n".join(warnings), self)
        self.warnings.setWordWrap(True)
        self.warnings.setProperty("role", "issue-warning")
        self.warnings.setVisible(bool(warnings))

        self.tabs = QTabWidget(self)
        self.matrix = self._table(6, 6, [f"{j + 1}" for j in range(6)])
        self.matrix.setVerticalHeaderLabels([f"{i + 1}" for i in range(6)])
        self.matrix.verticalHeader().setVisible(True)
        self.matrix.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.moduli_table = self._table(0, 4, ["", "Voigt", "Reuss", "Hill"])
        if fit is not None:
            for i in range(6):
                for j in range(6):
                    item = QTableWidgetItem(_cell(float(fit.c[i, j]), float(fit.errors[i, j])))
                    item.setTextAlignment(RIGHT)
                    self.matrix.setItem(i, j, item)
            self._fill_moduli(fit)
        matrix_page = QWidget(self.tabs)
        matrix_column = QVBoxLayout(matrix_page)
        caption = QLabel(
            "C_ij in GPa (Voigt notation: 1 xx, 2 yy, 3 zz, 4 yz, 5 xz, 6 xy), with the fit's "
            "standard errors; the Laue class's symmetry is imposed.",
            matrix_page,
        )
        caption.setWordWrap(True)
        caption.setProperty("role", "muted")
        matrix_column.addWidget(caption)
        matrix_column.addWidget(self.matrix)
        self.tabs.addTab(matrix_page, "Stiffness C")
        self.tabs.addTab(self.moduli_table, "Moduli")

        self.plots: dict[str, CurvesPlot] = {}
        plots_page = QWidget(self.tabs)
        plots_row = QHBoxLayout(plots_page)
        for j in sorted({p.pattern for p in data.points}):
            plot = self._pattern_plot(j, fit)
            self.plots[PATTERN_NAMES[j]] = plot
            plots_row.addWidget(plot)
        self.tabs.addTab(plots_page, "Stress–strain")

        self.runs = self._table(len(data.points), 8, ["Run", "Strain (%)", *STRESS_NAMES])
        for row, p in enumerate(data.points):
            cells = [p.step, f"{p.strain * 100:+.2f}", *(f"{x:.3f}" for x in p.stress)]
            for col, text in enumerate(cells):
                self.runs.setItem(row, col, QTableWidgetItem(text))
        self.tabs.addTab(self.runs, "Runs (GPa)")

        self.notes = QLabel("\n".join(data.notes), self)
        self.notes.setWordWrap(True)
        self.notes.setProperty("role", "muted")
        self.notes.setVisible(bool(data.notes))
        column = QVBoxLayout(self)
        column.addWidget(self.title)
        column.addWidget(self.summary)
        column.addWidget(self.warnings)
        column.addWidget(self.tabs, 1)
        column.addWidget(self.notes)

    def _table(self, rows: int, columns: int, headers: list[str]) -> QTableWidget:
        table = QTableWidget(rows, columns, self)
        table.setHorizontalHeaderLabels(headers)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)
        return table

    def _fill_moduli(self, fit: ElasticFit) -> None:
        m = fit.moduli
        rows = [
            (
                "Bulk modulus K (GPa)",
                f"{m.bulk_voigt:.2f}",
                f"{m.bulk_reuss:.2f}",
                f"{m.bulk_hill:.2f}",
            ),
            (
                "Shear modulus G (GPa)",
                f"{m.shear_voigt:.2f}",
                f"{m.shear_reuss:.2f}",
                f"{m.shear_hill:.2f}",
            ),
            ("Young's modulus E (GPa)", "", "", f"{m.young_hill:.2f}"),
            ("Poisson's ratio ν", "", "", f"{m.poisson_hill:.3f}"),
        ]
        eigenvalues = ", ".join(f"{x:.1f}" for x in m.eigenvalues)
        verdict = "stable: every" if m.stable else "UNSTABLE: not every"
        rows.append(
            ("Born stability", f"{verdict} eigenvalue of C is positive ({eigenvalues} GPa)", "", "")
        )
        self.moduli_table.setRowCount(len(rows))
        for r, cells in enumerate(rows):
            for c, text in enumerate(cells):
                self.moduli_table.setItem(r, c, QTableWidgetItem(text))
        self.moduli_table.setSpan(len(rows) - 1, 1, 1, 3)

    def _pattern_plot(self, pattern: int, fit: ElasticFit | None) -> CurvesPlot:
        name = PATTERN_NAMES[pattern]
        ions = "ions relaxed" if self.data.relax_ions.get(name) else "ions fixed"
        plot = CurvesPlot(
            f"Strain {name} ({ions}): runs (circles), fit (lines)",
            f"strain {name} (%)",
            "stress (GPa)",
            self,
            legend_corner="bottom",
        )
        plot.set_title(plot.title)
        points = [p for p in self.data.points if p.pattern == pattern]
        strains = [p.strain for p in points]
        shown = [
            i
            for i in range(6)
            if max((p.stress[i] for p in points), default=0.0)
            - min((p.stress[i] for p in points), default=0.0)
            > VISIBLE_STRESS_GPA
        ]
        if fit is not None and strains:
            lo, hi = min(strains), max(strains)
            xs = np.array([lo, hi])
            plot.set_curves(
                [
                    Curve(
                        STRESS_NAMES[i],
                        xs * 100,
                        fit.residual_stress[i] + fit.c[i, pattern] * xs,
                        color=k,
                    )
                    for k, i in enumerate(shown)
                ]
            )
        plot.set_points("Runs", [(p.strain * 100, p.stress[i]) for p in points for i in shown])
        return plot


#: every study document (MainWindow keeps one per workflow)
STUDY_DOCUMENTS = (
    StudyDocument,
    EosDocument,
    ElasticDocument,
    NebDocument,
    QuasiHarmonicDocument,
    ConductivityDocument,
)

__all__ = [
    "STUDY_DOCUMENTS",
    "ElasticDocument",
    "EosDocument",
    "StudyDocument",
    "elastic_summary",
    "eos_summary",
]
