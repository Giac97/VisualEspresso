# SPDX-License-Identifier: GPL-3.0-or-later
"""Results of a study (M5): one document per workflow.

A convergence test (WP2) shows, for each scanned parameter, how far each run is from the
best-converged one: |ΔE| per atom on a log scale with the precision level's threshold and the
suggested value marked, and a table with every run (energy, pressure and force differences).
"Use These Values" asks for a new calculation with the suggestions
(:func:`~pwgui.core.workflow.studies.suggested_options`). The document reads nothing itself:
:func:`~pwgui.core.workflow.studies.load_convergence` runs in the background.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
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

from pwgui.core.analysis.convergence import ScanResult
from pwgui.core.qe.options import ScanParameter
from pwgui.core.workflow.studies import ConvergenceData
from pwgui.gui.plots import SeriesPlot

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


__all__ = ["StudyDocument"]
