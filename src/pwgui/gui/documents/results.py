# SPDX-License-Identifier: GPL-3.0-or-later
"""Results document (M1 WP5): what a finished calculation produced, and what to do next.

Built from a :class:`ResultsSource`: a project calculation (its stored results JSON, structures
and input) or a finished session job. The summary, trajectory plots and parameter view come from
that data at once; pw.out (the geometry of every ionic step, for the step slider) and pw.in are
read in the background.

Actions are signals; the main window carries them out (it owns projects, jobs and documents).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.qe.pw_input import PwCalculation, input_rows
from pwgui.core.qe.pw_out import IonicStep, PwProgress, read_pw_out
from pwgui.core.qe.pw_rules import run_targets
from pwgui.core.qe.results import results_table
from pwgui.core.run.jobfile import INPUT_NAME, OUTPUT_NAME
from pwgui.core.run.local import RunSpec
from pwgui.core.structure.compare import GeometryChange, geometry_change
from pwgui.core.structure.model import Structure
from pwgui.errors import PwguiError
from pwgui.gui.documents.monitor import atoms_of_step
from pwgui.gui.plots import SeriesPlot
from pwgui.gui.theme import monospace_font
from pwgui.gui.viewer3d.structure_view import StructureView
from pwgui.gui.workers import run_in_background


@dataclass
class ResultsSource:
    """Everything the results document shows, whatever it comes from."""

    name: str
    status: str  # display text ("done", "Failed", …)
    data: dict[str, Any]  # results JSON (``results_to_dict``)
    workdir: Path
    input_structure: Structure
    final_structure: Structure | None
    input: dict[str, Any]  # ``PwCalculation.to_dict()``: parameters, k-points, pseudos
    project_calc: tuple[Path, str] | None = None
    calc: PwCalculation | None = None  # None: the main window loads it when an action needs it
    spec: RunSpec | None = None  # how it ran (for "Continue Relaxation")

    @property
    def relaxes(self) -> bool:
        return run_targets(self.input.get("parameters") or {}).relaxes

    @property
    def moved(self) -> bool:
        return self.final_structure is not None and self.final_structure != self.input_structure


@dataclass(frozen=True)
class _Files:
    progress: PwProgress | None  # None: no pw.out
    input_text: str | None


def _read_files(workdir: Path) -> _Files:
    out, inp = workdir / OUTPUT_NAME, workdir / INPUT_NAME
    progress = read_pw_out(out) if out.exists() else None
    try:
        text: str | None = inp.read_text(errors="replace")
    except OSError:
        text = None
    return _Files(progress, text)


def geometry_rows(change: GeometryChange) -> list[tuple[str, str, str, str]]:
    """Before/after rows: (quantity, before, after, change)."""
    names = ("a (Å)", "b (Å)", "c (Å)", "α (°)", "β (°)", "γ (°)")
    rows = []
    for i, name in enumerate(names):
        b, a = change.before[i], change.after[i]
        fmt = ".4f" if i < 3 else ".3f"
        rows.append((name, format(b, fmt), format(a, fmt), f"{a - b:+{fmt}}"))
    rows.append(
        (
            "Volume (Å³)",
            f"{change.volume_before:.3f}",
            f"{change.volume_after:.3f}",
            f"{change.volume_change:+.2%}",
        )
    )
    rows.append(
        (
            "Largest displacement (Å)",
            "",
            f"{change.max_displacement:.4f}",
            f"atom {change.max_displacement_atom + 1}",
        )
    )
    return rows


def _table(columns: Sequence[str], name: str, parent: QWidget) -> QTableWidget:
    table = QTableWidget(0, len(columns), parent)
    table.setHorizontalHeaderLabels(list(columns))
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.verticalHeader().setVisible(False)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    table.horizontalHeader().setStretchLastSection(True)
    table.setAccessibleName(name)
    return table


def _fill(table: QTableWidget, rows: Sequence[Sequence[str]]) -> None:
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            item = QTableWidgetItem(text)
            item.setToolTip(text)
            table.setItem(r, c, item)


class ResultsDocument(QWidget):
    """A finished calculation. Call :meth:`dispose` before discarding it (3D view)."""

    open_structure_requested = Signal(object)  # Structure
    new_calculation_requested = Signal(object)  # Structure
    continue_requested = Signal(object)  # ResultsDocument
    export_requested = Signal(object)  # ResultsDocument

    def __init__(self, source: ResultsSource, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.source = source
        self.progress: PwProgress | None = None  # pw.out, once read
        self.files_loaded = False
        data = source.data

        # -------------------------------------------------------------- header and actions
        self.title = QLabel(source.name, self)
        self.title.setProperty("role", "heading")
        self.status = QLabel(source.status[:1].upper() + source.status[1:], self)
        energy = data.get("energy_ev")
        self.energy = QLabel("" if energy is None else f"E = {energy:.6f} eV", self)
        self.energy.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.problems = QLabel(self)
        self.problems.setWordWrap(True)
        self.problems.setProperty("role", "issue-warning")
        self.problems.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lines = (
            [f"Problem: {d['message']} Fix: {d['suggestion']}" for d in data["diagnoses"]]
            if (data.get("diagnoses"))
            else []
        )
        if note := data.get("note"):
            lines.append(f"Note: {note}")
        self.problems.setText("\n".join(lines))
        self.problems.setVisible(bool(lines))

        final = source.final_structure if source.moved else None
        # short labels (the document must fit beside the docks); tooltips say the rest
        self.open_final_button = QPushButton("Open Final", self)
        self.new_calc_button = QPushButton("New Calculation…", self)
        self.continue_button = QPushButton("Continue", self)
        self.folder_button = QPushButton("Open Folder", self)
        self.export_button = QPushButton("Export Deck…", self)
        target = final or source.input_structure
        self.open_final_button.setEnabled(final is not None)
        self.open_final_button.setToolTip(
            "Open the final (relaxed) structure in a new tab"
            if final is not None
            else "The run did not change the structure"
        )
        self.new_calc_button.setToolTip(
            "Set up a new calculation of the final structure with these settings"
            if final
            else "Set up a new calculation of this structure with these settings"
        )
        self.continue_button.setVisible(source.relaxes)
        self.continue_button.setEnabled(False)  # until pw.out is read (or no geometry at all)
        self.continue_button.setToolTip(
            "Continue the relaxation from its last geometry (a new calculation)"
        )
        self.folder_button.setToolTip(f"Open the work directory, {source.workdir}")
        self.folder_button.setEnabled(source.workdir.exists())
        self.export_button.setToolTip("Write this calculation as a portable input deck")
        self.open_final_button.clicked.connect(lambda: self.open_structure_requested.emit(final))
        self.new_calc_button.clicked.connect(lambda: self.new_calculation_requested.emit(target))
        self.continue_button.clicked.connect(lambda: self.continue_requested.emit(self))
        self.folder_button.clicked.connect(self.open_folder)
        self.export_button.clicked.connect(lambda: self.export_requested.emit(self))

        header = QHBoxLayout()
        for widget in (self.title, self.status, self.energy):
            header.addWidget(widget)
        header.addStretch(1)
        actions = QHBoxLayout()
        for button in (
            self.open_final_button,
            self.new_calc_button,
            self.continue_button,
            self.folder_button,
            self.export_button,
        ):
            actions.addWidget(button)
        actions.addStretch(1)

        # -------------------------------------------------------------- left: tables and input
        self.summary_table = _table(("Quantity", "Value", "Unit"), "Results summary", self)
        _fill(self.summary_table, [(r.label, r.text, r.unit) for r in results_table(data)])
        self.geometry_table = _table(
            ("Quantity", "Before", "After", "Change"), "Geometry change", self
        )
        self.change: GeometryChange | None = None
        if final is not None:
            try:
                self.change = geometry_change(source.input_structure, final)
            except PwguiError:
                self.change = None
        if self.change is not None:
            _fill(self.geometry_table, geometry_rows(self.change))
        self.parameters_table = _table(("Setting", "Value"), "Input parameters", self)
        _fill(self.parameters_table, input_rows(source.input))
        self.input_text = QPlainTextEdit(self)
        self.input_text.setReadOnly(True)
        self.input_text.setFont(monospace_font())
        self.input_text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.input_text.setAccessibleName("pw.in")
        self.input_text.setPlaceholderText("Reading pw.in…")
        self.tabs = QTabWidget(self)
        self.tabs.addTab(self.summary_table, "Summary")
        if self.change is not None:
            self.tabs.addTab(self.geometry_table, "Geometry Change")
        self._trajectory_index = self.tabs.count()
        self.tabs.addTab(self.parameters_table, "Parameters")
        self.tabs.addTab(self.input_text, "pw.in")

        # -------------------------------------------------------------- right: trajectory, 3D
        steps = data.get("steps") or []
        self.plots: dict[str, SeriesPlot] = {}
        right = QWidget(self)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        #: the trajectory plots, stacked in their own tab at full width
        self.trajectory_page = QWidget(self)
        plots_layout = QVBoxLayout(self.trajectory_page)
        plots_layout.setContentsMargins(4, 4, 4, 4)
        if len(steps) > 1:
            xs = list(range(1, len(steps) + 1))
            e0 = steps[0]["energy_ev"]
            self.plots["energy"] = SeriesPlot("Total energy", "Ionic step", "E − E₀ (meV)")
            self.plots["energy"].setToolTip(f"E₀ = {e0:.6f} eV, the first ionic step")
            self.plots["energy"].set_series(xs, [(s["energy_ev"] - e0) * 1000 for s in steps])
            forces = [s.get("max_force_ev_ang") for s in steps]
            if any(f is not None for f in forces):
                self.plots["force"] = SeriesPlot(
                    "Max force", "Ionic step", "Max |F| per atom (eV/Å)", log_y=True
                )
                self.plots["force"].set_series(xs, forces)
            pressures = [s.get("pressure_gpa") for s in steps]
            if any(p is not None for p in pressures):
                self.plots["pressure"] = SeriesPlot("Pressure", "Ionic step", "Pressure (GPa)")
                self.plots["pressure"].set_series(xs, pressures)
            temperatures = [s.get("temperature_k") for s in steps]
            if any(t is not None for t in temperatures):
                self.plots["temperature"] = SeriesPlot("Temperature", "Ionic step", "T (K)")
                self.plots["temperature"].set_series(xs, temperatures)
            for plot in self.plots.values():
                plots_layout.addWidget(plot)
        self.view = StructureView((final or source.input_structure).to_ase(), self)
        self.view.setAccessibleName("Structure")
        right_layout.addWidget(self.view, 1)
        self.slider = QSlider(Qt.Orientation.Horizontal, self)
        self.slider.setAccessibleName("Ionic step")
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self.show_step)
        self.step_label = QLabel(self)
        self.step_label.setProperty("role", "muted")
        slider_row = QHBoxLayout()
        slider_row.addWidget(QLabel("Step", self))
        slider_row.addWidget(self.slider, 1)
        slider_row.addWidget(self.step_label)
        right_layout.addLayout(slider_row)
        self.step_label.setText("Reading pw.out…" if source.workdir.exists() else "")
        has_trajectory = len(steps) > 1
        self.slider.setVisible(has_trajectory)
        self.step_label.setVisible(has_trajectory or source.workdir.exists())

        if self.plots:
            self.tabs.insertTab(self._trajectory_index, self.trajectory_page, "Trajectory")
        else:
            self.trajectory_page.hide()
        body = QSplitter(Qt.Orientation.Horizontal, self)
        body.addWidget(self.tabs)
        body.addWidget(right)
        body.setStretchFactor(0, 2)
        body.setStretchFactor(1, 3)
        body.setChildrenCollapsible(False)
        self.tabs.setMinimumWidth(300)
        right.setMinimumWidth(200)
        body.setSizes([500, 500])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addLayout(header)
        layout.addWidget(self.problems)
        layout.addLayout(actions)
        layout.addWidget(body, 1)

        if source.workdir.exists():
            run_in_background(
                lambda: _read_files(source.workdir), self._files_read, self._files_failed, self
            )
        else:
            self._files_read(_Files(None, None))

    # ------------------------------------------------------------------ background
    def _files_read(self, files: _Files) -> None:
        self.files_loaded = True
        self.progress = files.progress
        if files.input_text is not None:
            self.input_text.setPlainText(files.input_text)
        else:
            self.input_text.setPlaceholderText(f"No {INPUT_NAME} in {self.source.workdir}.")
        steps = files.progress.steps if files.progress is not None else ()
        if files.progress is None:
            self.step_label.setText(f"No {OUTPUT_NAME}: the trajectory geometry is not available.")
        if len(steps) > 1:
            self.slider.setRange(0, len(steps) - 1)
            self.slider.setEnabled(True)
            self.slider.setValue(len(steps) - 1)
            self.show_step(len(steps) - 1)
        elif files.progress is not None:
            self.step_label.setText("")
        self.continue_button.setEnabled(
            self.source.relaxes and (bool(steps) or self.source.final_structure is not None)
        )

    def _files_failed(self, exc: BaseException) -> None:
        self._files_read(_Files(None, None))
        self.step_label.setText(f"Cannot read {OUTPUT_NAME}: {exc}")

    # ------------------------------------------------------------------ steps
    def show_step(self, index: int) -> None:
        """Show ionic step ``index`` (0-based) in 3D and mark it on the plots."""
        if self.progress is None or not 0 <= index < len(self.progress.steps):
            return
        step = self.progress.steps[index]
        atoms = atoms_of_step(step, self.source.input_structure.pbc)
        if atoms is not None:
            self.view.set_atoms(atoms)
        for plot in self.plots.values():
            plot.set_marker(index + 1)
        final = " (final SCF)" if step.final_scf else ""
        self.step_label.setText(
            f"{index + 1} of {len(self.progress.steps)}{final} · E = {step.energy_ev:.6f} eV"
        )

    def continuation_geometry(self) -> IonicStep | Structure | None:
        """Where "Continue Relaxation" starts: the last ionic step of pw.out (with all decimals
        of its card), else the final structure."""
        if self.progress is not None and self.progress.steps:
            return self.progress.steps[-1]
        return self.source.final_structure

    # ------------------------------------------------------------------ actions
    def open_folder(self) -> None:
        if self.source.workdir.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.source.workdir)))

    def restyle(self) -> None:
        for plot in self.plots.values():
            plot.restyle()
        self.view.redraw(reset_camera=False)

    def dispose(self) -> None:
        self.view.dispose()


__all__ = ["ResultsDocument", "ResultsSource", "geometry_rows"]
