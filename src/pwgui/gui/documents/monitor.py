# SPDX-License-Identifier: GPL-3.0-or-later
"""Live job monitor (M1 WP4): one document tab per job.

Shows what :class:`~pwgui.core.qe.pw_out.PwProgress` knows about the run, updated at each poll of
the :class:`~pwgui.gui.jobs.JobManager`:

- a header: status, phase, ionic step n of ``nstep``, elapsed time, k-points, bands, memory;
- plots: SCF accuracy (log, ``conv_thr`` line), energy per ionic step, max force per step (log,
  ``forc_conv_thr`` line) and pressure per step (variable cell, ``press`` line);
- the current geometry in 3D (ionic runs);
- the pw.out tail and every series as a table (accessibility, and what tests check).

A workflow job (M2 WP7) adds a table of its steps (state, start, elapsed time, outcome; a
double-click asks for the step's results), and its plots follow the latest pw.x step. Its
output is every step's output in turn, under a header line per step. Stop cancels the workflow.

The monitor only reads the job; parsing happens in the manager's poll task.
"""

from __future__ import annotations

import datetime as _dt
import time
from collections.abc import Sequence
from pathlib import Path

from ase import Atoms
from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QTextCursor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.qe.pw_out import IonicStep, PwProgress
from pwgui.core.qe.pw_rules import RunTargets
from pwgui.core.structure.model import element_of_kind
from pwgui.gui.jobs import MAX_LINES, Job, JobManager
from pwgui.gui.plots import SeriesPlot
from pwgui.gui.theme import monospace_font
from pwgui.gui.viewer3d.structure_view import StructureView
from pwgui.gui.widgets.jobs_panel import ask_delete_remote, elapsed_text, status_text

PHASE_TEXT = {
    "setup": "setting up",
    "scf": "SCF",
    "ionic": "moving ions",
    "final": "final SCF",
    "done": "finished",
    "failed": "stopped with a problem",
}
CALCULATION_TEXT = {
    "scf": "SCF",
    "nscf": "non-SCF",
    "bands": "bands",
    "relax": "relaxation",
    "vc-relax": "variable-cell relaxation",
    "md": "molecular dynamics",
    "vc-md": "variable-cell MD",
}
STEP_COLUMNS = (
    "Step",
    "Energy (eV)",
    "ΔE (eV)",
    "Max force (eV/Å)",
    "Pressure (GPa)",
    "SCF iterations",
)
SCF_COLUMNS = ("Iteration", "Energy (eV)", "Estimated accuracy (eV)")
#: steps shown without scrolling in a workflow's steps table
MAX_STEP_ROWS = 8
WORKFLOW_COLUMNS = ("Step", "Program", "State", "Started", "Elapsed", "Result")
STEP_STATE_TEXT = {
    "pending": "waiting",
    "running": "running",
    "done": "done",
    "failed": "failed",
    "cancelled": "cancelled",
    "timeout": "timed out",
    "skipped": "skipped",
    "interrupted": "interrupted",
}


# ---------------------------------------------------------------------- pure helpers
def visible_plots(targets: RunTargets | None, progress: PwProgress | None) -> list[str]:
    """Which plots a run needs: SCF accuracy always; ionic-step plots for runs that move ions
    (or, without targets, that have more than one step); pressure for variable-cell runs or when
    pw.x reports stress."""
    steps = progress.steps if progress is not None else ()
    ionic = targets.moves_ions if targets is not None else len(steps) > 1
    names = ["scf"]
    if ionic:
        names += ["energy", "force"]
    cell = targets.variable_cell if targets is not None else False
    if ionic and (cell or any(s.pressure_gpa is not None for s in steps)):
        names.append("pressure")
    return names


def step_label(targets: RunTargets | None, progress: PwProgress | None) -> str:
    """``ionic step 3 of 50`` (only for runs that move ions)."""
    if progress is None or targets is None or not targets.moves_ions:
        return ""
    current = len([s for s in progress.steps if not s.final_scf])
    if progress.phase not in ("done", "failed", "final"):
        current += 1  # the SCF in progress belongs to the next step
    return f"ionic step {max(1, current)} of {targets.nstep}"


def detail_text(job: Job) -> str:
    """The header's second line: calculation, phase, step, elapsed time, size of the run."""
    parts: list[str] = []
    t, p = job.targets, job.progress
    if job.is_workflow:
        if job.status == "running" and job.message:
            parts.append(job.message)  # "step 2 of 4: bands (pw.x)"
        if job.progress_step != job.step:  # the parsed pw.x step is over: only its plots stay
            if p is not None and p.scf and job.progress_step is not None:
                parts.append(f"plots: step {job.progress_step}")
            t = p = None
    if t is not None:
        parts.append(CALCULATION_TEXT.get(t.calculation, t.calculation))
    if p is not None and job.status == "running":
        parts.append(PHASE_TEXT.get(p.phase, p.phase))
    if step := step_label(t, p):
        parts.append(step)
    if (seconds := job.elapsed()) is not None:
        parts.append(elapsed_text(seconds))
    if p is not None:
        if p.nks is not None:
            parts.append(f"{p.nks} k-points")
        if p.nbnd is not None:
            parts.append(f"{p.nbnd} bands")
        if p.estimated_ram_mb is not None:
            parts.append(f"≈{p.estimated_ram_mb:.0f} MB")
    return "  ·  ".join(parts)


def step_rows(job: Job, now: float | None = None) -> list[tuple[str, ...]]:
    """The rows of a workflow's steps table: name, program, state, start, elapsed, result."""
    now = time.time() if now is None else now
    rows: list[tuple[str, ...]] = []
    for s in job.step_info:
        started = (
            _dt.datetime.fromtimestamp(float(s.started)).strftime("%H:%M:%S") if s.started else ""
        )
        elapsed = s.elapsed_s
        if elapsed is None and s.started and s.state == "running":
            elapsed = now - float(s.started)
        result = job.step_messages.get(s.name, "")
        if not result and s.state in ("skipped", "failed") and s.error:
            result = s.error
        rows.append(
            (
                s.name,
                s.program,
                STEP_STATE_TEXT.get(s.state, s.state),
                started,
                elapsed_text(elapsed),
                result,
            )
        )
    return rows


def atoms_of_step(step: IonicStep, pbc: Sequence[bool]) -> Atoms | None:
    """The geometry of an ionic step as ASE atoms (kinds → elements), or None if unknown."""
    if step.positions_ang is None or not step.species:
        return None
    symbols = [element_of_kind(kind) or "X" for kind in step.species]
    return Atoms(
        symbols=symbols,
        positions=step.positions_ang,
        cell=step.cell_ang,
        pbc=list(pbc) if step.cell_ang is not None else False,
    )


def _cell(value: float | int | None, fmt: str) -> QTableWidgetItem:
    item = QTableWidgetItem("" if value is None else format(value, fmt))
    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return item


def _table(columns: Sequence[str], name: str, parent: QWidget) -> QTableWidget:
    table = QTableWidget(0, len(columns), parent)
    table.setHorizontalHeaderLabels(list(columns))
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.verticalHeader().setVisible(False)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    table.setAccessibleName(name)
    return table


class MonitorDocument(QWidget):
    """Live view of one job. Call :meth:`dispose` before discarding it (3D view)."""

    results_requested = Signal(object)  # Job: open its results document
    step_requested = Signal(object, str)  # Job, step name: open that step's results

    def __init__(self, job: Job, manager: JobManager, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.job = job
        self.manager = manager
        self._steps_shown = -1
        self.view: StructureView | None = None

        # -------------------------------------------------------------- header
        self.title = QLabel(job.name, self)
        self.title.setProperty("role", "heading")
        self.status = QLabel(self)
        self.detail = QLabel(self)
        self.detail.setProperty("role", "muted")
        self.energy = QLabel(self)
        self.energy.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.problems = QLabel(self)
        self.problems.setWordWrap(True)
        self.problems.setProperty("role", "issue-warning")
        self.problems.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.problems.hide()
        self.stop_button = QPushButton("Stop", self)
        self.stop_button.setToolTip(
            "Stop the workflow: the running step and every step after it"
            if job.is_workflow
            else "Stop this job (terminates pw.x and its MPI ranks)"
        )
        self.stop_button.clicked.connect(lambda: self.manager.stop(self.job))
        self.results_button = QPushButton("Results", self)
        self.results_button.setToolTip("Open the results: summary, trajectory and next steps")
        self.results_button.clicked.connect(lambda: self.results_requested.emit(self.job))
        self.open_button = QPushButton("Open Folder", self)
        self.open_button.setToolTip(f"Open {job.workdir}")
        self.open_button.clicked.connect(self.open_folder)

        # a cluster job: connection banner and the cluster actions
        self.banner = QLabel(self)
        self.banner.setWordWrap(True)
        self.banner.setProperty("role", "issue-warning")
        self.banner.hide()
        self.connect_button = QPushButton("Connect", self)
        self.connect_button.setToolTip("Log in to the cluster again")
        self.connect_button.clicked.connect(lambda: self.manager.connect_cluster(self.job))
        self.connect_button.hide()
        self.fetch_button = QPushButton("Fetch", self)
        self.fetch_button.setToolTip("Download the job's directory (wavefunctions stay there)")
        self.fetch_button.clicked.connect(lambda: self.manager.fetch_remote(self.job))
        self.delete_remote_button = QPushButton("Delete Remote Files", self)
        self.delete_remote_button.setToolTip("Delete the finished job's directory on the cluster")
        self.delete_remote_button.clicked.connect(self._delete_remote)
        self.fetch_button.hide()
        self.delete_remote_button.hide()

        header = QGridLayout()
        header.addWidget(self.title, 0, 0)
        header.addWidget(self.status, 0, 1)
        header.addWidget(self.energy, 0, 2)
        header.setColumnStretch(3, 1)
        header.addWidget(self.stop_button, 0, 4)
        header.addWidget(self.results_button, 0, 5)
        header.addWidget(self.open_button, 0, 6)
        header.addWidget(self.detail, 1, 0, 1, 7)
        header.addWidget(self.problems, 2, 0, 1, 7)
        banner_row = QHBoxLayout()
        banner_row.addWidget(self.banner, 1)
        banner_row.addWidget(self.connect_button)
        banner_row.addWidget(self.fetch_button)
        banner_row.addWidget(self.delete_remote_button)
        header.addLayout(banner_row, 3, 0, 1, 7)

        # -------------------------------------------------------------- plots
        self.plots = {
            "scf": SeriesPlot("SCF accuracy", "SCF iteration", "Estimated accuracy (eV)", True),
            "energy": SeriesPlot("Total energy", "Ionic step", "E − E₀ (meV)"),
            "force": SeriesPlot("Max force", "Ionic step", "Max |F| per atom (eV/Å)", True),
            "pressure": SeriesPlot("Pressure", "Ionic step", "Pressure (GPa)"),
        }
        self.plots["scf"].setToolTip(
            "pw.x's estimated SCF accuracy in the current SCF. The line is conv_thr; during a "
            "relaxation pw.x tightens it as the forces drop (ions.upscale)."
        )
        self.plots["force"].setToolTip(
            "Largest force on an atom. pw.x's BFGS tests every force component against "
            "forc_conv_thr (the line), so |F| below it is enough but not required."
        )
        self.plots["pressure"].setToolTip(
            "QE's pressure P (positive under compression); the line is the target cell.press."
        )
        grid_widget = QWidget(self)
        grid = QGridLayout(grid_widget)
        grid.setContentsMargins(0, 0, 0, 0)
        for i, name in enumerate(("scf", "energy", "force", "pressure")):
            grid.addWidget(self.plots[name], i // 2, i % 2)
        self.plot_area = QSplitter(Qt.Orientation.Horizontal, self)
        self.plot_area.addWidget(grid_widget)

        # -------------------------------------------------------------- output and tables
        self.output = QPlainTextEdit(self)
        self.output.setReadOnly(True)
        self.output.setFont(monospace_font())
        self.output.setMaximumBlockCount(MAX_LINES)
        self.output.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.output.setAccessibleName("pw.x output")
        self.output.setPlainText("\n".join(job.output))
        self.output.moveCursor(QTextCursor.MoveOperation.End)
        # Follow the output's end until the user scrolls up (and again once they are back).
        # The range also grows when the layout settles or lines arrive: stay at its end then.
        self._following = True
        bar = self.output.verticalScrollBar()
        bar.valueChanged.connect(self._on_scrolled)
        bar.rangeChanged.connect(self._on_output_range)
        self.steps_table = _table(STEP_COLUMNS, "Ionic steps", self)
        self.scf_table = _table(SCF_COLUMNS, "Current SCF", self)
        self.tabs = QTabWidget(self)
        self.tabs.addTab(self.output, "Output")
        self.tabs.addTab(self.steps_table, "Ionic Steps")
        self.tabs.addTab(self.scf_table, "SCF")

        self.workflow_table = _table(WORKFLOW_COLUMNS, "Workflow steps", self)
        self.workflow_table.horizontalHeader().setStretchLastSection(True)
        self.workflow_table.setToolTip("Double-click a finished step to open its results")
        self.workflow_table.doubleClicked.connect(self._on_step_activated)
        self.workflow_table.setVisible(job.is_workflow)

        body = QSplitter(Qt.Orientation.Vertical, self)
        body.addWidget(self.plot_area)
        body.addWidget(self.tabs)
        body.setStretchFactor(0, 3)
        body.setStretchFactor(1, 2)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addLayout(header)
        layout.addWidget(self.workflow_table)  # as tall as its rows (a workflow has few)
        layout.addWidget(body, 1)

        self._clock = QTimer(self)
        self._clock.setInterval(1000)
        self._clock.timeout.connect(self._tick)
        manager.job_progress.connect(self._on_progress)
        manager.job_changed.connect(self._on_changed)
        manager.job_output.connect(self._on_output)
        self.refresh()

    # ------------------------------------------------------------------ updates
    def _on_progress(self, job: Job) -> None:
        if job is self.job:
            self.refresh()

    def _on_changed(self, job: Job) -> None:
        if job is self.job:
            self.refresh()

    def _on_scrolled(self, value: int) -> None:
        self._following = value >= self.output.verticalScrollBar().maximum()

    def _on_output_range(self, _low: int, high: int) -> None:
        if self._following:
            self.output.verticalScrollBar().setValue(high)

    def _on_output(self, job: Job, line: str) -> None:
        if job is self.job:
            self.output.appendPlainText(line)

    def refresh(self) -> None:
        """Redraw everything from the job's current state (cheap: a few hundred points)."""
        self._refresh_header()
        job, progress, targets = self.job, self.job.progress, self.job.targets
        shown = visible_plots(targets, progress)
        for name, plot in self.plots.items():
            plot.setVisible(name in shown)
        if job.is_workflow:  # bands and nscf runs have no SCF to plot
            self.plot_area.setVisible(progress is not None and bool(progress.scf))
            self._fill_workflow()
        if progress is not None:
            self._plot(progress, targets)
            self._fill_tables(progress)
            if len(progress.steps) != self._steps_shown:
                self._steps_shown = len(progress.steps)
                self._show_geometry(progress, targets)
        running = job.status == "running"
        if running and not self._clock.isActive():
            self._clock.start()
        elif not running:
            self._clock.stop()

    def _tick(self) -> None:
        self._refresh_header()
        if self.job.is_workflow:
            self._fill_workflow()

    def _fill_workflow(self) -> None:
        rows = step_rows(self.job)
        self.workflow_table.setRowCount(len(rows))
        for r, values in enumerate(rows):
            for c, text in enumerate(values):
                item = QTableWidgetItem(text)
                if c == 4:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                if c == 5:
                    item.setToolTip(text)
                self.workflow_table.setItem(r, c, item)
        table = self.workflow_table
        height = table.horizontalHeader().height() + 2 * table.frameWidth()
        height += sum(table.rowHeight(r) for r in range(min(len(rows), MAX_STEP_ROWS)))
        table.setFixedHeight(height)

    def _on_step_activated(self, index: object) -> None:
        row = self.workflow_table.currentRow()
        item = self.workflow_table.item(row, 0) if row >= 0 else None
        if item is not None:
            self.step_requested.emit(self.job, item.text())

    def _refresh_header(self) -> None:
        job = self.job
        self.status.setText(status_text(job))
        self._refresh_cluster()
        problem = job.status in ("failed", "timeout", "interrupted", "error")
        muted = job.status in ("queued", "cancelled")
        self.status.setProperty("role", "issue-error" if problem else "muted" if muted else "")
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)
        self.detail.setText(detail_text(job))
        step = job.progress.last_step if job.progress is not None else None
        self.energy.setText(f"E = {step.energy_ev:.6f} eV" if step is not None else "")
        self.stop_button.setEnabled(not job.finished)
        self.results_button.setVisible(job.finished and not job.is_workflow)
        self.results_button.setEnabled(job.run is not None)
        if job.finished and (job.diagnoses or (job.message and job.status != "done")):
            lines = [f"Problem: {d.message} Fix: {d.suggestion}" for d in job.diagnoses]
            if not lines:
                lines = [f"Note: {job.message}"]
            self.problems.setText("\n".join(lines))
            self.problems.show()
        else:
            self.problems.hide()

    def _refresh_cluster(self) -> None:
        job = self.job
        remote = job.remote
        shown = remote is not None
        self.fetch_button.setVisible(shown)
        self.delete_remote_button.setVisible(shown)
        self.delete_remote_button.setEnabled(job.finished)
        lost = shown and job.disconnected
        self.connect_button.setVisible(lost)
        if remote is None:
            self.banner.hide()
            return
        if lost:
            self.banner.setText(
                f"Warning: cannot reach {remote.profile.host}. The job keeps running on the "
                "cluster; this shows its last known state. Connect to log in again."
            )
        else:
            self.banner.setText(f"Cluster {job.cluster_text}")
        self.banner.setProperty("role", "issue-warning" if lost else "muted")
        self.banner.style().unpolish(self.banner)
        self.banner.style().polish(self.banner)
        self.banner.show()

    def _delete_remote(self) -> None:
        if ask_delete_remote(self, self.job):
            self.manager.delete_remote_files(self.job)

    def _plot(self, progress: PwProgress, targets: RunTargets | None) -> None:
        scf = progress.scf
        self.plots["scf"].set_series([it.iteration for it in scf], [it.accuracy_ev for it in scf])
        steps = progress.steps
        xs = [s.index + 1 for s in steps]
        e0 = steps[0].energy_ev if steps else 0.0
        self.plots["energy"].set_series(xs, [(s.energy_ev - e0) * 1000.0 for s in steps])
        self.plots["energy"].setToolTip(f"E₀ = {e0:.6f} eV, the first ionic step" if steps else "")
        self.plots["force"].set_series(xs, [s.max_force_ev_ang for s in steps])
        self.plots["pressure"].set_series(xs, [s.pressure_gpa for s in steps])
        if targets is not None:
            thr = targets.conv_thr_ev
            self.plots["scf"].set_threshold("conv_thr", thr, f"conv_thr {thr:.1e} eV")
            f = targets.forc_conv_thr_ev_ang
            label = f"forc_conv_thr {f:.1e} eV/Å" if f is not None else ""
            self.plots["force"].set_threshold("forc_conv_thr", f, label)
            press = targets.press_gpa
            label = f"press {press:g} GPa" if press is not None else ""
            self.plots["pressure"].set_threshold("press", press, label)

    def _fill_tables(self, progress: PwProgress) -> None:
        steps = progress.steps
        self.steps_table.setRowCount(len(steps))
        previous: float | None = None
        for row, s in enumerate(steps):
            delta = None if previous is None else s.energy_ev - previous
            previous = s.energy_ev
            label = f"{s.index + 1} (final SCF)" if s.final_scf else str(s.index + 1)
            self.steps_table.setItem(row, 0, QTableWidgetItem(label))
            self.steps_table.setItem(row, 1, _cell(s.energy_ev, ".6f"))
            self.steps_table.setItem(row, 2, _cell(delta, ".2e"))
            self.steps_table.setItem(row, 3, _cell(s.max_force_ev_ang, ".4f"))
            self.steps_table.setItem(row, 4, _cell(s.pressure_gpa, ".3f"))
            self.steps_table.setItem(row, 5, _cell(s.scf_iterations, "d"))
        scf = progress.scf
        self.scf_table.setRowCount(len(scf))
        for row, it in enumerate(scf):
            self.scf_table.setItem(row, 0, _cell(it.iteration, "d"))
            self.scf_table.setItem(row, 1, _cell(it.energy_ev, ".6f"))
            self.scf_table.setItem(row, 2, _cell(it.accuracy_ev, ".2e"))

    def _show_geometry(self, progress: PwProgress, targets: RunTargets | None) -> None:
        if targets is None or not targets.moves_ions or progress.last_step is None:
            return
        atoms = atoms_of_step(progress.last_step, self.job.pbc)
        if atoms is None:
            return
        if self.view is None:
            self.view = StructureView(atoms, self)
            self.view.setAccessibleName("Current geometry")
            self.plot_area.addWidget(self.view)
            self.plot_area.setStretchFactor(0, 3)
            self.plot_area.setStretchFactor(1, 2)
        else:
            self.view.set_atoms(atoms)

    # ------------------------------------------------------------------ actions
    def open_folder(self) -> None:
        if Path(self.job.workdir).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.job.workdir)))

    def restyle(self) -> None:
        for plot in self.plots.values():
            plot.restyle()
        if self.view is not None:
            self.view.redraw(reset_camera=False)

    def dispose(self) -> None:
        self._clock.stop()
        for signal, slot in (
            (self.manager.job_progress, self._on_progress),
            (self.manager.job_changed, self._on_changed),
            (self.manager.job_output, self._on_output),
        ):
            signal.disconnect(slot)
        if self.view is not None:
            self.view.dispose()


__all__ = [
    "MonitorDocument",
    "atoms_of_step",
    "detail_text",
    "step_label",
    "step_rows",
    "visible_plots",
]
