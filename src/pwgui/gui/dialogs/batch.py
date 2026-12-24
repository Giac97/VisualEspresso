# SPDX-License-Identifier: GPL-3.0-or-later
"""Run for Several Structures (M7 WP1): tick structures, set up the calculation on the first of
them, see what each run would be, and queue them.

A view of :func:`pwgui.core.batch.plan_batch`: the plan is worked out in the background and
shown one row per structure; ``plan`` and ``run_spec`` are what the main window queues.
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pwgui.config import Config
from pwgui.core.batch import BatchItem, BatchPlan, batch_options, item_summary, plan_batch
from pwgui.core.qe.options import CalcOptions
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.remote.profiles import ClusterProfile
from pwgui.core.run.local import RunSpec
from pwgui.core.structure.io import read_structure
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.flow import Flow, outline_options
from pwgui.errors import PwguiError
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.help_viewer import leave_help_usable
from pwgui.gui.workers import run_in_background

COLUMNS = ("Structure", "Formula", "Atoms", "Cutoffs", "k-points", "Steps", "State")


class BatchDialog(QDialog):
    """Pick structures and settings for a batch. After ``exec()`` is accepted, :attr:`plan`,
    :attr:`run_spec` and the cluster say what to queue."""

    def __init__(
        self,
        structures: Sequence[Structure],
        ticked: Sequence[str],
        config: Config,
        library: PseudoLibrary,
        parent: QWidget | None = None,
        qe_version: str | None = None,
        flow: Flow | None = None,
    ) -> None:
        super().__init__(parent)
        leave_help_usable(self)
        self.flow = flow  # a custom workflow: it has the settings, the setup only the resources
        self.setWindowTitle(
            "Run for Several Structures" if flow is None else f"Run Workflow: {flow.name}"
        )
        self.config = config
        self.library = library
        self.qe_version = qe_version
        self.structures: list[Structure] = []
        #: for any structure (core batch_options)
        self.options: CalcOptions | None = None if flow is None else CalcOptions()
        self._shown: CalcOptions | None = None  # the same, to open the setup again
        self.pseudos: dict[str, str] = {}  # element → file, as chosen in the setup
        cpus = os.cpu_count() or 1
        self.run_spec = RunSpec(nprocs=1 if flow is None else min(config.default_nprocs, cpus))
        self.cluster: ClusterProfile | None = None
        self.nodes: int | None = None
        self.plan: BatchPlan | None = None
        self._generation = 0  # drops plans of earlier settings
        self._filling = False

        layout = QVBoxLayout(self)
        intro = QLabel(
            "Tick the structures and set up the calculation once. Every run uses the same "
            "pseudopotentials and the cutoffs of the most demanding element, so the energies can "
            "be compared; the k-mesh follows each cell."
            if flow is None
            else "Tick the structures to run the workflow for. All use the same pseudopotentials, "
            "and each step the same cutoffs; the k-mesh follows each cell."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        row = QHBoxLayout()
        self.name_edit = QLineEdit()
        self.name_edit.setAccessibleName("Name of the batch")
        self.name_edit.setPlaceholderText("Name of the batch")
        self.add_button = QPushButton("Add Files…")
        self.add_button.clicked.connect(lambda: self.add_files(self.ask_files()))
        self.tick_all = QCheckBox("Tick all")
        self.tick_all.clicked.connect(self._tick_all)
        row.addWidget(self.name_edit, 1)
        row.addWidget(self.tick_all)
        row.addWidget(self.add_button)
        layout.addLayout(row)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)
        self.table.itemChanged.connect(self._on_item_changed)
        self.table.itemSelectionChanged.connect(self._show_issues)
        layout.addWidget(self.table, 1)
        self.issues = QPlainTextEdit()
        self.issues.setReadOnly(True)
        self.issues.setAccessibleName("Issues of the selected structure")
        self.issues.setMaximumHeight(110)
        layout.addWidget(self.issues)

        row = QHBoxLayout()
        self.setup_button = QPushButton(
            "Set Up Calculation…" if flow is None else "Resources and Pseudopotentials…"
        )
        self.setup_button.clicked.connect(self.set_up)
        self.status = QLabel()
        self.status.setWordWrap(True)
        row.addWidget(self.setup_button)
        row.addWidget(self.status, 1)
        layout.addLayout(row)

        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.queue_button = QPushButton("Queue Runs")
        self.buttons.addButton(self.queue_button, QDialogButtonBox.ButtonRole.AcceptRole)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        self.resize(900, 600)
        for structure in structures:
            self._add(structure, structure.id in ticked)
        self._update()

    # ------------------------------------------------------------------ structures
    def _add(self, structure: Structure, ticked: bool) -> None:
        if any(s.id == structure.id for s in self.structures):
            return
        self._filling = True
        self.structures.append(structure)
        row = self.table.rowCount()
        self.table.insertRow(row)
        texts = [structure.label or structure.formula, structure.formula, str(structure.nat)]
        for column in range(len(COLUMNS)):
            item = QTableWidgetItem(texts[column] if column < len(texts) else "")
            if column == 0:
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if ticked else Qt.CheckState.Unchecked)
            self.table.setItem(row, column, item)
        self._filling = False

    def ask_files(self) -> list[str]:
        """Structure files to add (tests patch this)."""
        paths, _ = QFileDialog.getOpenFileNames(self, "Add Structures")
        return list(paths)

    def add_files(self, paths: Sequence[str | Path]) -> None:
        failed = []
        for path in paths:
            try:
                self._add(read_structure(path), True)
            except (PwguiError, OSError) as exc:
                failed.append(f"{Path(path).name}: {exc}")
        self._update()
        if failed:
            self.issues.setPlainText("Not added:\n" + "\n".join(failed))

    def _cell(self, row: int, column: int) -> QTableWidgetItem:
        item = self.table.item(row, column)
        assert item is not None  # every cell is filled in _add
        return item

    def ticked(self) -> list[Structure]:
        return [
            s
            for row, s in enumerate(self.structures)
            if self._cell(row, 0).checkState() == Qt.CheckState.Checked
        ]

    def set_ticked(self, structure_id: str, on: bool = True) -> None:
        row = [s.id for s in self.structures].index(structure_id)
        self._cell(row, 0).setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)

    def _tick_all(self, on: bool) -> None:
        self._filling = True
        for row in range(self.table.rowCount()):
            self._cell(row, 0).setCheckState(
                Qt.CheckState.Checked if on else Qt.CheckState.Unchecked
            )
        self._filling = False
        self._update()

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if not self._filling and item.column() == 0:
            self._update()

    # ------------------------------------------------------------------ settings
    def set_up(self) -> None:
        """Open the calculation setup on the first ticked structure and take its settings."""
        ticked = self.ticked()
        if not ticked:
            return
        dialog = CalculationSetupDialog(
            ticked[0], self.config, self, qe_version=self.qe_version, library=self.library
        )
        if self.flow is not None:
            self._set_resources(dialog, self.flow)
            return
        if self._shown is not None:
            dialog.set_options(self._shown)
        dialog.set_batch()
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.run_request is not None:
            self.use_settings(dialog)

    def _set_resources(self, dialog: CalculationSetupDialog, flow: Flow) -> None:
        """How to run the workflow, and the pseudopotentials that the user changes."""
        first = dataclasses.replace(outline_options(flow), properties=())
        dialog.set_options(first)
        dialog.set_resources_only()
        if self.plan is not None:
            dialog.choose_pseudos({e: p.path for e, p in self.plan.pseudos.items()})
        dialog.set_run_spec(self.run_spec)
        before = dialog.selected_pseudos()
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.run_request is None:
            return
        for element, info in dialog.selected_pseudos().items():
            if info is not None and info != before[element]:
                self.pseudos[element] = str(info.path)
        self.run_spec = dialog.run_request[1]
        self.cluster, self.nodes = dialog.run_cluster, dialog.run_nodes
        self._update()

    def use_settings(self, dialog: CalculationSetupDialog) -> None:
        """The settings of ``dialog`` (its Run was pressed) for every structure."""
        if dialog.run_request is None:
            return
        template, spec = dialog.run_request
        try:
            self.options = batch_options(dialog.options(), template)
        except PwguiError as exc:
            self.options = None
            self._update()
            self.status.setText(str(exc))
            return
        # values by label stay as they were typed, without those by element
        self._shown = dataclasses.replace(
            self.options, hubbard=dialog.options().hubbard, per_kind=dialog.options().per_kind
        )
        self.pseudos = {p.element: str(p.path) for p in template.pseudos.values()}
        self.run_spec = spec
        self.cluster, self.nodes = dialog.run_cluster, dialog.run_nodes
        self._update()

    # ------------------------------------------------------------------ plan
    def _update(self) -> None:
        """Work out the plan again (in the background) for the ticked structures."""
        self._generation += 1
        generation = self._generation
        self.plan = None
        ticked = self.ticked()
        self.tick_all.setChecked(bool(ticked) and len(ticked) == len(self.structures))
        self.setup_button.setEnabled(bool(ticked))
        self.queue_button.setEnabled(False)
        self._show_plan({})
        options = self.options
        if not ticked or options is None:
            self.status.setText(
                "Set up the calculation." if ticked else "Tick at least one structure."
            )
            return
        self.status.setText("Checking the inputs…")
        elements = {e for s in ticked for e in s.elements}
        pseudos = {e: f for e, f in self.pseudos.items() if e in elements}

        def work() -> BatchPlan:
            return plan_batch(
                ticked,
                options,
                self.library,
                pseudos=pseudos,
                use_family=self.flow is not None or options.pseudo_family is not None,
                qe_version=self.qe_version,
                flow=self.flow,
            )

        def done(plan: BatchPlan) -> None:
            if generation != self._generation:
                return
            self.plan = plan
            self._show_plan({i.structure.id: i for i in plan.items})
            ready, left = len(plan.runnable), len(plan.items) - len(plan.runnable)
            self.status.setText(
                f"{ready} ready"
                + (f", {left} left out because of errors" if left else "")
                + (f". {self._where()}" if self.flow is not None else "")
            )
            self.queue_button.setText(f"Queue {ready} Run{'s' if ready != 1 else ''}")
            self.queue_button.setEnabled(ready > 0)

        def failed(exc: BaseException) -> None:
            if generation == self._generation:
                self.status.setText(f"Error: {exc}")

        run_in_background(work, done, failed, owner=self)

    def _where(self) -> str:
        n = self.run_spec.nprocs
        where = f"on {self.cluster.name}" if self.cluster is not None else "on this computer"
        return f"Each runs {where} with {n} process{'es' if n != 1 else ''}."

    def _show_plan(self, items: dict[str, BatchItem]) -> None:
        self._filling = True
        for row, structure in enumerate(self.structures):
            item = items.get(structure.id)
            texts = ["", "", "", ""]
            if item is not None:
                about = item_summary(item)
                levels = [i.level for _, i in item.issues]
                warned = f"{levels.count('warning')} warning(s)" if "warning" in levels else "Ready"
                state = warned if item.ok else "Error: left out"
                texts = [about["cutoffs"], about["kpoints"], about["steps"], state]
            for column, text in enumerate(texts, start=3):
                self._cell(row, column).setText(text)
        self._filling = False
        self._show_issues()

    def _show_issues(self) -> None:
        """The issues of the selected structure, else of every one with errors."""
        if self.plan is None:
            self.issues.clear()
            return
        rows = {i.row() for i in self.table.selectedIndexes()}
        chosen = {self.structures[row].id for row in rows}
        lines = [
            f"{item.label}{' · ' + step if step else ''}: {issue}"
            for item in self.plan.items
            for step, issue in item.issues
            if (item.structure.id in chosen if chosen else issue.level == "error")
        ]
        self.issues.setPlainText("\n".join(lines))

    def batch_name(self) -> str:
        first = self.plan.runnable[0].label if self.plan and self.plan.runnable else "Batch"
        given = self.name_edit.text().strip()
        return given or (self.flow.name if self.flow is not None else f"{first} and others")


__all__ = ["BatchDialog"]
