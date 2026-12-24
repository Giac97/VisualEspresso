# SPDX-License-Identifier: GPL-3.0-or-later
"""The runs of a project side by side (M7 WP2): a view of :mod:`pwgui.core.compare`.

Tests read ``table``, ``shown_runs()``, ``notes`` and ``plot.points()``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.compare import (
    QUANTITIES,
    Comparison,
    Quantity,
    Run,
    compare,
    comparison_csv,
    default_quantities,
    sort_key,
    value_text,
)
from pwgui.core.project.store import BatchRecord
from pwgui.errors import PwguiError
from pwgui.gui.plots import CurvesPlot
from pwgui.gui.workers import run_in_background

FIXED = ("Run", "Formula", "Status")
ID_ROLE = Qt.ItemDataRole.UserRole + 1
MAX_LABELS = 12  # more names than this would cover the points


def _padded(values: Sequence[float], above: float = 0.15) -> tuple[float, float]:
    low, high = min(values), max(values)
    span = (high - low) or abs(high) or 1.0
    return low - 0.15 * span, high + above * span


class _Cell(QTableWidgetItem):
    """A cell that sorts by its value: numbers, then texts, then what is missing."""

    def __init__(self, text: str, value: float | str | None) -> None:
        super().__init__(text)
        self.value = value
        if isinstance(value, float):
            self.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

    def __lt__(self, other: QTableWidgetItem) -> bool:
        if isinstance(other, _Cell):
            return sort_key(self.value) < sort_key(other.value)
        return super().__lt__(other)


class CompareDocument(QWidget):
    """A sortable table of runs, with a plot of one quantity against another."""

    #: "calculation" or "workflow", id
    run_activated = Signal(str, str)

    def __init__(
        self,
        read: Callable[[], tuple[list[Run], list[BatchRecord]] | None],
        name: str,
        folder: Path,
        parent: QWidget | None = None,
    ) -> None:
        """``read`` gives the project's runs and batches (None: the project is closed)."""
        super().__init__(parent)
        self._read = read
        self.folder = folder
        self.runs: list[Run] = []
        self.hidden: set[str] = set()
        self.comparison = Comparison(())
        self._chosen: list[str] | None = None  # quantity keys; None: the default ones
        self._updating = False

        title = QLabel(f"Comparison: {name}")
        title.setProperty("role", "heading")
        self.batch = QComboBox()
        self.batch.setAccessibleName("Runs to show")
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter by name or formula")
        self.filter.setClearButtonEnabled(True)
        self.reference = QComboBox()
        self.reference.setAccessibleName("Reference of ΔE")
        self.reference.setToolTip(
            "ΔE per atom is relative to this run. It is given for runs of the same composition "
            "and method only."
        )
        self.columns = QToolButton()
        self.columns.setText("Columns")
        self.columns.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.columns.setMenu(QMenu(self.columns))
        self.hide_button = QPushButton("Hide Selected")
        self.show_button = QPushButton("Show All")
        self.refresh_button = QPushButton("Refresh")
        self.export_button = QPushButton("Export CSV…")
        top = QHBoxLayout()
        top.addWidget(self.batch)
        top.addWidget(self.filter, 1)
        top.addWidget(QLabel("ΔE relative to"))
        top.addWidget(self.reference)
        top.addWidget(self.columns)

        self.table = QTableWidget(0, 0)
        self.table.setAccessibleName("Runs")
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().hide()
        self.table.setSortingEnabled(True)
        self.table.horizontalHeader().setSortIndicatorClearable(True)
        self.table.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.doubleClicked.connect(lambda index: self._activate(index.row()))

        self.x_axis = QComboBox()
        self.x_axis.setAccessibleName("Horizontal axis")
        self.y_axis = QComboBox()
        self.y_axis.setAccessibleName("Vertical axis")
        self.plot = CurvesPlot("Comparison", "", "", legend=False)
        axes = QHBoxLayout()
        axes.addWidget(self.y_axis)
        axes.addWidget(QLabel("against"))
        axes.addWidget(self.x_axis)
        axes.addStretch(1)
        chart = QWidget()
        chart_layout = QVBoxLayout(chart)
        chart_layout.setContentsMargins(0, 0, 0, 0)
        chart_layout.addLayout(axes)
        chart_layout.addWidget(self.plot, 1)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.table)
        splitter.addWidget(chart)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setChildrenCollapsible(False)

        self.notes = QLabel()
        self.notes.setWordWrap(True)
        self.status = QLabel()
        self.status.setProperty("role", "muted")
        bottom = QHBoxLayout()
        bottom.addWidget(self.status, 1)
        for button in (
            self.hide_button,
            self.show_button,
            self.refresh_button,
            self.export_button,
        ):
            button.setAutoDefault(False)
            bottom.addWidget(button)
        layout = QVBoxLayout(self)
        layout.addWidget(title)
        layout.addLayout(top)
        layout.addWidget(splitter, 1)
        layout.addWidget(self.notes)
        layout.addLayout(bottom)

        self.batch.currentIndexChanged.connect(lambda _: self._update())
        self.filter.textChanged.connect(lambda _: self._update())
        self.reference.currentIndexChanged.connect(lambda _: self._update())
        for axis in (self.x_axis, self.y_axis):
            axis.currentIndexChanged.connect(lambda _: self._update_plot())
        self.hide_button.clicked.connect(self.hide_selected)
        self.show_button.clicked.connect(self.show_all)
        self.refresh_button.clicked.connect(self.refresh)
        self.export_button.clicked.connect(self._export)
        self.refresh()

    # ------------------------------------------------------------------ data
    def refresh(self) -> None:
        """Read the project's runs again."""
        found = self._read()
        if found is None:
            self.status.setText("The project is closed.")
            return
        self.runs, batches = found
        chosen = self.batch.currentData()
        self._updating = True
        self.batch.clear()
        self.batch.addItem("All runs", None)
        for b in reversed(batches):
            self.batch.addItem(f"Batch: {b.name}", b.id)
        self.batch.setCurrentIndex(max(0, self.batch.findData(chosen)))
        self._updating = False
        self._update()

    def show_batch(self, batch_id: str) -> None:
        self.batch.setCurrentIndex(max(0, self.batch.findData(batch_id)))

    def shown_runs(self) -> list[Run]:
        batch = self.batch.currentData()
        words = self.filter.text().lower().split()
        return [
            r
            for r in self.runs
            if r.id not in self.hidden
            and (batch is None or r.batch_id == batch)
            and all(w in f"{r.label} {r.formula}".lower() for w in words)
        ]

    def quantities(self) -> list[Quantity]:
        """The columns shown."""
        if self._chosen is None:
            return default_quantities(self.comparison)
        return [q for q in self.comparison.available() if q.key in self._chosen]

    def set_quantities(self, keys: Sequence[str]) -> None:
        self._chosen = list(keys)
        self._update()

    def _update(self) -> None:
        if self._updating:
            return
        self._updating = True
        runs = self.shown_runs()
        reference = self.reference.currentData()
        self.reference.clear()
        self.reference.addItem("Lowest of each composition", None)
        for r in runs:
            if r.comparable:
                self.reference.addItem(r.label, r.id)
        self.reference.setCurrentIndex(max(0, self.reference.findData(reference)))
        try:
            self.comparison = compare(runs, self.reference.currentData())
        except PwguiError as exc:
            self.comparison = Comparison(tuple(runs), notes=(str(exc),))
        self._fill_table()
        self._fill_columns()
        self._fill_axes()
        self._updating = False
        self._update_plot()
        self.notes.setText("\n".join(f"Note: {n}" for n in self.comparison.notes))
        self.notes.setVisible(bool(self.comparison.notes))
        left_out = len(self.runs) - len(runs)
        self.status.setText(
            f"{len(runs)} run{'s' if len(runs) != 1 else ''}"
            + (f", {left_out} not shown" if left_out else "")
        )
        self.show_button.setEnabled(bool(self.hidden))
        self.export_button.setEnabled(bool(runs))

    def _fill_table(self) -> None:
        quantities = self.quantities()
        header = self.table.horizontalHeader()
        column, order = header.sortIndicatorSection(), header.sortIndicatorOrder()
        old = self.table.horizontalHeaderItem(column) if column >= 0 else None
        sorted_by = old.text() if old is not None else None
        titles = [*FIXED, *(q.title for q in quantities)]
        self.table.setSortingEnabled(False)  # or rows move while they are filled
        self.table.clear()
        self.table.setColumnCount(len(titles))
        self.table.setRowCount(len(self.comparison.runs))
        self.table.setHorizontalHeaderLabels(titles)
        for row, run in enumerate(self.comparison.runs):
            for i, text in enumerate((run.label, run.formula, run.status)):
                cell = _Cell(text, text)
                cell.setData(ID_ROLE, run.id)
                self.table.setItem(row, i, cell)
            for i, q in enumerate(quantities, start=len(FIXED)):
                value = run.values.get(q.key)
                self.table.setItem(row, i, _Cell(value_text(q, value), value))
        header.setSortIndicator(titles.index(sorted_by) if sorted_by in titles else -1, order)
        self.table.setSortingEnabled(True)

    def _fill_columns(self) -> None:
        menu = self.columns.menu()
        menu.clear()
        shown = {q.key for q in self.quantities()}
        group = ""
        for q in self.comparison.available():
            if q.group != group:
                group = q.group
                menu.addSection(group)
            action = QAction(q.title, menu)
            action.setCheckable(True)
            action.setChecked(q.key in shown)
            action.setData(q.key)
            action.toggled.connect(lambda on, key=q.key: self._toggle(key, on))
            menu.addAction(action)

    def _toggle(self, key: str, on: bool) -> None:
        keys = [q.key for q in self.quantities()]
        # rebuilt after the menu has closed: its actions must not vanish under the click
        self._chosen = [*keys, key] if on else [k for k in keys if k != key]
        self._updating = True
        self._fill_table()
        self._updating = False

    def _fill_axes(self) -> None:
        numeric = [
            q
            for q in self.comparison.available()
            if any(isinstance(r.values.get(q.key), float) for r in self.comparison.runs)
        ]
        # total energies of different elements say nothing side by side
        energies = ("formation_ev", "relative_ev", "energy_atom_ev")
        shown = {q.key for q in default_quantities(self.comparison)}
        energy = next((k for k in energies if k in shown), energies[-1])
        for axis, usual in ((self.x_axis, "volume_atom"), (self.y_axis, energy)):
            chosen = axis.currentData() or usual
            axis.clear()
            for q in numeric:
                axis.addItem(q.title, q.key)
            axis.setCurrentIndex(max(0, axis.findData(chosen)))

    def _update_plot(self) -> None:
        if self._updating:
            return
        x, y = self.x_axis.currentData(), self.y_axis.currentData()
        points, labels = [], []
        for run in self.comparison.runs:
            a, b = run.values.get(x), run.values.get(y)
            if isinstance(a, float) and isinstance(b, float):
                points.append((a, b))
                labels.append(run.label)
        if len(labels) > MAX_LABELS:
            labels = [""] * len(labels)
        self.plot.set_points("runs", points, labels)
        if points:  # room for the names, which stand above their points
            self.plot.set_ranges(
                _padded([p[0] for p in points]), _padded([p[1] for p in points], above=0.35)
            )
        if x and y:
            self.plot.getPlotItem().setLabel("bottom", QUANTITIES[x].title)
            self.plot.getPlotItem().setLabel("left", QUANTITIES[y].title)

    def restyle(self) -> None:
        self.plot.restyle()

    # ------------------------------------------------------------------ actions
    def _run_at(self, row: int) -> str:
        item = self.table.item(row, 0)
        return str(item.data(ID_ROLE)) if item is not None else ""

    def _activate(self, row: int) -> None:
        run = next((r for r in self.runs if r.id == self._run_at(row)), None)
        if run is not None:
            self.run_activated.emit(run.kind, run.id)

    def hide_selected(self) -> None:
        rows = {i.row() for i in self.table.selectedIndexes()}
        if rows:
            self.hidden |= {self._run_at(row) for row in rows}
            self._update()

    def show_all(self) -> None:
        self.hidden.clear()
        self._update()

    def ask_csv_path(self) -> str:
        """Where to save (tests patch this)."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", str(self.folder / "comparison.csv"), "CSV files (*.csv)"
        )
        return path

    def _export(self) -> None:
        if not (path := self.ask_csv_path()):
            return
        target, text = Path(path), comparison_csv(self.comparison, self.quantities())
        run_in_background(
            lambda: target.write_text(text, encoding="utf-8"),
            lambda _: self.status.setText(f"Wrote {target}"),
            lambda exc: self.status.setText(f"Error: cannot write {target}: {exc}"),
            self,
        )


__all__ = ["CompareDocument"]
