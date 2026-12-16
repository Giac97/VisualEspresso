# SPDX-License-Identifier: GPL-3.0-or-later
"""Build → Search Structure Databases: a view of :mod:`pwgui.core.structure.optimade`.

Each ticked database is asked in its own background task; its answers fill the results table
as they arrive, and its failures stay in its own row of the Databases table (never a modal
dialog). Nothing goes out until the user presses Search.
"""

from __future__ import annotations

import dataclasses
import functools
import re
from dataclasses import dataclass
from typing import Any

from ase.data import atomic_numbers, chemical_symbols
from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from pwgui.config import Config
from pwgui.core.qe.validate import LEVEL_PREFIX, Issue
from pwgui.core.structure import optimade
from pwgui.core.structure.model import Structure
from pwgui.core.structure.optimade import Entry, OptimadeQuery, Page, Provider
from pwgui.core.structure.symmetry import SymmetryInfo, symmetry_info
from pwgui.errors import OptimadeError, PwguiError
from pwgui.gui import theme
from pwgui.gui.viewer3d.structure_view import StructureView
from pwgui.gui.workers import run_in_background

MATCH_TEXT = {
    "all": "all of them (and maybe others)",
    "exactly": "exactly these",
    "any": "any of them",
}
RESULT_COLUMNS = ("Database", "ID", "Formula", "Sites", "Elements")
STATUS_COLUMNS = ("Database", "Status", "")
_SEVERITY = {"info": 0, "warning": 1, "error": 2}
_ENTRY_ROLE = Qt.ItemDataRole.UserRole + 1


# ============================================================================ element picker
def table_position(z: int) -> tuple[int, int]:
    """Row and column (both from 0) of element ``z`` in an 18-column periodic table, with the
    lanthanides and actinides in rows 8 and 9 (row 7 is a gap)."""
    if 57 <= z <= 71:
        return 8, z - 57 + 2
    if 89 <= z <= 103:
        return 9, z - 89 + 2
    ends = (2, 10, 18, 36, 54, 86, 118)
    period = next(i for i, end in enumerate(ends) if z <= end)
    start = ends[period - 1] + 1 if period else 1
    i = z - start
    if period == 0:
        return 0, 0 if z == 1 else 17
    if period in (1, 2):
        return period, i if i < 2 else i + 10
    if period in (3, 4):
        return period, i
    if i < 2:
        return period, i
    return period, z - (68 if period == 5 else 100) - 1


class ElementPicker(QDialog):
    """A periodic table of toggle buttons."""

    def __init__(self, selected: tuple[str, ...] = (), parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Choose Elements")
        grid = QGridLayout()
        grid.setSpacing(2)
        self.buttons: dict[str, QToolButton] = {}
        for z in range(1, 119):
            symbol = chemical_symbols[z]
            button = QToolButton()
            button.setText(symbol)
            button.setCheckable(True)
            button.setProperty("role", "element")  # checked: accent (theme.py)
            button.setChecked(symbol in selected)
            button.setToolTip(f"{symbol} (Z = {z})")
            button.setAccessibleName(symbol)
            button.setFixedSize(34, 28)
            row, col = table_position(z)
            grid.addWidget(button, row, col)
            self.buttons[symbol] = button
        grid.setRowMinimumHeight(7, 10)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        clear = buttons.addButton("Clear", QDialogButtonBox.ButtonRole.ResetRole)
        clear.clicked.connect(self.clear)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(grid)
        layout.addWidget(buttons)

    def clear(self) -> None:
        for button in self.buttons.values():
            button.setChecked(False)

    def selected(self) -> tuple[str, ...]:
        """The checked elements, by atomic number."""
        return tuple(s for s, b in self.buttons.items() if b.isChecked())


def parse_elements(text: str) -> tuple[str, ...]:
    """``"pt, o"`` → ``("Pt", "O")``: symbols in any case, separated by spaces or commas.
    Unknown symbols are kept as typed, so the query's checks name them."""
    symbols = []
    for word in re.split(r"[\s,;]+", text.strip()):
        if not word:
            continue
        symbol = word[:1].upper() + word[1:].lower()
        symbols.append(symbol if symbol in atomic_numbers else word)
    return tuple(dict.fromkeys(symbols))


# ============================================================================ the dialog
@dataclass(frozen=True)
class Preview:
    """What a selected entry turned into (computed off the GUI thread)."""

    entry: Entry
    structure: Structure | None
    issues: tuple[Issue, ...]
    symmetry: SymmetryInfo | None


def _prepare(entry: Entry) -> Preview:
    issues = optimade.entry_issues(entry)
    if any(i.level == "error" for i in issues):
        return Preview(entry, None, tuple(issues), None)
    try:
        structure = optimade.to_structure(entry)
    except OptimadeError as exc:
        return Preview(entry, None, (Issue("error", "optimade.entry", str(exc)),), None)
    try:
        symmetry: SymmetryInfo | None = symmetry_info(structure)
    except (PwguiError, ValueError, RuntimeError):
        symmetry = None
    return Preview(entry, structure, tuple(issues), symmetry)


class DatabaseSearchDialog(QDialog):
    """Search OPTIMADE databases and import a structure. Non-modal: it stays open with its
    results, and **Import** emits :attr:`import_requested` (``MainWindow`` opens the
    structure as a document). Call :meth:`dispose` before discarding it (3D view)."""

    import_requested = Signal(object, str)  # Structure, source text

    def __init__(self, config: Config | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Search Structure Databases (OPTIMADE)")
        self.config = config
        self.providers: dict[str, Provider] = {p.key: p for p in optimade.providers(config)}
        self._issue_labels: dict[str, QLabel] = {}
        self._generation = 0
        self._state: dict[str, str] = {}  # key → searching, more, done, error, stopped
        self._pages: dict[str, Page] = {}
        self.errors: dict[str, OptimadeError] = {}
        self.entries: list[Entry] = []
        self.preview: Preview | None = None
        self._more_buttons: dict[str, QPushButton] = {}

        # ---- the form
        form_pane = QWidget()
        form_pane.setMaximumWidth(380)
        column = QVBoxLayout(form_pane)
        column.setContentsMargins(0, 0, 8, 0)
        heading = QLabel("Search for")
        heading.setProperty("role", "heading")
        column.addWidget(heading)
        self.form = QFormLayout()
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        column.addLayout(self.form)

        self.elements = QLineEdit()
        self.elements.setPlaceholderText("e.g. Pt O")
        self.elements.setAccessibleName("Elements")
        self.pick_button = QPushButton("Table…")
        self.pick_button.setToolTip("Choose the elements in a periodic table")
        self.pick_button.clicked.connect(self.pick_elements)
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(self.elements, 1)
        row_layout.addWidget(self.pick_button)
        self._add_row("Elements", row, "elements")
        self.match = QComboBox()
        for key, text in MATCH_TEXT.items():
            self.match.addItem(text, key)
        self._add_row("Containing", self.match, "match")
        self.nelements_min = self._any_spin(0, 10)
        self.nelements_max = self._any_spin(0, 10)
        span = QWidget()
        span_layout = QHBoxLayout(span)
        span_layout.setContentsMargins(0, 0, 0, 0)
        span_layout.addWidget(self.nelements_min)
        span_layout.addWidget(QLabel("to"))
        span_layout.addWidget(self.nelements_max)
        self._add_row("Number of elements", span, "nelements")
        self.formula = QLineEdit()
        self.formula.setPlaceholderText("e.g. TiO2 (reduced, any order)")
        self.formula.setAccessibleName("Formula")
        self._add_row("Formula", self.formula, "formula")
        self.nsites_max = self._any_spin(0, 10000)
        self._add_row("At most sites", self.nsites_max, "nsites")
        self.spacegroup = self._any_spin(0, 230)
        self.spacegroup.setToolTip(
            "International Tables number. Not every database can search by it: those that "
            "cannot say so in their row."
        )
        self._add_row("Space group", self.spacegroup, "spacegroup")
        self.raw = QLineEdit()
        self.raw.setPlaceholderText('OPTIMADE filter, e.g. nsites<=8 AND elements HAS "O"')
        self.raw.setAccessibleName("OPTIMADE filter")
        self.raw.setToolTip("Added to the criteria above with AND (for experts).")
        self._add_row("Filter", self.raw, "raw")

        heading = QLabel("Databases")
        heading.setProperty("role", "heading")
        column.addWidget(heading)
        self.provider_checks: dict[str, QCheckBox] = {}
        for p in self.providers.values():
            box = QCheckBox(p.name)
            box.setChecked(p.default)
            box.setToolTip(f"{p.description}\n{p.base_url}".strip())
            column.addWidget(box)
            self.provider_checks[p.key] = box
        self.databases_issue = QLabel()
        self.databases_issue.setWordWrap(True)
        self.databases_issue.hide()
        column.addWidget(self.databases_issue)
        note = QLabel(
            "Queries go only to the ticked databases, and only when you press Search. "
            "Their structures carry their own licences."
        )
        note.setProperty("role", "muted")
        note.setWordWrap(True)
        column.addWidget(note)
        buttons_row = QHBoxLayout()
        self.search_button = QPushButton("Search")
        self.search_button.setDefault(True)
        self.search_button.clicked.connect(self.search)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setAutoDefault(False)
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop)
        buttons_row.addStretch(1)
        buttons_row.addWidget(self.stop_button)
        buttons_row.addWidget(self.search_button)
        column.addLayout(buttons_row)
        column.addStretch(1)

        # ---- the answers
        answers = QWidget()
        answers_layout = QVBoxLayout(answers)
        answers_layout.setContentsMargins(0, 0, 0, 0)
        self.offline = QLabel()
        self.offline.setWordWrap(True)
        self.offline.setProperty("role", "issue-warning")
        self.offline.hide()
        answers_layout.addWidget(self.offline)
        self.status_table = QTableWidget(0, len(STATUS_COLUMNS))
        self.status_table.setHorizontalHeaderLabels(STATUS_COLUMNS)
        self.status_table.setAccessibleName("Databases")
        self.status_table.verticalHeader().hide()
        self.status_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.status_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.status_table.setWordWrap(True)
        header = self.status_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.status_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        answers_layout.addWidget(self.status_table)
        self.results = QTableWidget(0, len(RESULT_COLUMNS))
        self.results.setHorizontalHeaderLabels(RESULT_COLUMNS)
        self.results.setAccessibleName("Results")
        self.results.verticalHeader().hide()
        self.results.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.results.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.results.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.results.setSortingEnabled(True)
        self.results.horizontalHeader().setStretchLastSection(True)
        self.results.itemSelectionChanged.connect(self._selection_changed)
        self.results.itemDoubleClicked.connect(lambda _item: self.import_selected())
        answers_layout.addWidget(self.results, 1)

        # ---- the preview
        preview_pane = QWidget()
        preview_layout = QVBoxLayout(preview_pane)
        preview_layout.setContentsMargins(8, 0, 0, 0)
        self.view = StructureView(_placeholder_atoms(), self)
        preview_layout.addWidget(self.view, 1)
        self.info = QLabel("Select a result to see it here.")
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        preview_layout.addWidget(self.info)
        self.entry_issues = QLabel()
        self.entry_issues.setWordWrap(True)
        self.entry_issues.hide()
        preview_layout.addWidget(self.entry_issues)
        actions = QHBoxLayout()
        self.browser_button = QPushButton("Open in Browser")
        self.browser_button.setAutoDefault(False)
        self.browser_button.setEnabled(False)
        self.browser_button.clicked.connect(self.open_in_browser)
        self.import_button = QPushButton("Import")
        self.import_button.setAutoDefault(False)
        self.import_button.setEnabled(False)
        self.import_button.setToolTip("Open the structure as a new document (double-click a row)")
        self.import_button.clicked.connect(self.import_selected)
        actions.addStretch(1)
        actions.addWidget(self.browser_button)
        actions.addWidget(self.import_button)
        preview_layout.addLayout(actions)
        self.message = QLabel()
        self.message.setProperty("role", "muted")
        self.message.setWordWrap(True)
        preview_layout.addWidget(self.message)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(form_pane)
        splitter.addWidget(answers)
        splitter.addWidget(preview_pane)
        splitter.setStretchFactor(1, 3)
        splitter.setStretchFactor(2, 2)
        splitter.setChildrenCollapsible(False)
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        for button in close.buttons():
            if isinstance(button, QPushButton):
                button.setAutoDefault(False)
        close.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(splitter, 1)
        layout.addWidget(close)
        self.resize(1320, 720)

        for widget in (self.elements, self.formula, self.raw):
            widget.textChanged.connect(self.refresh)
        for spin in (self.nelements_min, self.nelements_max, self.nsites_max, self.spacegroup):
            spin.valueChanged.connect(self.refresh)
        self.match.currentIndexChanged.connect(self.refresh)
        for box in self.provider_checks.values():
            box.toggled.connect(self.refresh)
        self.refresh()

    # ------------------------------------------------------------------ form
    def _any_spin(self, low: int, high: int) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(low, high)
        spin.setSpecialValueText("any")
        return spin

    def _add_row(self, label: str, widget: QWidget, where: str) -> None:
        holder = QWidget()
        box = QVBoxLayout(holder)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(2)
        box.addWidget(widget)
        issue = QLabel()
        issue.setWordWrap(True)
        issue.hide()
        box.addWidget(issue)
        self._issue_labels[where] = issue
        self.form.addRow(label, holder)

    def pick_elements(self) -> None:
        picker = ElementPicker(parse_elements(self.elements.text()), self)
        if picker.exec() == QDialog.DialogCode.Accepted:
            self.elements.setText(" ".join(picker.selected()))

    def query(self) -> OptimadeQuery:
        def maybe(spin: QSpinBox) -> int | None:
            return spin.value() or None

        return OptimadeQuery(
            elements=parse_elements(self.elements.text()),
            match=str(self.match.currentData()),
            nelements_min=maybe(self.nelements_min),
            nelements_max=maybe(self.nelements_max),
            formula=self.formula.text().strip(),
            nsites_max=maybe(self.nsites_max),
            spacegroup=maybe(self.spacegroup),
            raw=self.raw.text().strip(),
        )

    def set_query(self, query: OptimadeQuery) -> None:
        """Fill the form from ``query`` (the inverse of :meth:`query`)."""
        self.elements.setText(" ".join(query.elements))
        self.match.setCurrentIndex(max(0, self.match.findData(query.match)))
        self.nelements_min.setValue(query.nelements_min or 0)
        self.nelements_max.setValue(query.nelements_max or 0)
        self.formula.setText(query.formula)
        self.nsites_max.setValue(query.nsites_max or 0)
        self.spacegroup.setValue(query.spacegroup or 0)
        self.raw.setText(query.raw)

    def chosen(self) -> list[Provider]:
        return [self.providers[k] for k, box in self.provider_checks.items() if box.isChecked()]

    def issues(self) -> list[Issue]:
        return optimade.query_issues(self.query())

    def refresh(self, *_args: object) -> None:
        """Show the query's issues under their fields; Search needs a valid query and a
        database."""
        issues = self.issues()
        for field_label in self._issue_labels.values():
            field_label.hide()
        shown: dict[str, int] = {}
        for issue in issues:
            label = self._issue_labels.get(issue.where or "")
            if label is None:
                continue
            severity = _SEVERITY[issue.level]
            if severity <= shown.get(issue.where or "", -1):
                continue
            shown[issue.where or ""] = severity
            _set_issue(label, issue)
        no_database = not self.chosen()
        if no_database:
            _set_issue(
                self.databases_issue,
                Issue("error", "search.no_database", "Tick at least one database."),
            )
        else:
            self.databases_issue.hide()
        errors = [i for i in issues if i.level == "error"]
        self.search_button.setEnabled(not errors and not no_database)
        self.search_button.setToolTip(
            f"{LEVEL_PREFIX['error']}: {errors[0].message}" if errors else ""
        )

    # ------------------------------------------------------------------ searching
    def searching(self) -> bool:
        return any(state in ("searching", "more") for state in self._state.values())

    def search(self) -> None:
        """Ask every ticked database, each in its own background task."""
        self.refresh()
        if not self.search_button.isEnabled():
            return
        query = self.query()
        self._generation += 1
        generation = self._generation
        self._state.clear()
        self._pages.clear()
        self.errors.clear()
        self.entries.clear()
        self.results.setRowCount(0)
        self._show_preview(None)
        self.offline.hide()
        self.message.clear()
        chosen = self.chosen()
        self.status_table.setRowCount(len(chosen))
        self._more_buttons.clear()
        for row, p in enumerate(chosen):
            name = QTableWidgetItem(p.name)
            name.setData(_ENTRY_ROLE, p.key)
            name.setToolTip(p.base_url)
            self.status_table.setItem(row, 0, name)
            self._state[p.key] = "searching"
            self._set_status(p.key, "Searching…")
            run_in_background(
                functools.partial(optimade.search, p, query),
                functools.partial(self._arrived, generation, p.key),
                functools.partial(self._failed, generation, p.key),
                owner=self,
            )
        self.stop_button.setEnabled(True)
        self._fit_status_table()

    def more(self, key: str) -> None:
        """The next page of ``key``'s results."""
        page = self._pages.get(key)
        if page is None or not page.more or self.searching():
            return
        self._state[key] = "more"
        self._more_button(key, False)
        self._set_status(key, f"{self._count_text(key)} · loading more…")
        self.stop_button.setEnabled(True)
        run_in_background(
            functools.partial(optimade.next_page, self.providers[key], page),
            functools.partial(self._arrived, self._generation, key),
            functools.partial(self._failed, self._generation, key),
            owner=self,
        )

    def stop(self) -> None:
        """Stop waiting: answers still on their way are dropped."""
        self._generation += 1
        for key, state in self._state.items():
            if state == "searching":
                self._state[key] = "stopped"
                self._set_status(key, "Stopped.")
            elif state == "more":
                self._state[key] = "done"
                self._set_status(key, self._count_text(key))
                self._more_button(key, True)
        self._finished_one()

    def _arrived(self, generation: int, key: str, page: Page) -> None:
        if generation != self._generation:
            return
        previous = self._pages.get(key)
        if previous is not None and page.total is None:  # later pages may not repeat it
            page = dataclasses.replace(page, total=previous.total)
        shown = len(self._shown(key)) + len(page.entries)
        self._pages[key] = page
        self._state[key] = "done"
        sorting = self.results.isSortingEnabled()
        self.results.setSortingEnabled(False)
        name = self.providers[key].name
        for entry in page.entries:
            index = len(self.entries)
            self.entries.append(entry)
            row = self.results.rowCount()
            self.results.insertRow(row)
            values: tuple[object, ...] = (
                name,
                entry.id,
                entry.formula,
                entry.nsites,
                entry.nelements,
            )
            for col, value in enumerate(values):
                item = _Item(value)
                item.setData(_ENTRY_ROLE, index)
                self.results.setItem(row, col, item)
        self.results.setSortingEnabled(sorting)
        self.results.resizeColumnsToContents()
        self._set_status(key, self._count_text(key, shown))
        self._more_button(key, page.more)
        self._finished_one()

    def _failed(self, generation: int, key: str, exc: BaseException) -> None:
        if generation != self._generation:
            return
        error = (
            exc
            if isinstance(exc, OptimadeError)
            else OptimadeError(f"{self.providers[key].name}: {exc}", key)
        )
        self.errors[key] = error
        had_page = key in self._pages
        self._state[key] = "done" if had_page else "error"
        self._set_status(key, f"{LEVEL_PREFIX['error']}: {error}", error=True)
        if had_page:
            self._more_button(key, self._pages[key].more)
        self._finished_one()

    def _finished_one(self) -> None:
        if self.searching():
            return
        self.stop_button.setEnabled(False)
        tried = [k for k, s in self._state.items() if s in ("error", "done")]
        if tried and all(
            k in self.errors and self.errors[k].reason in ("unreachable", "timeout") for k in tried
        ):
            self.offline.setText(
                f"{LEVEL_PREFIX['warning']}: none of the databases could be reached. You may "
                "be offline: check the network connection and search again."
            )
            self.offline.show()

    def _more_button(self, key: str, enabled: bool) -> None:
        """``key``'s More button, made when it first has more results (cell widgets cannot
        stay hidden: the table shows them)."""
        button = self._more_buttons.get(key)
        if button is None:
            if not enabled:
                return
            button = QPushButton("More")
            button.setAutoDefault(False)
            button.setToolTip(f"Ask {self.providers[key].name} for the next page of results")
            button.clicked.connect(functools.partial(self.more, key))
            for row in range(self.status_table.rowCount()):
                item = self.status_table.item(row, 0)
                if item is not None and item.data(_ENTRY_ROLE) == key:
                    self.status_table.setCellWidget(row, 2, button)
            self._more_buttons[key] = button
        button.setEnabled(enabled)

    def _shown(self, key: str) -> list[Entry]:
        return [e for e in self.entries if e.provider == key]

    def _count_text(self, key: str, shown: int | None = None) -> str:
        page = self._pages.get(key)
        n = len(self._shown(key)) if shown is None else shown
        if page is None:
            return "No answer."
        if n == 0:
            return "No matches."
        if page.total is not None and page.total > n:
            return f"{n} of {page.total} matches shown."
        if page.more:
            return f"{n} matches shown; there are more."
        return f"{n} match{'es' if n != 1 else ''}."

    def status_text(self, key: str) -> str:
        """The Databases table's status for ``key`` (tests)."""
        for row in range(self.status_table.rowCount()):
            item = self.status_table.item(row, 0)
            if item is not None and item.data(_ENTRY_ROLE) == key:
                status = self.status_table.item(row, 1)
                return status.text() if status is not None else ""
        return ""

    def _set_status(self, key: str, text: str, error: bool = False) -> None:
        for row in range(self.status_table.rowCount()):
            name = self.status_table.item(row, 0)
            if name is None or name.data(_ENTRY_ROLE) != key:
                continue
            item = QTableWidgetItem(text)
            item.setToolTip(text)
            if error:
                item.setForeground(QColor(theme.tokens().error))
            self.status_table.setItem(row, 1, item)
        self._fit_status_table()

    def _fit_status_table(self) -> None:
        """Every database's row in view: the table is as tall as its rows."""
        table = self.status_table
        table.resizeRowsToContents()
        rows = sum(table.rowHeight(r) for r in range(table.rowCount()))
        table.setFixedHeight(table.horizontalHeader().height() + rows + 2 * table.frameWidth())

    # ------------------------------------------------------------------ preview
    def selected_entry(self) -> Entry | None:
        rows = self.results.selectionModel().selectedRows()
        if not rows:
            return None
        item = self.results.item(rows[0].row(), 0)
        if item is None:
            return None
        index = item.data(_ENTRY_ROLE)
        return self.entries[index] if isinstance(index, int) else None

    def select(self, provider: str, entry_id: str) -> bool:
        """Select a result row by database and id (tests, scripting)."""
        for row in range(self.results.rowCount()):
            item = self.results.item(row, 0)
            index = item.data(_ENTRY_ROLE) if item is not None else None
            if isinstance(index, int):
                entry = self.entries[index]
                if (entry.provider, entry.id) == (provider, entry_id):
                    self.results.selectRow(row)
                    return True
        return False

    def _selection_changed(self) -> None:
        entry = self.selected_entry()
        self.browser_button.setEnabled(entry is not None)
        self.import_button.setEnabled(False)
        if entry is None:
            self._show_preview(None)
            return
        self.info.setText(f"Reading {entry.id}…")
        self.entry_issues.hide()
        run_in_background(
            functools.partial(_prepare, entry),
            self._prepared,
            lambda exc: self._prepared(
                Preview(entry, None, (Issue("error", "optimade.entry", str(exc)),), None)
            ),
            owner=self,
        )

    def _prepared(self, preview: Preview) -> None:
        if preview.entry != self.selected_entry():
            return  # the selection moved on
        self._show_preview(preview)

    def _show_preview(self, preview: Preview | None) -> None:
        self.preview = preview
        self.import_button.setEnabled(preview is not None and preview.structure is not None)
        self.browser_button.setEnabled(preview is not None)
        if preview is None:
            self.info.setText("Select a result to see it here.")
            self.entry_issues.hide()
            return
        entry, s = preview.entry, preview.structure
        name = self.providers[entry.provider].name if entry.provider in self.providers else ""
        if s is None:
            self.info.setText(f"{entry.formula} · {name} {entry.id}")
        else:
            self.view.set_atoms(s.to_ase(), reset_camera=True)
            parts = [s.formula, f"{name} {entry.id}"]
            if preview.symmetry is not None:
                parts.append(f"{preview.symmetry} {preview.symmetry.crystal_system}")
            parts += [f"{s.nat} atom{'s' if s.nat != 1 else ''}", f"{s.density:.3f} g/cm³"]
            self.info.setText(" · ".join(parts))
        if preview.issues:
            worst = max(preview.issues, key=lambda i: _SEVERITY[i.level])
            self.entry_issues.setText(
                "\n".join(f"{LEVEL_PREFIX[i.level]}: {i.message}" for i in preview.issues)
            )
            self.entry_issues.setProperty("role", f"issue-{worst.level}")
            self.entry_issues.style().unpolish(self.entry_issues)
            self.entry_issues.style().polish(self.entry_issues)
            self.entry_issues.show()
        else:
            self.entry_issues.hide()

    # ------------------------------------------------------------------ actions
    def import_selected(self) -> Structure | None:
        """Hand the previewed structure to the main window (``import_requested``)."""
        if self.preview is None or self.preview.structure is None:
            return None
        entry, structure = self.preview.entry, self.preview.structure
        name = self.providers[entry.provider].name if entry.provider in self.providers else ""
        self.import_requested.emit(structure, f"OPTIMADE: {name} {entry.id}".strip())
        self.message.setText(f"Opened {structure.label or structure.formula}.")
        return structure

    def entry_url(self) -> str:
        entry = self.selected_entry()
        return optimade.entry_page(entry, self.config) if entry is not None else ""

    def open_in_browser(self) -> None:
        url = self.entry_url()
        if url:
            QDesktopServices.openUrl(QUrl(url))

    def dispose(self) -> None:
        """Release the 3D view (before the dialog is discarded)."""
        self._generation += 1
        self.view.dispose()


class _Item(QTableWidgetItem):
    """Sorts numbers as numbers; missing values (None) sort first and show as —."""

    def __init__(self, value: object) -> None:
        super().__init__("—" if value is None else str(value))
        self._key: tuple[int, float | str] = (
            (0, 0.0)
            if value is None
            else (1, float(value))
            if isinstance(value, int | float)
            else (2, str(value).lower())
        )

    def __lt__(self, other: QTableWidgetItem) -> bool:
        if isinstance(other, _Item):
            return self._key < other._key
        return super().__lt__(other)


def _set_issue(label: QLabel, issue: Issue) -> None:
    label.setText(f"{LEVEL_PREFIX[issue.level]}: {issue.message}")
    label.setProperty("role", f"issue-{issue.level}")
    label.style().unpolish(label)
    label.style().polish(label)
    label.show()


def _placeholder_atoms() -> Any:
    from ase import Atoms

    return Atoms("H", cell=[3, 3, 3], pbc=True)
