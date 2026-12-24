# SPDX-License-Identifier: GPL-3.0-or-later
"""The editor of custom workflows (M7 WP5): the steps as a drawing, and the settings of the
selected one beside it.

Every change is an edit of :mod:`pwgui.core.workflow.flow_edit` on the undo stack, so the document
always shows one :class:`~pwgui.core.workflow.flow.Flow` (``flow``). Saving, exporting and running
are signals that the main window carries out. Tests read ``flow``, ``canvas``, ``settings_table``
and ``issues``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from PySide6.QtCore import (
    QAbstractItemModel,
    QModelIndex,
    QPersistentModelIndex,
    QPoint,
    Qt,
    Signal,
)
from PySide6.QtGui import QFont, QUndoCommand, QUndoStack
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QSplitter,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.qe.options import CALCULATIONS, MD_CALCULATIONS, PROPERTIES
from pwgui.core.workflow import flow_edit
from pwgui.core.workflow.flow import (
    REPEATABLE,
    Flow,
    FlowError,
    check_flow,
    describe_type,
)
from pwgui.gui.widgets.flow_canvas import KIND_TEXT, FlowCanvas

COLUMNS = ("Setting", "Value", "If empty", "Takes")
STEP_ROLE = Qt.ItemDataRole.UserRole + 1
CHOICES_ROLE = Qt.ItemDataRole.UserRole + 2


class _Edit(QUndoCommand):
    def __init__(self, doc: FlowDocument, before: Any, after: Any, text: str) -> None:
        super().__init__(text)
        self.doc, self.before, self.after = doc, before, after

    def redo(self) -> None:
        self.doc._show(*self.after)

    def undo(self) -> None:
        self.doc._show(*self.before)


class _ValueDelegate(QStyledItemDelegate):
    """A list to choose from for settings that have only some values, else a line."""

    def createEditor(
        self,
        parent: QWidget,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> QWidget:
        values = index.data(CHOICES_ROLE)
        if not values:
            return super().createEditor(parent, option, index)
        combo = QComboBox(parent)
        combo.addItem("(default)", "")
        for value in values:
            combo.addItem(value, value)
        return combo

    def setEditorData(self, editor: QWidget, index: QModelIndex | QPersistentModelIndex) -> None:
        if isinstance(editor, QComboBox):
            editor.setCurrentIndex(max(0, editor.findData(index.data() or "")))
        else:
            super().setEditorData(editor, index)

    def setModelData(
        self,
        editor: QWidget,
        model: QAbstractItemModel,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        if isinstance(editor, QComboBox):
            model.setData(index, editor.currentData())
        else:
            super().setModelData(editor, model, index)


class FlowDocument(QWidget):
    """A document tab that edits one flow. ``path`` is the file it is kept in, if any."""

    changed = Signal()  # the flow, its name or whether it is saved
    save_requested = Signal()
    export_requested = Signal()
    run_requested = Signal()

    def __init__(self, flow: Flow, path: Path | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.flow = flow
        self.path = path
        self.selected: str | None = None
        self.undo_stack = QUndoStack(self)
        self._filling = False
        self._extra: list[str] = []  # pw.x variables shown for the selected step, also if empty

        self.add_calculation = self._menu_button("Add Calculation", self._fill_calculations)
        self.add_property = self._menu_button("Add Property", self._fill_properties)
        self.remove_button = QPushButton("Remove")
        self.remove_button.setToolTip("Remove the selected step (Delete)")
        self.remove_button.clicked.connect(lambda: self.selected and self.remove(self.selected))
        self.save_button = QPushButton("Save")
        self.save_button.setToolTip("Keep the workflow under its name")
        self.save_button.clicked.connect(self.save_requested)
        self.export_button = QPushButton("Export File…")
        self.export_button.setToolTip("Write the workflow to a file, for another computer")
        self.export_button.clicked.connect(self.export_requested)
        self.run_button = QPushButton("Run…")
        self.run_button.setToolTip("Run the workflow for one or more structures")
        self.run_button.clicked.connect(self.run_requested)
        bar = QHBoxLayout()
        for widget in (self.add_calculation, self.add_property, self.remove_button):
            bar.addWidget(widget)
        bar.addStretch(1)
        for widget in (self.save_button, self.export_button, self.run_button):
            bar.addWidget(widget)

        self.canvas = FlowCanvas()
        self.canvas.selected.connect(self.select)
        self.canvas.moved.connect(self.move_step)
        self.canvas.remove.connect(self.remove)
        self.canvas.menu_requested.connect(self._context_menu)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setProperty("role", "muted")
        self.issues = QListWidget()
        self.issues.setAccessibleName("Problems of the workflow")
        self.issues.setMaximumHeight(110)
        self.issues.setWordWrap(True)
        self.issues.itemClicked.connect(self._on_issue)
        left = QWidget()
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.canvas, 1)
        column.addWidget(self.hint)
        column.addWidget(self.issues)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(self._panel())
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([700, 460])
        splitter.setChildrenCollapsible(False)
        layout = QVBoxLayout(self)
        layout.addLayout(bar)
        layout.addWidget(splitter, 1)
        # signal to signal: Qt drops it when the document goes, before its stack is cleared
        self.undo_stack.cleanChanged.connect(self.changed)
        self._refresh()

    # ------------------------------------------------------------------ widgets
    def _menu_button(self, text: str, fill: Callable[[QMenu], None]) -> QToolButton:
        button = QToolButton()
        button.setText(text)
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(button)
        menu.setToolTipsVisible(True)
        menu.aboutToShow.connect(menu.clear)
        menu.aboutToShow.connect(partial(fill, menu))
        button.setMenu(menu)
        return button

    def _panel(self) -> QWidget:
        panel = QWidget()
        column = QVBoxLayout(panel)
        column.setContentsMargins(8, 0, 0, 0)
        self.heading = QLabel()
        self.heading.setProperty("role", "heading")
        column.addWidget(self.heading)
        form = QFormLayout()
        self.name_edit = QLineEdit()
        self.name_edit.editingFinished.connect(self._on_name)
        self.description_edit = QLineEdit()
        self.description_edit.editingFinished.connect(self._on_description)
        self.kind_combo = QComboBox()
        for kind in CALCULATIONS:
            self.kind_combo.addItem(KIND_TEXT[kind], kind)
        self.kind_combo.activated.connect(self._on_kind)
        self.after_combo = QComboBox()
        self.after_combo.activated.connect(self._on_after)
        form.addRow("Name", self.name_edit)
        form.addRow("Description", self.description_edit)
        form.addRow("Calculation", self.kind_combo)
        form.addRow("Starts after", self.after_combo)
        self.form = form
        column.addLayout(form)
        self.settings_label = QLabel()
        self.settings_label.setWordWrap(True)
        self.settings_label.setProperty("role", "muted")
        column.addWidget(self.settings_label)

        row = QHBoxLayout()
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("Find a setting")
        self.filter_edit.setAccessibleName("Find a setting")
        self.filter_edit.setClearButtonEnabled(True)
        self.filter_edit.textChanged.connect(self._apply_filter)
        self.only_set = QCheckBox("Only changed")
        self.only_set.toggled.connect(self._apply_filter)
        row.addWidget(self.filter_edit, 1)
        row.addWidget(self.only_set)
        column.addLayout(row)
        self.settings_table = QTableWidget(0, len(COLUMNS))
        self.settings_table.setAccessibleName("Settings")
        self.settings_table.setHorizontalHeaderLabels(COLUMNS)
        self.settings_table.verticalHeader().hide()
        self.settings_table.verticalHeader().setDefaultSectionSize(26)
        self.settings_table.setItemDelegateForColumn(1, _ValueDelegate(self.settings_table))
        self.settings_table.setEditTriggers(QTableWidget.EditTrigger.AllEditTriggers)
        self.settings_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        header = self.settings_table.horizontalHeader()
        header.setStretchLastSection(True)
        for index, width in enumerate((165, 110, 80)):
            header.setSectionResizeMode(index, QHeaderView.ResizeMode.Interactive)
            self.settings_table.setColumnWidth(index, width)
        self.settings_table.itemChanged.connect(self._on_value)
        column.addWidget(self.settings_table, 1)
        row = QHBoxLayout()
        self.variable_edit = QLineEdit()
        self.variable_edit.setPlaceholderText("pw.x variable, such as electrons.mixing_beta")
        self.variable_edit.setAccessibleName("Variable of pw.x to add")
        self.variable_edit.returnPressed.connect(self._add_variable)
        self.variable_button = QPushButton("Add Variable")
        self.variable_button.clicked.connect(self._add_variable)
        row.addWidget(self.variable_edit, 1)
        row.addWidget(self.variable_button)
        column.addLayout(row)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setProperty("role", "issue-error")
        column.addWidget(self.message)
        return panel

    # ------------------------------------------------------------------ state
    @property
    def modified(self) -> bool:
        return not self.undo_stack.isClean()

    def mark_saved(self, path: Path) -> None:
        self.path = path
        self.undo_stack.setClean()
        self.changed.emit()

    def replace_flow(self, flow: Flow, text: str, select: str | None = None) -> None:
        """Make ``flow`` the current one, as one step to undo."""
        self.message.clear()
        if flow != self.flow:
            before = (self.flow, self.selected)
            self.undo_stack.push(_Edit(self, before, (flow, select), text))
        else:
            self._show(flow, select)

    def _try(self, edit: Callable[[], Flow], text: str, select: str | None = None) -> bool:
        """Carry out a core edit, or say why it cannot be done."""
        try:
            flow = edit()
        except FlowError as exc:
            self._refresh()
            self.message.setText(f"Error: {exc}")
            return False
        self.replace_flow(flow, text, select if select is not None else self.selected)
        return True

    def _show(self, flow: Flow, selected: str | None) -> None:
        self.flow = flow
        known = {s.name for s in flow.steps}
        selected = selected if selected in known else None
        if selected != self.selected:
            self._extra = []
        self.selected = selected
        self._refresh()
        self.changed.emit()

    def select(self, name: str | None) -> None:
        if name != self.selected:
            self.selected = name
            self._extra = []
            self.message.clear()
            self._refresh()

    # ------------------------------------------------------------------ edits
    def add(self, kind: str) -> None:
        """A new step below the selected one (or below the last calculation)."""
        after = self.selected
        if after is None and self.flow.calculations:
            after = self.flow.calculations[-1].name
        try:
            flow, name = flow_edit.add_step(self.flow, kind, after)
        except FlowError as exc:
            self.message.setText(f"Error: {exc}")
            return
        self.replace_flow(flow, f"Add {name}", name)

    def remove(self, name: str) -> None:
        above = self.flow.step(name).after
        self._try(lambda: flow_edit.remove_step(self.flow, name), f"Remove {name}", above)

    def move_step(self, name: str, after: str) -> None:
        self._try(lambda: flow_edit.move_step(self.flow, name, after), f"Move {name}", name)

    def set_value(self, setting: str, text: str) -> bool:
        """Set a setting of the selected step (or of all calculations) as typed; "" unsets it."""
        step = self.selected

        def edit() -> Flow:
            if not text.strip():
                return flow_edit.without_setting(self.flow, step, setting)
            value = flow_edit.parse_value(self.flow, step, setting, text)
            return flow_edit.with_setting(self.flow, step, setting, value)

        return self._try(edit, f"Set {setting}")

    def _on_name(self) -> None:
        text, step = self.name_edit.text().strip(), self.selected
        if step is None:
            if text != self.flow.name:
                self.replace_flow(dataclasses.replace(self.flow, name=text), "Rename")
        elif text != step:
            self._try(lambda: flow_edit.rename_step(self.flow, step, text), f"Rename {step}", text)

    def _on_description(self) -> None:
        text = self.description_edit.text().strip()
        if self.selected is None and text != self.flow.description:
            self.replace_flow(dataclasses.replace(self.flow, description=text), "Describe")

    def _on_kind(self, _index: int) -> None:
        name, kind = self.selected, self.kind_combo.currentData()
        if name is not None and kind != self.flow.step(name).kind:
            self._try(lambda: flow_edit.change_kind(self.flow, name, kind), f"Change {name}")

    def _on_after(self, _index: int) -> None:
        name, after = self.selected, self.after_combo.currentData()
        if name is not None and after is not None and after != self.flow.step(name).after:
            self.move_step(name, after)

    def _on_value(self, item: QTableWidgetItem) -> None:
        if not self._filling and item.column() == 1:
            setting = self._setting(item.row())
            values = flow_edit.settings_of(self.flow, self.selected)
            old = flow_edit.value_text(values[setting]) if setting in values else ""
            if item.text().strip() != old:
                self.set_value(setting, item.text())

    def _add_variable(self) -> None:
        name = self.variable_edit.text().strip().lower()
        if not name:
            return
        known = flow_edit.known_settings(self.flow, self.selected)
        if name not in known and flow_edit.find_variable(name) is None:
            self.message.setText(
                f"Error: {name!r} is not a variable of pw.x. Write its namelist too, such as "
                "electrons.mixing_beta."
            )
            return
        self.message.clear()
        self.variable_edit.clear()
        self.filter_edit.clear()
        self.only_set.setChecked(False)
        if name not in known and name not in self._extra:
            self._extra.append(name)
        self._fill_settings()
        row = self._names().index(name)
        self.settings_table.setCurrentCell(row, 1)
        self.settings_table.setFocus()

    # ------------------------------------------------------------------ menus
    def _fill_calculations(self, menu: QMenu) -> None:
        for kind in CALCULATIONS:
            menu.addAction(KIND_TEXT[kind], partial(self.add, kind))

    def _fill_properties(self, menu: QMenu) -> None:
        """The properties, without those that the flow cannot have here."""
        above = None
        if self.flow.calculations:
            name = self.selected or self.flow.calculations[-1].name
            above = self.flow.step(flow_edit.calculation_at(self.flow, name))
        kinds = {s.kind for s in self.flow.steps}
        for kind in PROPERTIES:
            action = menu.addAction(KIND_TEXT[kind], partial(self.add, kind))
            why = ""
            if above is None:
                why = "Add a calculation first"
            elif above.kind in MD_CALCULATIONS:
                why = "Add an SCF or a relaxation after the molecular dynamics first"
            elif kind not in REPEATABLE and kind in kinds:
                why = "It is in the workflow already, and can be there only once"
            action.setEnabled(not why)
            action.setToolTip(why)

    def _context_menu(self, name: str | None, position: QPoint) -> None:
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        self._fill_calculations(menu.addMenu("Add Calculation After"))
        properties = menu.addMenu("Add Property")
        properties.setToolTipsVisible(True)
        self._fill_properties(properties)
        if name is not None:
            menu.addSeparator()
            menu.addAction("Remove", lambda: self.remove(name))
        menu.exec(position)
        menu.deleteLater()

    # ------------------------------------------------------------------ showing
    def _refresh(self) -> None:
        flow = self.flow
        issues = check_flow(flow)
        wrong = frozenset(name for name, issue in issues if issue.level == "error" and name)
        self.canvas.show_flow(flow, wrong, self.selected)
        self.hint.setText(
            "Click a step to change it, drag it onto another calculation to move it."
            if flow.steps
            else "Start with Add Calculation. Each later calculation starts from the final "
            "structure of the one before it."
        )
        self.issues.clear()
        for name, issue in issues if flow.steps else ():
            item = QListWidgetItem(f"{name + ': ' if name else ''}{issue}")
            item.setData(STEP_ROLE, name)
            self.issues.addItem(item)
        self.issues.setVisible(self.issues.count() > 0)
        correct = bool(flow.steps) and not any(i.level == "error" for _, i in issues)
        why = "" if correct else "Correct the errors first" if flow.steps else "Add a step first"
        self.run_button.setEnabled(correct)
        self.run_button.setToolTip(why or "Run the workflow for one or more structures")
        self.remove_button.setEnabled(self.selected is not None)
        self._fill_form()
        self._fill_settings()

    def _fill_form(self) -> None:
        name = self.selected
        step = self.flow.step(name) if name is not None else None
        self.heading.setText(
            "Workflow" if step is None else KIND_TEXT.get(step.kind, step.kind) + " step"
        )
        self.name_edit.setText(self.flow.name if step is None else step.name)
        self.description_edit.setText(self.flow.description)
        self.form.setRowVisible(self.description_edit, step is None)
        self.form.setRowVisible(self.kind_combo, step is not None and step.is_calculation)
        self.form.setRowVisible(self.after_combo, step is not None and step.after is not None)
        self.after_combo.clear()
        if step is None:
            self.settings_label.setText(
                "Settings of all its calculations. A calculation's own settings come before these."
            )
        else:
            self.kind_combo.setCurrentIndex(max(0, self.kind_combo.findData(step.kind)))
            under = flow_edit.below(self.flow, step.name)
            for other in self.flow.calculations:
                if other.name not in under:
                    self.after_combo.addItem(other.name, other.name)
            self.after_combo.setCurrentIndex(self.after_combo.findData(step.after))
            self.settings_label.setText(
                "Settings of this calculation. It does not take over those of the one before it."
                if step.is_calculation
                else "Settings of this property."
            )
        calculation = step is None or step.is_calculation
        self.variable_edit.setVisible(calculation)
        self.variable_button.setVisible(calculation)

    def _setting(self, row: int) -> str:
        item = self.settings_table.item(row, 0)
        assert item is not None  # every row has a name
        return item.text()

    def _names(self) -> list[str]:
        return [self._setting(row) for row in range(self.settings_table.rowCount())]

    def _fill_settings(self) -> None:
        known = flow_edit.known_settings(self.flow, self.selected)
        values = flow_edit.settings_of(self.flow, self.selected)
        self._extra += [n for n in values if n not in known and n not in self._extra]
        names = [*known, *(n for n in self._extra if n not in known)]
        table = self.settings_table
        self._filling = True
        if names != self._names():  # else in place: a cell may be open for editing
            table.setRowCount(0)
            table.setRowCount(len(names))
            for row, name in enumerate(names):
                hint, default = known.get(name, (None, None))
                takes = describe_type(hint) if name in known else "variable of pw.x"
                takes = "name = value, …" if takes == "object" else takes
                empty = "" if default is None else flow_edit.value_text(default)
                if isinstance(default, float):
                    empty = f"{default:.4g}"
                for column, text in enumerate((name, "", empty, takes)):
                    item = QTableWidgetItem(text)
                    if column != 1:
                        item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                    item.setToolTip(text)
                    table.setItem(row, column, item)
        for row, name in enumerate(names):
            label, cell = table.item(row, 0), table.item(row, 1)
            assert label is not None
            assert cell is not None
            cell.setData(CHOICES_ROLE, list(flow_edit.choices(known.get(name, (None, None))[0])))
            cell.setText(flow_edit.value_text(values[name]) if name in values else "")
            font = QFont(table.font())
            font.setBold(name in values)
            label.setFont(font)
        self._filling = False
        self._apply_filter()

    def _apply_filter(self) -> None:
        wanted = self.filter_edit.text().strip().lower()
        values = flow_edit.settings_of(self.flow, self.selected)
        for row, name in enumerate(self._names()):
            hidden = wanted not in name.lower() or (
                self.only_set.isChecked() and name not in values
            )
            self.settings_table.setRowHidden(row, hidden)

    def _on_issue(self, item: QListWidgetItem) -> None:
        self.select(item.data(STEP_ROLE) or None)

    def restyle(self) -> None:
        self.canvas.restyle()


__all__ = ["FlowDocument"]
