# SPDX-License-Identifier: GPL-3.0-or-later
"""Atom table of a structure document: positions, kinds, initial moments and constraints, with
the set-up helpers for relaxations (magnetic orderings, fixing atoms).

The table never changes a structure itself. Every edit goes through a core operation
(:mod:`pwgui.core.structure.edit`, ``Structure.with_*``), and the result is emitted as
:attr:`AtomsTable.edited` (new structure, description); the document applies it with undo.
Core refusals (``StructureError``) are shown under the table, prefixed "Error:".
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QModelIndex, QPersistentModelIndex, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QAction, QColor, QKeySequence, QPainter
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMenu,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.structure import edit
from pwgui.core.structure.model import Structure
from pwgui.errors import StructureError
from pwgui.gui.theme import tokens

COLUMNS = (
    ("#", "Atom number (as in pw.x's output)"),
    ("Element", "Chemical element; type a symbol to substitute this atom"),
    ("Kind", "QE species label (at most 3 characters, e.g. Fe1); sites of one kind share a "
     "pseudopotential, a starting magnetization and a U"),
    ("a", "Fractional coordinate along a"),
    ("b", "Fractional coordinate along b"),
    ("c", "Fractional coordinate along c"),
    ("x (Å)", "Cartesian x"),
    ("y (Å)", "Cartesian y"),
    ("z (Å)", "Cartesian z"),
    ("Moment (μB)", "Initial magnetic moment; pw.x starts from it with nspin = 2"),
    ("Fix x", "Keep the x coordinate fixed in relaxations and MD (if_pos = 0)"),
    ("Fix y", "Keep the y coordinate fixed in relaxations and MD (if_pos = 0)"),
    ("Fix z", "Keep the z coordinate fixed in relaxations and MD (if_pos = 0)"),
)  # fmt: skip
COL_ELEMENT, COL_KIND, COL_MOMENT, COL_FIX = 1, 2, 9, 10
_AXES = "abc"
_ORDERS = {
    "fm": "Ferromagnetic",
    "afm_layers": "Antiferromagnetic by Layer",
    "afm_sublattice": "Antiferromagnetic by Sublattice",
}


def _fixed(value: float, digits: int) -> str:
    """``value`` with ``digits`` decimals, never "-0.0000" (a coordinate a hair below zero)."""
    text = f"{value:.{digits}f}"
    return text[1:] if text.startswith("-") and float(text) == 0 else text


def _atoms(n: int) -> str:
    return f"{n} atom{'s' if n != 1 else ''}"


class _CheckDelegate(QStyledItemDelegate):
    """Check-box cells with an outline that stays visible (≥ 3:1) on light rows, where
    Fusion's own box border almost vanishes."""

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        super().paint(painter, option, index)
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        widget = opt.widget
        style = widget.style() if widget is not None else QApplication.style()
        rect = style.subElementRect(
            QStyle.SubElement.SE_ItemViewItemCheckIndicator, opt, widget
        ).adjusted(1, 1, -2, -2)
        painter.save()
        painter.setPen(QColor(tokens().text_muted))
        painter.drawRect(rect)
        painter.restore()


class MagneticOrderDialog(QDialog):
    """Moment (and stacking axis for layers) of a magnetic ordering, naming the atoms it acts
    on."""

    def __init__(
        self, order: str, structure: Structure, sites: list[int], parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(_ORDERS[order])
        form = QFormLayout(self)
        symbols = structure.symbols
        elements = ", ".join(dict.fromkeys(symbols[i] for i in sites))
        scope = QLabel(f"Applies to {_atoms(len(sites))} ({elements}).", self)
        scope.setProperty("role", "muted")
        scope.setWordWrap(True)
        form.addRow(scope)
        self.moment = QDoubleSpinBox(self)
        self.moment.setRange(0.0, 10.0)
        self.moment.setDecimals(2)
        self.moment.setSingleStep(0.5)
        self.moment.setSuffix(" μB")
        current = 0.0 if structure.magmoms is None else float(np.abs(structure.magmoms).max())
        self.moment.setValue(current or 2.0)
        self.moment.setToolTip("Size of the initial moment; antiferromagnets alternate its sign")
        form.addRow("Moment", self.moment)
        self.axis = QComboBox(self)
        self.axis.addItems([f"along {a}" for a in _AXES])
        self.axis.setCurrentIndex(2)
        self.axis.setToolTip("Layers are lattice planes stacked along this lattice vector")
        if order == "afm_layers":
            form.addRow("Layers", self.axis)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)


class AtomsTable(QWidget):
    edited = Signal(object, str)  # new Structure, description (for undo)
    selection_changed = Signal(list)  # 0-based atom indices

    def __init__(self, structure: Structure, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.structure = structure
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(4)

        bar = QHBoxLayout()
        bar.setContentsMargins(6, 0, 6, 0)
        self.magnetism_button = self._menu_button(
            "Magnetism",
            "Initial moments: ferro- and antiferromagnetic orderings (on the selection, or on "
            "the Cr, Mn, Fe, Co and Ni atoms)",
            [
                ("Ferromagnetic…", lambda: self.ask_magnetic_order("fm")),
                ("Antiferromagnetic by Layer…", lambda: self.ask_magnetic_order("afm_layers")),
                (
                    "Antiferromagnetic by Sublattice…",
                    lambda: self.ask_magnetic_order("afm_sublattice"),
                ),
                None,
                ("Non-magnetic", self.make_nonmagnetic),
            ],
        )
        self.constraints_button = self._menu_button(
            "Constraints",
            "Fix atoms in relaxations and MD",
            [
                ("Fix Selected", lambda: self.fix_selected(True)),
                ("Free Selected", lambda: self.fix_selected(False)),
                ("Fix All but Selected", self.fix_all_but_selected),
                ("Fix Below Height…", self.ask_fix_below),
                None,
                ("Free All", self.free_all),
            ],
        )
        self.substitute_button = QToolButton(self)
        self.substitute_button.setText("Substitute…")
        self.substitute_button.setToolTip("Replace the selected atoms by another element")
        self.substitute_button.clicked.connect(self.ask_substitute)
        self.delete_button = QToolButton(self)
        self.delete_button.setText("Delete")
        self.delete_button.setToolTip("Delete the selected atoms (Del)")
        self.delete_button.clicked.connect(self.delete_selected)
        for button in (
            self.magnetism_button,
            self.constraints_button,
            self.substitute_button,
            self.delete_button,
        ):
            button.setAutoRaise(True)
            bar.addWidget(button)
        bar.addStretch(1)
        self.selection_label = QLabel(self)
        self.selection_label.setProperty("role", "muted")
        bar.addWidget(self.selection_label)
        layout.addLayout(bar)

        self.table = QTableWidget(0, len(COLUMNS), self)
        self.table.setObjectName("AtomsTable")
        for col, (title, tip) in enumerate(COLUMNS):
            header = QTableWidgetItem(title)
            header.setToolTip(tip)
            self.table.setHorizontalHeaderItem(col, header)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
            | QAbstractItemView.EditTrigger.AnyKeyPressed
        )
        self.table.setAlternatingRowColors(True)
        self._check_delegate = _CheckDelegate(self.table)
        for axis in range(3):
            self.table.setItemDelegateForColumn(COL_FIX + axis, self._check_delegate)
        self.table.itemChanged.connect(self._on_item_changed)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        delete = QAction("Delete Atoms", self.table)
        delete.setShortcut(QKeySequence(QKeySequence.StandardKey.Delete))
        delete.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
        delete.triggered.connect(self.delete_selected)
        self.table.addAction(delete)
        layout.addWidget(self.table, 1)

        self.error = QLabel(self)
        self.error.setProperty("role", "issue-error")
        self.error.setWordWrap(True)
        self.error.setContentsMargins(6, 0, 6, 4)
        self.error.hide()
        layout.addWidget(self.error)
        self.set_structure(structure)

    def _menu_button(
        self, text: str, tip: str, entries: list[tuple[str, Callable[[], object]] | None]
    ) -> QToolButton:
        button = QToolButton(self)
        button.setText(text)
        button.setToolTip(tip)
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(button)
        for entry in entries:
            if entry is None:
                menu.addSeparator()
                continue
            label, slot = entry
            action = menu.addAction(label)
            action.triggered.connect(lambda _checked=False, f=slot: f())
        button.setMenu(menu)
        return button

    def action(self, button: QToolButton, text: str) -> QAction:
        """The menu entry ``text`` of a helper button (tests trigger it)."""
        menu = button.menu()
        assert menu is not None
        for action in menu.actions():
            if action.text() == text:
                return action
        raise KeyError(text)

    # ------------------------------------------------------------------ content
    def set_structure(self, structure: Structure) -> None:
        """Show ``structure``, keeping the selection when the atoms are the same."""
        keep = self.selected() if structure.nat == self.structure.nat else []
        self.structure = structure
        s = structure
        frac = s.scaled_positions
        assert s.fixed is not None
        moments = np.zeros(s.nat) if s.magmoms is None else s.magmoms
        editable = Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled
        with QSignalBlocker(self.table):
            self.table.setRowCount(s.nat)
            for row in range(s.nat):
                cells: list[str] = [
                    str(row + 1),
                    s.symbols[row],
                    s.kinds[row],
                    *(_fixed(v, 6) for v in frac[row]),
                    *(_fixed(v, 4) for v in s.positions[row]),
                    f"{moments[row]:g}",
                ]
                for col, text in enumerate(cells):
                    item = QTableWidgetItem(text)
                    flags = editable
                    if col in (COL_ELEMENT, COL_KIND, COL_MOMENT):
                        flags |= Qt.ItemFlag.ItemIsEditable
                    if col == 0 or col >= 3:
                        item.setTextAlignment(
                            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                        )
                    item.setFlags(flags)
                    self.table.setItem(row, col, item)
                for axis in range(3):
                    item = QTableWidgetItem()
                    item.setFlags(editable | Qt.ItemFlag.ItemIsUserCheckable)
                    fixed = bool(s.fixed[row, axis])
                    item.setCheckState(Qt.CheckState.Checked if fixed else Qt.CheckState.Unchecked)
                    item.setToolTip(f"{'Fixed' if fixed else 'Free'} along {'xyz'[axis]}")
                    self.table.setItem(row, COL_FIX + axis, item)
        self.select(keep)
        self._update_selection_label()

    # ------------------------------------------------------------------ selection
    def selected(self) -> list[int]:
        return sorted({index.row() for index in self.table.selectionModel().selectedRows()})

    def select(self, indices: list[int]) -> None:
        """Select these atoms (and show the first), without echoing selection_changed."""
        with QSignalBlocker(self.table):
            self.table.clearSelection()
            model = self.table.selectionModel()
            from PySide6.QtCore import QItemSelectionModel

            for row in indices:
                if 0 <= row < self.table.rowCount():
                    model.select(
                        self.table.model().index(row, 0),
                        QItemSelectionModel.SelectionFlag.Select
                        | QItemSelectionModel.SelectionFlag.Rows,
                    )
            if indices and 0 <= indices[0] < self.table.rowCount():
                self.table.scrollTo(self.table.model().index(indices[0], 0))
        self._update_selection_label()

    def _on_selection_changed(self) -> None:
        self._update_selection_label()
        self.selection_changed.emit(self.selected())

    def _update_selection_label(self) -> None:
        n = len(self.selected())
        self.selection_label.setText(
            f"{_atoms(n)} selected" if n else f"{_atoms(self.structure.nat)}"
        )
        self.substitute_button.setEnabled(n > 0)
        self.delete_button.setEnabled(0 < n < self.structure.nat)

    # ------------------------------------------------------------------ edits
    def _propose(self, change: Callable[[Structure], Structure], text: str) -> bool:
        """Apply a core edit to the shown structure and emit it; False (and an inline error)
        when core refuses it."""
        try:
            new = change(self.structure)
        except StructureError as exc:
            self.show_error(str(exc))
            self.set_structure(self.structure)  # undo what the cell editor shows
            return False
        self.show_error("")
        if new.id != self.structure.id:
            self.edited.emit(new, text)
        return True

    def show_error(self, message: str) -> None:
        self.error.setText(f"Error: {message}" if message else "")
        self.error.setVisible(bool(message))

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        row, col = item.row(), item.column()
        atom = f"atom {row + 1}"
        if col == COL_ELEMENT:
            element = item.text().strip()
            self._propose(
                lambda s: s.with_element([row], element), f"Substitute {atom} by {element}"
            )
        elif col == COL_KIND:
            label = item.text().strip()
            kinds = list(self.structure.kinds)
            kinds[row] = label
            self._propose(lambda s: s.with_kinds(kinds), f"Kind of {atom}: {label}")
        elif col == COL_MOMENT:
            try:
                moment = float(item.text().replace(",", "."))
            except ValueError:
                self.show_error(f"{item.text()!r} is not a number: give the moment in μB.")
                self.set_structure(self.structure)
                return
            self._propose(lambda s: edit.set_moment(s, [row], moment), f"Moment of {atom}")
        elif col >= COL_FIX:
            axis = col - COL_FIX
            fixed = item.checkState() == Qt.CheckState.Checked
            assert self.structure.fixed is not None
            values = self.structure.fixed.copy()
            values[row, axis] = fixed
            what = "Fix" if fixed else "Free"
            self._propose(lambda s: s.with_fixed(values), f"{what} {'xyz'[axis]} of {atom}")

    # ------------------------------------------------------------------ helpers
    def ask_magnetic_order(self, order: str) -> None:
        sites = edit.magnetic_sites(self.structure, self.selected())
        dialog = MagneticOrderDialog(order, self.structure, sites, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.apply_magnetic_order(order, dialog.moment.value(), dialog.axis.currentIndex())

    def apply_magnetic_order(self, order: str, moment: float, axis: int = 2) -> bool:
        selection = self.selected()
        if order == "fm":
            return self._propose(
                lambda s: edit.set_ferromagnetic(s, moment, selection),
                f"Ferromagnetic, {moment:g} μB",
            )
        if order == "afm_layers":
            return self._propose(
                lambda s: edit.set_antiferromagnetic_layers(s, moment, selection, axis),
                f"Antiferromagnetic layers along {_AXES[axis]}",
            )
        return self._propose(
            lambda s: edit.set_antiferromagnetic_sublattice(s, moment, selection),
            "Antiferromagnetic sublattices",
        )

    def make_nonmagnetic(self) -> bool:
        return self._propose(edit.set_nonmagnetic, "Non-magnetic")

    def fix_selected(self, fixed: bool) -> bool:
        selection = self.selected()
        if not selection:
            self.show_error(
                "Select the atoms to fix or free first (click rows, or atoms in the view)."
            )
            return False
        verb = "Fix" if fixed else "Free"
        return self._propose(
            lambda s: edit.set_fixed(s, selection, fixed), f"{verb} {_atoms(len(selection))}"
        )

    def fix_all_but_selected(self) -> bool:
        selection = self.selected()
        return self._propose(
            lambda s: edit.fix_all_but(s, selection), f"Fix all but {_atoms(len(selection))}"
        )

    def free_all(self) -> bool:
        return self._propose(lambda s: s.with_fixed(None), "Free all atoms")

    def ask_fix_below(self) -> None:
        z = self.structure.positions[:, 2]
        height, ok = QInputDialog.getDouble(
            self,
            "Fix Below Height",
            "Fix the atoms below z (Å) and free the others:",
            (float(np.min(z)) + float(np.max(z))) / 2,
            -1e4,
            1e4,
            3,
        )
        if ok:
            self.fix_below(height)

    def fix_below(self, height: float) -> bool:
        return self._propose(
            lambda s: edit.fix_below(s, height), f"Fix atoms below z = {height:g} Å"
        )

    def ask_substitute(self) -> None:
        selection = self.selected()
        if not selection:
            return
        element, ok = QInputDialog.getText(
            self, "Substitute", f"Element for the {_atoms(len(selection))} selected:"
        )
        if ok and element.strip():
            self.substitute(element.strip())

    def substitute(self, element: str) -> bool:
        selection = self.selected()
        return self._propose(
            lambda s: s.with_element(selection, element),
            f"Substitute {_atoms(len(selection))} by {element}",
        )

    def delete_selected(self) -> bool:
        selection = self.selected()
        if not selection:
            return False
        return self._propose(
            lambda s: s.without_atoms(selection), f"Delete {_atoms(len(selection))}"
        )
