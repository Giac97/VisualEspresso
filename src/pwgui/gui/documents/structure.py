# SPDX-License-Identifier: GPL-3.0-or-later
"""Structure document: the 3D view over the atom table, one undo stack of structure versions.

A tool bar picks what clicking an atom does: **Select** (the atom table's selection) or
**Measure** (2 atoms give a distance, 3 an angle, 4 a dihedral; core
:func:`~pwgui.core.structure.measure.measure`, periodic images included). **Add Atom** and
**Move** open dialogs whose results are core edits, pushed on the undo stack like the table's.

Structures are immutable, so an undo step is just (before, after). ``saved`` is the version the
document was opened from or last saved to the project; :meth:`version_to_save` gives the
current structure as one child of it, with the edits in between listed in its provenance.
"""

from __future__ import annotations

import dataclasses

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QKeySequence, QShowEvent, QUndoCommand, QUndoStack
from PySide6.QtWidgets import QDialog, QLabel, QSplitter, QToolBar, QVBoxLayout, QWidget

from pwgui.core.structure.measure import Measurement, measure
from pwgui.core.structure.model import Structure
from pwgui.errors import StructureError
from pwgui.gui.dialogs.edit_atoms import AddAtomDialog, MoveDialog
from pwgui.gui.viewer3d.structure_view import StructureView
from pwgui.gui.widgets.atoms_table import AtomsTable


class _Edit(QUndoCommand):
    def __init__(self, doc: StructureDocument, before: Structure, after: Structure, text: str):
        super().__init__(text)
        self.doc, self.before, self.after = doc, before, after

    def redo(self) -> None:
        self.doc._show(self.after)

    def undo(self) -> None:
        self.doc._show(self.before)


class StructureDocument(QWidget):
    """A document tab holding one structure, its 3D view and its atom table."""

    structure_changed = Signal(object)  # the shown Structure
    modified_changed = Signal(bool)  # differs from the saved version
    status_message = Signal(str)  # for the main window's status bar (measurements)

    MEASURE_HINT = "Click atoms: 2 for a distance, 3 for an angle, 4 for a dihedral."

    def __init__(
        self, doc_id: str, structure: Structure, source: str, parent: QWidget | None = None
    ):
        super().__init__(parent)
        self.doc_id = doc_id
        self.structure = structure
        self.saved = structure
        self.source = source
        self._versions: dict[str, Structure] = {structure.id: structure}
        self.undo_stack = QUndoStack(self)
        self.mode = "select"
        self.picks: list[int] = []  # Measure: atoms in the order clicked
        self.measurement: Measurement | None = None
        self.view = StructureView(structure.to_ase(), self)
        self.tools = self._build_tools(self.view.toolbar)
        self.atoms = AtomsTable(structure, self)
        self.splitter = QSplitter(Qt.Orientation.Vertical, self)
        self.splitter.addWidget(self.view)
        self.splitter.addWidget(self.atoms)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 2)
        self.splitter.setChildrenCollapsible(False)
        self._sized = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.splitter)
        self.atoms.edited.connect(self.apply)
        self.atoms.selection_changed.connect(self._selection_changed)
        self.view.atom_clicked.connect(self._on_atom_clicked)
        self._selection_changed(self.atoms.selected())

    def _build_tools(self, bar: QToolBar) -> QToolBar:
        """The editing tools, at the front of the 3D view's tool bar (one row for both)."""
        first = bar.actions()[0]  # the view's own (Reset, …) follow the tools
        group = QActionGroup(self)
        group.setExclusive(True)
        self.act_select = QAction("Select", self)
        self.act_select.setToolTip("Click atoms to select them (Ctrl or Shift: add to it)")
        self.act_measure = QAction("Measure", self)
        self.act_measure.setToolTip(
            "Click 2 atoms for a distance, 3 for an angle, 4 for a dihedral (periodic images "
            "included). Esc clears."
        )
        for action, mode in ((self.act_select, "select"), (self.act_measure, "measure")):
            action.setCheckable(True)
            group.addAction(action)
            bar.insertAction(first, action)
            action.triggered.connect(lambda _checked=False, m=mode: self.set_mode(m))
        self.act_select.setChecked(True)
        bar.insertSeparator(first)
        self.act_add_atom = QAction("Add Atom…", self)
        self.act_add_atom.setToolTip("Add an atom at a position, or next to the selected one")
        self.act_add_atom.triggered.connect(self.open_add_atom)
        bar.insertAction(first, self.act_add_atom)
        self.act_move = QAction("Move…", self)
        self.act_move.setToolTip("Translate the selected atoms, or set one atom's position")
        self.act_move.triggered.connect(self.open_move)
        bar.insertAction(first, self.act_move)
        bar.insertSeparator(first)
        self.act_clear = QAction("Clear Measurement", self)
        self.act_clear.setShortcut(QKeySequence(Qt.Key.Key_Escape))
        self.act_clear.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.act_clear.triggered.connect(self.clear_picks)
        self.addAction(self.act_clear)
        bar.addSeparator()
        self.measure_label = QLabel()
        self.measure_label.setProperty("role", "muted")
        self.measure_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        bar.addWidget(self.measure_label)
        return bar

    # ------------------------------------------------------------------ tools
    def set_mode(self, mode: str) -> None:
        """``select`` or ``measure``: what clicking an atom does."""
        if mode not in ("select", "measure"):
            raise ValueError(mode)
        self.mode = mode
        (self.act_measure if mode == "measure" else self.act_select).setChecked(True)
        self.clear_picks()
        if mode == "select":
            self.measure_label.clear()
            self.view.set_selection(self.atoms.selected())

    def clear_picks(self) -> None:
        self.picks = []
        self._update_measurement()

    def pick(self, index: int) -> None:
        """Measure: add atom ``index`` to the picks (-1 clears them). A fifth atom, or one
        already picked, starts a new measurement; clicking the last one again does nothing."""
        if index < 0:
            self.picks = []
        elif self.picks and index == self.picks[-1]:
            return
        elif len(self.picks) >= 4 or index in self.picks:
            self.picks = [index]
        else:
            self.picks.append(index)
        self._update_measurement()

    def _update_measurement(self) -> None:
        self.picks = [i for i in self.picks if 0 <= i < self.structure.nat]
        self.measurement = None
        text = ""
        if self.mode == "measure":
            if len(self.picks) >= 2:
                try:
                    self.measurement = measure(self.structure, self.picks)
                    text = str(self.measurement)
                except StructureError as exc:
                    text = f"Error: {exc}"
            elif self.picks:
                i = self.picks[0]
                text = f"{self.structure.symbols[i]}{i + 1} · " + self.MEASURE_HINT
            else:
                text = self.MEASURE_HINT
            self.view.set_selection(self.picks)
        self.measure_label.setText(text)
        m = self.measurement
        self.view.set_measurement(None if m is None else m.points, str(m) if m else "")
        if m is not None:
            self.status_message.emit(str(m))

    def _selection_changed(self, selection: list[int]) -> None:
        if self.mode == "select":
            self.view.set_selection(selection)
        self.act_move.setEnabled(bool(selection))

    def open_add_atom(self) -> Structure | None:
        dialog = AddAtomDialog(self.structure, self.atoms.selected(), self)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.built is None:
            return None
        added = dialog.built
        i = added.nat - 1
        self.apply(added, f"Add {added.symbols[i]}{i + 1}")
        self.atoms.select([i])
        self._selection_changed([i])
        return added

    def open_move(self) -> Structure | None:
        selection = self.atoms.selected()
        dialog = MoveDialog(self.structure, selection, self)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.built is None:
            return None
        n = len(selection)
        self.apply(dialog.built, f"Move {n} atom{'s' if n != 1 else ''}")
        return dialog.built

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        if not self._sized:  # sizes set before the first show are not kept
            self._sized = True
            height = max(self.splitter.height(), 400)
            self.splitter.setSizes([height * 3 // 5, height * 2 // 5])

    @property
    def modified(self) -> bool:
        return self.structure.id != self.saved.id

    def apply(self, structure: Structure, text: str) -> None:
        """Make ``structure`` the current version, as one undoable step."""
        if structure.id != self.structure.id:
            self.undo_stack.push(_Edit(self, self.structure, structure, text))

    def _show(self, structure: Structure) -> None:
        was_modified = self.modified
        self.structure = structure
        self._versions.setdefault(structure.id, structure)
        self.view.set_atoms(structure.to_ase(), reset_camera=False)
        self.atoms.set_structure(structure)
        if self.mode == "select":
            self.view.set_selection(self.atoms.selected())
        self._update_measurement()  # the measured atoms may have moved
        self.structure_changed.emit(structure)
        if self.modified != was_modified:
            self.modified_changed.emit(self.modified)

    def _on_atom_clicked(self, index: int, additive: bool) -> None:
        if self.mode == "measure":
            self.pick(index)
            return
        selection = self.atoms.selected()
        if index < 0:
            selection = selection if additive else []
        elif additive:
            selection = sorted(set(selection) ^ {index})
        else:
            selection = [index]
        self.atoms.select(selection)
        self._selection_changed(selection)

    def edit_steps(self) -> list[str]:
        """The operations from the saved version to the current one (provenance ops); empty
        when the current version was not reached by edits from it (e.g. after undoing past it)."""
        steps: list[str] = []
        s = self.structure
        while s.id != self.saved.id:
            parent = s.provenance.get("parent")
            steps.append(str(s.provenance.get("op", "edit")))
            if not isinstance(parent, str) or parent not in self._versions:
                return []
            s = self._versions[parent]
        return steps[::-1]

    def version_to_save(self) -> Structure:
        """The current structure as one child of the saved version (itself if unedited)."""
        if not self.modified:
            return self.structure
        provenance = {"parent": self.saved.id, "op": "edit", "steps": self.edit_steps()}
        return dataclasses.replace(self.structure, provenance=provenance)

    def mark_saved(self, structure: Structure) -> None:
        """``structure`` (the current one, possibly with other provenance) is now saved."""
        was_modified = self.modified
        self.structure = structure
        self.saved = structure
        self._versions[structure.id] = structure
        self.undo_stack.setClean()
        if was_modified:
            self.modified_changed.emit(False)

    def dispose(self) -> None:
        self.view.dispose()
