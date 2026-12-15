# SPDX-License-Identifier: GPL-3.0-or-later
"""Structure document: the 3D view over the atom table, one undo stack of structure versions.

Structures are immutable, so an undo step is just (before, after). ``saved`` is the version the
document was opened from or last saved to the project; :meth:`version_to_save` gives the
current structure as one child of it, with the edits in between listed in its provenance.
"""

from __future__ import annotations

import dataclasses

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QShowEvent, QUndoCommand, QUndoStack
from PySide6.QtWidgets import QSplitter, QVBoxLayout, QWidget

from pwgui.core.structure.model import Structure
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
        self.view = StructureView(structure.to_ase(), self)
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
        layout.addWidget(self.splitter)
        self.atoms.edited.connect(self.apply)
        self.atoms.selection_changed.connect(self.view.set_selection)
        self.view.atom_clicked.connect(self._on_atom_clicked)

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
        self.view.set_selection(self.atoms.selected())
        self.structure_changed.emit(structure)
        if self.modified != was_modified:
            self.modified_changed.emit(self.modified)

    def _on_atom_clicked(self, index: int, additive: bool) -> None:
        selection = self.atoms.selected()
        if index < 0:
            selection = selection if additive else []
        elif additive:
            selection = sorted(set(selection) ^ {index})
        else:
            selection = [index]
        self.atoms.select(selection)
        self.view.set_selection(selection)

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
