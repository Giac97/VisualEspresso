# SPDX-License-Identifier: GPL-3.0-or-later
"""Add Atom and Move: the structure document's editing dialogs, views of core edits
(:func:`pwgui.core.structure.edit.add_atom`, ``translate``, ``set_position``).

Each dialog computes its result as the fields change (:meth:`compute`), shows the core's
issues under the fields, and leaves the result in ``built`` when accepted (never ``result``:
that is :meth:`QDialog.result`).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.qe.validate import LEVEL_PREFIX, Issue
from pwgui.core.structure import edit
from pwgui.core.structure.model import Structure
from pwgui.errors import StructureError

UNITS = {"cartesian": "Å (Cartesian)", "fractional": "fractional (of a, b, c)"}
_SEVERITY = {"info": 0, "warning": 1, "error": 2}


class _EditDialog(QDialog):
    """Form + issues + OK/Cancel; subclasses implement :meth:`compute`."""

    ok_text = "OK"

    def __init__(self, structure: Structure, selection: Sequence[int], parent: QWidget | None):
        super().__init__(parent)
        self.structure = structure
        self.selection = [i for i in selection if 0 <= i < structure.nat]
        self.built: Structure | None = None
        self._issues: list[Issue] = []
        self._issue_labels: dict[str, QLabel] = {}
        self.form = QFormLayout()
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setProperty("role", "muted")
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        accept = QDialogButtonBox.ButtonRole.AcceptRole
        self.ok_button = self.buttons.addButton(self.ok_text, accept)
        for button in self.buttons.buttons():
            if isinstance(button, QPushButton):
                button.setAutoDefault(False)
        self.ok_button.setDefault(True)
        self.buttons.accepted.connect(self._accept)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(self.form)
        layout.addWidget(self.summary)
        layout.addWidget(self.buttons)
        self.setMinimumWidth(460)

    # ------------------------------------------------------------------ form helpers
    def _row(self, label: str, widget: QWidget, where: str | None = None) -> QWidget:
        """Add a form row (issues whose ``where`` is ``where`` appear under it); returns the
        row's field widget."""
        if where is None:
            self.form.addRow(label, widget)
            return widget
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
        return holder

    def _vector_row(self, label: str) -> tuple[list[QDoubleSpinBox], QComboBox]:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        spins = []
        for axis in "xyz":
            spin = QDoubleSpinBox()
            spin.setRange(-1000.0, 1000.0)
            spin.setDecimals(4)
            spin.setSingleStep(0.1)
            spin.setAccessibleName(f"{label} {axis}")
            spin.valueChanged.connect(self.refresh)
            layout.addWidget(spin)
            spins.append(spin)
        units = QComboBox()
        for key, text in UNITS.items():
            units.addItem(text, key)
        layout.addWidget(units)
        self.vector_field = self._row(label, row, "position")
        return spins, units

    @staticmethod
    def _vector(spins: list[QDoubleSpinBox]) -> np.ndarray:
        return np.array([s.value() for s in spins])

    @staticmethod
    def _set_vector(spins: list[QDoubleSpinBox], values: Sequence[float] | np.ndarray) -> None:
        for spin, value in zip(spins, list(values), strict=True):
            spin.blockSignals(True)
            spin.setValue(float(value))
            spin.blockSignals(False)

    # ------------------------------------------------------------------ computing
    def compute(self) -> tuple[Structure | None, list[Issue]]:
        raise NotImplementedError

    def structure_result(self) -> Structure | None:
        """The structure the dialog would make now (tests)."""
        return self.compute()[0]

    def issues(self) -> list[Issue]:
        return self.compute()[1]

    def refresh(self, *_args: object) -> None:
        result, issues = self.compute()
        self._issues = issues
        for field_label in self._issue_labels.values():
            field_label.hide()
        shown: dict[str, int] = {}
        for issue in issues:
            key = issue.where or ""
            label = self._issue_labels.get(key)
            if label is None or _SEVERITY[issue.level] <= shown.get(key, -1):
                continue
            shown[key] = _SEVERITY[issue.level]
            label.setText(f"{LEVEL_PREFIX[issue.level]}: {issue.message}")
            label.setProperty("role", f"issue-{issue.level}")
            label.style().unpolish(label)
            label.style().polish(label)
            label.show()
        self.ok_button.setEnabled(result is not None)
        self.summary.setText(self.describe(result) if result is not None else "")

    def describe(self, result: Structure) -> str:
        return ""

    def _accept(self) -> None:
        result, _ = self.compute()
        if result is not None:
            self.built = result
            self.accept()


class AddAtomDialog(_EditDialog):
    """One new atom at a position, or next to an atom (an offset in Å or fractional)."""

    ok_text = "Add"

    def __init__(
        self, structure: Structure, selection: Sequence[int] = (), parent: QWidget | None = None
    ) -> None:
        super().__init__(structure, selection, parent)
        self.setWindowTitle("Add Atom")
        self.element = QLineEdit()
        self.element.setPlaceholderText("e.g. O")
        self.element.setAccessibleName("Element")
        self.element.textChanged.connect(self.refresh)
        self._row("Element", self.element, "element")
        self.placement = QComboBox()
        self.placement.addItem("At a position", "position")
        self.placement.addItem("Next to an atom (offset)", "near")
        self.placement.currentIndexChanged.connect(self._placement_changed)
        self._row("Place", self.placement)
        self.atom = QSpinBox()
        self.atom.setRange(1, structure.nat)
        self.atom.setAccessibleName("Atom")
        self.atom.valueChanged.connect(self.refresh)
        self._row("Atom", self.atom)
        self.position, self.units = self._vector_row("Position")
        self.units.currentIndexChanged.connect(self._units_changed)
        self._last_units = "cartesian"
        if self.selection:
            self.atom.setValue(self.selection[0] + 1)
            self.placement.setCurrentIndex(1)
        self._placement_changed()

    def placement_mode(self) -> str:
        return str(self.placement.currentData())

    def _placement_changed(self, *_args: object) -> None:
        near = self.placement_mode() == "near"
        self.atom.setEnabled(near)
        self.form.labelForField(self.atom).setEnabled(near)
        label = self.form.labelForField(self.vector_field)
        if isinstance(label, QLabel):
            label.setText("Offset" if near else "Position")
        self.units.blockSignals(True)
        self.units.setCurrentIndex(0)
        self.units.blockSignals(False)
        self._last_units = "cartesian"
        if near:
            self._set_vector(self.position, (0.0, 0.0, 2.0))  # 2 Å above the atom
        else:
            self._set_vector(self.position, self.structure.cell.sum(axis=0) / 2)  # the middle
        self.refresh()

    def _units_changed(self, *_args: object) -> None:
        """Keep the same point (or offset) in the other units."""
        new = str(self.units.currentData())
        if new != self._last_units:
            vector = self._vector(self.position)
            cell = self.structure.cell
            converted = vector @ cell if new == "cartesian" else np.linalg.solve(cell.T, vector)
            self._set_vector(self.position, converted)
            self._last_units = new
        self.refresh()

    def compute(self) -> tuple[Structure | None, list[Issue]]:
        element = self.element.text().strip()
        if not element:
            return None, [Issue("error", "edit.element", "Give the new atom's element.", "element")]
        try:
            result = edit.add_atom(
                self.structure,
                element,
                self._vector(self.position),
                fractional=self.units.currentData() == "fractional",
                near=self.atom.value() - 1 if self.placement_mode() == "near" else None,
            )
        except StructureError as exc:
            where = "element" if "chemical element" in str(exc) else "position"
            return None, [Issue("error", "edit.invalid", str(exc), where)]
        return result, edit.placement_issues(result, [result.nat - 1])

    def describe(self, result: Structure) -> str:
        i = result.nat - 1
        x, y, z = result.positions[i]
        text = f"New atom {result.symbols[i]}{i + 1} at ({x:.4f}, {y:.4f}, {z:.4f}) Å"
        closest = edit.closest_atoms(result, [i])
        if closest and closest[0][1] != i:
            _, j, d = closest[0]
            text += f"; nearest atom {result.symbols[j]}{j + 1} at {d:.3f} Å"
        return text + "."


class MoveDialog(_EditDialog):
    """Translate the selected atoms by a vector, or put one atom at a position."""

    ok_text = "Move"

    def __init__(
        self, structure: Structure, selection: Sequence[int] = (), parent: QWidget | None = None
    ) -> None:
        super().__init__(structure, selection, parent)
        self.setWindowTitle("Move Atoms")
        names = ", ".join(f"{structure.symbols[i]}{i + 1}" for i in self.selection[:8])
        more = f" and {len(self.selection) - 8} more" if len(self.selection) > 8 else ""
        self.atoms_label = QLabel(names + more if names else "No atoms selected.")
        self.atoms_label.setWordWrap(True)
        self._row("Atoms", self.atoms_label, "atoms")
        self.mode = QComboBox()
        self.mode.addItem("Translate by a vector", "translate")
        if len(self.selection) == 1:
            self.mode.addItem("Set the position", "set")
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self._row("Move", self.mode)
        self.vector, self.units = self._vector_row("Vector")
        self._prefilled = np.zeros(3)
        self.units.currentIndexChanged.connect(self._mode_changed)
        self._mode_changed()

    def move_mode(self) -> str:
        return str(self.mode.currentData())

    def _mode_changed(self, *_args: object) -> None:
        label = self.form.labelForField(self.vector_field)
        if self.move_mode() == "set":
            if isinstance(label, QLabel):
                label.setText("Position")
            position = self.structure.positions[self.selection[0]]
            if self.units.currentData() == "fractional":
                position = np.linalg.solve(self.structure.cell.T, position)
            self._set_vector(self.vector, position)  # start from where the atom is
            self._prefilled = self._vector(self.vector)
        else:
            if isinstance(label, QLabel):
                label.setText("Vector")
            self._set_vector(self.vector, (0.0, 0.0, 0.0))
        self.refresh()

    def compute(self) -> tuple[Structure | None, list[Issue]]:
        if not self.selection:
            return None, [
                Issue("error", "edit.no_selection", "Select the atoms to move first.", "atoms")
            ]
        fractional = self.units.currentData() == "fractional"
        vector = self._vector(self.vector)
        try:
            if self.move_mode() == "set":
                if np.array_equal(vector, self._prefilled):
                    return None, []  # still where it was (up to the fields' rounding)
                result = edit.set_position(self.structure, self.selection[0], vector, fractional)
            else:
                if not np.any(vector):
                    return None, []
                result = edit.translate(self.structure, self.selection, vector, fractional)
        except StructureError as exc:
            return None, [Issue("error", "edit.invalid", str(exc), "position")]
        return result, edit.placement_issues(result, self.selection)

    def describe(self, result: Structure) -> str:
        shift = result.positions[self.selection[0]] - self.structure.positions[self.selection[0]]
        n = len(self.selection)
        return (
            f"{n} atom{'s' if n != 1 else ''} moved by {float(np.linalg.norm(shift)):.4f} Å."
            if self.move_mode() == "translate"
            else f"Moved by {float(np.linalg.norm(shift)):.4f} Å."
        )


__all__ = ["AddAtomDialog", "MoveDialog"]
