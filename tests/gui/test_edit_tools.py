# SPDX-License-Identifier: GPL-3.0-or-later
"""M3 WP8: the structure document's tools (Measure, Add Atom, Move) and their dialogs."""

import numpy as np
import pytest
from ase.build import bulk, fcc111
from PySide6.QtWidgets import QDialog

from pwgui.core.structure.model import Structure
from pwgui.gui.dialogs.edit_atoms import AddAtomDialog, MoveDialog
from pwgui.gui.documents.structure import StructureDocument
from pwgui.gui.main_window import MainWindow

pytestmark = pytest.mark.gui

SI = Structure.from_ase(bulk("Si", "diamond", a=5.431, cubic=True), label="Si")
BOND = 5.431 * np.sqrt(3) / 4


def slab() -> Structure:
    return Structure.from_ase(fcc111("Pt", size=(1, 1, 3), vacuum=6.0), label="Pt(111)")


@pytest.fixture
def doc(qtbot):
    d = StructureDocument("s1", SI, "test")
    qtbot.addWidget(d)
    yield d
    d.dispose()


def neighbours(structure: Structure, i: int) -> list[int]:
    atoms = structure.to_ase()
    return [j for j in range(len(atoms)) if j != i and atoms.get_distance(i, j, mic=True) < 2.5]


# ----------------------------------------------------------------------------- measure
def test_measure_distance_angle_dihedral(doc) -> None:
    assert doc.mode == "select"
    doc.act_measure.trigger()
    assert doc.mode == "measure"
    assert doc.measure_label.text() == StructureDocument.MEASURE_HINT
    a, b = 0, neighbours(SI, 0)[0]
    received = []
    doc.status_message.connect(received.append)
    doc._on_atom_clicked(a, False)  # what a click in the view sends
    assert doc.picks == [0]
    assert doc.measure_label.text().startswith("Si1 · Click atoms")
    assert doc.view.selection == [0]
    assert doc.atoms.selected() == []  # Measure does not change the selection
    doc._on_atom_clicked(b, False)
    assert doc.measurement.kind == "distance"
    assert doc.measurement.value == pytest.approx(BOND)
    text = f"Si1–Si{b + 1}: {BOND:.3f} Å"
    assert doc.measure_label.text() == text
    assert received == [text]
    points, label = doc.view.measurement
    assert label == text
    assert np.linalg.norm(points[1] - points[0]) == pytest.approx(BOND)
    c = next(j for j in neighbours(SI, b) if j != a)
    doc._on_atom_clicked(c, False)
    assert doc.measurement.kind == "angle"
    assert doc.measurement.value == pytest.approx(109.4712, abs=1e-3)
    d = next(j for j in neighbours(SI, c) if j != b)
    doc._on_atom_clicked(d, False)
    assert doc.measurement.kind == "dihedral"
    # staggered: the chain's fourth atom is trans (180°) or gauche (±60°)
    assert min(abs(abs(doc.measurement.value) - x) for x in (60.0, 180.0)) < 1e-6
    doc._on_atom_clicked(d, False)  # the last atom again: nothing changes
    assert len(doc.picks) == 4
    doc._on_atom_clicked(a, False)  # a fifth: a new measurement
    assert doc.picks == [a]
    assert doc.view.measurement is None
    doc._on_atom_clicked(-1, False)  # empty space clears
    assert doc.picks == []
    doc.act_select.trigger()
    assert doc.measure_label.text() == ""


def test_escape_clears_and_edits_keep_the_measurement(doc) -> None:
    doc.set_mode("measure")
    b = neighbours(SI, 0)[0]
    doc.pick(0)
    doc.pick(b)
    doc.act_clear.trigger()
    assert doc.picks == []
    assert doc.measurement is None
    doc.pick(0)
    doc.pick(b)
    moved = SI.positions.copy()
    moved[b] += [0.1, 0.0, 0.0]
    doc.apply(SI.with_positions(moved), "nudge")
    assert doc.measurement.value != pytest.approx(BOND)  # measured again after the edit
    doc.undo_stack.undo()
    assert doc.measurement.value == pytest.approx(BOND)


def test_measure_errors_are_shown(qtbot) -> None:
    from ase import Atoms

    line = Structure.from_ase(
        Atoms("H4", positions=[[1, 5, 5], [2, 5, 5], [3, 5, 5], [4, 6, 5]], cell=[10] * 3)
    )
    d = StructureDocument("s2", line, "test")
    qtbot.addWidget(d)
    d.set_mode("measure")
    for i in range(4):
        d.pick(i)
    assert d.measurement is None
    assert d.measure_label.text().startswith("Error: H1–H2–H3–H4: three atoms in a row")
    d.dispose()


# ----------------------------------------------------------------------------- add atom
def test_add_atom_dialog(qtbot) -> None:
    s = slab()
    top = int(np.argmax(s.positions[:, 2]))
    dialog = AddAtomDialog(s, [top])
    qtbot.addWidget(dialog)
    assert dialog.placement_mode() == "near"  # a selected atom: next to it
    assert dialog.form.labelForField(dialog.vector_field).text() == "Offset"
    assert dialog.atom.value() == top + 1
    assert not dialog.ok_button.isEnabled()  # no element yet
    assert [i.code for i in dialog.issues()] == ["edit.element"]
    dialog.element.setText("o")
    result = dialog.structure_result()
    assert result.symbols[-1] == "O"
    np.testing.assert_allclose(result.positions[-1], s.positions[top] + [0, 0, 2])
    assert dialog.issues() == []
    assert dialog.summary.text().startswith(f"New atom O{s.nat + 1} at (")
    assert f"nearest atom Pt{top + 1} at 2.000 Å" in dialog.summary.text()
    dialog.element.setText("Qq")
    assert [i.code for i in dialog.issues()] == ["edit.invalid"]
    label = dialog._issue_labels["element"]
    assert not label.isHidden()
    assert label.text().startswith("Error: 'Qq' is not a chemical")
    dialog.element.setText("O")
    for spin in dialog.position:
        spin.setValue(0.0)  # on the atom itself
    assert [i.code for i in dialog.issues()] == ["edit.overlap"]
    assert dialog.ok_button.isEnabled()  # a warning does not stop it
    dialog.placement.setCurrentIndex(0)  # at a position: the cell's middle by default
    np.testing.assert_allclose(
        dialog.structure_result().positions[-1], s.cell.sum(axis=0) / 2, atol=1e-4
    )
    dialog.units.setCurrentIndex(1)  # the same point in fractional coordinates
    assert [spin.value() for spin in dialog.position] == pytest.approx([0.5, 0.5, 0.5], abs=1e-4)
    dialog.ok_button.click()
    assert dialog.built is not None
    assert dialog.built.nat == s.nat + 1


def test_add_atom_in_the_document_with_undo(qtbot, monkeypatch) -> None:
    d = StructureDocument("s3", slab(), "test")
    qtbot.addWidget(d)

    def fill(dialog: AddAtomDialog) -> QDialog.DialogCode:
        dialog.element.setText("O")
        dialog._accept()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(AddAtomDialog, "exec", fill)
    before = d.structure
    added = d.open_add_atom()
    assert d.structure is added
    assert added.nat == before.nat + 1
    assert d.atoms.selected() == [added.nat - 1]
    assert d.undo_stack.undoText() == f"Add O{added.nat}"
    d.undo_stack.undo()
    assert d.structure.id == before.id
    d.dispose()


# ----------------------------------------------------------------------------- move
def test_move_dialog(qtbot) -> None:
    s = slab()
    dialog = MoveDialog(s, [0, 1])
    qtbot.addWidget(dialog)
    assert dialog.mode.count() == 1  # setting a position needs one atom
    assert dialog.structure_result() is None  # a zero vector moves nothing
    dialog.vector[2].setValue(0.5)
    result = dialog.structure_result()
    np.testing.assert_allclose(result.positions[:2], s.positions[:2] + np.array([0, 0, 0.5]))
    np.testing.assert_allclose(result.positions[2:], s.positions[2:])
    assert dialog.summary.text() == "2 atoms moved by 0.5000 Å."
    one = MoveDialog(s, [2])
    qtbot.addWidget(one)
    one.mode.setCurrentIndex(1)
    assert [spin.value() for spin in one.vector] == pytest.approx(s.positions[2], abs=1e-4)
    assert one.structure_result() is None  # where it already is: nothing to do
    assert not one.ok_button.isEnabled()
    one.units.setCurrentIndex(1)  # fractional: the atom's own coordinates again
    frac = np.linalg.solve(s.cell.T, s.positions[2])
    assert [spin.value() for spin in one.vector] == pytest.approx(frac, abs=1e-4)
    one.vector[2].setValue(frac[2] + 0.01)
    moved = one.structure_result()
    assert moved.positions[2, 2] == pytest.approx(s.positions[2, 2] + 0.01 * s.cell[2, 2], abs=1e-3)
    one.units.setCurrentIndex(0)
    for spin, value in zip(one.vector, s.positions[1], strict=True):
        spin.setValue(value)  # onto another atom
    assert [i.code for i in one.issues()] == ["edit.overlap"]
    none = MoveDialog(s, [])
    qtbot.addWidget(none)
    assert [i.code for i in none.issues()] == ["edit.no_selection"]
    assert not none.ok_button.isEnabled()


def test_move_in_the_document(qtbot, monkeypatch) -> None:
    d = StructureDocument("s4", slab(), "test")
    qtbot.addWidget(d)
    assert not d.act_move.isEnabled()  # nothing selected
    d.atoms.select([0])
    d._selection_changed([0])
    assert d.act_move.isEnabled()

    def fill(dialog: MoveDialog) -> QDialog.DialogCode:
        dialog.vector[0].setValue(0.25)
        dialog._accept()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(MoveDialog, "exec", fill)
    before = d.structure
    d.open_move()
    assert d.structure.positions[0, 0] == pytest.approx(before.positions[0, 0] + 0.25)
    assert d.undo_stack.undoText() == "Move 1 atom"
    d.undo_stack.undo()
    assert d.structure.id == before.id
    d.dispose()


# ----------------------------------------------------------------------------- window
def test_measurements_reach_the_status_bar(qtbot, monkeypatch) -> None:
    w = MainWindow()
    monkeypatch.setattr(MainWindow, "ask_save_structures", lambda self, docs: "discard")
    qtbot.addWidget(w)
    doc = w.open_structure(SI, "test")
    doc.set_mode("measure")
    doc.pick(0)
    doc.pick(neighbours(SI, 0)[0])
    assert w.statusBar().currentMessage() == str(doc.measurement)
    w.close_project()
