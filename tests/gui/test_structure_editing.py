# SPDX-License-Identifier: GPL-3.0-or-later
"""WP7: the atom table, shared selection, undo/redo and edited structures in projects."""

import numpy as np
import pytest
from ase.build import bulk, fcc111
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QInputDialog

from pwgui.core.structure.model import Structure
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.documents.structure import StructureDocument
from pwgui.gui.main_window import MainWindow
from pwgui.gui.viewer3d.structure_view import nearest_atom
from pwgui.gui.widgets.atoms_table import COL_ELEMENT, COL_FIX, COL_KIND, COL_MOMENT

pytestmark = pytest.mark.gui


@pytest.fixture
def window(qtbot, monkeypatch):
    """Unsaved edits are discarded when pytest-qt closes the window; ``w.asked`` records
    every question (tests that answer differently patch it again)."""
    w = MainWindow()
    w.asked = []
    monkeypatch.setattr(
        MainWindow, "ask_save_structures", lambda self, docs: self.asked.append(docs) or "discard"
    )
    qtbot.addWidget(w)
    yield w
    w.close_project()


def fe() -> Structure:
    return Structure.from_ase(bulk("Fe", "bcc", a=2.87, cubic=True), label="Fe bcc")


def slab() -> Structure:
    return Structure.from_ase(fcc111("Pt", size=(1, 1, 4), vacuum=6.0), label="Pt slab")


@pytest.fixture
def doc(qtbot) -> StructureDocument:
    d = StructureDocument("s1", fe(), "test")
    qtbot.addWidget(d)
    yield d
    d.dispose()


def cell(d: StructureDocument, row: int, col: int):
    return d.atoms.table.item(row, col)


# ---------------------------------------------------------------- table
def test_table_shows_the_structure(doc) -> None:
    t = doc.atoms.table
    assert t.rowCount() == 2
    assert cell(doc, 1, COL_ELEMENT).text() == "Fe"
    assert cell(doc, 1, COL_KIND).text() == "Fe"
    assert [cell(doc, 1, c).text() for c in (3, 4, 5)] == ["0.500000"] * 3
    assert cell(doc, 1, 8).text() == "1.4350"  # z in Å
    assert cell(doc, 0, COL_MOMENT).text() == "2.3"  # ASE's initial moment for Fe
    assert cell(doc, 0, COL_FIX).checkState() == Qt.CheckState.Unchecked
    assert doc.atoms.selection_label.text() == "2 atoms"


def test_cell_edits_go_through_core_with_undo(doc) -> None:
    original = doc.structure
    cell(doc, 1, COL_MOMENT).setText("-2.3")
    assert doc.structure.magmoms.tolist() == [2.3, -2.3]
    assert doc.structure.kinds == ("Fe1", "Fe2")  # split so each kind has one moment
    assert cell(doc, 1, COL_KIND).text() == "Fe2"
    cell(doc, 0, COL_FIX + 2).setCheckState(Qt.CheckState.Checked)
    assert doc.structure.fixed.tolist() == [[False, False, True], [False] * 3]
    cell(doc, 1, COL_ELEMENT).setText("Co")
    assert doc.structure.symbols == ["Fe", "Co"]
    assert doc.undo_stack.count() == 3
    assert doc.undo_stack.undoText() == "Substitute atom 2 by Co"
    doc.undo_stack.undo()
    doc.undo_stack.undo()
    doc.undo_stack.undo()
    assert doc.structure.id == original.id
    assert cell(doc, 1, COL_MOMENT).text() == "2.3"
    doc.undo_stack.redo()
    assert doc.structure.kinds == ("Fe1", "Fe2")


def test_refused_edits_show_an_error_and_revert(doc) -> None:
    cell(doc, 0, COL_KIND).setText("Co1")  # not an Fe label
    assert "Error:" in doc.atoms.error.text()
    assert "Co1" in doc.atoms.error.text()
    assert not doc.atoms.error.isHidden()
    assert cell(doc, 0, COL_KIND).text() == "Fe"
    assert doc.undo_stack.count() == 0
    cell(doc, 0, COL_ELEMENT).setText("Xx")
    assert "not a chemical element" in doc.atoms.error.text()
    cell(doc, 0, COL_MOMENT).setText("abc")
    assert "not a number" in doc.atoms.error.text()
    assert cell(doc, 0, COL_MOMENT).text() == "2.3"
    cell(doc, 0, COL_KIND).setText("Fe1")  # a valid edit clears the error
    assert doc.atoms.error.isHidden()
    assert doc.structure.kinds == ("Fe1", "Fe")


def test_magnetic_helpers(doc) -> None:
    a = doc.atoms
    assert a.apply_magnetic_order("afm_sublattice", 2.0)
    assert doc.structure.magmoms.tolist() == [2.0, -2.0]
    assert a.apply_magnetic_order("fm", 1.5)
    assert doc.structure.magmoms.tolist() == [1.5, 1.5]
    assert doc.structure.kinds == ("Fe", "Fe")
    a.select([0])
    assert not a.apply_magnetic_order("afm_layers", 2.0, axis=0)  # one atom: one layer
    a.select([])
    assert "single layer" in a.error.text()
    assert a.make_nonmagnetic()
    assert doc.structure.magmoms is None
    assert doc.undo_stack.undoText() == "Non-magnetic"


def test_magnetic_menu_uses_the_dialog(doc, monkeypatch) -> None:
    def accept(dialog) -> int:
        assert "Applies to 1 atom (Fe)" in dialog.findChildren(type(doc.atoms.error))[0].text()
        dialog.moment.setValue(3.0)
        return QDialog.DialogCode.Accepted

    from pwgui.gui.widgets import atoms_table

    monkeypatch.setattr(atoms_table.MagneticOrderDialog, "exec", accept)
    doc.atoms.select([1])
    doc.atoms.action(doc.atoms.magnetism_button, "Ferromagnetic…").trigger()
    assert doc.structure.magmoms.tolist() == [2.3, 3.0]  # only the selection


def test_constraint_helpers(qtbot, monkeypatch) -> None:
    d = StructureDocument("s2", slab(), "test")
    qtbot.addWidget(d)
    a = d.atoms
    z = d.structure.positions[:, 2]
    monkeypatch.setattr(QInputDialog, "getDouble", lambda *args: (float(np.sort(z)[1]) + 0.1, True))
    a.action(a.constraints_button, "Fix Below Height…").trigger()
    assert d.structure.fixed.all(axis=1).sum() == 2
    top = int(np.argmax(z))
    a.select([top])
    assert a.selected() == [top]
    a.action(a.constraints_button, "Fix All but Selected").trigger()
    assert d.structure.fixed.all(axis=1).sum() == 3
    a.action(a.constraints_button, "Free Selected").trigger()
    a.action(a.constraints_button, "Free All").trigger()
    assert not d.structure.fixed.any()
    a.select([])
    assert not a.fix_selected(True)
    assert "Select the atoms" in a.error.text()
    d.dispose()


def test_substitute_and_delete(qtbot, monkeypatch) -> None:
    d = StructureDocument("s3", slab(), "test")
    qtbot.addWidget(d)
    a = d.atoms
    assert not a.delete_button.isEnabled()
    a.select([0, 1])
    assert a.selection_label.text() == "2 atoms selected"
    monkeypatch.setattr(QInputDialog, "getText", lambda *args: ("Au", True))
    a.substitute_button.click()
    assert d.structure.formula == "Au2Pt2"
    a.select([0, 1])
    a.delete_button.click()
    assert d.structure.formula == "Pt2"
    assert a.table.rowCount() == 2
    assert a.selected() == []  # the atoms changed: no stale selection
    a.select([0, 1])
    assert not a.delete_button.isEnabled()  # never all atoms
    d.dispose()


def test_selection_is_shared_with_the_view(doc) -> None:
    doc.atoms.select([1])
    doc.atoms._on_selection_changed()
    assert doc.view.selection == [1]
    doc._on_atom_clicked(0, additive=True)
    assert doc.atoms.selected() == [0, 1]
    assert doc.view.selection == [0, 1]
    doc._on_atom_clicked(1, additive=True)  # Ctrl+click toggles
    assert doc.atoms.selected() == [0]
    doc._on_atom_clicked(-1, additive=False)  # empty space clears
    assert doc.atoms.selected() == []
    assert doc.view.selection == []


def test_nearest_atom() -> None:
    atoms = fe().to_ase()
    assert nearest_atom(np.array([0.5, 0, 0]), atoms) == 0  # on atom 0's sphere (r ≈ 0.6 Å)
    assert nearest_atom(atoms.positions[1] + [0, 0, 0.6], atoms) == 1
    assert nearest_atom(np.array([1.4, 0, 0]), atoms) is None  # between atoms


# ---------------------------------------------------------------- main window
def test_edit_menu_undo_follows_the_current_document(window) -> None:
    assert not window.act_undo.isEnabled()
    first = window.open_structure(fe(), "test")
    first.atoms.make_nonmagnetic()
    assert window.act_undo.isEnabled()
    assert window.act_undo.text() == "&Undo Non-magnetic"
    second = window.open_structure(slab(), "test")
    assert not window.act_undo.isEnabled()  # the slab has no edits
    window.documents.setCurrentWidget(first)
    window.act_undo.trigger()
    assert first.structure.magmoms is not None
    assert window.act_redo.isEnabled()
    window.act_redo.trigger()
    assert first.structure.magmoms is None
    assert window.properties.values["formula"].text() == "Fe2"
    second.atoms.select([0])
    second.atoms.delete_selected()
    window.documents.setCurrentWidget(second)
    assert window.properties.values["nat"].text() == "3"
    assert window.documents.tabText(window.documents.indexOf(second)) == "Pt slab"  # no project
    assert not window.act_save_structure.isEnabled()
    assert "Open a project" in window.act_save_structure.toolTip()


def test_edited_structure_saved_as_child_in_project(window, tmp_path) -> None:
    doc = window.open_structure(fe(), "test")
    project = window.new_project(tmp_path / "P")
    (original,) = project.list_structures()
    doc.atoms.apply_magnetic_order("afm_sublattice", 2.0)
    doc.atoms.fix_below(0.1)
    index = window.documents.indexOf(doc)
    assert window.documents.tabText(index) == "Fe bcc *"
    assert window.act_save_structure.isEnabled()
    window.act_save_structure.trigger()
    assert window.documents.tabText(index) == "Fe bcc"
    assert not window.act_save_structure.isEnabled()
    records = {r.id: r for r in project.list_structures()}
    child = records[doc.structure.id]
    assert child.parent_id == original.id
    stored = project.get_structure(child.id)
    assert stored.provenance["steps"] == ["afm_sublattice", "fix_below:0.1"]
    assert stored.kinds == ("Fe1", "Fe2")
    assert window.explorer.item_texts(window.explorer.structures)[1].startswith("  Fe bcc")
    assert window.open_project_structure(child.id) is doc
    window.act_undo.trigger()  # away from the saved version: modified again
    assert window.documents.tabText(index) == "Fe bcc *"


def test_closing_edited_project_documents_asks(window, tmp_path, monkeypatch) -> None:
    doc = window.open_structure(fe(), "test")
    window.new_project(tmp_path / "P")
    doc.atoms.make_nonmagnetic()
    answers = iter(["cancel", "cancel", "save"])
    asked = []
    monkeypatch.setattr(
        MainWindow, "ask_save_structures", lambda self, docs: asked.append(docs) or next(answers)
    )
    window.close_current_tab()
    assert window.current_structure() is doc  # cancelled
    assert not window.new_project(tmp_path / "Q")  # leaving the project asks too
    window.close_current_tab()
    assert window.current_structure() is None
    assert len(window.project.list_structures()) == 2  # saved
    assert [len(d) for d in asked] == [1, 1, 1]
    doc = window.open_project_structure(window.project.list_structures()[0].id)
    doc.atoms.make_nonmagnetic()
    monkeypatch.setattr(MainWindow, "ask_save_structures", lambda self, docs: "discard")
    window.close_current_tab()
    assert len(window.project.list_structures()) == 2  # discarded


def test_unedited_or_session_documents_close_silently(window, tmp_path) -> None:
    doc = window.open_structure(fe(), "test")
    doc.atoms.make_nonmagnetic()  # session: nothing to keep it in
    window.close_current_tab()  # an unpatched question would fail the test
    window.new_project(tmp_path / "P")
    window.open_structure(fe(), "test")
    window.close_current_tab()
    assert window.asked == []


def test_running_an_edited_structure_saves_it(window, tmp_path, monkeypatch) -> None:
    doc = window.open_structure(fe(), "test")
    project = window.new_project(tmp_path / "P")
    doc.atoms.make_nonmagnetic()

    def accept(dialog) -> int:
        dialog.run_request = (dialog.calculation(), dialog.run_spec())
        return QDialog.DialogCode.Accepted

    submitted = []
    monkeypatch.setattr(CalculationSetupDialog, "exec", accept)
    monkeypatch.setattr(
        MainWindow, "submit_job", lambda self, calc, spec, name, *_: submitted.append(calc)
    )
    window.act_run.trigger()
    (calc,) = submitted
    assert not doc.modified
    record = {r.id: r for r in project.list_structures()}[calc.structure.id]
    assert record.parent_id == fe().id


def test_coordinates_never_show_negative_zero(qtbot) -> None:
    from ase import Atoms

    s = Structure.from_ase(
        Atoms("H2", positions=[[-1e-9, -4e-5, 1.0], [1, 1, -1e-12]], cell=[5] * 3)
    )
    d = StructureDocument("s9", s, "test")
    qtbot.addWidget(d)
    texts = [cell(d, r, c).text() for r in range(2) for c in range(3, 9)]
    assert not any(t.startswith("-0.0") and float(t) == 0 for t in texts), texts
    d.dispose()
