# SPDX-License-Identifier: GPL-3.0-or-later
import pytest
from ase.build import bulk, graphene
from PySide6.QtWidgets import QDialog

from pwgui.core.project.store import Project
from pwgui.core.structure.io import write_structure
from pwgui.core.structure.model import Structure
from pwgui.gui.dialogs.builders import (
    AdsorbateDialog,
    CrystalDialog,
    DefectDialog,
    InterfaceDialog,
    SlabDialog,
    SupercellDialog,
)
from pwgui.gui.main_window import MainWindow

pytest.importorskip("pymatgen")

PT = Structure.from_ase(bulk("Pt", "fcc", a=3.97), label="Pt")
NACL = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64), label="NaCl")
SI = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")


def codes(dialog) -> list[str]:
    return [i.code for i in dialog.issues()]


@pytest.fixture
def make(qtbot):
    made = []

    def factory(cls, *args):
        dialog = cls(*args)
        qtbot.addWidget(dialog)
        made.append(dialog)
        return dialog

    yield factory
    for dialog in made:
        dialog.preview.dispose()


def visible_issue(dialog, where: str) -> str:
    label = dialog._issue_labels[where]
    return label.text() if not label.isHidden() else ""


# ----------------------------------------------------------------------------- crystal
def test_crystal_dialog(make) -> None:
    d = make(CrystalDialog)
    assert d.structure().nat == 4  # fcc Cu, the starting example
    d.sites.setRowCount(0)
    d.add_site("Zn", ("1/3", "2/3", "0"))
    d.add_site("O", ("1/3", "2/3", "0.382"))
    d.set_spacegroup("P6_3mc")
    assert [n for n, box in d.lattice.items() if box.isEnabled()] == ["a", "c"]
    d.lattice["a"].setValue(3.25)
    d.lattice["c"].setValue(5.21)
    d.refresh()
    s = d.structure()
    assert (s.nat, s.label) == (4, "ZnO (P6_3mc)")
    assert d.build_button.isEnabled()
    assert "ZnO (P6_3mc): O2Zn2, 4 atoms" in d.summary.text()


def test_crystal_dialog_errors(make) -> None:
    d = make(CrystalDialog)
    d.add_site("Cu", ("1/2", "1/2", "0"))  # equivalent to the first site in Fm-3m
    d.refresh()
    assert codes(d) == ["build.equivalent_sites"]
    assert d.structure() is None
    assert not d.build_button.isEnabled()
    assert visible_issue(d, "sites").startswith("Error: Sites 1 and 2 are equivalent")
    d.sites.item(1, 1).setText("a")
    d.refresh()
    assert "build.position" in codes(d)


# ----------------------------------------------------------------------------- supercell
def test_supercell_dialog(make) -> None:
    d = make(SupercellDialog, SI)
    assert d.structure().nat == 16  # 2×2×2 by default
    assert d.structure().label == "Si"
    d.set_matrix([[1, 0, 0], [0, 1, 0], [0, 0, 0]])
    assert codes(d) == ["build.matrix"]
    assert visible_issue(d, "matrix").startswith("Error: The matrix is singular")
    d.set_mode("conventional")
    assert not d.matrix[0][0].isEnabled()
    assert d.structure().nat == 8


# ----------------------------------------------------------------------------- slab
def test_slab_dialog_terminations(make) -> None:
    d = make(SlabDialog, NACL)
    d.layers.setValue(5)
    d.refresh()
    assert len(d.terminations()) == 2
    assert d.termination_list.count() == 2
    assert "slab.stoichiometry" in codes(d)
    d.select_termination(1)
    top = d.terminations()[1].top
    assert d.structure().provenance["params"]["termination"] == 1
    assert d.structure().label == "NaCl(111), 5 layers"
    d.layers.setValue(4)
    d.refresh()
    assert len(d.terminations()) == 1
    d.symmetric_only.setChecked(True)
    d.refresh()
    assert d.structure() is None
    assert codes(d) == ["slab.termination"]
    assert top in ("Na", "Cl")


def test_slab_dialog_fields(make) -> None:
    d = make(SlabDialog, PT)
    d.miller.setText("000")
    d.refresh()
    assert "slab.miller" in codes(d)
    assert visible_issue(d, "miller").startswith("Error:")
    d.miller.setText("100")
    d.vacuum.setValue(6.0)
    d.fix_bottom.setValue(2)
    d.refresh()
    s = d.structure()
    assert s.nat == 4
    assert s.fixed.any(axis=1).sum() == 2
    assert visible_issue(d, "vacuum").startswith("Warning:")


# ----------------------------------------------------------------------------- adsorbate
@pytest.fixture
def pt_slab(make) -> Structure:
    d = make(SlabDialog, PT)
    d.layers.setValue(3)
    d.vacuum.setValue(14.0)
    d.refresh()
    return d.structure()


def test_adsorbate_dialog(make, pt_slab) -> None:
    d = make(AdsorbateDialog, pt_slab)
    labels = [s.label for s in d.adsorption_sites()]
    assert labels == ["top", "bridge", "hollow (fcc)", "hollow (hcp)"]
    d.select_site("hollow (fcc)")
    s = d.structure()
    assert s.label == "Pt(111), 3 layers + O at hollow (fcc)"
    assert d.preview.selection == [3]
    assert "Coverage 1/1 ML" not in d.summary.text()
    assert "Coverage 1 ML" in d.summary.text()
    d.repeat[0].setValue(2)
    d.repeat[1].setValue(2)
    d.refresh()
    s = d.structure()
    assert s.nat == 13
    assert s.provenance["parent"] == pt_slab.id
    assert s.provenance["params"]["surface_cell"] == [2, 2]
    assert "Coverage 1/4 ML" in d.summary.text()
    d.adsorbate.setCurrentText("CO")
    d.height_box.setValue(0.2)
    d.select_site("top")
    assert "adsorbate.overlap" in codes(d)
    assert visible_issue(d, "height").startswith("Error:")


def test_adsorbate_needs_a_slab(make) -> None:
    d = make(AdsorbateDialog, PT)
    assert d.adsorption_sites() == []
    assert codes(d) == ["adsorbate.not_slab"]
    assert not d.build_button.isEnabled()


# ----------------------------------------------------------------------------- defects
def test_defect_dialog(make) -> None:
    d = make(DefectDialog, SI)
    assert "defect.small_cell" in codes(d)
    assert d.structure().nat == 1
    for box in d.repeat:
        box.setValue(3)
    d.refresh()
    assert codes(d) == []
    assert d.structure().nat == 53
    assert d.structure().provenance["parent"] == SI.id
    assert d.structure().provenance["params"]["supercell"] == [3, 3, 3]
    d.substitution.setChecked(True)
    d.refresh()
    assert codes(d) == ["defect.element"]
    d.element.setText("P")
    d.refresh()
    assert d.structure().symbols.count("P") == 1
    assert d.preview.selection == [0]


# ----------------------------------------------------------------------------- main window
@pytest.fixture
def window(qtbot, monkeypatch):
    w = MainWindow()
    monkeypatch.setattr(MainWindow, "ask_save_structures", lambda self, docs: "discard")
    qtbot.addWidget(w)
    yield w
    w.close_project()


def test_build_actions_follow_the_current_structure(window) -> None:
    actions = window.build_actions
    assert actions["crystal"].isEnabled()
    assert not actions["slab"].isEnabled()
    window.open_structure(PT, "test")
    assert all(a.isEnabled() for a in actions.values())


def test_without_pymatgen_slabs_are_disabled(window, monkeypatch) -> None:
    from pwgui.gui import main_window

    monkeypatch.setattr(main_window, "builders_available", lambda: False)
    window.open_structure(PT, "test")
    window._update_build_actions(True)
    assert not window.build_actions["slab"].isEnabled()
    assert "pymatgen" in window.build_actions["slab"].toolTip()
    assert window.build_actions["supercell"].isEnabled()


def test_built_structures_join_the_project_as_children(window, tmp_path, monkeypatch) -> None:
    window.open_structure(PT, "test")
    project = window.new_project(tmp_path / "P")

    def build_slab(dialog) -> int:
        dialog.layers.setValue(3)
        dialog.vacuum.setValue(14.0)
        dialog._accept()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(SlabDialog, "exec", build_slab)
    slab = window.build_actions["slab"].trigger() or window.current_structure().structure
    assert slab.label == "Pt(111), 3 layers"
    assert window.tab_title(window.current_structure()) == "Pt(111), 3 layers"

    def build_adsorbate(dialog) -> int:
        dialog.select_site("hollow (fcc)")
        dialog._accept()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(AdsorbateDialog, "exec", build_adsorbate)
    window.build_actions["adsorbate"].trigger()
    with_o = window.current_structure().structure
    records = {r.id: r for r in project.list_structures()}
    assert records[slab.id].parent_id == PT.id
    assert records[with_o.id].parent_id == slab.id
    assert "Built (adsorbate) from Pt(111), 3 layers" in window.documents.tabToolTip(
        window.documents.currentIndex()
    )


def test_cancelled_builder_opens_nothing(window, monkeypatch) -> None:
    window.open_structure(PT, "test")
    monkeypatch.setattr(SupercellDialog, "exec", lambda self: QDialog.DialogCode.Rejected)
    count = window.documents.count()
    assert window.open_builder("supercell") is None
    assert window.documents.count() == count


def sheet(a: float, label: str) -> Structure:
    return Structure.from_ase(graphene(a=a, vacuum=8.0), label=label)


def test_interface_dialog(make, tmp_path, monkeypatch) -> None:
    low, high = sheet(2.50, "BN"), sheet(2.46, "C")
    d = make(InterfaceDialog, low, [("C", high), ("BN", low)])
    assert d.film_structure() is high
    assert codes(d) == ["interface.contact"]
    assert d.structure().nat == 4
    count = len(d.matches())
    assert d.match_list.count() == count > 1
    d.select_match(1)
    assert d.structure().nat == d.matches()[1].nat
    d.distance.setValue(3.3)
    d.shift[0].setValue(0.5)
    d.refresh()
    assert codes(d) == []
    assert d.match_list.currentRow() == 1  # the choice stays while the search is the same
    d.max_strain.setValue(0.1)
    d.max_area.setValue(20)
    d.refresh()
    assert codes(d) == ["interface.no_match"]
    assert visible_issue(d, "match").startswith("Error: No common cell")
    assert not d.build_button.isEnabled()
    d.max_strain.setValue(3)
    d.superlattice.setChecked(True)
    d.refresh()
    assert not d.vacuum.isEnabled()
    assert d.structure().cell[2, 2] == pytest.approx(6.6)
    path = tmp_path / "film.cif"
    write_structure(sheet(2.47, "strained C"), path)
    monkeypatch.setattr(d, "ask_file", lambda: str(path))
    d.file_button.click()
    assert d.film_structure().cell[0, 0] == pytest.approx(2.47, abs=1e-4)
    assert d.structure() is not None


def test_interface_dialog_without_a_film(make) -> None:
    d = make(InterfaceDialog, sheet(2.46, "C"))
    assert codes(d) == ["interface.film"]
    d = make(InterfaceDialog, PT, [("C", sheet(2.46, "C"))])
    assert codes(d) == ["interface.not_slab"]
    assert visible_issue(d, "substrate").startswith("Error:")


def test_interface_from_the_menu(window, monkeypatch, tmp_path) -> None:
    project = Project.create(tmp_path / "i.pwgui")
    low, high = sheet(2.50, "BN"), sheet(2.46, "C")
    project.add_structure(high)  # known to the project only
    window.project = project
    window.open_structure(PT, "test")
    window.open_structure(low, "test")
    offered = []

    def run(dialog) -> int:
        offered.extend(dialog.film.itemText(i) for i in range(dialog.film.count()))
        dialog.film.setCurrentIndex(dialog.film.findText("C"))
        dialog._accept()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(InterfaceDialog, "exec", run)
    window.build_actions["interface"].trigger()
    assert offered == ["BN", "C"]  # not the bulk crystal
    built = window.current_structure().structure
    assert built.label == "C on BN"
    records = {r.id: r for r in project.list_structures()}
    assert records[built.id].parent_id == low.id
    assert built.provenance["params"]["film"] == high.id


def test_build_is_the_default_button(make) -> None:
    d = make(SupercellDialog, SI)
    assert d.build_button.isDefault()
    assert not any(b.autoDefault() for b in d.buttons.buttons() if b is not d.build_button)


def test_fixed_parameters_show_their_values(make) -> None:
    d = make(CrystalDialog)
    d.set_spacegroup("P6_3mc")
    d.lattice["a"].setValue(3.25)
    d.refresh()
    assert d.lattice["b"].value() == 3.25
    assert d.lattice["gamma"].value() == 120.0
    d.set_spacegroup("14")
    d.lattice["beta"].setValue(110.0)
    assert d.lattice["beta"].value() == 110.0  # monoclinic angles above 100°


def test_fixed_layers_are_highlighted(make) -> None:
    d = make(SlabDialog, PT)
    d.fix_bottom.setValue(2)
    d.refresh()
    assert len(d.preview.selection) == 2
    assert "2 fixed bottom layers are highlighted" in d.summary.text()
