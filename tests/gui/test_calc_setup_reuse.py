# SPDX-License-Identifier: GPL-3.0-or-later
"""Setup dialog from existing calculations (M1 WP6): set_options/options round trip, cloned
calculations reproduced byte for byte, k-point modes, the Hubbard editor, Expert leftovers."""

import dataclasses
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.kpoints import KGamma, KMesh
from pwgui.core.qe.options import CalcOptions, MdOptions, RelaxOptions, ScfOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import HubbardSpec, PwCalculation
from pwgui.core.qe.pw_read import read_pw_input
from pwgui.core.structure.model import Structure
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from tests.unit.qe import test_options as golden_options
from tests.unit.qe import test_pw_input as golden_inputs

pytestmark = pytest.mark.gui
DATA = Path(__file__).parents[1] / "data"


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def make_dialog(qtbot, structure: Structure, lib: PseudoLibrary) -> CalculationSetupDialog:
    d = CalculationSetupDialog(structure, Config.load(), library=lib)
    qtbot.addWidget(d)
    return d


def golden_calcs(lib) -> dict[str, PwCalculation]:
    calcs = {**golden_inputs.cases(lib), **golden_options.cases(lib)}
    del calcs["feo-afm"]  # its O pseudopotential exists only in memory
    return calcs


@pytest.mark.parametrize(
    "name",
    [
        "si-nc",
        "si-paw",
        "fe-bcc-spin",
        "si-relax",
        "si-vcrelax",
        "si-md",
        "si-insulator",
        "si-pbe0-nc",
    ],
)
def test_cloned_settings_reproduce_the_input(qtbot, lib, name) -> None:
    calc = golden_calcs(lib)[name]
    d = make_dialog(qtbot, calc.structure, lib)
    notes = d.set_calculation(calc, "Si golden")
    assert notes == []
    rebuilt = dataclasses.replace(d.calculation(), pseudo_dir=calc.pseudo_dir)
    assert rebuilt.to_text() == calc.to_text()
    assert d.overrides == {}  # every value fits a field
    assert not d.origin.isHidden()
    assert d.origin.text() == "Settings from Si golden."


def test_set_options_of_options_keeps_the_dialog(qtbot, lib) -> None:
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    d = make_dialog(qtbot, s, lib)
    d.set_options(
        CalcOptions(
            calculation="vc-relax",
            precision="high",
            title="kept",
            functional="pbesol",
            kpoints=KMesh((3, 4, 5), (1, 1, 1)),
            scf=ScfOptions(conv_thr_ev=1e-6, mixing_beta=0.25, mixing_mode="local-TF"),
            relax=RelaxOptions(fmax_ev_ang=0.01, press_gpa=2.5, cell="shape", max_steps=70),
            md=MdOptions(dt_fs=1.5),
            hubbard=HubbardSpec("atomic", {("Si", "3p"): 1.5}),
            overrides={"system": {"nbnd": 16}, "control": {"tstress": None}},
            per_kind={"starting_charge": {"Si": 0.25}},
        )
    )
    first = d.options()
    text = d.calculation().to_text(force=True)
    d.set_options(first)
    assert d.options() == first
    assert d.calculation().to_text(force=True) == text
    assert "nbnd = 16" in text
    assert "tstress" not in text
    assert "starting_charge(1) = 0.25" in text
    assert "  3 4 5 1 1 1" in text
    assert "HUBBARD {atomic}\n  U Si-3p 1.5" in text
    labels = [d.overrides_table.item(r, 0).text() for r in range(d.overrides_table.rowCount())]
    assert labels == ["&CONTROL tstress", "&SYSTEM nbnd", "starting_charge (per kind)"]
    assert d.overrides_table.item(0, 1).text().startswith("(not written")


def test_handwritten_input_through_the_dialog(qtbot, lib) -> None:
    calc, notes = read_pw_input(DATA / "qe" / "in" / "si-handwritten.pw.in", lib)
    d = make_dialog(qtbot, calc.structure, lib)
    shown = d.set_calculation(calc, "si-handwritten.pw.in", notes)
    assert shown == ["The CONSTRAINTS card is not supported yet and was left out."]
    assert "Note: The CONSTRAINTS card" in d.origin.text()
    assert d.calculation().to_text(force=True) == calc.to_text(force=True)
    assert d.kmode.currentData() == "mesh"
    assert d.kshift.currentData() == "111"
    assert d.prefix_edit.text() == "si"
    # removing a per-kind leftover in Expert drops it from the input
    rows = d.overrides_table.rowCount()
    d.overrides_table.selectRow(rows - 1)
    assert d.overrides_table.item(rows - 1, 0).text() == "starting_magnetization (per kind)"
    d._remove_override()
    d.refresh()
    assert "starting_magnetization" not in d.preview.toPlainText()


def test_settings_on_another_structure(qtbot, lib) -> None:
    """Clone onto a relaxed structure: the settings come along, the structure is the dialog's."""
    calc = golden_calcs(lib)["si-relax"]
    atoms = bulk("Si", "diamond", a=5.50)
    relaxed = Structure.from_ase(atoms, label="Si relaxed")
    d = make_dialog(qtbot, relaxed, lib)
    d.set_calculation(calc)
    new = d.calculation()
    assert new.structure == relaxed
    assert new.get("control", "calculation") == "relax"
    assert new.get("control", "title") == "Si relax"
    assert new.pseudos["Si"].filename == calc.pseudos["Si"].filename


def test_kpoint_modes(qtbot, lib) -> None:
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    d = make_dialog(qtbot, s, lib)
    spacing_mesh = d.kmesh()
    d.kmode.setCurrentIndex(d.kmode.findData("mesh"))
    assert tuple(spin.value() for spin in d.kmesh_spins) == spacing_mesh  # starts from it
    assert not d.kspacing.isEnabled()
    d.kmesh_spins[2].setValue(9)
    d.refresh()
    assert d.calculation().kpoints == KMesh((spacing_mesh[0], spacing_mesh[1], 9))
    assert d.kmesh_label.text().startswith(f"{spacing_mesh[0]} × {spacing_mesh[1]} × 9")
    d.kmode.setCurrentIndex(d.kmode.findData("gamma"))
    d.refresh()
    assert d.calculation().kpoints == KGamma()
    assert "K_POINTS gamma" in d.preview.toPlainText()


def test_hubbard_editor(qtbot, lib) -> None:
    atoms = bulk("Fe", "bcc", a=2.87)
    atoms.set_initial_magnetic_moments([2.5])
    d = make_dialog(qtbot, Structure.from_ase(atoms, label="Fe"), lib)
    assert d.options().hubbard is None
    d.hubbard_box.setChecked(True)
    d.add_hubbard_row()
    manifold = d.hubbard_table.cellWidget(0, 1)
    assert manifold.text() == "3d"  # the element's usual manifold; U is not filled in
    assert d.hubbard_table.cellWidget(0, 2).value() == 0.0
    d.hubbard_table.cellWidget(0, 2).setValue(4.0)
    assert d.options().hubbard == HubbardSpec("ortho-atomic", {("Fe", "3d"): 4.0})
    d.refresh()
    assert "HUBBARD {ortho-atomic}\n  U Fe-3d 4.0" in d.preview.toPlainText()
    manifold.setText("3x")
    d.refresh()
    label = d._issue_labels["hubbard"]
    assert not label.isHidden()
    assert label.text().startswith("Error:")
    assert "hubbard.manifold" in {i.code for i in d.current_issues}
    d.hubbard_box.setChecked(False)
    d.refresh()
    assert "HUBBARD" not in d.preview.toPlainText()


def test_values_the_fields_cannot_show_become_overrides(qtbot, lib) -> None:
    calc = build_pw(
        Structure.from_ase(bulk("Si", "diamond", a=5.431)),
        {"Si": lib.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")},
        CalcOptions(calculation="md", md=MdOptions(dt_fs=1.0)),
    )
    params = calc.params()
    params["control"]["dt"] = 20.123456  # more digits than the time-step field shows
    calc = dataclasses.replace(calc, parameters=params)
    d = make_dialog(qtbot, calc.structure, lib)
    d.set_calculation(calc)
    assert d.calculation().to_text(force=True) == calc.to_text(force=True)
    assert d.overrides[("control", "dt")] == 20.123456
