# SPDX-License-Identifier: GPL-3.0-or-later
"""Post-processing inputs (bands.x, dos.x, projwfc.x, pp.x): golden files, managed variables,
schema checks, and the rules taken from QE's sources."""

import dataclasses
import os

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111

from pwgui.core.qe.post import (
    MIN_WORK_FUNCTION_VACUUM,
    NamelistInput,
    vacuum_widths,
    work_function_axis,
    work_function_issues,
)
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.structure.model import Structure
from pwgui.errors import ValidationError
from tests.unit.qe.test_pw_input import GOLDEN, cases

POST_GOLDEN = GOLDEN / "post"


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([GOLDEN.parent / "pseudos"])
    library.refresh()
    return library


def codes(inp: NamelistInput) -> set[str]:
    return {i.code for i in inp.validate()}


def golden_cases(calcs) -> dict[str, NamelistInput]:
    si, fe = calcs["si-paw"], calcs["fe-bcc-spin"]
    return {
        "si-dos": NamelistInput("dos", {"dos": {"degauss": 0.01, "DeltaE": 0.02}}, parent=si),
        "si-projwfc": NamelistInput("projwfc", {"projwfc": {"degauss": 0.01}}, parent=si),
        "si-bands": NamelistInput("bands", {}, parent=si),
        "si-density": NamelistInput("pp", {"inputpp": {"plot_num": 0}}, parent=si),
        "fe-spin-density": NamelistInput("pp", {"inputpp": {"plot_num": 6}}, parent=fe),
    }


@pytest.mark.parametrize(
    "name", ["si-dos", "si-projwfc", "si-bands", "si-density", "fe-spin-density"]
)
def test_golden(lib, name) -> None:
    inp = golden_cases(cases(lib))[name]
    text = inp.to_text()
    path = POST_GOLDEN / f"{name}.in"
    if os.environ.get("PWGUI_UPDATE_GOLDEN"):
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
    assert text == path.read_text(), f"{name}: regenerate with PWGUI_UPDATE_GOLDEN=1 and review"
    assert inp.to_text() == text  # deterministic


def test_managed_values_follow_the_parent(lib) -> None:
    si = cases(lib)["si-paw"]
    parent = dataclasses.replace(
        si, parameters={**si.params(), "control": {**si.params()["control"], "prefix": "si"}}
    )
    text = NamelistInput("dos", {}, parent=parent).to_text()
    assert "  prefix = 'si'\n" in text
    assert "  outdir = './out'\n" in text
    assert "  fildos = 'si.dos'\n" in text
    pp = NamelistInput("pp", {"inputpp": {"plot_num": 11}}, parent=parent)
    assert pp.output_files() == {"filplot": "si.plot11", "fileout": "si.plot11.cube"}
    text = pp.to_text()
    assert text.index("&INPUTPP") < text.index("&PLOT")
    assert "  filepp(1) = 'si.plot11'\n" in text
    assert "  output_format = 6\n" in text


def test_outdir_override(lib) -> None:
    """A step that reads its parent's data in place, from its own directory."""
    si = cases(lib)["si-paw"]
    inp = NamelistInput("dos", {}, parent=si, outdir_override="../nscf/out")
    assert "  outdir = '../nscf/out'\n" in inp.to_text()
    assert inp.prefix == "pwgui"


def test_without_parent_uses_defaults() -> None:
    inp = NamelistInput("bands")
    assert (inp.prefix, inp.outdir) == ("pwgui", "./out")
    assert inp.validate() == []
    assert inp.to_text().startswith("&BANDS\n  prefix = 'pwgui'\n")


@pytest.mark.parametrize(
    ("program", "parameters", "code"),
    [
        ("dos", {"dos": {"fildos": "x.dos"}}, "schema.managed"),
        ("pp", {"plot": {"fileout": "x.cube"}, "inputpp": {"plot_num": 0}}, "schema.managed"),
        ("pp", {"plot": {"filepp(1)": "x"}, "inputpp": {"plot_num": 0}}, "schema.managed"),
        ("dos", {"dos": {"degaus": 0.01}}, "schema.unknown_var"),
        ("dos", {"dos": {"degauss": "lots"}}, "schema.type"),
        ("dos", {"system": {"ecutwfc": 30.0}}, "schema.unknown_namelist"),
        ("dos", {"dos": {"bz_sum": "bogus"}}, "schema.option"),
    ],
)
def test_schema_checks(program, parameters, code) -> None:
    inp = NamelistInput(program, parameters)
    assert code in codes(inp)
    with pytest.raises(ValidationError):
        inp.to_text()
    assert inp.to_text(force=True)


def test_schema_suggestions_come_from_the_program() -> None:
    (issue,) = NamelistInput("dos", {"dos": {"degaus": 0.01}}).validate()
    assert "degauss" in issue.message


@pytest.mark.parametrize(
    ("plot_num", "code"),
    [
        (None, "pp.plot_num_missing"),
        (-1, "pp.plot_num_missing"),
        (15, "pp.plot_num_removed"),
        (26, "pp.plot_num"),
        (99, "pp.plot_num"),
    ],
)
def test_pp_plot_num(plot_num, code) -> None:
    params = {"inputpp": {"plot_num": plot_num}} if plot_num is not None else {}
    assert code in codes(NamelistInput("pp", params))


@pytest.mark.parametrize("plot_num", [0, 11, 25, 119, 123])
def test_pp_plot_num_accepted(plot_num) -> None:
    assert not {c for c in codes(NamelistInput("pp", {"inputpp": {"plot_num": plot_num}}))}


def _noncollinear(calc):
    params = calc.params()
    system = {k: v for k, v in params["system"].items() if k != "nspin"}
    return dataclasses.replace(calc, parameters={**params, "system": {**system, "noncolin": True}})


@pytest.mark.parametrize("plot_num", [3, 8, 19, 123])
def test_pp_refuses_noncollinear(lib, plot_num) -> None:
    fe = cases(lib)["fe-bcc-spin"]
    inp = NamelistInput("pp", {"inputpp": {"plot_num": plot_num}}, parent=fe)
    assert "pp.noncollinear" not in codes(inp)
    nc = dataclasses.replace(inp, parent=_noncollinear(fe))
    assert "pp.noncollinear" in codes(nc)


@pytest.mark.parametrize("plot_num", [13, 18])
def test_pp_needs_noncollinear(lib, plot_num) -> None:
    fe = cases(lib)["fe-bcc-spin"]
    inp = NamelistInput("pp", {"inputpp": {"plot_num": plot_num}}, parent=fe)
    assert "pp.needs_noncollinear" in codes(inp)
    assert "pp.needs_noncollinear" not in codes(dataclasses.replace(inp, parent=_noncollinear(fe)))


def test_pp_spin_density_needs_spin(lib) -> None:
    calcs = cases(lib)
    inp = NamelistInput("pp", {"inputpp": {"plot_num": 6}}, parent=calcs["si-paw"])
    assert "pp.no_spin_density" in codes(inp)
    assert "pp.no_spin_density" not in codes(dataclasses.replace(inp, parent=calcs["fe-bcc-spin"]))
    assert inp.to_text()  # a warning only


def test_pp_all_electron_density_needs_paw(lib) -> None:
    calcs = cases(lib)
    inp = NamelistInput("pp", {"inputpp": {"plot_num": 21}}, parent=calcs["si-paw"])
    assert "pp.no_paw" not in codes(inp)
    assert "pp.no_paw" in codes(dataclasses.replace(inp, parent=calcs["si-nc"]))


def test_pp_hubbard_projectors_need_hubbard(lib) -> None:
    calcs = cases(lib)
    inp = NamelistInput("pp", {"inputpp": {"plot_num": 25}}, parent=calcs["feo-afm"])
    assert "pp.needs_hubbard" not in codes(inp)
    no_u = dataclasses.replace(calcs["feo-afm"], hubbard=None)
    assert "pp.needs_hubbard" in codes(dataclasses.replace(inp, parent=no_u))


def _without_wavefunctions(calc, kinds):
    pseudos = {
        k: dataclasses.replace(info, n_wfc=0) if k in kinds else info
        for k, info in calc.pseudos.items()
    }
    return dataclasses.replace(calc, pseudos=pseudos)


def test_projwfc_needs_atomic_wavefunctions(lib) -> None:
    si = cases(lib)["si-paw"]
    inp = NamelistInput("projwfc", parent=si)
    assert not codes(inp)
    bare = dataclasses.replace(inp, parent=_without_wavefunctions(si, {"Si"}))
    assert "projwfc.no_wavefunctions" in codes(bare)
    unknown = dataclasses.replace(inp, parent=cases(lib)["si-nc"])  # n_wfc not in the header
    assert not codes(unknown)


def test_projwfc_warns_for_some_atoms_without_wavefunctions(lib) -> None:
    feo = cases(lib)["feo-afm"]
    inp = NamelistInput("projwfc", parent=_without_wavefunctions(feo, {"O"}))
    assert codes(inp) == {"projwfc.missing_wavefunctions"}
    assert "projwfc.missing_wavefunctions" not in codes(dataclasses.replace(inp, parent=feo))


def test_projwfc_pawproj_needs_paw(lib) -> None:
    calcs = cases(lib)
    inp = NamelistInput("projwfc", {"projwfc": {"pawproj": True}}, parent=calcs["si-paw"])
    assert "projwfc.pawproj_not_paw" not in codes(inp)
    assert "projwfc.pawproj_not_paw" in codes(dataclasses.replace(inp, parent=calcs["si-nc"]))


# ---------------------------------------------------------------------- work function
def al_slab(vacuum: float) -> Structure:
    return Structure.from_ase(fcc111("Al", size=(1, 1, 3), vacuum=vacuum / 2), label="Al(111)")


def test_vacuum_widths() -> None:
    slab = al_slab(10.0)
    widths = vacuum_widths(slab)
    assert widths[2] == pytest.approx(10.0)
    assert work_function_axis(slab) == 2
    si = Structure.from_ase(bulk("Si", "diamond", a=5.431, cubic=True))
    assert max(vacuum_widths(si)) == pytest.approx(5.431 / 4)


def test_vacuum_across_the_cell_boundary() -> None:
    """Atoms near both faces: the vacuum is the gap in the middle, not at the boundary."""
    atoms = al_slab(10.0).to_ase()
    atoms.translate([0, 0, 0.5 * atoms.cell[2, 2]])
    atoms.wrap()
    assert vacuum_widths(Structure.from_ase(atoms))[2] == pytest.approx(10.0)


def test_work_function_needs_vacuum() -> None:
    assert work_function_issues(al_slab(MIN_WORK_FUNCTION_VACUUM + 1)) == []
    thin = work_function_issues(al_slab(MIN_WORK_FUNCTION_VACUUM - 2))
    assert [i.code for i in thin] == ["workfunction.no_vacuum"]
    bulk_si = Structure.from_ase(bulk("Si", "diamond", a=5.431))
    assert [i.code for i in work_function_issues(bulk_si)] == ["workfunction.no_vacuum"]


def test_work_function_axis_must_have_the_vacuum() -> None:
    slab = al_slab(12.0)
    assert work_function_issues(slab, axis=2) == []
    (issue,) = work_function_issues(slab, axis=0)
    assert issue.code == "workfunction.axis_no_vacuum"
    assert "along c" in issue.message


def test_vacuum_widths_of_a_skewed_cell() -> None:
    """Measured perpendicular to the planes, not along the (tilted) axis."""
    cell = np.array([[3.0, 0, 0], [0, 3.0, 0], [2.0, 0, 20.0]])
    s = Structure.from_ase(Atoms("Al", cell=cell, scaled_positions=[[0, 0, 0]], pbc=True))
    assert vacuum_widths(s)[2] == pytest.approx(20.0)
