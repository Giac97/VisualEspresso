# SPDX-License-Identifier: GPL-3.0-or-later
"""Reading pw.x inputs back (M1 WP6): golden files, a hand-written input, cards, errors."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from pwgui.core.qe.kpoints import KGamma, KList, KMesh
from pwgui.core.qe.options import build_pw, options_from
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import HubbardSpec
from pwgui.core.qe.pw_read import PwReadError, read_pw_input, read_pw_parameters
from pwgui.errors import PwguiError
from pwgui.units import BOHR_ANG

DATA = Path(__file__).parents[2] / "data"
GOLDEN = DATA / "golden"
HANDWRITTEN = DATA / "qe" / "in" / "si-handwritten.pw.in"
#: golden files whose pseudopotentials are all in tests/data/pseudos (FeO's O file is made in
#: memory by its test)
READABLE = sorted(p.name for p in GOLDEN.glob("*.pw.in") if p.name != "feo-afm.pw.in")


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


@pytest.mark.parametrize("name", READABLE)
def test_golden_inputs_read_back_byte_identical(lib, name) -> None:
    calc, notes = read_pw_input(GOLDEN / name, lib)
    assert notes == []
    calc = dataclasses.replace(calc, pseudo_dir=Path("pseudo"))
    assert calc.to_text() == (GOLDEN / name).read_text()
    # … and their options rebuild them (the dialog's "Import pw.x Input…")
    options, notes = options_from(calc)
    assert notes == []
    rebuilt = build_pw(calc.structure, calc.pseudos, options, qe_version=calc.qe_version)
    assert dataclasses.replace(rebuilt, pseudo_dir=Path("pseudo")).to_text() == calc.to_text()


def test_missing_pseudopotential_is_a_note(lib) -> None:
    calc, notes = read_pw_input(GOLDEN / "feo-afm.pw.in", lib)
    assert set(calc.pseudos) == {"Fe1", "Fe2"}
    assert len(notes) == 1
    assert "O.pbe-n-kjpaw_psl.1.0.0.UPF" in notes[0]
    assert calc.hubbard == HubbardSpec("ortho-atomic", {("Fe1", "3d"): 4.3, ("Fe2", "3d"): 4.3})
    assert calc.per_kind["starting_magnetization"] == {"Fe1": 0.25, "O": 0.0, "Fe2": -0.25}


def test_handwritten_input() -> None:
    calc, notes = read_pw_input(HANDWRITTEN)  # pseudo_dir relative to the input's directory
    assert notes == ["The CONSTRAINTS card is not supported yet and was left out."]
    assert calc.pseudos["Si"].filename == "Si.pbe-n-kjpaw_psl.1.0.0.UPF"
    p = calc.params()
    assert p["control"] == {"calculation": "scf", "prefix": "si", "outdir": "./tmp"}
    assert p["system"]["smearing"] == "m-v"  # as written, not canonicalized
    assert p["system"]["degauss"] == 0.02
    assert p["electrons"]["conv_thr"] == 1e-8
    assert "ibrav" not in p["system"]
    assert "nat" not in p["system"]
    assert calc.per_kind == {"starting_magnetization": {"Si": 0.1}}
    assert calc.kpoints == KMesh((4, 4, 4), (1, 1, 1))

    options, notes = options_from(calc)
    assert notes == []
    assert options.prefix == "si"
    assert options.ecutwfc_ry == 30.0
    assert options.spin == "collinear"  # no moments in the structure, but nspin = 2
    assert options.degauss_ev == pytest.approx(0.272, abs=1e-3)
    assert options.overrides["system"] == {"ecutrho": None, "nbnd": 12, "smearing": "m-v"}
    assert build_pw(calc.structure, calc.pseudos, options).to_text() == calc.to_text(force=True)


def test_kpoint_cards_and_hubbard() -> None:
    text = """&CONTROL
/
&SYSTEM
  ecutwfc = 30
/
&ELECTRONS
/
ATOMIC_SPECIES
  Ni 58.69 Ni.upf
  O 16.0 O.upf
K_POINTS tpiba
  2
  0.0 0.0 0.0 1.0
  0.5 0.5 0.5 3.0
HUBBARD (atomic)
  U Ni-3d 6.0
  V Ni-3d O-2p 1 2 0.5
"""
    parsed = read_pw_parameters(text)
    assert isinstance(parsed.kpoints, KList)
    assert parsed.kpoints.units == "tpiba"
    assert np.allclose(parsed.kpoints.weights, [1.0, 3.0])
    assert parsed.hubbard == HubbardSpec("atomic", {("Ni", "3d"): 6.0})
    assert len(parsed.notes) == 1
    assert "V Ni-3d" in parsed.notes[0]
    assert parsed.parameters["system"]["ecutwfc"] == 30.0  # typed by the schema: REAL
    assert parsed.species == (("Ni", "Ni.upf"), ("O", "O.upf"))
    assert read_pw_parameters(text.replace("K_POINTS tpiba", "K_POINTS gamma")).kpoints == KGamma()


def test_namelists_on_one_line_and_bands_paths() -> None:
    parsed = read_pw_parameters(
        "&control calculation='scf', tprnfor=.true. /\n&system ecutwfc=25 /\n"
        "K_POINTS crystal_b\n  2\n  0 0 0 10\n  0.5 0 0 1\n"
    )
    assert parsed.parameters["control"] == {"calculation": "scf", "tprnfor": True}
    assert isinstance(parsed.kpoints, KList)
    assert parsed.kpoints.path  # a band path: the weights are point counts
    assert parsed.kpoints.units == "crystal"
    assert parsed.kpoints.weights.tolist() == [10.0, 1.0]
    assert not parsed.notes
    tpiba = read_pw_parameters("&control /\nK_POINTS tpiba_b\n  2\n  0 0 0 5\n  1 0 0 1\n")
    assert tpiba.kpoints.path
    assert tpiba.kpoints.units == "tpiba"


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("ATOMIC_SPECIES\n  Si 28 Si.upf\n", "not a pw.x input"),
        ("&SYSTEM\n  ecutwfc = 30\n", "not closed"),
        ("&SYSTEM\n  ecutwfc = lots\n/\n", "ecutwfc"),
        (
            "&SYSTEM\n  starting_magnetization(2) = 0.5\n/\nATOMIC_SPECIES\n  Fe 55.8 Fe.upf\n",
            "species 2",
        ),
        ("&SYSTEM\n/\nK_POINTS automatic\n  4 4\n", "K_POINTS automatic"),
    ],
)
def test_unreadable_inputs(text, match) -> None:
    with pytest.raises(PwReadError, match=match):
        read_pw_parameters(text)


def test_ibrav_inputs_read_as_their_ibrav0_equivalent(tmp_path) -> None:
    """The hand-written fcc cell (a = 5.431 Å) given as ibrav = 2 is the same calculation."""
    original, _ = read_pw_input(HANDWRITTEN)
    celldm = 5.431 / BOHR_ANG
    path = tmp_path / "si.in"
    path.write_text(
        HANDWRITTEN.read_text()
        .replace("ibrav = 0", f"ibrav = 2, celldm(1) = {celldm!r}")
        .replace("pseudo_dir = '../../pseudos'", f"pseudo_dir = '{DATA / 'pseudos'}'")
    )
    calc, notes = read_pw_input(path)
    assert notes == ["The CONSTRAINTS card is not supported yet and was left out."]
    assert "celldm(1)" not in calc.params()["system"]
    assert np.allclose(calc.structure.cell, original.structure.cell, atol=1e-10)
    assert calc.to_text(force=True) == original.to_text(force=True)


def test_ibrav_errors_name_the_problem(tmp_path) -> None:
    path = tmp_path / "si.in"
    path.write_text(HANDWRITTEN.read_text().replace("ibrav = 0", "ibrav = 4, celldm(1) = 9.0"))
    with pytest.raises(PwguiError, match="celldm\\(3\\)"):
        read_pw_input(path)
