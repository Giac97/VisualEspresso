# SPDX-License-Identifier: GPL-3.0-or-later
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.pw_setup import apply_settings, select_pseudos
from pwgui.core.structure.model import Structure
from pwgui.errors import PseudoError, SchemaError

DATA = Path(__file__).parents[2] / "data"


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


@pytest.fixture
def fe_afm(lib) -> PwCalculation:
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
    atoms.set_initial_magnetic_moments([2.0, -2.0])
    s = Structure.from_ase(atoms).with_kinds_from_magmoms()
    return PwCalculation.default_scf(s, {"Fe": lib.get("Fe.pbe-spn-rrkjus_psl.1.0.0.UPF")})


def test_select_pseudos_default_explicit_and_path(lib) -> None:
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431))
    (auto,) = select_pseudos(s, lib)
    assert (auto.info.filename, auto.explicit) == ("Si.pbe-n-kjpaw_psl.1.0.0.UPF", False)
    (named,) = select_pseudos(s, lib, {"si": "Si_ONCV_PBE-1.2.upf"})
    assert (named.info.filename, named.explicit) == ("Si_ONCV_PBE-1.2.upf", True)
    path = DATA / "pseudos" / "Si_ONCV_PBE-1.2.upf"
    empty = PseudoLibrary([])
    (by_path,) = select_pseudos(s, empty, {"Si": str(path)})
    assert by_path.info.path == path


def test_select_pseudos_errors(lib) -> None:
    au = Structure.from_ase(bulk("Au", "fcc", a=4.08))
    with pytest.raises(PseudoError, match="No pseudopotential for Au"):
        select_pseudos(au, lib)
    si = Structure.from_ase(bulk("Si", "diamond", a=5.431))
    with pytest.raises(PseudoError, match="is a Na pseudopotential"):
        select_pseudos(si, lib, {"Si": "Na.pbe-spn-kjpaw_psl.1.0.0.UPF"})
    with pytest.raises(PseudoError, match="not in the structure"):
        select_pseudos(si, lib, {"O": "O.pz-us-v1.UPF"})


def test_apply_settings_types_namelists_and_indices(fe_afm) -> None:
    calc = apply_settings(
        fe_afm,
        [
            "&SYSTEM.ecutwfc=70",
            "ecutrho=600",
            "electrons.mixing_beta=0.3d0",
            "smearing=cold",
            "tprnfor=.false.",
            "starting_charge(2)=0.1",
            "Hubbard_occ(1, 2)=0.5",
        ],
    )
    system = calc.params()["system"]
    assert system["ecutwfc"] == 70.0
    assert system["ecutrho"] == 600.0
    assert system["smearing"] == "marzari-vanderbilt"
    assert system["starting_charge(2)"] == 0.1
    assert system["hubbard_occ(1,2)"] == 0.5
    assert calc.get("electrons", "mixing_beta") == 0.3
    assert calc.get("control", "tprnfor") is False


def test_apply_settings_per_kind(fe_afm) -> None:
    calc = apply_settings(fe_afm, ["starting_magnetization(Fe1)=0.6", "angle1(Fe)=90"])
    assert calc.per_kind["starting_magnetization"]["Fe1"] == 0.6
    assert calc.per_kind["starting_magnetization"]["Fe2"] < 0  # untouched default
    assert calc.per_kind["angle1"] == {"Fe1": 90.0, "Fe2": 90.0}  # element → all its kinds


def test_ecutrho_follows_ecutwfc_unless_set(fe_afm) -> None:
    assert fe_afm.get("system", "ecutrho") == 8 * fe_afm.get("system", "ecutwfc")
    scaled = apply_settings(fe_afm, ["ecutwfc=50"])
    assert scaled.get("system", "ecutrho") == 400.0
    both = apply_settings(fe_afm, ["ecutwfc=50", "ecutrho=250"])
    assert both.get("system", "ecutrho") == 250.0
    assert apply_settings(fe_afm, []).params() == fe_afm.params()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("ecutwf=40", "Did you mean ecutwfc"),
        ("control.ecutwfc=40", "not a variable of &CONTROL"),
        ("pseudo_dir=/x", "computed by PWGui"),
        ("nspin=2.5", "expected an integer"),
        ("smearing=hot", "is not one of"),
        ("starting_magnetization(O)=1", "not a kind of the structure"),
        ("just text", "expected namelist.variable=value"),
    ],
)
def test_apply_settings_errors(fe_afm, text, message) -> None:
    with pytest.raises(SchemaError, match=message):
        apply_settings(fe_afm, [text])
