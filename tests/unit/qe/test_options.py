# SPDX-License-Identifier: GPL-3.0-or-later
"""CalcOptions → build_pw: defaults, units, precision levels, goldens per calculation type."""

import dataclasses
import os
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk
from ase.io import read

from pwgui.core.qe.kpoints import KGamma, KMesh
from pwgui.core.qe.options import (
    DEFAULT_DEGAUSS_EV,
    PRECISION_LEVELS,
    CalcOptions,
    MdOptions,
    OptionsError,
    RelaxOptions,
    ScfOptions,
    build_pw,
    irreducible_kpoints,
    prefer_norm_conserving,
    pseudo_functional,
    suggest_resources,
)
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.structure.model import Structure
from pwgui.units import RY_BOHR_TO_EV_ANG

GOLDEN = Path(__file__).parents[2] / "data" / "golden"
PSEUDO_DIR = Path("pseudo")
PAW = "Si.pbe-n-kjpaw_psl.1.0.0.UPF"
NC = "Si_ONCV_PBE-1.2.upf"


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([Path(__file__).parents[2] / "data" / "pseudos"])
    library.refresh()
    return library


def si() -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")


def si_displaced() -> Structure:
    atoms = bulk("Si", "diamond", a=5.431)
    atoms.positions[1] += [0.05, 0.0, -0.03]
    return Structure.from_ase(atoms, label="Si displaced")


def build(lib, options: CalcOptions, structure=None, pseudo=PAW) -> PwCalculation:
    calc = build_pw(structure or si(), {"Si": lib.get(pseudo)}, options)
    return dataclasses.replace(calc, pseudo_dir=PSEUDO_DIR)


def cases(lib) -> dict[str, PwCalculation]:
    return {
        "si-relax": build(lib, CalcOptions(calculation="relax", title="Si relax"), si_displaced()),
        "si-vcrelax": build(
            lib,
            CalcOptions(
                calculation="vc-relax",
                precision="high",
                relax=RelaxOptions(press_gpa=1.0, cell="ibrav", max_steps=100),
            ),
        ),
        "si-md": build(
            lib,
            CalcOptions(
                calculation="md",
                precision="low",
                md=MdOptions(dt_fs=2.0, steps=20, thermostat="svr", temperature_k=500.0),
            ),
        ),
        "si-insulator": build(
            lib,
            CalcOptions(occupations="fixed", scf=ScfOptions(mixing_beta=0.3, max_steps=200)),
        ),
        "si-pbe0-nc": build(lib, CalcOptions(functional="pbe0"), pseudo=NC),
    }


#: deliberate: Low precision scales cutoffs below the suggestion; the ONCV file has none
EXPECTED_ISSUES = {
    "si-md": {"cutoff.below_suggestion"},
    "si-pbe0-nc": {"pseudo.hybrid_on_parent", "pseudo.cutoff_unknown"},
}


@pytest.mark.parametrize("name", ["si-relax", "si-vcrelax", "si-md", "si-insulator", "si-pbe0-nc"])
def test_golden(lib, name) -> None:
    calc = cases(lib)[name]
    text = calc.to_text()
    path = GOLDEN / f"{name}.pw.in"
    if os.environ.get("PWGUI_UPDATE_GOLDEN"):
        path.write_text(text)
    assert text == path.read_text(), f"{name}: regenerate with PWGUI_UPDATE_GOLDEN=1 and review"
    assert {i.code for i in calc.validate()} == EXPECTED_ISSUES.get(name, set())


@pytest.mark.parametrize("name", ["si-relax", "si-vcrelax", "si-md"])
def test_golden_reads_back_with_ase(lib, tmp_path, name) -> None:
    calc = cases(lib)[name]
    path = tmp_path / "pw.in"
    path.write_text(calc.to_text())
    atoms = read(path, format="espresso-in")
    assert np.allclose(atoms.positions, calc.structure.positions, atol=1e-8)


def test_default_scf_is_build_pw_default(lib) -> None:
    s = si()
    p = {"Si": lib.get(PAW)}
    assert PwCalculation.default_scf(s, p).to_text() == build_pw(s, p).to_text()
    assert build_pw(s, p, CalcOptions()).to_text() == build_pw(s, p).to_text()


def test_unit_conversions(lib) -> None:
    relax = build(lib, CalcOptions(calculation="relax", relax=RelaxOptions(fmax_ev_ang=0.026)))
    assert relax.get("control", "forc_conv_thr") == pytest.approx(1e-3, rel=0.02)
    normal = build(lib, CalcOptions(calculation="relax"))
    assert normal.get("control", "forc_conv_thr") == pytest.approx(
        0.02 / RY_BOHR_TO_EV_ANG, rel=2e-3
    )
    assert normal.get("system", "degauss") == 0.01  # 0.136 eV, written exactly
    assert build(lib, CalcOptions(degauss_ev=0.136)).get("system", "degauss") == 0.01
    vc = build(lib, CalcOptions(calculation="vc-relax", relax=RelaxOptions(press_gpa=1.0)))
    assert vc.params()["cell"]["press"] == 10.0  # kbar
    md = build(lib, CalcOptions(calculation="md", md=MdOptions(dt_fs=1.0)))
    assert md.get("control", "dt") == 20.7  # Ry atomic time units
    scf = build(lib, CalcOptions(scf=ScfOptions(conv_thr_ev=1.36e-8)))
    assert scf.get("electrons", "conv_thr") == 1e-9


def test_precision_levels_are_monotone(lib) -> None:
    order = ["low", "normal", "high", "accurate"]
    calcs = [build(lib, CalcOptions(precision=name)) for name in order]  # type: ignore[arg-type]
    wfc = [c.get("system", "ecutwfc") for c in calcs]
    meshes = [np.prod(c.kpoints.mesh) for c in calcs]
    conv = [c.get("electrons", "conv_thr") for c in calcs]
    assert wfc == sorted(wfc)
    assert len(set(wfc)) == 4
    assert meshes == sorted(meshes)
    assert conv == sorted(conv, reverse=True)
    for level in PRECISION_LEVELS.values():
        assert level.kspacing > 0
        assert level.fmax_ev_ang > 0
    with pytest.raises(OptionsError, match="Unknown precision"):
        build(lib, CalcOptions(precision="extreme"))  # type: ignore[arg-type]


def test_explicit_cutoffs(lib) -> None:
    default = build(lib, CalcOptions())
    dual = default.get("system", "ecutrho") / default.get("system", "ecutwfc")
    only_wfc = build(lib, CalcOptions(ecutwfc_ry=60))
    assert only_wfc.get("system", "ecutwfc") == 60.0
    assert only_wfc.get("system", "ecutrho") == pytest.approx(60 * dual)
    both = build(lib, CalcOptions(ecutwfc_ry=60, ecutrho_ry=200))
    assert both.get("system", "ecutrho") == 200.0  # kept as given, and reported:
    assert "cutoff.ecutrho_too_small" in {i.code for i in both.validate()}
    assert build(lib, CalcOptions(ecutrho_ry=500)).get("system", "ecutrho") == 500.0


def test_only_non_default_values_are_written(lib) -> None:
    text = build(lib, CalcOptions()).to_text()
    for name in ("mixing_beta", "mixing_mode", "electron_maxstep", "diagonalization", "title"):
        assert name not in text
    changed = build(lib, CalcOptions(scf=ScfOptions(mixing_beta=0.3, diagonalization="cg")))
    assert changed.get("electrons", "mixing_beta") == 0.3
    assert changed.get("electrons", "diagonalization") == "cg"
    relax = build(lib, CalcOptions(calculation="relax"))
    assert relax.get("control", "nstep") is None  # 50 is pw.x's default


def test_overrides_win_case_insensitively(lib) -> None:
    calc = build(
        lib,
        CalcOptions(
            calculation="relax",
            overrides={"control": {"FORC_CONV_THR": 1e-4}, "system": {"nbnd": 12}},
        ),
    )
    control = calc.params()["control"]
    assert [k for k in control if k.lower() == "forc_conv_thr"] == ["forc_conv_thr"]  # one
    assert calc.get("control", "forc_conv_thr") == 1e-4
    assert calc.get("system", "nbnd") == 12


def test_spin_modes(lib) -> None:
    fe = bulk("Fe", "bcc", a=2.87)
    fe.set_initial_magnetic_moments([2.0])
    s = Structure.from_ase(fe)
    p = {"Fe": lib.get("Fe.pbe-spn-rrkjus_psl.1.0.0.UPF")}
    auto = build_pw(s, p, CalcOptions())
    assert auto.get("system", "nspin") == 2
    assert auto.per_kind["starting_magnetization"]
    none = build_pw(s, p, CalcOptions(spin="none"))
    assert none.get("system", "nspin") is None
    assert not none.per_kind
    soc = build_pw(s, p, CalcOptions(spin="soc"))
    assert soc.get("system", "noncolin") is True
    assert soc.get("system", "lspinorb") is True
    plain = build_pw(si(), {"Si": lib.get(PAW)}, CalcOptions(spin="auto"))
    assert plain.get("system", "nspin") is None


def test_gamma_for_molecules(lib) -> None:
    from ase import Atoms

    mol = Atoms("Si2", positions=[[0, 0, 0], [2.3, 0, 0]], cell=[10, 10, 10], pbc=False)
    calc = build_pw(Structure.from_ase(mol), {"Si": lib.get(PAW)})
    assert isinstance(calc.kpoints, KGamma)


def test_pseudo_choice_for_functional() -> None:
    assert pseudo_functional(CalcOptions()) == "PBE"
    assert pseudo_functional(CalcOptions(functional="pbe0")) == "PBE"
    assert pseudo_functional(CalcOptions(functional="hse")) == "PBE"
    assert pseudo_functional(CalcOptions(functional="pbesol")) == "PBEsol"
    assert prefer_norm_conserving(CalcOptions(functional="pbe0"))
    assert not prefer_norm_conserving(CalcOptions(functional="pbesol"))
    assert not prefer_norm_conserving(CalcOptions())


def test_suggest_resources(lib) -> None:
    calc = build(lib, CalcOptions())
    nks = irreducible_kpoints(calc)
    assert isinstance(calc.kpoints, KMesh)
    assert 1 < nks < np.prod(calc.kpoints.mesh)  # symmetry reduces the mesh
    spec = suggest_resources(calc, 14)
    assert spec.nprocs == 14
    assert spec.npool is not None
    assert 14 % spec.npool == 0
    assert spec.npool <= nks
    assert suggest_resources(calc, 1).npool is None
    gamma = dataclasses.replace(calc, kpoints=KGamma())
    assert suggest_resources(gamma, 8).npool is None
    spin = build(lib, dataclasses.replace(CalcOptions(), spin="collinear"))
    assert irreducible_kpoints(spin) == 2 * nks


def test_default_degauss_is_one_hundredth_rydberg() -> None:
    assert pytest.approx(0.136057, rel=1e-5) == DEFAULT_DEGAUSS_EV


def test_md_turns_symmetry_off(lib) -> None:
    """pw.x aborts in checkallsym once thermostat velocities break the symmetry; symmetrized
    forces would also keep an MD trajectory artificially symmetric."""
    for calc in ("md", "vc-md"):
        assert build(lib, CalcOptions(calculation=calc)).get("system", "nosym") is True
    for calc in ("scf", "relax", "vc-relax"):
        assert build(lib, CalcOptions(calculation=calc)).get("system", "nosym") is None
