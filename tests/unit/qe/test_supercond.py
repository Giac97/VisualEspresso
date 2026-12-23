# SPDX-License-Identifier: GPL-3.0-or-later
"""Superconductivity with EPW (M6 WP13): settings, inputs, α²F, Tc and the Eliashberg equations."""

import dataclasses
import re
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.core.qe import epw, supercond
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.structure.model import Structure
from pwgui.core.structure.symmetry import crystal_rotations

DATA = Path(__file__).parents[2] / "data"
POST = PostOptions(phonon_qspacing=1.1, wannier_kspacing=0.55, wannier_num_wann=4)
ONE_GRID = {"system": {"ecutwfc": 30.0, "ecutrho": 120.0}}


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos", DATA / "pseudos-metal"])
    library.refresh()
    return library


def al_calc(lib, **options):
    s = Structure.from_ase(bulk("Al", "fcc", a=4.05), label="Al")
    settings = {"occupations": "smearing", "overrides": ONE_GRID, **options}
    pseudos = {"Al": lib.get("Al.pbe-n-kjpaw_psl.1.0.0.UPF")}
    return build_pw(s, pseudos, CalcOptions(**settings))


def codes(calc, **post) -> dict[str, str]:
    found = supercond.supercond_issues(calc, dataclasses.replace(POST, **post))
    return {i.code: i.level for i in found}


def test_aluminium_is_supported(lib) -> None:
    assert codes(al_calc(lib)) == {}


@pytest.mark.parametrize(
    ("options", "code"),
    [
        ({"occupations": "fixed"}, "supercond.insulator"),
        ({"spin": "collinear"}, "supercond.spin"),
        ({"overrides": {"system": {**ONE_GRID["system"], "nosym": True}}}, "supercond.nosym"),
        ({"overrides": {"system": {"ecutwfc": 30.0, "ecutrho": 240.0}}}, "supercond.double_grid"),
    ],
)
def test_refusals(lib, options, code) -> None:
    assert codes(al_calc(lib, **options)) == {code: "error"}


@pytest.mark.parametrize(
    ("post", "code", "level"),
    [
        ({"supercond_muc": -0.1}, "muc", "error"),
        ({"supercond_gap": "d-wave"}, "gap", "error"),
        ({"supercond_temperatures": (0.0, 2.0)}, "temperatures", "error"),
        ({"supercond_temperatures": tuple(range(1, 52))}, "temperatures", "error"),
        ({"supercond_smearing_ev": 0.0}, "smearing", "error"),
        ({"supercond_window_ev": 0.0}, "window", "error"),
        ({"supercond_window_ev": 0.2}, "window", "warning"),
        ({"supercond_fine_qspacing": 0.0}, "fine_mesh", "error"),
        ({"supercond_fine_kspacing": 0.3}, "fine_mesh", "warning"),
    ],
)
def test_settings(lib, post, code, level) -> None:
    assert codes(al_calc(lib), **post) == {f"supercond.{code}": level}


def test_two_grids_need_norm_conserving_files(lib) -> None:
    """EPW 6.0 mixes the grids up with augmentation charges: NaN on 1, 3, 6 and 8 processes,
    plausible numbers on 2 and 4."""
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431))
    two = {"system": {"ecutwfc": 30.0, "ecutrho": 240.0}}

    def issues(name, overrides):
        options = CalcOptions(occupations="fixed", overrides=overrides)
        calc = build_pw(s, {"Si": lib.get(name)}, options)
        found = epw.mobility_issues(calc, dataclasses.replace(POST, wannier_num_wann=8))
        return [i.code for i in found if i.level == "error"]

    assert issues("Si.pbe-n-kjpaw_psl.1.0.0.UPF", two) == ["mobility.double_grid"]
    assert issues("Si.pbe-n-kjpaw_psl.1.0.0.UPF", ONE_GRID) == []
    assert issues("Si_ONCV_PBE-1.2.upf", two) == []


def test_the_fine_k_mesh_is_a_multiple_of_the_q_mesh(lib) -> None:
    s = al_calc(lib).structure
    post = dataclasses.replace(POST, supercond_fine_kspacing=0.15, supercond_fine_qspacing=0.35)
    k, q = supercond.fine_meshes(s, post)
    assert q == (8, 8, 8)
    assert k == (24, 24, 24)  # 18 would do for the spacing


def value(text: str, name: str) -> str:
    found = re.search(rf"^\s*{name} = (.*)$", text, re.M)
    assert found, name
    return found[1]


def inputs(lib, **post):
    calc, options = al_calc(lib), dataclasses.replace(POST, **post)
    setup, _ = epw.epw_setup(calc, options)
    a2f = supercond.a2f_text(calc, options, setup, "./out")
    gap = supercond.gap_text(calc, options, setup, (1.5, 3.0), 40.0, "./out", "pwgui")
    tc = supercond.tc_text(calc, options, setup, (2.0, 4.0), 40.0, "./out", "pwgui")
    return a2f, tc, gap


def test_inputs(lib) -> None:
    a2f, tc, gap = inputs(lib, supercond_muc=0.13)
    assert value(a2f, "muc").startswith("0.01 ")  # the real one is applied to the result
    assert value(a2f, "lpolar") == ".false."
    assert "limag" not in a2f
    assert value(tc, "muc") == value(gap, "muc") == "0.13"
    assert value(tc, "tc_linear") == ".true."
    assert value(gap, "liso") == ".true."
    assert value(gap, "fila2f") == "'pwgui.a2f'"
    assert value(gap, "temps") == "1.5, 3.0"
    assert float(value(gap, "wscut")) == pytest.approx(0.4)  # ten phonon energies (eV)
    for text in (a2f, tc, gap):
        assert "lpade" not in text  # NaN with many frequencies
        assert value(text, "nkf1") == "18"


def test_anisotropic_input(lib) -> None:
    gap = inputs(lib, supercond_gap="anisotropic")[2]
    assert value(gap, "laniso") == ".true."
    assert "liso" not in gap
    assert "fila2f" not in gap


@pytest.fixture
def aluminium(post_run) -> Path:
    return post_run("al-supercond")


def printed(path: Path, label: str) -> float:
    found = re.search(rf"{re.escape(label)} =\s*(\S+)", path.read_text())
    assert found
    return float(found[1])


def test_the_estimates_are_epws(aluminium) -> None:
    spectrum = supercond.read_a2f(aluminium / "a2f" / "pwgui.a2f")
    assert len(spectrum.energies_mev) == 500
    assert spectrum.electron_smearing_ev == 0.1
    out = {0.01: aluminium / "a2f" / "epw.out", 0.1: aluminium / "tc" / "epw.out"}
    assert spectrum.coupling == pytest.approx(printed(out[0.1], "coupling strength"), rel=1e-5)
    for muc, path in out.items():
        found = supercond.tc_estimates(spectrum, muc)
        allen_dynes = "Allen-Dynes modified McMillan expression"
        assert found.mcmillan == pytest.approx(printed(path, "using McMillan expression"), rel=1e-3)
        assert found.allen_dynes == pytest.approx(printed(path, allen_dynes), rel=1e-3)
        assert found.omega_log_mev == pytest.approx(printed(path, "w_log"), rel=1e-3)
    assert supercond.tc_estimates(spectrum, 0.9).allen_dynes == 0


def test_a_spectrum_that_is_not_a_number(aluminium) -> None:
    path = aluminium / "a2f" / "pwgui.a2f"
    lines = path.read_text().splitlines()
    fields = lines[1].split()
    path.write_text("\n".join([lines[0], " ".join([fields[0], *["NaN"] * 20]), *lines[2:]]))
    with pytest.raises(supercond.SupercondError, match="not a number"):
        supercond.read_a2f(path)
    with pytest.raises(supercond.SupercondError):
        supercond.read_a2f(path.with_name("nothing.a2f"))


def test_temperatures_follow_the_estimate(aluminium) -> None:
    spectrum = supercond.read_a2f(aluminium / "a2f" / "pwgui.a2f")
    estimate = supercond.tc_estimates(spectrum, 0.1).allen_dynes
    assert supercond.nothing_to_solve(spectrum, 0.1) == ""
    assert "no superconductivity" in supercond.nothing_to_solve(spectrum, 0.9)
    assert "K only" in supercond.nothing_to_solve(spectrum, 0.25)
    ts = supercond.tc_temperatures(spectrum, 0.1)
    assert ts[0] == pytest.approx(estimate / 2, rel=1e-3)
    assert ts[-1] == pytest.approx(2 * estimate, rel=1e-3)
    assert supercond.gap_temperatures(POST, 5.0, 40.0)[-1] == pytest.approx(4.9)
    given = dataclasses.replace(POST, supercond_temperatures=(4.0, 2.0))
    assert supercond.gap_temperatures(given, 5.0, 40.0) == (2.0, 4.0)
    # low temperatures need many frequencies: the cutoff comes down, to five phonon energies
    assert supercond.cutoff_ev(40.0, 10.0) == pytest.approx(0.4)
    assert supercond.cutoff_ev(40.0, 0.1) == pytest.approx(0.2)


def test_tc_is_where_the_eigenvalue_is_one(aluminium) -> None:
    found = supercond.read_eigenvalues(aluminium / "tc" / "epw.out")
    assert len(found.temperatures) == 16
    assert (np.diff(found.values) < 0).all()
    assert found.tc is not None
    above, below = found.temperatures[found.values >= 1], found.temperatures[found.values < 1]
    assert above[-1] < found.tc < below[0]
    # EPW's own MgB2 test: 1.0139884 at 34 K and 0.9943346 at 35 K
    mgb2 = supercond.Eigenvalues(np.array([34.0, 35.0]), np.array([1.0139884, 0.9943346]))
    assert mgb2.tc == pytest.approx(34.71, abs=0.01)
    outside = supercond.Eigenvalues(np.array([34.0, 35.0]), np.array([1.3, 1.2]))
    assert outside.tc is None


def test_the_anisotropic_gap(aluminium) -> None:
    gaps = supercond.read_gaps(aluminium / "gap" / "epw.out")
    assert [g.temperature for g in gaps] == [1.5, 2.5]
    assert all(g.converged for g in gaps)
    assert gaps[0].highest > gaps[1].highest > 0
    assert gaps[0].lowest <= gaps[0].gap <= gaps[0].highest
    files = supercond.distribution_files(aluminium / "gap")
    assert sorted(files) == [1.5, 2.5]
    energies, weights = supercond.read_distribution(files[1.5])
    assert weights.max() == pytest.approx(1.0)
    assert energies[-1] >= gaps[0].highest * 0.95


ISOTROPIC = """
     temp(  1) =      0.71180 K
        iter      ethr          znormi      deltai [meV]
          1   2.683683E+00   1.471692E+00   4.185072E-01
          9   3.985341E-05   1.471339E+00   5.400068E-01
     Convergence was reached in nsiter =      9
     Temp (itemp =   1) =    0.712 K  Free energy =    -0.000195 meV
     temp(  2) =      5.00000 K
        iter      ethr          znormi      deltai [meV]
          1   2.683683E+00   1.471692E+00   4.185072E-02
        500   3.985341E-02   1.471339E+00   5.400068E-04
"""


def test_an_isotropic_gap_that_does_not_converge(tmp_path) -> None:
    path = tmp_path / "epw.out"
    path.write_text(ISOTROPIC)
    first, second = supercond.read_gaps(path)
    assert first == supercond.Gap(0.7118, 0.5400068, 0.5400068, 0.5400068, -0.000195, 9, True)
    assert not second.converged
    assert second.iterations == 500
    path.write_text("nothing")
    with pytest.raises(supercond.SupercondError):
        supercond.read_gaps(path)


def test_the_fermi_surface_on_a_mesh(aluminium) -> None:
    """The interpolated bands give EPW's density of states on its mesh, up to the symmetry that
    the coarse Wannier mesh breaks (EPW takes the irreducible points)."""
    h = epw.read_hamiltonian(aluminium / "epw" / "pwgui_hr.dat")
    fermi, dos = supercond.read_fermi_level(aluminium / "a2f" / "epw.out")
    assert fermi == pytest.approx(7.65, abs=0.02)
    assert supercond.dos_at(h, (18, 18, 18), fermi, 0.1) == pytest.approx(dos, rel=0.35)
    rotations = crystal_rotations(Structure.from_ase(bulk("Al", "fcc", a=4.05)))
    # the coarse mesh breaks the symmetry; the identity finds nothing, nor does an empty window
    assert 0.01 < epw.fermi_symmetry_error(h, rotations, (12, 12, 12), fermi, 0.2) < 1.0
    identity = np.eye(3, dtype=int)[None]
    assert epw.fermi_symmetry_error(h, identity, (6, 6, 6), fermi, 0.2) < 1e-9
    assert epw.fermi_symmetry_error(h, rotations, (6, 6, 6), 500.0, 0.2) == 0.0
