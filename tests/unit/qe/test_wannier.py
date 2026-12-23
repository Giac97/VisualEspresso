# SPDX-License-Identifier: GPL-3.0-or-later
"""Wannier90 setup (M5 WP7): modes, mesh, inputs, and the readers on a real Si run."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.core.qe.kpath import kpath
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.wannier import (
    WannierError,
    chi_count,
    mesh_points,
    nscf_for,
    pw2wannier_parameters,
    read_band_dat,
    read_wout,
    wannier_setup,
    win_text,
)
from pwgui.core.structure.model import Structure

DATA = Path(__file__).parents[2] / "data"
PAW = "Si.pbe-n-kjpaw_psl.1.0.0.UPF"


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def si_calc(lib, **options):
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    return build_pw(s, {"Si": lib.get(PAW)}, CalcOptions(**options))


def codes(issues) -> set[str]:
    return {i.code for i in issues}


def test_mesh_runs_the_first_index_slowest() -> None:
    points = mesh_points((2, 3, 4))
    assert points.shape == (24, 3)
    assert points[0].tolist() == [0, 0, 0]
    assert points[1].tolist() == [0, 0, 0.25]  # the last index runs fastest
    assert points[4].tolist() == pytest.approx([0, 1 / 3, 0])
    assert points[12].tolist() == [0.5, 0, 0]


def test_insulators_use_isolated_scdm_on_the_occupied_bands(lib) -> None:
    setup, issues = wannier_setup(si_calc(lib, occupations="fixed"), PostOptions())
    assert not issues
    assert setup is not None
    assert (setup.mode, setup.num_wann, setup.num_bands, setup.exact_bands) == (
        "isolated",
        4,
        4,
        True,
    )
    assert pw2wannier_parameters(setup, 5.0) == {
        "scdm_proj": True,
        "scdm_entanglement": "isolated",
    }


def test_isolated_more_functions_than_occupied_bands_is_refused(lib) -> None:
    calc = si_calc(lib, occupations="fixed")
    _, issues = wannier_setup(calc, PostOptions(wannier_num_wann=8))
    assert "wannier.isolated_bands" in codes(issues)
    # the same count is fine in the erfc mode
    setup, issues = wannier_setup(calc, PostOptions(wannier_mode="erfc", wannier_num_wann=8))
    assert not codes(issues)
    assert setup is not None


def test_entangled_bands_need_the_number_of_functions_without_pp_chi(lib) -> None:
    calc = si_calc(lib, occupations="smearing")
    setup, issues = wannier_setup(calc, PostOptions())
    assert setup is None
    assert "wannier.num_wann" in codes(issues)  # the test header has no PP_CHI
    setup, issues = wannier_setup(calc, PostOptions(wannier_num_wann=8))
    assert setup is not None
    assert (setup.mode, setup.num_wann, setup.num_bands) == ("erfc", 8, 12)
    assert not setup.exact_bands
    assert pw2wannier_parameters(setup, 6.0) == {
        "scdm_proj": True,
        "scdm_entanglement": "erfc",
        "scdm_mu": 6.0,
        "scdm_sigma": 2.0,
    }


def test_the_number_of_functions_is_counted_from_the_pseudopotentials(lib, tmp_path) -> None:
    upf = tmp_path / "Si.upf"
    upf.write_text(
        '<UPF><PP_PSWFC>\n<PP_CHI.1 index="1" label="3S" l="0" occupation="2.0">\n'
        '<PP_CHI.2 index="2" label="3P" l="1" occupation="2.0">\n</PP_PSWFC></UPF>'
    )
    calc = si_calc(lib, occupations="smearing")
    info = dataclasses.replace(calc.pseudos["Si"], path=upf)
    calc = dataclasses.replace(calc, pseudos={"Si": info})
    assert chi_count(calc) == 2 * (1 + 3)  # two atoms with s and p
    setup, _ = wannier_setup(calc, PostOptions())
    assert setup is not None
    assert setup.num_wann == 8
    # QE ignores functions with a negative occupation (unbound), so they are not counted
    upf.write_text(upf.read_text().replace('l="1" occupation="2.0"', 'l="1" occupation="-1.0"'))
    assert chi_count(calc) == 2
    assert chi_count(si_calc(lib)) is None  # a header without wavefunctions
    # fully relativistic: p1/2 and p3/2 are listed apart, but are still three functions
    tags = "".join(
        f'<PP_CHI.{i} l="{ell}" occupation="1.0"></PP_CHI.{i}>'
        for i, ell in ((1, 0), (2, 1), (3, 1))
    ) + "".join(
        f'<PP_RELWFC.{i} index="{i}" lchi="{ell}" jchi="{j}" nn="1"/>'
        for i, ell, j in ((1, 0, 0.5), (2, 1, 1.5), (3, 1, 0.5))
    )
    upf.write_text(tags)
    assert chi_count(calc) == 8
    spinors = dataclasses.replace(calc, parameters=si_calc(lib, spin="soc").parameters)
    setup, _ = wannier_setup(spinors, PostOptions(), coupling=True)
    assert setup is not None
    assert setup.num_wann == 16
    assert wannier_setup(spinors, PostOptions())[0] is None  # Wannier90's own steps: no spin


def test_explicit_projections_and_spin_and_dimensionality(lib) -> None:
    calc = si_calc(lib, occupations="fixed")
    _, issues = wannier_setup(calc, PostOptions(wannier_mode="projections", wannier_num_wann=4))
    assert "wannier.no_projections" in codes(issues)
    setup, issues = wannier_setup(
        calc,
        PostOptions(
            wannier_mode="projections", wannier_num_wann=4, wannier_projections=("Si:sp3",)
        ),
    )
    assert setup is not None
    assert not issues
    assert "auto_projections" not in win_text(setup, nscf_for(calc, setup), None, None)
    assert "begin projections\nSi:sp3\nend projections" in win_text(
        setup, nscf_for(calc, setup), None, None
    )
    _, issues = wannier_setup(si_calc(lib, spin="collinear"), PostOptions())
    assert "wannier.spin" in codes(issues)


def test_the_nscf_run_is_the_full_mesh_without_symmetry(lib) -> None:
    calc = si_calc(lib, occupations="fixed")
    setup, _ = wannier_setup(calc, PostOptions(wannier_kspacing=0.6))
    assert setup is not None
    nscf = nscf_for(calc, setup)
    n = int(np.prod(setup.mesh))
    assert nscf.kpoints.kpts.shape == (n, 3)
    assert nscf.kpoints.weights.sum() == pytest.approx(1.0)
    assert nscf.get("system", "nosym") is True
    assert nscf.get("system", "noinv") is True
    assert nscf.get("system", "nbnd") == 4
    assert nscf.get("control", "calculation") == "nscf"
    text = nscf.to_text(force=True)
    lines = text.splitlines()
    assert lines[lines.index("K_POINTS crystal") + 1].strip() == str(n)


def test_win_file(lib) -> None:
    calc = si_calc(lib, occupations="smearing")
    setup, _ = wannier_setup(calc, PostOptions(wannier_num_wann=8, wannier_mu_ev=0.5))
    assert setup is not None
    nscf = nscf_for(calc, setup)
    path = kpath(nscf.structure, 4.0)
    text = win_text(setup, nscf, path, 6.0)
    lines = text.splitlines()
    assert "num_wann = 8" in lines
    assert f"num_bands = {nscf.get('system', 'nbnd')}" in lines
    assert "auto_projections = .true." in lines
    assert "dis_froz_max = 6.5" in lines  # E_F + 0.5 eV
    assert "bands_plot = .true." in lines
    assert f"mp_grid = {' '.join(map(str, setup.mesh))}" in lines
    start = lines.index("begin kpoints") + 1
    end = lines.index("end kpoints")
    assert end - start == int(np.prod(setup.mesh))
    assert lines[start] == "0.0000000000 0.0000000000 0.0000000000"
    assert any(line.startswith("G 0.0000000000 0.0000000000 0.0000000000 X ") for line in lines)
    assert text == win_text(setup, nscf, path, 6.0)  # deterministic
    # Expert keywords replace PWGui's
    expert, _ = wannier_setup(calc, PostOptions(wannier_num_wann=8, wannier_win={"num_iter": 7}))
    assert expert is not None
    assert "num_iter = 7" in win_text(expert, nscf, None, 6.0).splitlines()
    assert "bands_plot = .false." in win_text(expert, nscf, None, 6.0).splitlines()


# ---------------------------------------------------------------- readers: a real Si run
def test_read_a_real_wannier90_run(post_run) -> None:
    step = post_run("si-wannier") / "w90"
    result = read_wout(step / "pwgui.wout")
    assert result.centres.shape == (4, 3)
    # four bond-centred functions along the <111> bonds, 0.679 Å from the bond's midpoint axes
    assert np.abs(result.centres).round(3).tolist() == [[0.679, 0.679, 0.679]] * 4
    assert result.spreads.tolist() == pytest.approx([1.61] * 4, abs=1e-3)
    assert result.omega["total"] == pytest.approx(6.440011687)
    assert result.omega["i"] + result.omega["d"] + result.omega["od"] == pytest.approx(
        result.omega["total"], abs=1e-6
    )
    assert result.total_spread == pytest.approx(result.omega["total"], abs=1e-3)
    assert result.converged
    assert len(result.iterations) == 61
    assert result.omega_history[0] > result.omega_history[-1]  # the spread only decreases
    distance, energies, labels = read_band_dat(step)
    assert energies.shape == (45, 4)
    assert distance.shape == (45,)
    assert [name for name, _ in labels[:3]] == ["G", "X", "W"]
    assert labels[1][1] == pytest.approx(1.1569113068)
    # the lowest valence band at Γ is the s-like one, the others are degenerate
    assert energies[0, 0] == pytest.approx(-5.7421178)
    assert energies[0, 1:] == pytest.approx([6.2289496] * 3)


def test_unfinished_runs_say_so(tmp_path) -> None:
    (tmp_path / "pwgui.wout").write_text(" Wannier90\n Initial State\n")
    with pytest.raises(WannierError, match="did not finish"):
        read_wout(tmp_path / "pwgui.wout")
    with pytest.raises(WannierError, match="cannot read"):
        read_band_dat(tmp_path)
