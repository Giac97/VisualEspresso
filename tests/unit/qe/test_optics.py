# SPDX-License-Identifier: GPL-3.0-or-later
"""epsilon.x setup (M5 WP8): restrictions, the nscf run, the input and the readers."""

from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.core.qe.optics import (
    OpticsError,
    epsilon_text,
    mesh_for,
    nbnd_for,
    nscf_for,
    optics_issues,
    read_epsilon,
)
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.structure.model import Structure

DATA = Path(__file__).parents[2] / "data"


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def si_calc(lib, pseudo="Si_ONCV_PBE-1.2.upf", **options):
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    return build_pw(s, {"Si": lib.get(pseudo)}, CalcOptions(**options))


def codes(issues) -> set[str]:
    return {i.code for i in issues}


def test_norm_conserving_files_only(lib) -> None:
    assert not codes(optics_issues(si_calc(lib, occupations="fixed"), PostOptions()))
    issues = optics_issues(si_calc(lib, "Si.pbe-n-kjpaw_psl.1.0.0.UPF"), PostOptions())
    assert "optics.uspp" in codes(issues)
    assert "PAW" in next(i.message for i in issues if i.code == "optics.uspp")


def test_settings_are_checked(lib) -> None:
    calc = si_calc(lib, occupations="fixed")
    assert "optics.smeartype" in codes(optics_issues(calc, PostOptions(optics_smeartype="box")))  # type: ignore[arg-type]
    assert "optics.bands" in codes(optics_issues(calc, PostOptions(optics_nbnd=4)))
    assert "optics.grid" in codes(optics_issues(calc, PostOptions(optics_wmax_ev=0.0)))
    assert "optics.smear" in codes(optics_issues(calc, PostOptions(optics_smear_ev=0.0)))


def test_empty_bands_default(lib) -> None:
    calc = si_calc(lib)
    assert nbnd_for(calc, PostOptions()) == 12  # 4 occupied: 4 + 8
    assert nbnd_for(calc, PostOptions(optics_nbnd=20)) == 20


def test_the_nscf_run_has_every_k_point(lib) -> None:
    calc = si_calc(lib, occupations="fixed")
    post = PostOptions(optics_kspacing=0.5)
    nscf = nscf_for(calc, post)
    assert nscf.kpoints.mesh == mesh_for(calc, post)
    assert nscf.get("system", "nosym") is True
    assert nscf.get("system", "noinv") is True
    assert nscf.get("system", "nbnd") == 12
    assert nscf.get("control", "calculation") == "nscf"


def test_input(lib) -> None:
    calc = si_calc(lib, occupations="fixed")
    text = epsilon_text(calc, PostOptions(optics_nw=100), "../onscf/out")
    assert text == (
        "&inputpp\n  calculation = 'eps'\n  outdir = '../onscf/out'\n  prefix = 'pwgui'\n/\n"
        "&energy_grid\n  smeartype = 'gauss'\n  intersmear = 0.1\n  intrasmear = 0.1\n"
        "  wmin = 0.0\n  wmax = 20.0\n  nw = 100\n  shift = 0.0\n/\n"
    )
    assert "nw = 5" in epsilon_text(calc, PostOptions(), None, {"energy_grid": {"NW": 5}})
    with pytest.raises(OpticsError, match="set by PWGui"):
        epsilon_text(calc, PostOptions(), None, {"inputpp": {"prefix": "x"}})


def test_read_a_real_run(post_run) -> None:
    result = read_epsilon(post_run("si-optics") / "epsilon")
    assert result.eps1.shape == (151, 3)
    assert result.energies_ev[0] == 0.0
    assert result.energies_ev[-1] == pytest.approx(15.0)
    # cubic: the three directions agree up to the coarse mesh
    assert np.allclose(result.eps2[:, 0], result.eps2[:, 1], rtol=0.1, atol=0.01)
    assert result.static[0] > 1.0  # ε₁(0) of a dielectric
    energy, value = result.peak()
    assert 3.0 < energy < 5.0  # Si's E1/E2 absorption
    assert value > 0
    assert result.eps2[0, 0] == 0.0  # no absorption below the gap at ω = 0


def test_missing_files_are_an_error(tmp_path) -> None:
    with pytest.raises(OpticsError, match="cannot read"):
        read_epsilon(tmp_path)
