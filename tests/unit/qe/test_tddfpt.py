# SPDX-License-Identifier: GPL-3.0-or-later
"""TDDFPT setup (M5 WP8 part 2): restrictions, inputs and readers."""

from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.core.qe.kpoints import KGamma
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.tddfpt import (
    TddfptError,
    lanczos_text,
    read_spectrum,
    spectrum_text,
    tddfpt_issues,
)
from pwgui.core.structure.model import Structure
from pwgui.units import RY_EV

DATA = Path(__file__).parents[2] / "data"


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def calc(lib, pseudo="Si_ONCV_PBE-1.2.upf", **options):
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    options.setdefault("occupations", "fixed")
    return build_pw(s, {"Si": lib.get(pseudo)}, CalcOptions(**options))


def codes(issues) -> set[str]:
    return {i.code for i in issues}


def test_molecule_restrictions(lib) -> None:
    gamma = calc(lib, kpoints=KGamma())
    assert not codes(tddfpt_issues(gamma, PostOptions(), "molecule"))
    assert codes(tddfpt_issues(calc(lib), PostOptions(), "molecule")) == {"tddfpt.kpoints"}
    paw = calc(lib, "Si.pbe-n-kjpaw_psl.1.0.0.UPF", kpoints=KGamma())
    assert codes(tddfpt_issues(paw, PostOptions(), "molecule")) == {"tddfpt.paw"}
    # ultrasoft files are fine for the molecular code
    assert "tddfpt.paw" not in codes(
        tddfpt_issues(
            calc(lib, "Fe.pbe-spn-rrkjus_psl.1.0.0.UPF", kpoints=KGamma()),
            PostOptions(),
            "molecule",
        )
    )
    spin = calc(lib, kpoints=KGamma(), spin="collinear")
    assert "tddfpt.spin" in codes(tddfpt_issues(spin, PostOptions(), "molecule"))
    metal = calc(lib, kpoints=KGamma(), occupations="smearing")
    assert "tddfpt.metal" in codes(tddfpt_issues(metal, PostOptions(), "molecule"))


def test_eels_restrictions(lib) -> None:
    assert not codes(tddfpt_issues(calc(lib), PostOptions(), "eels"))
    assert codes(tddfpt_issues(calc(lib, kpoints=KGamma()), PostOptions(), "eels")) == {
        "eels.kpoints"
    }
    assert codes(tddfpt_issues(calc(lib), PostOptions(eels_q=(0.0, 0.0, 0.0)), "eels")) == {
        "eels.q"
    }
    paw = calc(lib, "Si.pbe-n-kjpaw_psl.1.0.0.UPF")
    assert codes(tddfpt_issues(paw, PostOptions(), "eels")) == {"eels.uspp"}


def test_settings_are_checked(lib) -> None:
    c = calc(lib, kpoints=KGamma())
    assert "tddfpt.extrapolation" in codes(
        tddfpt_issues(c, PostOptions(tddfpt_extrapolation="cubic"), "molecule")  # type: ignore[arg-type]
    )
    assert "tddfpt.itermax" in codes(tddfpt_issues(c, PostOptions(tddfpt_itermax=2), "molecule"))
    assert "tddfpt.grid" in codes(tddfpt_issues(c, PostOptions(tddfpt_wmax_ev=0.0), "molecule"))
    assert "tddfpt.smear" in codes(tddfpt_issues(c, PostOptions(tddfpt_smear_ev=0), "molecule"))


def test_inputs(lib) -> None:
    c = calc(lib)
    post = PostOptions(tddfpt_itermax=100, eels_q=(0.5, 0.0, 0.0))
    assert lanczos_text(c, post, "molecule", "../scf/out") == (
        "&lr_input\n  prefix = 'pwgui'\n  outdir = '../scf/out'\n  restart = .false.\n/\n"
        "&lr_control\n  itermax = 100\n  ipol = 4\n/\n"
    )
    eels = lanczos_text(c, post, "eels", "../scf/out")
    assert "q1 = 0.5" in eels
    assert "ipol" not in eels
    spectrum = spectrum_text(c, post, "eels", "../scf/out")
    assert "eels = .true." in spectrum
    assert "units = 1" in spectrum
    assert "itermax0 = 100" in spectrum
    assert "extrapolation = 'osc'" in spectrum
    assert "ipol = 4" in spectrum_text(c, post, "molecule")
    with pytest.raises(TddfptError, match="set by PWGui"):
        lanczos_text(c, post, "molecule", None, {"lr_input": {"prefix": "x"}})
    extra = {"lr_control": {"lr_threshold": 1e-5}}
    assert "lr_threshold = 1.0d-5" in lanczos_text(c, post, "molecule", None, extra)


def test_read_methane(post_run) -> None:
    result = read_spectrum(post_run("ch4-tddfpt") / "tdspectrum", "molecule")
    assert result.chi_re.shape[1:] == (3, 3)
    assert len(result.energies_ev) == result.strength.shape[0] == 251
    # methane's polarizability is about 17 bohr³ (LDA/GGA a bit below)
    assert 12.0 < result.static_polarizability < 20.0
    energy, value = result.peak()
    assert 8.0 < energy < 25.0
    assert value > 0
    assert np.allclose(result.chi_re[0], result.chi_re[0].T, atol=1e-3)  # symmetric
    assert result.strength[0] == 0.0


def test_read_silicon_loss(post_run) -> None:
    result = read_spectrum(post_run("si-eels") / "eelsspectrum", "eels")
    assert result.loss is not None
    assert result.eps1 is not None
    energy, _value = result.peak()
    assert 15.0 < energy < 21.0  # the bulk plasmon (16.7 eV; a coarse run gives a bit more)
    assert result.eps1[0] > 1.0  # screening at ω = 0
    assert result.static_polarizability is None


def test_missing_files(tmp_path) -> None:
    with pytest.raises(TddfptError, match="cannot read"):
        read_spectrum(tmp_path, "molecule")


def test_the_broadening_is_written_in_rydberg(lib) -> None:
    """turbo_spectrum.x reads ``epsil`` in Ry even with ``units = 1`` (eV)."""
    text = spectrum_text(calc(lib), PostOptions(tddfpt_smear_ev=0.1), "molecule")
    written = next(line for line in text.splitlines() if "epsil" in line).split("=")[1]
    assert float(written.replace("d", "e")) * RY_EV == pytest.approx(0.1)


def test_the_programs_used_that_broadening(post_run) -> None:
    for case, step in (("ch4-tddfpt", "tdspectrum"), ("si-eels", "eelsspectrum")):
        (out,) = (post_run(case) / step).glob("*.out")
        line = next(x for x in out.read_text().splitlines() if "Broadening" in x)
        assert line.split()[-1] == "Ry"
        assert float(line.split()[-2]) * RY_EV == pytest.approx(0.1, abs=1e-6)
