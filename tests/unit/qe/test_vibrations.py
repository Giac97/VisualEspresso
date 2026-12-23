# SPDX-License-Identifier: GPL-3.0-or-later
"""Molecular vibrations from ph.x at Γ (M6 WP3): setup, matrix, projection, infrared."""

import dataclasses

import numpy as np
import pytest

from pwgui.core.qe import phonon, vibrations
from pwgui.core.qe.kpoints import KGamma, KMesh
from pwgui.core.qe.options import PostOptions
from pwgui.core.qe.phonon import PhononError
from pwgui.core.qe.vibrations import GammaMatrix, molecular_modes, read_gamma_matrix
from pwgui.core.structure.model import Structure
from pwgui.units import AMU_RY, BOHR_ANG, RY_EV


def codes(calc) -> set[str]:
    return {i.code for i in vibrations.vibration_issues(calc, PostOptions())}


def test_the_root_has_no_gamma_tricks(water) -> None:
    """ph.x: "cannot start from pw.x data file using Gamma-point tricks"."""
    root = water().root
    assert root.kpoints == KMesh((1, 1, 1))
    assert root.get("electrons", "conv_thr") == phonon.SCF_CONV_THR_RY
    assert codes(root) == set()
    assert isinstance(water(["tddfpt"]).root.kpoints, KGamma)


def test_restrictions(water) -> None:
    root = water().root
    assert "vibrations.kpoints" in codes(dataclasses.replace(root, kpoints=KMesh((2, 2, 2))))
    smeared = water(occupations="smearing").root
    assert codes(smeared) == {"vibrations.no_infrared"}
    assert "epsil = .false." in vibrations.ph_text(smeared, PostOptions(), "../scf/out")
    atom = root.structure.to_ase()[[0]]
    lone = dataclasses.replace(root, structure=Structure.from_ase(atom))
    assert "vibrations.atom" in codes(lone)


def test_ph_input(water) -> None:
    text = vibrations.ph_text(water().root, PostOptions(phonon_tr2=1e-16), "../scf/out")
    lines = text.splitlines()
    assert lines[1] == "&INPUTPH"
    assert lines[-1] == "0.0 0.0 0.0"
    assert "epsil = .true." in text
    assert "tr2_ph = 1.0d-16" in text
    assert "ldisp" not in text
    with pytest.raises(PhononError, match="fildyn"):
        vibrations.ph_text(water().root, PostOptions(), "o", {"fildyn": "x"})


def test_water(post_run) -> None:
    """Real ph.x 7.5 (40 Ry). dynmat.x's zero-dim rule gives 1404 cm⁻¹ for the bend; ph.x's own
    modes, whose rigid motions are far off, 1617."""
    steps = post_run("h2o-vibrations")
    matrix = read_gamma_matrix(steps / "vib" / "pwgui.dyn")
    assert matrix.masses == pytest.approx([15.999, 1.008, 1.008], abs=0.01)
    assert np.diag(matrix.cell) == pytest.approx([7.0] * 3, abs=1e-6)
    modes = molecular_modes(matrix)
    assert modes.frequencies_cm1 == pytest.approx([1616.9, 3813.7, 3921.0], abs=0.1)
    assert np.max(np.abs(modes.rigid_cm1)) == pytest.approx(602.7, abs=0.5)
    assert not modes.imaginary
    assert modes.zero_point_ev == pytest.approx(9351.6 * phonon.CM1_EV / 2, rel=1e-3)
    # the bend and the asymmetric stretch absorb, the symmetric stretch hardly
    assert modes.infrared is not None
    bend, symmetric, asymmetric = modes.infrared
    assert min(bend, asymmetric) > 10 * symmetric
    x, y = vibrations.infrared_spectrum(modes, 5.0)
    assert np.trapezoid(y, x) == pytest.approx(modes.infrared.sum(), rel=0.02)
    # no net translation: Σ m u = 0
    momentum = np.einsum("a,mai->mi", matrix.masses, modes.displacements)
    assert np.abs(momentum).max() < 1e-8


def test_a_molecule_across_the_boundary(post_run) -> None:
    matrix = read_gamma_matrix(post_run("h2o-vibrations") / "vib" / "pwgui.dyn")
    moved = (matrix.positions + np.array([0.0, 3.4, 3.4])) % 7.0
    assert np.ptp(moved, axis=0).max() > 5
    split = dataclasses.replace(matrix, positions=moved)
    expected = molecular_modes(matrix).frequencies_cm1
    assert molecular_modes(split).frequencies_cm1 == pytest.approx(expected, abs=1e-6)


def dimer(k: float, charge: float, net: float = 0.0) -> GammaMatrix:
    """Masses 1 and 3 amu with a spring ``k`` (Ry/bohr²) along z and charges ±``charge``."""
    c = np.zeros((6, 6))
    c[2, 2] = c[5, 5] = k
    c[2, 5] = c[5, 2] = -k
    born = np.array([(charge + net / 2) * np.eye(3), (-charge + net / 2) * np.eye(3)])
    r = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    return GammaMatrix(np.array([1.0, 3.0]), r, np.eye(3) * 8, c, born)


def test_a_linear_molecule_has_one_vibration() -> None:
    modes = molecular_modes(dimer(0.5, 0.4))
    omega = np.sqrt(0.5 / (0.75 * AMU_RY)) * RY_EV / phonon.CM1_EV  # √(k/μ)
    assert modes.frequencies_cm1 == pytest.approx([omega])
    assert len(modes.rigid_cm1) == 5
    # (dμ/dQ)² = q²/μ, in km/mol
    expected = 0.4**2 / 0.75 * 4.80324**2 * 42.2561
    assert modes.infrared == pytest.approx([expected])
    assert BOHR_ANG  # force constants stay in Ry/bohr²


def test_the_charge_sum_rule_keeps_an_ions_charge() -> None:
    neutral = molecular_modes(dimer(0.5, 0.4, net=0.1)).infrared  # 0.1 e is an error: removed
    assert neutral == pytest.approx(molecular_modes(dimer(0.5, 0.4)).infrared)
    ion = molecular_modes(dimer(0.5, 0.4, net=1.0)).infrared
    assert ion is not None
    assert ion != pytest.approx(neutral)


def test_an_unstable_molecule() -> None:
    modes = molecular_modes(dimer(-0.1, 0.0))
    assert modes.imaginary
    assert modes.frequencies_cm1[0] < 0
    assert modes.zero_point_ev == 0


def test_unreadable_matrix(tmp_path, post_run) -> None:
    good = (post_run("h2o-vibrations") / "vib" / "pwgui.dyn").read_text()
    path = tmp_path / "x.dyn"
    for text in ("", good[: len(good) // 5], good.replace("q = (    0.0", "q = (    0.5")):
        path.write_text(text)
        with pytest.raises(PhononError, match=r"x\.dyn"):
            read_gamma_matrix(path)
