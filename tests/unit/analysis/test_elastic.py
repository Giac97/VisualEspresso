# SPDX-License-Identifier: GPL-3.0-or-later
"""Elastic constants (M5 WP4): symmetry-adapted stiffness, strain patterns, the fit and the
moduli."""

import numpy as np
import pytest
from ase.build import bulk
from ase.spacegroup import crystal

from pwgui.core.analysis.elastic import (
    PATTERN_NAMES,
    fit_elastic,
    moduli,
    rotate_stiffness,
    strain_patterns,
    strain_tensor,
    stress_voigt,
    symmetric_basis,
    to_tensor,
    to_voigt,
)
from pwgui.core.structure.model import Structure
from pwgui.core.structure.symmetry import standard_frame

# pw.x 7.5, Si pslibrary PAW, 2-atom cell at a = 5.47 Å, Low precision (M5.md §0): stresses
# (ASE sign, GPa) of e1 and e4 (ions relaxed) at ±0.5 % and ±1 %
SI_RUNS = [
    ("e1", -0.01, [-1.514110652, -0.560282804, -0.560282804, 0.0, 0.0, 0.0]),
    ("e1", -0.005, [-0.736640389, -0.255551351, -0.255551351, 0.0, 0.0, 0.0]),
    ("e1", 0.005, [0.802797634, 0.317084510, 0.317084510, 0.0, 0.0, 0.0]),
    ("e1", 0.01, [1.556903243, 0.581699524, 0.581699524, 0.0, 0.0, 0.0]),
    ("e4", -0.01, [0.034104059, 0.026707004, 0.026707004, -0.744899739, 0.0, 0.0]),
    ("e4", -0.005, [0.033248361, 0.031403891, 0.031403891, -0.371501296, 0.0, 0.0]),
    ("e4", 0.005, [0.033254699, 0.031413869, 0.031413869, 0.371201112, 0.0, 0.0]),
    ("e4", 0.01, [0.034112682, 0.026714472, 0.026714472, 0.744604215, 0.0, 0.0]),
]


def basis_of(atoms):
    return symmetric_basis(standard_frame(Structure.from_ase(atoms)).point_group)


def voigt(index: int, value: float) -> np.ndarray:
    e = np.zeros(6)
    e[index] = value
    return e


def test_si_from_pw_x() -> None:
    basis = basis_of(bulk("Si", "diamond", a=5.47))
    strains = [voigt(PATTERN_NAMES.index(p), x) for p, x, _ in SI_RUNS]
    fit = fit_elastic(strains, [s for *_, s in SI_RUNS], basis)
    c = fit.c
    assert fit.independent == 3
    assert c[0, 0] == pytest.approx(153.6, abs=0.1)
    assert c[0, 1] == pytest.approx(57.1, abs=0.1)
    assert c[3, 3] == pytest.approx(74.4, abs=0.1)
    assert c[1, 1] == c[2, 2] == pytest.approx(c[0, 0])  # cubic, imposed
    assert c[0, 3] == 0
    assert fit.errors[0, 0] < 1.0
    assert fit.issues == ()
    m = fit.moduli
    assert m.bulk_voigt == pytest.approx((c[0, 0] + 2 * c[0, 1]) / 3)
    assert m.bulk_voigt == pytest.approx(m.bulk_reuss)  # cubic: equal
    assert m.bulk_hill == pytest.approx(89.3, abs=0.1)  # = B₀ of the EOS within 3 %
    assert m.shear_voigt > m.shear_reuss
    assert m.stable


CRYSTALS = {
    "cubic": (lambda: bulk("Si", "diamond", a=5.43), "m-3m", 3, ["e1", "e4"]),
    "hexagonal": (lambda: bulk("Mg", "hcp", a=3.2, c=5.2), "6/mmm", 5, ["e1", "e3", "e4"]),
    "tetragonal": (
        lambda: crystal(
            ["Ti", "O"],
            basis=[(0, 0, 0), (0.3, 0.3, 0)],
            spacegroup=136,
            cellpar=[4.6, 4.6, 2.96, 90, 90, 90],
        ),
        "4/mmm",
        6,
        ["e1", "e3", "e4", "e6"],
    ),
    "trigonal": (
        lambda: crystal(
            ["Al", "O"],
            basis=[(0, 0, 0.352), (0.306, 0, 0.25)],
            spacegroup=167,
            cellpar=[4.76, 4.76, 12.99, 90, 90, 120],
        ),
        "-3m",
        6,
        ["e1", "e3", "e4"],
    ),
    "monoclinic": (
        lambda: crystal(["Si"], [(0.1, 0.2, 0.3)], spacegroup=12, cellpar=[5, 6, 7, 90, 100, 90]),
        "2/m",
        13,
        ["e1", "e3", "e4", "e2", "e5", "e6"],
    ),
    "triclinic": (
        lambda: crystal(["Si"], [(0.1, 0.2, 0.3)], spacegroup=1, cellpar=[5, 6, 7, 80, 100, 95]),
        "-1",
        21,
        ["e1", "e3", "e4", "e2", "e5", "e6"],
    ),
}


@pytest.mark.parametrize("name", list(CRYSTALS))
def test_independent_constants_and_patterns(name) -> None:
    atoms, laue, count, patterns = CRYSTALS[name]
    frame = standard_frame(Structure.from_ase(atoms()))
    assert frame.laue_class == laue
    basis = symmetric_basis(frame.point_group)
    assert len(basis) == count
    assert [PATTERN_NAMES[j] for j in strain_patterns(basis)] == patterns


def test_hexagonal_constants_are_recovered_exactly() -> None:
    c11, c12, c13, c33, c44 = 300.0, 120.0, 90.0, 350.0, 80.0
    c = np.zeros((6, 6))
    c[0, 0] = c[1, 1] = c11
    c[2, 2] = c33
    c[0, 1] = c[1, 0] = c12
    c[0, 2] = c[2, 0] = c[1, 2] = c[2, 1] = c13
    c[3, 3] = c[4, 4] = c44
    c[5, 5] = (c11 - c12) / 2
    sigma0 = np.array([0.3, 0.3, -0.2, 0, 0, 0])
    basis = basis_of(bulk("Mg", "hcp", a=3.2, c=5.2))
    strains = [voigt(j, x) for j in strain_patterns(basis) for x in (-0.01, -0.005, 0.005, 0.01)]
    fit = fit_elastic(strains, [sigma0 + c @ e for e in strains], basis)
    assert np.allclose(fit.c, c, atol=1e-8)
    assert np.allclose(fit.residual_stress, sigma0, atol=1e-10)
    assert np.nanmax(fit.errors) < 1e-6


def test_voigt_tensor_and_rotation() -> None:
    c = np.arange(36, dtype=float).reshape(6, 6)
    c = c + c.T
    assert np.allclose(to_voigt(to_tensor(c)), c)
    assert np.allclose(strain_tensor([1, 2, 3, 4, 5, 6])[1, 2], 2.0)  # e4 = 2 ε_yz
    assert np.allclose(stress_voigt(np.diag([1.0, 2.0, 3.0])), [1, 2, 3, 0, 0, 0])
    # a cubic C is invariant under a 90° rotation, a general one is not
    cubic = np.zeros((6, 6))
    cubic[:3, :3] = 60.0
    np.fill_diagonal(cubic[:3, :3], 150.0)
    cubic[3, 3] = cubic[4, 4] = cubic[5, 5] = 75.0
    quarter = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(rotate_stiffness(cubic, quarter), cubic)
    assert not np.allclose(rotate_stiffness(c, quarter), c)


def test_isotropic_moduli() -> None:
    lam, mu = 60.0, 40.0
    c = np.zeros((6, 6))
    c[:3, :3] = lam
    for i in range(3):
        c[i, i] = lam + 2 * mu
        c[i + 3, i + 3] = mu
    m = moduli(c)
    assert m.bulk_voigt == pytest.approx(lam + 2 * mu / 3)
    assert m.bulk_reuss == pytest.approx(m.bulk_voigt)
    assert m.shear_voigt == pytest.approx(mu)
    assert m.shear_reuss == pytest.approx(mu)
    assert m.poisson_hill == pytest.approx(lam / (2 * (lam + mu)))
    assert m.young_hill == pytest.approx(mu * (3 * lam + 2 * mu) / (lam + mu))


def test_warnings_and_impossible_fits() -> None:
    basis = basis_of(bulk("Si", "diamond", a=5.43))
    strains = [voigt(j, x) for j in (0, 3) for x in (-0.01, 0.01)]
    c = np.diag([100.0, 100.0, 100.0, -20.0, -20.0, -20.0])  # C44 < 0
    c[0, 1] = c[1, 0] = c[0, 2] = c[2, 0] = c[1, 2] = c[2, 1] = 40.0
    stressed = np.array([3.0, 3.0, 3.0, 0, 0, 0])
    fit = fit_elastic(strains, [stressed + c @ e for e in strains], basis)
    assert {i.code for i in fit.issues} == {"elastic.unstable", "elastic.residual_stress"}
    assert not fit.moduli.stable
    with pytest.raises(ValueError, match="do not determine"):
        fit_elastic(strains[:2], [c @ e for e in strains[:2]], basis)  # no shear
    with pytest.raises(ValueError, match="one stress per strain"):
        fit_elastic(strains, [c @ e for e in strains[:3]], basis)
