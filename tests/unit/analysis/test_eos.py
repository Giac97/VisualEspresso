# SPDX-License-Identifier: GPL-3.0-or-later
"""The Birch–Murnaghan fit (M5 WP3): real Si energies, exact synthetic data, and the
warnings."""

import numpy as np
import pytest

from pwgui.core.analysis.eos import fit_birch_murnaghan
from pwgui.units import EV_ANG3_TO_GPA

# pw.x 7.5, Si pslibrary PAW, 2-atom cell, Low precision, 7 volumes over ±6 % (M5.md §0)
SI_VOLUMES = [38.461821, 39.280158, 40.098494, 40.916831, 41.735167, 42.553504, 43.371841]
SI_ENERGIES = [
    -1271.44084901,
    -1271.46865139,
    -1271.48455129,
    -1271.48984064,
    -1271.48567902,
    -1271.47317867,
    -1271.45332279,
]


def bm3(v, v0, e0, b0_gpa, bp):
    b0 = b0_gpa / EV_ANG3_TO_GPA
    eta = (v0 / np.asarray(v)) ** (2 / 3)
    return e0 + 9 * v0 * b0 / 16 * ((eta - 1) ** 3 * bp + (eta - 1) ** 2 * (6 - 4 * eta))


def test_si_from_pw_x() -> None:
    fit = fit_birch_murnaghan(SI_VOLUMES, SI_ENERGIES, nat=2)
    assert (4 * fit.v0) ** (1 / 3) == pytest.approx(5.4715, abs=2e-4)  # a₀ of the cubic cell
    assert fit.b0_gpa == pytest.approx(91.6, abs=0.1)
    assert 4 < fit.b_prime < 5.5
    assert fit.rms_mev_per_atom < 0.05
    assert fit.issues == ()
    assert fit.pressure_gpa([fit.v0])[0] == pytest.approx(0, abs=1e-9)
    assert fit.energy([fit.v0])[0] == pytest.approx(fit.e0)
    assert fit.scale(SI_VOLUMES[3]) == pytest.approx((fit.v0 / SI_VOLUMES[3]) ** (1 / 3))


def test_exact_bm3_data_are_recovered() -> None:
    volumes = np.linspace(17.0, 23.0, 9)
    energies = bm3(volumes, 20.0, -10.0, 150.0, 4.5)
    fit = fit_birch_murnaghan(volumes, energies, nat=1)
    assert fit.v0 == pytest.approx(20.0, rel=1e-9)
    assert fit.e0 == pytest.approx(-10.0, abs=1e-9)
    assert fit.b0_gpa == pytest.approx(150.0, rel=1e-7)
    assert fit.b_prime == pytest.approx(4.5, rel=1e-6)
    # P = -dE/dV against a finite difference
    v, h = 21.0, 1e-4
    numeric = -(bm3(v + h, 20.0, -10.0, 150.0, 4.5) - bm3(v - h, 20.0, -10.0, 150.0, 4.5)) / 2 / h
    assert fit.pressure_gpa([v])[0] == pytest.approx(numeric * EV_ANG3_TO_GPA, rel=1e-6)


def test_agrees_with_ase() -> None:
    from ase.eos import EquationOfState

    v0, e0, b0 = EquationOfState(SI_VOLUMES, SI_ENERGIES, eos="birchmurnaghan").fit()
    fit = fit_birch_murnaghan(SI_VOLUMES, SI_ENERGIES, nat=2)
    assert fit.v0 == pytest.approx(v0, rel=1e-5)
    assert fit.e0 == pytest.approx(e0, abs=1e-6)
    assert fit.b0_gpa == pytest.approx(b0 * EV_ANG3_TO_GPA, rel=1e-3)


def test_minimum_outside_the_scan() -> None:
    volumes = np.linspace(20.5, 24.0, 7)  # all above V₀ = 20
    fit = fit_birch_murnaghan(volumes, bm3(volumes, 20.0, -10.0, 150.0, 4.5), nat=1)
    assert [i.code for i in fit.issues] == ["eos.outside_range"]
    assert fit.v0 == pytest.approx(20.0, rel=1e-6)  # exact data still extrapolate exactly


def test_noisy_data() -> None:
    volumes = np.linspace(17.0, 23.0, 9)
    noise = np.array([1, -1, 1, -1, 1, -1, 1, -1, 1]) * 0.004  # ±4 meV on 2 atoms
    fit = fit_birch_murnaghan(volumes, bm3(volumes, 20.0, -10.0, 150.0, 4.5) + noise, nat=2)
    assert [i.code for i in fit.issues] == ["eos.noisy"]


@pytest.mark.parametrize(
    ("volumes", "energies", "match"),
    [
        ([20, 21, 22, 23], [-1, -2, -2.5, -2.6], "at least 5"),
        ([20, 20, 21, 21, 22], [-1, -1, -2, -2, -3], "at least 5"),
        ([20, 21, 22, 23, 24], [-1, -2, -3, -4, -5], "no minimum"),
        ([20, 21, 22], [-1, -2], "same length"),
    ],
)
def test_impossible_fits(volumes, energies, match) -> None:
    with pytest.raises(ValueError, match=match):
        fit_birch_murnaghan(volumes, energies, nat=1)


def test_a_vanishing_cubic_term_keeps_the_digits() -> None:
    """B' = 4 has no cubic term: the root of the derivative must not lose digits for it."""
    volumes = 40.0 * np.linspace(0.95, 1.05, 7)
    energies = 9 * 40.0 * 0.6 / 8 * ((40.0 / volumes) ** (2 / 3) - 1) ** 2
    fit = fit_birch_murnaghan(volumes.tolist(), energies.tolist(), 2)
    assert fit.v0 == pytest.approx(40.0, rel=1e-9)
    assert fit.b_prime == pytest.approx(4.0, abs=1e-3)
