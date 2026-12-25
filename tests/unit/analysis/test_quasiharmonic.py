# SPDX-License-Identifier: GPL-3.0-or-later
"""Thermal expansion (M9 WP1) against a model whose answer is known: an Einstein crystal with a
constant Grüneisen parameter, for which α = γ C_v / (B V) at every temperature."""

import dataclasses

import numpy as np
import pytest

from pwgui.core.analysis.quasiharmonic import (
    QuasiHarmonic,
    bulk_modulus_of_stress,
    quasi_harmonic,
)
from pwgui.core.qe.phonon import Thermodynamics
from pwgui.units import EV_ANG3_TO_GPA, K_BOLTZMANN_EV

V0, B0, NAT = 40.0, 0.6, 2  # Å³, eV/Å³
TEMPERATURES = np.arange(0.0, 601.0, 10.0)


def einstein(volume: float, gamma: float) -> Thermodynamics:
    w = 0.03 * (volume / V0) ** -gamma  # eV
    modes = 3 * NAT
    t = np.maximum(TEMPERATURES, 1e-6)
    kt = K_BOLTZMANN_EV * t
    x = np.minimum(w / kt, 500)
    n = 1 / np.expm1(x)
    u = modes * w * (0.5 + n)
    f = modes * (w / 2 + kt * np.log(-np.expm1(-x)))
    c = modes * K_BOLTZMANN_EV * x**2 * np.exp(x) * n**2
    return Thermodynamics(TEMPERATURES, f, u, (u - f) / t, c, modes * w / 2)


def solve(gamma: float, spread: float = 0.05, points: int = 7) -> QuasiHarmonic:
    volumes = V0 * np.linspace(1 - spread, 1 + spread, points)
    # B' = 4: Birch–Murnaghan of second order, which the fit has exactly
    energies = 9 * V0 * B0 / 8 * ((V0 / volumes) ** (2 / 3) - 1) ** 2
    return quasi_harmonic(volumes, energies, [einstein(v, gamma) for v in volumes], NAT)


@pytest.mark.parametrize("gamma", [2.0, -0.5])
def test_grueneisen_relation(gamma) -> None:
    r = solve(gamma)
    assert r.stopped == ""
    assert r.static_volume == pytest.approx(V0)
    assert r.static_bulk_modulus == pytest.approx(B0 * EV_ANG3_TO_GPA, rel=1e-6)
    expected = gamma * r.heat_capacity_v / (r.bulk_modulus / EV_ANG3_TO_GPA * r.volume)
    middle = slice(10, -1)  # from 100 K: below, α changes too fast for steps of 10 K
    assert r.expansion[middle] == pytest.approx(expected[middle], rel=0.02)
    assert r.expansion[0] == 0
    assert (r.volume[0] > V0) == (gamma > 0)  # the zero-point motion
    i = r.at(300)
    assert r.temperatures[i] == 300
    extra = r.heat_capacity_p[i] - r.heat_capacity_v[i]
    assert extra == pytest.approx(gamma * r.expansion[i] * 300 * r.heat_capacity_v[i], rel=0.03)


def test_nothing_is_extrapolated() -> None:
    r = solve(3.0, spread=0.012)
    assert 0 < r.temperatures[-1] < 600
    assert "larger volumes" in r.stopped
    assert r.volume.max() <= V0 * 1.012


def test_the_side_that_is_missing() -> None:
    volumes = V0 * np.linspace(1.03, 1.1, 5)
    energies = 9 * V0 * B0 / 8 * ((V0 / volumes) ** (2 / 3) - 1) ** 2
    with pytest.raises(ValueError, match=r"At 0 K .* scan smaller volumes"):
        quasi_harmonic(volumes, energies, [einstein(v, 0.0) for v in volumes], NAT)


def test_refused_input() -> None:
    thermo = [einstein(v, 2.0) for v in (39.0, 40.0)]
    with pytest.raises(ValueError, match="same length"):
        quasi_harmonic([39.0, 40.0], [0.0], thermo, NAT)
    with pytest.raises(ValueError, match="5 different volumes"):
        quasi_harmonic([39.0, 40.0], [0.1, 0.0], thermo, NAT)
    other = dataclasses.replace(thermo[1], temperatures=TEMPERATURES + 1)
    with pytest.raises(ValueError, match="same temperatures"):
        quasi_harmonic([39.0, 40.0], [0.1, 0.0], [thermo[0], other], NAT)


def test_noisy_energies_are_noted() -> None:
    """The stress of an incomplete basis is shifted, its slope is right."""
    from pwgui.core.workflow.quasiharmonic import VolumePoint, _noisy_energies

    r = solve(2.0)
    volumes = V0 * np.linspace(0.96, 1.04, 7)
    b = B0 * EV_ANG3_TO_GPA
    x = V0 / volumes
    pressures = 1.5 * b * (x ** (7 / 3) - x ** (5 / 3)) - 3.0
    assert bulk_modulus_of_stress(volumes, pressures, V0) == pytest.approx(b, rel=0.01)
    points = [
        VolumePoint("V", v, 0.0, None, 0.0, p) for v, p in zip(volumes, pressures, strict=True)
    ]
    assert _noisy_energies(r, points) == []
    (note,) = _noisy_energies(dataclasses.replace(r, static_bulk_modulus=1.13 * b), points)
    assert "Raise the cutoff" in note
    assert _noisy_energies(r, [dataclasses.replace(points[0], pressure_gpa=None)]) == []
