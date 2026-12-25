# SPDX-License-Identifier: GPL-3.0-or-later
"""Equation of state (M5 WP3): the third-order Birch–Murnaghan fit of E(V).

BM3 is a cubic polynomial in x = V^(-2/3) (decision D5), so the fit is linear least squares
(numpy, deterministic): E = c0 + c1 x + c2 x² + c3 x³. The minimum gives V₀ and E₀, and the
derivatives at V₀ give B₀ = V f''(V₀) and B′ = -(1 + V₀ f'''(V₀) / f''(V₀)), with f(V) = E.
Energies are in eV and volumes in Å³ (per cell); B₀ is in GPa.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.polynomial import Polynomial

from pwgui.core.qe.validate import Issue
from pwgui.units import EV_ANG3_TO_GPA

#: fewer points cannot tell a BM3 fit from its noise
MIN_POINTS = 5
#: RMS residual (meV/atom) above which the fit is called noisy
NOISY_RMS_MEV_PER_ATOM = 0.5


@dataclass(frozen=True)
class EosFit:
    """A BM3 fit of E(V) for one cell of ``nat`` atoms."""

    v0: float  # Å³ per cell
    e0: float  # eV per cell
    b0_gpa: float
    b_prime: float
    coefficients: tuple[float, float, float, float]  # c0…c3 of E(x), x = V^(-2/3)
    rms_mev_per_atom: float
    nat: int
    volume_range: tuple[float, float]
    issues: tuple[Issue, ...] = ()

    def energy(self, volumes: Sequence[float] | np.ndarray) -> np.ndarray:
        """E(V) of the fit (eV per cell)."""
        x = np.asarray(volumes, dtype=float) ** (-2.0 / 3.0)
        return np.asarray(Polynomial(self.coefficients)(x))

    def pressure_gpa(self, volumes: Sequence[float] | np.ndarray) -> np.ndarray:
        """P(V) = -dE/dV of the fit (GPa)."""
        v = np.asarray(volumes, dtype=float)
        dx_dv = -2.0 / 3.0 * v ** (-5.0 / 3.0)
        de_dx = Polynomial(self.coefficients).deriv()(v ** (-2.0 / 3.0))
        return np.asarray(-de_dx * dx_dv * EV_ANG3_TO_GPA)

    def scale(self, volume: float) -> float:
        """Lattice scale factor from a cell of ``volume`` to V₀: (V₀ / V)^(1/3)."""
        return float((self.v0 / volume) ** (1.0 / 3.0))


def fit_birch_murnaghan(volumes: Sequence[float], energies: Sequence[float], nat: int) -> EosFit:
    """The BM3 fit of ``energies`` (eV per cell) at ``volumes`` (Å³ per cell). Raises
    ValueError when there are too few points or the data have no minimum."""
    v = np.asarray(volumes, dtype=float)
    e = np.asarray(energies, dtype=float)
    if v.shape != e.shape or v.ndim != 1:
        raise ValueError("Volumes and energies must be two lists of the same length.")
    if len(np.unique(v)) < MIN_POINTS:
        raise ValueError(
            f"An equation of state needs at least {MIN_POINTS} different volumes "
            f"({len(np.unique(v))} given)."
        )
    if np.any(v <= 0):
        raise ValueError("Volumes must be positive.")
    x = v ** (-2.0 / 3.0)
    poly = Polynomial.fit(x, e, 3).convert()  # in x itself, not the scaled domain
    c = np.zeros(4)
    c[: len(poly.coef)] = poly.coef
    g = Polynomial(c)
    g1, g2, g3 = g.deriv(1), g.deriv(2), g.deriv(3)
    # the minimum of E(V): a root of dE/dx with d²E/dV² > 0, nearest to the data's minimum
    roots = [float(r.real) for r in np.asarray(g1.roots(), dtype=complex) if abs(r.imag) < 1e-12]
    x_best = float(x[int(np.argmin(e))])
    candidates = [r for r in roots if r > 0 and float(g2(r)) > 0]  # dE/dx = 0 there, so f'' ∝ g''
    if not candidates:
        raise ValueError(
            "The energies have no minimum in volume: the scan does not bracket the "
            "equilibrium. Center it on a relaxed structure or widen it."
        )
    x0 = min(candidates, key=lambda r: abs(r - x_best))
    for _ in range(3):  # with B′ near 4 the cubic term vanishes, and roots() loses digits
        x0 -= float(g1(x0) / g2(x0))
    v0 = float(x0 ** (-1.5))
    # derivatives of x(V) = V^(-2/3) at V₀
    d1 = -2.0 / 3.0 * v0 ** (-5.0 / 3.0)
    d2 = 10.0 / 9.0 * v0 ** (-8.0 / 3.0)
    d3 = -80.0 / 27.0 * v0 ** (-11.0 / 3.0)
    f2 = g2(x0) * d1**2 + g1(x0) * d2
    f3 = g3(x0) * d1**3 + 3.0 * g2(x0) * d1 * d2 + g1(x0) * d3
    b0 = v0 * f2 * EV_ANG3_TO_GPA
    b_prime = -(1.0 + v0 * f3 / f2)
    residuals = e - g(x)
    rms = float(math.sqrt(float(np.mean(residuals**2)))) * 1000.0 / nat
    issues: list[Issue] = []
    lo, hi = float(v.min()), float(v.max())
    if not lo <= v0 <= hi:
        issues.append(
            Issue(
                "warning",
                "eos.outside_range",
                f"The fitted equilibrium volume ({v0:.3f} Å³) lies outside the scanned range "
                f"({lo:.3f}–{hi:.3f} Å³): the fit is an extrapolation. Rerun the scan around V₀.",
                "eos",
            )
        )
    if rms > NOISY_RMS_MEV_PER_ATOM:
        issues.append(
            Issue(
                "warning",
                "eos.noisy",
                f"The fit's residuals are large ({rms:.2f} meV/atom RMS): check the cutoff and "
                "k-points (a convergence test), or narrow the volume range.",
                "eos",
            )
        )
    return EosFit(
        v0=v0,
        e0=float(g(x0)),
        b0_gpa=float(b0),
        b_prime=float(b_prime),
        coefficients=(float(c[0]), float(c[1]), float(c[2]), float(c[3])),
        rms_mev_per_atom=rms,
        nat=nat,
        volume_range=(lo, hi),
        issues=tuple(issues),
    )


__all__ = ["MIN_POINTS", "NOISY_RMS_MEV_PER_ATOM", "EosFit", "fit_birch_murnaghan"]
