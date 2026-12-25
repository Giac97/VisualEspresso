# SPDX-License-Identifier: GPL-3.0-or-later
"""The quasi-harmonic approximation (M9 WP1): thermal expansion from phonons at several volumes.

At each temperature the free energy F(V, T) = E(V) + F_vib(V, T) of the runs is fitted with the
third-order Birch–Murnaghan equation; its minimum is the volume at zero pressure, its curvature the
isothermal bulk modulus. The thermal expansion is the derivative of ln V, and C_p = C_v + α² B V T.

Energies are in eV and volumes in Å³ (per cell), α in 1/K, B in GPa. The temperatures end where the
minimum leaves the volumes that were calculated: nothing is extrapolated.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pwgui.core.analysis.eos import fit_birch_murnaghan
from pwgui.core.qe.phonon import Thermodynamics
from pwgui.units import EV_ANG3_TO_GPA

Array = NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class QuasiHarmonic:
    """Properties at zero pressure against temperature (K), per cell."""

    temperatures: Array
    volume: Array  # Å³
    expansion: Array  # volumetric α, 1/K
    bulk_modulus: Array  # isothermal, GPa
    free_energy: Array  # E + F_vib at the minimum, eV
    heat_capacity_v: Array  # eV/K, at V(T)
    heat_capacity_p: Array  # eV/K
    static_volume: float  # of E(V) alone, without vibrations
    static_bulk_modulus: float
    #: why the temperatures end before the last one asked for ("": they do not)
    stopped: str = ""

    def at(self, temperature: float) -> int:
        """The index of the temperature closest to ``temperature``."""
        return int(np.argmin(np.abs(self.temperatures - temperature)))


def quasi_harmonic(
    volumes: Sequence[float],
    energies: Sequence[float],
    thermo: Sequence[Thermodynamics],
    nat: int,
) -> QuasiHarmonic:
    """The quasi-harmonic properties from E(V) and the harmonic thermodynamics of each volume, all
    at the same temperatures. Raises ValueError when no temperature gives a minimum."""
    v, e = np.asarray(volumes, float), np.asarray(energies, float)
    if not len(v) == len(e) == len(thermo):
        raise ValueError("Volumes, energies and phonons must be lists of the same length.")
    t = np.asarray(thermo[0].temperatures, float) if len(thermo) else np.zeros(0)
    if any(not np.array_equal(t, h.temperatures) for h in thermo):
        raise ValueError("The phonons of all volumes must be at the same temperatures.")
    static = fit_birch_murnaghan(v.tolist(), e.tolist(), nat)
    f_vib = np.array([h.free_energy for h in thermo])  # (volume, temperature)
    c_v = np.array([h.heat_capacity for h in thermo])
    volume, modulus, free, heat = [], [], [], []
    stopped = ""
    for i, temperature in enumerate(t):
        try:
            fit = fit_birch_murnaghan(v.tolist(), (e + f_vib[:, i]).tolist(), nat)
            inside = v.min() <= fit.v0 <= v.max()
        except ValueError:
            inside = False
        if not inside:
            above = v[int(np.argmin(e + f_vib[:, i]))] > (v.min() + v.max()) / 2
            stopped = (
                f"At {temperature:g} K the volume leaves the calculated ones: scan "
                f"{'larger' if above else 'smaller'} volumes, or start from a relaxed cell."
            )
            break
        volume.append(fit.v0)
        modulus.append(fit.b0_gpa)
        free.append(fit.e0)
        # C_v is smooth in V: a parabola through the volumes, at the minimum
        x = v / fit.v0 - 1
        heat.append(float(np.polynomial.Polynomial.fit(x, c_v[:, i], 2)(0.0)))
    if len(volume) < 3:
        raise ValueError(
            stopped or "Thermal expansion needs phonons at three temperatures or more."
        )
    kept = t[: len(volume)]
    vt, bt, cv = (np.asarray(x) for x in (volume, modulus, heat))
    alpha = np.gradient(np.log(vt), kept)
    alpha[kept <= 0] = 0.0  # the third law; the one-sided difference is not exactly that
    c_p = cv + alpha**2 * bt / EV_ANG3_TO_GPA * vt * kept
    return QuasiHarmonic(
        kept, vt, alpha, bt, np.asarray(free), cv, c_p, static.v0, static.b0_gpa, stopped
    )


def bulk_modulus_of_stress(
    volumes: Sequence[float], pressures_gpa: Sequence[float], volume: float
) -> float:
    """B = -V dP/dV (GPa) at ``volume`` from the runs' own pressures. An incomplete basis shifts all
    pressures alike but makes the energies jump, so B of the energies is checked against it."""
    p = np.polynomial.Polynomial.fit(np.asarray(volumes, float), np.asarray(pressures_gpa), 2)
    return float(-volume * p.deriv()(volume))


__all__ = ["QuasiHarmonic", "bulk_modulus_of_stress", "quasi_harmonic"]
