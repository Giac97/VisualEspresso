# SPDX-License-Identifier: GPL-3.0-or-later
"""Ideal-gas chemical potentials from NIST-JANAF Shomate fits (M5 WP6a).

``delta_mu_ev(name, T)`` is Δμ(T, p°) = [H°(T) − H°(0 K)] − T S°(T) per molecule, in eV, at
p° = 1 bar: relative to the molecule at 0 K, which is what a DFT total energy stands for (Reuter
and Scheffler, PRB 65, 035406, eq. 22). The Shomate fits give H°(T) − H°(298.15 K); H°(298.15 K) −
H°(0 K) comes from the JANAF tables. The zero-point energy is not included: put it in the
reservoir's shift if it matters. The data (``data/gases.json``) are vendored by
``tools/fetch_thermo.py``. Outside a species' tabulated range nothing is extrapolated:
:class:`GasRangeError` (code ``thermo.gas_out_of_range``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pwgui.errors import PwguiError

DATA = Path(__file__).parent / "data" / "gases.json"
KJ_PER_MOL_PER_EV = 96.48533212331  # N_A e / 1000
P0_BAR = 1.0


class GasRangeError(PwguiError):
    """A temperature outside a gas's tabulated range (``thermo.gas_out_of_range``)."""

    code = "thermo.gas_out_of_range"


@dataclass(frozen=True)
class ShomateRange:
    t_min: float
    t_max: float
    coefficients: tuple[float, ...]  # A..H


@dataclass(frozen=True)
class Gas:
    name: str
    elements: dict[str, int]
    ranges: tuple[ShomateRange, ...]
    h298_h0: float  # H°(298.15 K) − H°(0 K), kJ/mol

    @property
    def t_range(self) -> tuple[float, float]:
        return self.ranges[0].t_min, self.ranges[-1].t_max

    def delta_mu_ev(self, temperature: ArrayLike) -> NDArray[np.float64]:
        """Δμ(T, p°) per molecule in eV."""
        temp = np.asarray(temperature, float)
        lo, hi = self.t_range
        if np.any(temp < lo) or np.any(temp > hi):
            raise GasRangeError(
                f"{self.name} is tabulated for {lo:g}–{hi:g} K; the requested temperatures "
                f"span {float(temp.min()):g}–{float(temp.max()):g} K. Narrow the range."
            )
        out = np.empty_like(temp)
        done = np.zeros(temp.shape, bool)
        for r in reversed(self.ranges):  # at a joint the higher range wins
            sel = (temp >= r.t_min) & ~done
            if sel.any():
                out[sel] = _shomate(r.coefficients, temp[sel])
                done |= sel
        return np.asarray(out + self.h298_h0 / KJ_PER_MOL_PER_EV, dtype=float)


def _shomate(c: tuple[float, ...], temp: NDArray[np.float64]) -> NDArray[np.float64]:
    """[H°(T) − H°(298.15 K)] − T S°(T) in eV."""
    a, b, cc, d, e, f, g, h = c
    t = temp / 1000.0
    dh = a * t + b * t**2 / 2 + cc * t**3 / 3 + d * t**4 / 4 - e / t + f - h  # kJ/mol
    s = a * np.log(t) + b * t + cc * t**2 / 2 + d * t**3 / 3 - e / (2 * t**2) + g  # J/mol/K
    result: NDArray[np.float64] = (dh - temp * s / 1000.0) / KJ_PER_MOL_PER_EV
    return result


@cache
def load_gases() -> dict[str, Gas]:
    data: dict[str, Any] = json.loads(DATA.read_text(encoding="utf-8"))
    return {
        name: Gas(
            name,
            {str(k): int(v) for k, v in g["elements"].items()},
            tuple(
                ShomateRange(r["t_min"], r["t_max"], tuple(float(x) for x in r["coefficients"]))
                for r in g["ranges"]
            ),
            float(g["h298_h0"]),
        )
        for name, g in sorted(data["gases"].items())
    }


def gas(name: str) -> Gas:
    table = load_gases()
    if name not in table:
        raise PwguiError(f"No thermochemical data for the gas {name!r}. Known: {', '.join(table)}.")
    return table[name]


def delta_mu_ev(name: str, temperature: ArrayLike) -> NDArray[np.float64]:
    return gas(name).delta_mu_ev(temperature)
