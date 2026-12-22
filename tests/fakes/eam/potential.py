# SPDX-License-Identifier: GPL-3.0-or-later
"""A synthetic EAM potential (LAMMPS ``eam/alloy`` setfl) for Fe and O.

Not physical: embedding F(ρ) = −A√ρ, an exponential density and Morse pairs, chosen so that
O₂ is a bound dimer, O sticks to an Fe surface and the Fe crystal is cohesive. It lets tests run
a deterministic "pw.x" (``pw_eam.py``) whose energies come from ASE's EAM calculator, so phase
diagrams can be tested end to end without Quantum ESPRESSO.
"""

from __future__ import annotations

import math
from pathlib import Path

ELEMENTS = ("Fe", "O")
NUMBERS = {"Fe": 26, "O": 8}
MASSES = {"Fe": 55.845, "O": 15.999}
CUTOFF = 5.0
NR, DR = 1000, CUTOFF / 1000
NRHO, DRHO = 1000, 0.05
#: Morse well depth (eV), width and minimum distance (Å) per pair
PAIRS = {
    ("Fe", "Fe"): (0.45, 1.4, 2.55),
    ("O", "O"): (2.5, 2.0, 1.21),
    ("Fe", "O"): (0.42, 1.7, 1.95),
}
EMBED = {"Fe": 1.0, "O": 0.15}
RHO_DECAY = {"Fe": 1.2, "O": 1.5}


def _shift(r: float) -> float:
    """Smooth switch to zero at the cutoff."""
    x = min(max((r - (CUTOFF - 1.0)) / 1.0, 0.0), 1.0)
    return 1.0 - x * x * (3.0 - 2.0 * x)


def density(element: str, r: float) -> float:
    return math.exp(-RHO_DECAY[element] * (r - 2.0)) * _shift(r)


def pair(a: str, b: str, r: float) -> float:
    d, alpha, r0 = PAIRS.get((a, b)) or PAIRS[(b, a)]
    x = math.exp(-alpha * (r - r0))
    return d * (x * x - 2.0 * x) * _shift(r)


def write_setfl(path: Path) -> Path:
    lines = ["synthetic Fe-O EAM for PWGui tests", "not physical", "", f"{len(ELEMENTS)} Fe O"]
    lines.append(f"{NRHO} {DRHO} {NR} {DR} {CUTOFF}")
    for el in ELEMENTS:
        lines.append(f"{NUMBERS[el]} {MASSES[el]} 2.87 bcc")
        lines += [f"{-EMBED[el] * math.sqrt(i * DRHO):.10e}" for i in range(NRHO)]
        lines += [f"{density(el, i * DR):.10e}" for i in range(NR)]
    for i, a in enumerate(ELEMENTS):
        for b in ELEMENTS[: i + 1]:
            lines += [f"{r * pair(a, b, r):.10e}" for r in (k * DR for k in range(NR))]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
