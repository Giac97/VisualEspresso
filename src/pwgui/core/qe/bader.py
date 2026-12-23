# SPDX-License-Identifier: GPL-3.0-or-later
"""Bader charges with Henkelman's ``bader`` program (M5 WP9).

The partition comes from a grid density and the charge in each basin is integrated on a grid:

- PAW: pp.x ``plot_num = 17`` (all-electron valence density, the one integrated) and 21
  (all-electron valence + core, the partition: ``bader valence.cube -ref total.cube``). Both need
  a dense real-space grid (a PAW reconstruction on the coarse grid leaves a few percent of the
  electrons out: Na₂O at ecutrho = 8·ecutwfc has 2.4 % too many electrons, at 16· 0.02 %).
- norm-conserving and ultrasoft: ``plot_num = 0``, the valence (pseudo) density only. Core regions
  are missing, so the partition near the nuclei is approximate.

``ACF.dat`` holds one row per atom (position, electrons in the basin, the minimum distance to the
basin's surface, the basin volume), then the vacuum and the electron count. ``bader`` keeps the
length unit of its input: bohr for cube files, which :func:`read_acf` converts to Å and Å³.

``bader`` treats no region as vacuum unless told to (``-vac off`` is its default since 1.03).
``auto`` leaves the cells below 1e-3 electrons per volume unit (bohr³ for cubes) out of the atoms.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.options import PostOptions
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.validate import Issue
from pwgui.errors import PwguiError
from pwgui.units import BOHR_ANG

METHODS = ("neargrid", "ongrid", "weight")
VACUUM = ("off", "auto")
#: ecutrho / ecutwfc below which a PAW all-electron density is too coarse
MIN_DENSITY_RATIO = 12.0
#: electrons missing or extra, relative to the valence count, above which the grid is too coarse
ELECTRON_TOLERANCE = 0.005
ACF = "ACF.dat"


class BaderError(PwguiError):
    """Bader charges that cannot be set up or read."""


def uses_all_electron(scf: PwCalculation) -> bool:
    """PAW atoms present: partition with the all-electron density (plot_num 17 and 21)."""
    return any(
        info.pseudo_type == "PAW"
        for kind, info in scf.pseudos.items()
        if kind in scf.structure.kinds
    )


def valence_electrons(scf: PwCalculation) -> list[float]:
    """The pseudopotentials' valence charge of every atom, in the structure's order."""
    return [scf.pseudos[k].z_valence for k in scf.structure.kinds]


def bader_issues(scf: PwCalculation, post: PostOptions) -> list[Issue]:
    issues: list[Issue] = []
    if post.bader_method not in METHODS:
        issues.append(
            Issue(
                "error",
                "bader.method",
                f"method {post.bader_method!r} is not one of {', '.join(METHODS)}.",
                "bader.method",
            )
        )
    if post.bader_vacuum not in VACUUM:
        issues.append(
            Issue(
                "error",
                "bader.vacuum",
                f"vacuum {post.bader_vacuum!r} is not one of {', '.join(VACUUM)}.",
                "bader.vacuum",
            )
        )
    if scf.get("system", "noncolin", False) is True:
        issues.append(
            Issue(
                "error",
                "bader.noncollinear",
                "pp.x writes the charge density of a noncollinear run, but its spin split is "
                "not analyzed: run a collinear calculation.",
                "system.noncolin",
            )
        )
    if uses_all_electron(scf):
        ecutwfc = float(scf.get("system", "ecutwfc", 0.0) or 0.0)
        ecutrho = float(scf.get("system", "ecutrho", 0.0) or 0.0) or 4 * ecutwfc
        if ecutwfc and ecutrho < MIN_DENSITY_RATIO * ecutwfc:
            issues.append(
                Issue(
                    "warning",
                    "bader.grid",
                    f"ecutrho = {ecutrho:g} Ry is {ecutrho / ecutwfc:.0f}× ecutwfc: the PAW "
                    "all-electron density needs a dense grid (about 16×), or electrons are "
                    f"missing or doubled in the integration. Raise ecutrho to "
                    f"{16 * ecutwfc:g} Ry.",
                    "system.ecutrho",
                )
            )
        if any(
            info.pseudo_type != "PAW"
            for kind, info in scf.pseudos.items()
            if kind in scf.structure.kinds
        ):
            issues.append(
                Issue(
                    "info",
                    "bader.mixed",
                    "Only the PAW atoms get an all-electron density: the others keep their "
                    "valence pseudo-density.",
                    "pseudos",
                )
            )
    else:
        issues.append(
            Issue(
                "warning",
                "bader.core",
                "Without PAW the density is the valence pseudo-density: the core regions are "
                "missing, so basins near the nuclei are approximate. Use PAW files for the "
                "all-electron partition.",
                "pseudos",
            )
        )
    return issues


def bader_arguments(cube: str, reference: str | None, post: PostOptions) -> tuple[str, ...]:
    """The command line after ``bader``."""
    args = [cube]
    if reference is not None:
        args += ["-ref", reference]
    args += ["-b", post.bader_method]
    args += ["-vac", post.bader_vacuum]
    return tuple(args)


# ====================================================================== results
@dataclass(frozen=True)
class BaderResult:
    """``ACF.dat``: per atom, in the order of the cube's atoms."""

    positions: NDArray[np.float64]  # Å
    charge: NDArray[np.float64]  # electrons in the basin
    min_distance: NDArray[np.float64]  # Å
    volume: NDArray[np.float64]  # Å³
    vacuum_charge: float
    vacuum_volume: float
    electrons: float  # total on the grid

    def net(self, valence: Sequence[float]) -> NDArray[np.float64]:
        """Valence electrons of the neutral atom minus the basin's: positive = cation."""
        z = np.asarray(valence, dtype=float)
        if len(z) != len(self.charge):
            raise BaderError(
                f"{len(self.charge)} Bader basins but {len(z)} atoms: was the structure edited?"
            )
        return np.asarray(z - self.charge, dtype=float)

    def electron_error(self, valence: Sequence[float], tot_charge: float = 0.0) -> float:
        """Integrated electrons relative to the expected valence count (grid error)."""
        expected = float(sum(valence)) - tot_charge
        return (self.electrons - expected) / expected if expected else 0.0


_FOOTER = re.compile(r"^\s*(VACUUM CHARGE|VACUUM VOLUME|NUMBER OF ELECTRONS):\s*(\S+)", re.M)


def read_acf(path: Path) -> BaderResult:
    """Parse the ``ACF.dat`` of a cube file (lengths in bohr) into Å."""
    try:
        text = path.read_text()
    except OSError as exc:
        raise BaderError(f"{path}: cannot read the Bader charges ({exc}).") from None
    rows: list[list[float]] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 7 and parts[0].isdigit():
            try:
                rows.append([float(x) for x in parts[1:]])
            except ValueError:
                continue
    footer = {m.group(1): m.group(2) for m in _FOOTER.finditer(text)}
    if not rows or "NUMBER OF ELECTRONS" not in footer:
        raise BaderError(f"{path.name} has no Bader charges: did bader finish?")
    data = np.array(rows)
    return BaderResult(
        data[:, 0:3] * BOHR_ANG,
        data[:, 3],
        data[:, 4] * BOHR_ANG,
        data[:, 5] * BOHR_ANG**3,
        float(footer.get("VACUUM CHARGE", 0.0)),
        float(footer.get("VACUUM VOLUME", 0.0)) * BOHR_ANG**3,
        float(footer["NUMBER OF ELECTRONS"]),
    )


def summary(result: BaderResult, valence: Sequence[float], kinds: Sequence[str]) -> dict[str, Any]:
    net = result.net(valence)
    return {
        "kinds": list(kinds),
        "valence": [float(z) for z in valence],
        "charge": [float(c) for c in result.charge],
        "net": [float(n) for n in net],
        "volume": [float(v) for v in result.volume],
        "min_distance": [float(d) for d in result.min_distance],
        "vacuum_charge": result.vacuum_charge,
        "vacuum_volume": result.vacuum_volume,
        "electrons": result.electrons,
    }


__all__ = [
    "ACF",
    "BaderError",
    "BaderResult",
    "bader_arguments",
    "bader_issues",
    "read_acf",
    "summary",
    "uses_all_electron",
    "valence_electrons",
]
