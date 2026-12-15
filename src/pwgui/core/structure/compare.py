# SPDX-License-Identifier: GPL-3.0-or-later
"""How a structure changed: lattice parameters, volume and atomic displacements (Å, degrees).

Used for the before/after table of a relaxation. The two structures must have the same atoms in
the same order (a relaxation never reorders them).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pwgui.core.structure.model import Structure
from pwgui.errors import StructureError

CellPar = tuple[float, float, float, float, float, float]  # a, b, c (Å), α, β, γ (degrees)


@dataclass(frozen=True)
class GeometryChange:
    before: CellPar
    after: CellPar
    volume_before: float  # Å³
    volume_after: float
    displacements: tuple[float, ...]  # Å per atom, minimum image in the final cell
    max_displacement_atom: int  # 0-based

    @property
    def max_displacement(self) -> float:
        return self.displacements[self.max_displacement_atom]

    @property
    def volume_change(self) -> float:
        """Relative change of the volume (0.01 = +1 %)."""
        return self.volume_after / self.volume_before - 1.0


def geometry_change(before: Structure, after: Structure) -> GeometryChange:
    """Compare two versions of a structure. Displacements are taken through periodic boundaries
    (minimum image in ``after``'s cell along its periodic directions)."""
    if before.nat != after.nat or list(before.numbers) != list(after.numbers):
        raise StructureError(
            f"Cannot compare {before.formula} ({before.nat} atoms) with {after.formula} "
            f"({after.nat} atoms): not the same atoms."
        )
    delta = after.positions - before.positions
    frac = delta @ np.linalg.inv(after.cell)
    periodic = np.array(after.pbc, dtype=bool)
    frac[:, periodic] -= np.round(frac[:, periodic])
    distances = np.linalg.norm(frac @ after.cell, axis=1)
    return GeometryChange(
        before=before.cellpar(),
        after=after.cellpar(),
        volume_before=before.volume,
        volume_after=after.volume,
        displacements=tuple(float(d) for d in distances),
        max_displacement_atom=int(np.argmax(distances)),
    )


__all__ = ["CellPar", "GeometryChange", "geometry_change"]
