# SPDX-License-Identifier: GPL-3.0-or-later
"""k-point specifications for pw.x and the k-spacing → mesh rule.

**Convention:** a k-spacing is in Å⁻¹ and *includes* 2π, like VASP's ``KSPACING``:
``n_i = max(1, ceil(2π·|b_i| / spacing))`` with ``b_i`` the reciprocal vectors without 2π.
(ASE's ``ase.io.espresso.kspacing_to_grid`` uses no 2π and ``int(r/spacing) + 1``: a different
convention, do not compare.) Non-periodic directions always get 1.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pwgui.errors import StructureError


@dataclass(frozen=True)
class KMesh:
    """Monkhorst–Pack mesh (``K_POINTS automatic``); shift 0/1 per direction as in pw.x."""

    mesh: tuple[int, int, int]
    shift: tuple[int, int, int] = (0, 0, 0)

    def __post_init__(self) -> None:
        if len(self.mesh) != 3 or any(int(n) < 1 for n in self.mesh):
            raise ValueError(f"k-point mesh must be three integers ≥ 1, got {self.mesh}.")
        if len(self.shift) != 3 or any(s not in (0, 1) for s in self.shift):
            raise ValueError(f"k-point shift must be three 0/1 values, got {self.shift}.")

    @property
    def nk(self) -> int:
        return self.mesh[0] * self.mesh[1] * self.mesh[2]


@dataclass(frozen=True)
class KGamma:
    """Γ point only, with pw.x's Γ tricks (``K_POINTS gamma``)."""


@dataclass(frozen=True, eq=False)
class KList:
    """Explicit list: ``K_POINTS tpiba|crystal``. With ``path`` it is a band path
    (``crystal_b``/``tpiba_b``): the points are the path's vertices and each weight is the number
    of points from that vertex to the next."""

    kpts: NDArray[np.float64]
    weights: NDArray[np.float64]
    units: Literal["tpiba", "crystal"] = "crystal"
    path: bool = False


KPoints = KMesh | KGamma | KList


def reciprocal_lengths(cell: ArrayLike) -> NDArray[np.float64]:
    """|b_i| in Å⁻¹, *without* 2π."""
    lattice = np.asarray(cell, dtype=float)
    if lattice.shape != (3, 3) or abs(np.linalg.det(lattice)) < 1e-12:
        raise StructureError("k-points need a non-singular 3×3 cell.")
    return np.asarray(np.linalg.norm(np.linalg.inv(lattice).T, axis=1), dtype=np.float64)


def mesh_from_spacing(
    cell: ArrayLike, spacing: float, pbc: Sequence[bool] = (True, True, True)
) -> tuple[int, int, int]:
    """Mesh for a k-spacing in Å⁻¹ (2π included; smaller spacing = denser mesh)."""
    if not spacing > 0:
        raise ValueError(f"k-spacing must be positive, got {spacing}.")
    lengths = reciprocal_lengths(cell)
    mesh = [
        max(1, math.ceil(2 * math.pi * float(b) / spacing - 1e-9)) if periodic else 1
        for b, periodic in zip(lengths, pbc, strict=True)
    ]
    return (mesh[0], mesh[1], mesh[2])


def effective_spacing(
    cell: ArrayLike, mesh: Sequence[int], pbc: Sequence[bool] = (True, True, True)
) -> float:
    """Largest actual spacing 2π|b_i|/n_i (Å⁻¹) of a mesh over the periodic directions."""
    lengths = reciprocal_lengths(cell)
    values = [2 * math.pi * float(b) / n for b, n, p in zip(lengths, mesh, pbc, strict=True) if p]
    return max(values) if values else math.inf


__all__ = [
    "KGamma",
    "KList",
    "KMesh",
    "KPoints",
    "effective_spacing",
    "mesh_from_spacing",
    "reciprocal_lengths",
]
