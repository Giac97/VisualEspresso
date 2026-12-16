# SPDX-License-Identifier: GPL-3.0-or-later
"""Distances, angles and dihedrals between atoms, with periodic images (minimum image).

Atoms are taken in the order given: each one is the image of its atom closest to the previous
one, along the periodic directions. So the distance between two atoms is the shortest one
between any of their images, and an angle is measured at the middle atom between its closest
neighbours' images.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from ase.geometry import find_mic
from numpy.typing import NDArray

from pwgui.core.structure.model import Structure
from pwgui.errors import StructureError

KINDS = {2: "distance", 3: "angle", 4: "dihedral"}
UNITS = {"distance": "Å", "angle": "°", "dihedral": "°"}


@dataclass(frozen=True, eq=False)
class Measurement:
    kind: str  # distance, angle or dihedral
    indices: tuple[int, ...]  # 0-based, in the order measured
    value: float  # Å or degrees (a dihedral in (-180, 180])
    points: NDArray[np.float64]  # (n, 3) Cartesian Å: the images used, chained
    names: tuple[str, ...]  # "Pt1", "O4": symbol and 1-based index

    @property
    def unit(self) -> str:
        return UNITS[self.kind]

    def __str__(self) -> str:
        digits = 3 if self.kind == "distance" else 2
        return f"{'–'.join(self.names)}: {self.value:.{digits}f} {self.unit}".replace(" °", "°")


def image_chain(structure: Structure, indices: Sequence[int]) -> NDArray[np.float64]:
    """Positions of ``indices``, each the image closest to the one before."""
    sites = [int(i) for i in indices]
    structure.site_indices(sites)  # range check
    positions = structure.positions
    chain = [positions[sites[0]]]
    for previous, current in itertools.pairwise(sites):
        step, _ = find_mic(
            (positions[current] - positions[previous]).reshape(1, 3),
            structure.cell,
            structure.pbc,
        )
        chain.append(chain[-1] + step[0])
    return np.array(chain)


def measure(structure: Structure, indices: Sequence[int]) -> Measurement:
    """The distance (2 atoms), angle at the middle atom (3) or dihedral (4) of ``indices``."""
    sites = tuple(int(i) for i in indices)
    kind = KINDS.get(len(sites))
    if kind is None:
        raise StructureError(
            f"Pick 2, 3 or 4 atoms (a distance, an angle or a dihedral), not {len(sites)}."
        )
    if len(set(sites)) != len(sites):
        raise StructureError("Pick different atoms: one atom appears twice.")
    p = image_chain(structure, sites)
    names = tuple(f"{structure.symbols[i]}{i + 1}" for i in sites)
    if kind == "distance":
        value = float(np.linalg.norm(p[1] - p[0]))
    elif kind == "angle":
        value = _angle(p[0] - p[1], p[2] - p[1], names)
    else:
        value = _dihedral(p, names)
    return Measurement(kind, sites, value, p, names)


def _angle(u: NDArray[np.float64], v: NDArray[np.float64], names: tuple[str, ...]) -> float:
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu < 1e-8 or nv < 1e-8:
        raise StructureError(f"{'–'.join(names)}: two atoms are at the same place.")
    cosine = float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def _dihedral(p: NDArray[np.float64], names: tuple[str, ...]) -> float:
    b0, b1, b2 = p[0] - p[1], p[2] - p[1], p[3] - p[2]
    n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
    if np.linalg.norm(n1) < 1e-8 or np.linalg.norm(n2) < 1e-8:
        raise StructureError(
            f"{'–'.join(names)}: three atoms in a row are on one line, so the dihedral is "
            "undefined."
        )
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    angle = math.degrees(math.atan2(y, x))
    return 180.0 if angle <= -180.0 + 1e-9 else angle


__all__ = ["KINDS", "Measurement", "image_chain", "measure"]
