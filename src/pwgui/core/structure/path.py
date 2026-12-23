# SPDX-License-Identifier: GPL-3.0-or-later
"""Paths between two structures for a transition-state search (M6 WP5): which atom goes where,
and the first guess of the images between them."""

from __future__ import annotations

import itertools
from functools import lru_cache
from typing import Literal

import numpy as np
from ase import Atoms
from numpy.typing import NDArray

from pwgui.core.structure.model import Structure
from pwgui.errors import StructureError

Interpolation = Literal["idpp", "linear"]
#: cells of the two ends may differ by this (Å): rounding in files
CELL_TOL_ANG = 0.01
#: IDPP: displacement that makes an atom a moving one, and how far its neighbours reach (Å)
MOVING_ANG = 0.3
NEIGHBOUR_ANG = 5.0


def _shifts(structure: Structure) -> NDArray[np.float64]:
    ranges = [(-1, 0, 1) if p else (0,) for p in structure.pbc]
    return np.array(list(itertools.product(*ranges)), float) @ np.asarray(structure.cell)


def shortest(vectors: NDArray[np.float64], structure: Structure) -> NDArray[np.float64]:
    """Each of ``vectors`` (n, 3) as its shortest periodic image."""
    cell = np.asarray(structure.cell)
    fractional = vectors @ np.linalg.inv(cell)
    vectors = vectors - np.round(fractional * np.array(structure.pbc)) @ cell
    images = vectors[:, None] + _shifts(structure)[None]
    nearest = np.argmin(np.einsum("nsi,nsi->ns", images, images), axis=1)
    return np.asarray(images[np.arange(len(vectors)), nearest], float)


def match_final(initial: Structure, final: Structure, keep_order: bool = False) -> Structure:
    """``final`` with its atoms in the order of ``initial``, each at the image nearest to where it
    starts; labels, moments and constraints are the initial structure's.

    Atoms of an element are paired so that the sum of squared displacements is smallest.
    ``keep_order`` pairs them by their order instead (for a path on which equal atoms swap places).
    Raises StructureError when no path can join the two."""
    if initial.nat != final.nat or sorted(initial.numbers) != sorted(final.numbers):
        raise StructureError(
            f"The two ends must hold the same atoms: {initial.formula} and {final.formula}."
        )
    if initial.pbc != final.pbc or not np.allclose(
        initial.cell, final.cell, atol=CELL_TOL_ANG, rtol=0
    ):
        raise StructureError(
            "The two ends have different cells: a path moves atoms in one fixed cell. Build the "
            "final structure from the initial one, or relax both at the same cell."
        )
    start, end = np.asarray(initial.positions), np.asarray(final.positions)
    if keep_order:
        if not np.array_equal(initial.numbers, final.numbers):
            raise StructureError(
                "The atoms of the two ends are not in the same order: let PWGui match them."
            )
        order = np.arange(initial.nat)
    else:
        from scipy.optimize import linear_sum_assignment

        order = np.empty(initial.nat, int)
        for z in np.unique(initial.numbers):
            a = np.flatnonzero(initial.numbers == z)
            b = np.flatnonzero(final.numbers == z)
            pairs = (end[b][None] - start[a][:, None]).reshape(-1, 3)
            cost = (shortest(pairs, initial) ** 2).sum(axis=1).reshape(len(a), len(b))
            rows, columns = linear_sum_assignment(cost)
            order[a[rows]] = b[columns]
    moved = shortest(end[order] - start, initial)
    out = initial.replace(op="path end", positions=start + moved)
    return out.with_params(final=final.id, order=[int(i) for i in order])


def _spaced(path: NDArray[np.float64]) -> NDArray[np.float64]:
    """The images moved along the path to equal distances."""
    steps = np.linalg.norm(np.diff(path, axis=0).reshape(len(path) - 1, -1), axis=1)
    s = np.concatenate([[0.0], np.cumsum(steps)])
    if s[-1] == 0:
        return path
    flat = path.reshape(len(path), -1)
    at = np.linspace(0.0, s[-1], len(path))
    out = np.array([np.interp(at, s, column) for column in flat.T]).T.reshape(path.shape)
    out[0], out[-1] = path[0], path[-1]
    return out


def interpolate(
    initial: Structure, final: Structure, images: int, method: Interpolation = "idpp"
) -> NDArray[np.float64]:
    """Positions (images, nat, 3) from ``initial`` to ``final`` (matched), both ends included.
    ``idpp`` interpolates the distances between atoms (Smidstrup et al.), which keeps atoms from
    running into each other as they do on a straight line. Fixed coordinates go straight, and so
    do atoms far from every one that moves."""
    ends = (np.asarray(initial.positions).tobytes(), np.asarray(final.positions).tobytes())
    return _interpolate(initial, final, images, method, ends).copy()


@lru_cache(maxsize=4)  # a dialog's preview asks for the same path again and again
def _interpolate(
    initial: Structure, final: Structure, images: int, method: str, ends: tuple[bytes, bytes]
) -> NDArray[np.float64]:
    a, b = np.asarray(initial.positions), np.asarray(final.positions)
    t = np.linspace(0.0, 1.0, images)[:, None, None]
    line = np.asarray(a[None] + t * (b - a)[None], float)
    near = _around_moving(initial, a, b)
    if method == "linear" or images < 3 or len(near) < 2:
        return line
    from ase.mep.neb import NEB, idpp_interpolate

    frames = []
    for positions in line:
        atoms = Atoms(numbers=initial.numbers, positions=positions)
        atoms.cell, atoms.pbc = initial.cell, initial.pbc
        frames.append(atoms[near])
    band = NEB(frames, method="improvedtangent")
    idpp_interpolate(band, traj=None, log=None, fmax=0.05, mic=any(initial.pbc), steps=200)
    path = line.copy()
    path[:, near] = [atoms.positions for atoms in frames]
    if not np.all(np.isfinite(path)):
        return line
    path = _spaced(path)
    fixed = np.broadcast_to(np.asarray(initial.fixed), path.shape)
    return np.where(fixed, line, path)


def _around_moving(
    s: Structure, a: NDArray[np.float64], b: NDArray[np.float64]
) -> NDArray[np.int64]:
    """The atoms that move, and those near one at either end (IDPP weights fall as d⁻⁴)."""
    moving = np.flatnonzero(np.linalg.norm(b - a, axis=1) > MOVING_ANG)
    near = np.zeros(s.nat, bool)
    near[moving] = True
    for positions in (a, b):
        for i in moving:
            d = np.linalg.norm(shortest(positions - positions[i], s), axis=1)
            near |= d < NEIGHBOUR_ANG
    return np.flatnonzero(near)


def closest_contact(structure: Structure, path: NDArray[np.float64]) -> tuple[int, float]:
    """(image, ratio) of the shortest distance on the path, as a fraction of the sum of the two
    covalent radii."""
    from ase.data import covalent_radii

    radii = covalent_radii[structure.numbers]
    i, j = np.triu_indices(structure.nat, 1)
    if len(i) == 0:
        return 0, np.inf
    best = (0, np.inf)
    for k, positions in enumerate(path):
        d = np.linalg.norm(shortest(positions[j] - positions[i], structure), axis=1)
        ratio = float(np.min(d / (radii[i] + radii[j])))
        if ratio < best[1]:
            best = (k, ratio)
    return best


__all__ = ["Interpolation", "closest_contact", "interpolate", "match_final", "shortest"]
