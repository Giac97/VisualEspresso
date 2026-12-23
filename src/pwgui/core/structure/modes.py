# SPDX-License-Identifier: GPL-3.0-or-later
"""Frames of a vibration (M6 WP3): atoms moving along a phonon's displacements, in a supercell
where the wave repeats."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from ase import Atoms
from numpy.typing import ArrayLike, NDArray

from pwgui.core.structure.model import Structure

#: longest period (cells per axis) shown whole, and the most atoms drawn
MAX_REPEAT = 8
MAX_ATOMS = 300


@dataclass(frozen=True, eq=False)
class ModeAnimation:
    """A mode's equilibrium atoms and complex displacements (Å, the largest of length 1)."""

    atoms: Atoms
    displacements: NDArray[np.complex128]  # (n, 3)
    repeat: tuple[int, int, int]
    commensurate: bool  # the wave fits the drawn supercell

    def frame(self, phase: float, amplitude: float = 0.3) -> Atoms:
        """The atoms at ``phase`` (radians, 2π a period); the largest amplitude is in Å."""
        out: Atoms = self.atoms.copy()
        out.positions += amplitude * np.real(self.displacements * np.exp(-1j * phase))
        return out


def _repeat(q: NDArray[np.float64], pbc: tuple[bool, ...], nat: int) -> tuple[list[int], bool]:
    repeat, fits = [1, 1, 1], True
    for i in range(3):
        if not pbc[i] or abs(q[i] - round(q[i])) < 1e-4:
            continue
        whole = [n for n in range(2, MAX_REPEAT + 1) if abs(n * q[i] - round(n * q[i])) < 1e-3]
        repeat[i] = whole[0] if whole else MAX_REPEAT
        fits = fits and bool(whole)
    while max(repeat) > 1 and nat * int(np.prod(repeat)) > MAX_ATOMS:
        repeat[int(np.argmax(repeat))] -= 1
        fits = False
    return repeat, fits


def mode_animation(structure: Structure, q: ArrayLike, displacements: ArrayLike) -> ModeAnimation:
    """The mode with ``displacements`` (nat, 3; complex) at ``q`` (crystal coordinates). The wave
    is u(R) = u·exp(2πi q·R) with R a lattice vector, as matdyn.x writes its displacements."""
    q = np.asarray(q, float)
    u = np.asarray(displacements, complex)
    if u.shape != (structure.nat, 3):
        raise ValueError(f"{structure.nat} atoms, but displacements of shape {u.shape}.")
    pbc = tuple(bool(p) for p in structure.pbc)
    repeat, fits = _repeat(q, pbc, structure.nat)
    cells = np.array(list(itertools.product(*(range(n) for n in repeat))), float)
    cell = np.asarray(structure.cell, float)
    positions = (np.asarray(structure.positions)[None] + (cells @ cell)[:, None]).reshape(-1, 3)
    waves = (u[None] * np.exp(2j * np.pi * (cells @ q))[:, None, None]).reshape(-1, 3)
    largest = float(np.sqrt((np.abs(u) ** 2).sum(axis=1)).max())
    if largest > 0:
        waves = waves / largest
    atoms = Atoms(
        numbers=np.tile(np.asarray(structure.numbers), len(cells)),
        positions=positions,
        cell=cell * np.array(repeat)[:, None],
        pbc=pbc,
    )
    return ModeAnimation(atoms, waves, (repeat[0], repeat[1], repeat[2]), fits)


__all__ = ["ModeAnimation", "mode_animation"]
