# SPDX-License-Identifier: GPL-3.0-or-later
"""What an exciton is made of (M6 WP14): ypp's inputs and results for one state of a finished BSE
run (:mod:`pwgui.core.qe.bse`), its weights on bands and k-points and its wavefunction.

Facts checked with ypp 5.3.0:

- States closer than ``Degen_step`` are averaged, and each gets the same file. The weights sum to
  the number of states averaged.
- The wavefunction is |ψ(r_e, r_h)|² for a hole held at ``Hole`` (bohr, Cartesian, **not
  negative**). ypp moves it to the nearest point of its grid, in the central one of the cells it
  draws. The cube has it as an atom with Z = −1, and ends with comments.
- Spin-polarized runs have one more column, the pair's spin (1 or −1), before the weight.
- The number of cells must be odd (ypp corrects it), and the function repeats itself after as many
  cells as the BSE has k-points along that axis.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe import bse
from pwgui.core.qe.post_out import PostOutputError, VolumeData, read_cube
from pwgui.core.structure.model import Structure
from pwgui.units import BOHR_ANG

#: states this close count as one (eV): coarse meshes split degenerate ones by some meV
DEGENERATE_EV = 0.01
#: plane waves of the plot: a grid of about 0.35 Å; fewer if the cells need more points
CUTOFF_RY = 25.0
MAX_POINTS = 3_000_000
#: where the hole goes unless told otherwise: this far from an atom (Å)
HOLE_DISTANCE_ANG = 0.5
#: |ψ|² per grid point of a cell, summed over its points (of order 1), below which the hole sits
#: where the valence states vanish
MIN_AMPLITUDE = 1e-3


class ExcitonError(bse.BseError):
    """An exciton that cannot be computed or read."""


# ====================================================================== inputs
def _common(kind: str, state: int) -> list[str]:
    return [
        "excitons",
        kind,
        f'States= "{state} - {state}"',
        "BSQindex= 1",
        f"Degen_Step= {DEGENERATE_EV:g} eV",
    ]


def weights_text(state: int) -> str:
    """ypp's input for the electron-hole pairs of ``state`` (1-based, by energy)."""
    return "\n".join([*_common("amplitude", state), "Weight_treshold= 0.0"]) + "\n"


def cells_for(mesh: Sequence[int]) -> tuple[int, int, int]:
    """Cells to draw: the wavefunction's whole period, or one more where that is even."""
    a, b, c = (n if n % 2 else n + 1 for n in mesh)
    return a, b, c


def cutoff_ry(structure: Structure, cells: Sequence[int], ecutwfc_ry: float) -> float:
    """Of the plane waves drawn, so that the grid has at most about :data:`MAX_POINTS` points."""
    cutoff = min(CUTOFF_RY, ecutwfc_ry)
    lengths = np.linalg.norm(np.asarray(structure.cell), axis=1) / BOHR_ANG
    points = math.prod(
        float(n) * (math.sqrt(cutoff) * float(a) / math.pi + 1)
        for n, a in zip(cells, lengths, strict=True)
    )
    return float(round(cutoff * min(1.0, float(MAX_POINTS / points) ** (2 / 3)), 2))


def hole_position(structure: Structure, atom: int, distance: float) -> tuple[float, float, float]:
    """``distance`` Å from an atom (0-based) towards its nearest neighbour (Å, Cartesian). On an
    atom itself p states vanish, and pseudo-wavefunctions are small."""
    positions, cell = np.asarray(structure.positions), np.asarray(structure.cell)
    if not 0 <= atom < len(positions):
        raise ExcitonError(f"There is no atom {atom + 1}.")
    ranges = [(-1, 0, 1) if periodic else (0,) for periodic in structure.pbc]
    shifts = np.array(list(itertools.product(*ranges)), float) @ cell
    vectors = (positions[None] + shifts[:, None] - positions[atom]).reshape(-1, 3)
    lengths = np.linalg.norm(vectors, axis=1)
    lengths[lengths < 1e-6] = np.inf
    nearest = int(np.argmin(lengths))
    here = positions[atom]
    if np.isfinite(lengths[nearest]):
        here = here + distance * vectors[nearest] / lengths[nearest]
    return float(here[0]), float(here[1]), float(here[2])


def positive_image(structure: Structure, position: Sequence[float]) -> NDArray[np.float64]:
    """The nearest image of ``position`` (Å) without a negative coordinate."""
    shifts = np.array(list(itertools.product(range(-4, 5), repeat=3)), float)
    images = np.asarray(position, float) + shifts @ np.asarray(structure.cell)
    images = images[(images > -1e-9).all(axis=1)]
    if not len(images):
        raise ExcitonError("No image of the hole has positive coordinates, as ypp needs.")
    best = images[int(np.argmin(np.linalg.norm(images, axis=1)))]
    return np.asarray(np.maximum(best, 0.0))


def wavefunction_text(
    structure: Structure,
    state: int,
    hole: Sequence[float],
    mesh: Sequence[int],
    ecutwfc_ry: float,
) -> str:
    """ypp's input for the electron around a hole held at ``hole`` (Å, Cartesian)."""
    cells = cells_for(mesh)
    x, y, z = positive_image(structure, hole) / BOHR_ANG
    lines = [
        *_common("wavefunction", state),
        'Format= "c"',
        'Direction= "123"',
        f"FFTGvecs= {cutoff_ry(structure, cells, ecutwfc_ry):g} Ry",
        "% Cells",
        " " + " | ".join(str(n) for n in cells) + " |",
        "%",
        "% Hole",
        f" {x:.6f} | {y:.6f} | {z:.6f} |",
        "%",
    ]
    return "\n".join(lines) + "\n"


# ====================================================================== results
@dataclass(frozen=True, eq=False)
class PairWeights:
    """Shares of an exciton (they sum to 1) by k-point and pair of bands: one entry per irreducible
    k-point, summed over its star. Sorted, the largest first."""

    kpoint: NDArray[np.int_]  # index of the irreducible point, 0-based
    valence: NDArray[np.int_]  # bands, 1-based
    conduction: NDArray[np.int_]
    share: NDArray[np.float64]
    spin: NDArray[np.int_] | None = None  # 0 up, 1 down; None without spin polarization

    def by_band(self, conduction: bool, spin: int = 0) -> dict[tuple[int, int], float]:
        """(k-point, band) → share, of the electron or of the hole, of one spin."""
        bands = self.conduction if conduction else self.valence
        out: dict[tuple[int, int], float] = {}
        spins = self.spin if self.spin is not None else np.zeros(len(bands), int)
        for k, band, share, s in zip(self.kpoint, bands, self.share, spins, strict=True):
            if s != spin:
                continue
            key = (int(k), int(band))
            out[key] = out.get(key, 0.0) + float(share)
        return out

    def by_kpoint(self) -> dict[int, float]:
        out: dict[int, float] = {}
        for k, share in zip(self.kpoint, self.share, strict=True):
            out[int(k)] = out.get(int(k), 0.0) + float(share)
        return out


def read_weights(path: Path) -> PairWeights:
    """``o-….exc_qpt1_weights_at_<state>``."""
    lines = path.read_text(errors="replace").splitlines()
    polarized = any(line.startswith("#") and "Band_V" in line and "Spin" in line for line in lines)
    rows = bse.read_rows(path, 8 if polarized else 7)
    weights = rows[:, -1]
    total = float(weights.sum())
    if total <= 0:
        raise ExcitonError(f"{path}: every weight is zero.")
    spins = np.where(rows[:, 6] > 0, 0, 1) if polarized else np.zeros(len(rows), int)
    table = np.column_stack([rows[:, [2, 0, 1]].astype(int), spins])
    keys, inverse = np.unique(table, axis=0, return_inverse=True)
    shares = np.bincount(np.ravel(inverse), weights=weights) / total
    order = np.argsort(-shares, kind="stable")
    keys = keys[order]
    return PairWeights(
        keys[:, 0] - 1, keys[:, 1], keys[:, 2], shares[order], keys[:, 3] if polarized else None
    )


@dataclass(frozen=True, eq=False)
class Wavefunction:
    """Where the electron is when the hole is at ``hole`` (Å). ``volume`` covers ``cells`` cells and
    is scaled to a maximum of 1."""

    volume: VolumeData
    hole: NDArray[np.float64]
    cells: tuple[int, int, int]
    distance_ang: float  # mean distance between electron and hole
    #: that distance relative to an electron spread evenly over the cells of the k-mesh's
    #: supercell (1: the hole does not hold it); None with one k-point
    spread: float | None
    node: bool  # the hole sits where the valence states vanish
    path: Path


def read_wavefunction(path: Path, mesh: Sequence[int]) -> Wavefunction:
    try:
        cube = read_cube(path)
    except PostOutputError as exc:
        raise ExcitonError(str(exc)) from None
    marks = cube.numbers < 0
    top = float(np.max(cube.values))
    if marks.sum() != 1 or not np.isfinite(top) or top <= 0:
        raise ExcitonError(f"{path}: not an exciton's wavefunction.")
    cells = cells_for(mesh)
    hole = cube.positions[marks][0]
    per_cell = cube.values.size / math.prod(cells)
    mean, even = _distances(cube, hole, mesh, cells)
    spread = mean / even if math.prod(mesh) > 1 else None
    volume = VolumeData(
        cube.values / top,
        cube.cell,
        cube.origin,
        cube.numbers[~marks],
        cube.positions[~marks],
        "unknown",
        "",
        cube.comment,
    )
    node = top * per_cell < MIN_AMPLITUDE
    return Wavefunction(volume, hole, cells, mean, spread, node, path)


def _distances(
    cube: VolumeData, hole: NDArray[np.float64], mesh: Sequence[int], cells: Sequence[int]
) -> tuple[float, float]:
    """Mean distance from the hole of |ψ|² over one period, and of the same function averaged over
    the period's cells: an electron that the hole does not hold."""
    n = [s // c * m for s, c, m in zip(cube.shape, cells, mesh, strict=True)]
    period = cube.cell * (np.asarray(mesh) / np.asarray(cells))[:, None]
    values = cube.values[: n[0], : n[1], : n[2]]
    split = [x for count, m in zip(n, mesh, strict=True) for x in (m, count // m)]
    even = np.tile(values.reshape(split).mean(axis=(0, 2, 4)), tuple(mesh))
    # every s-th point is enough for a mean
    stride = max(1, math.ceil((math.prod(n) / 40_000) ** (1 / 3)))
    axes = [np.arange(0, count, stride) for count in n]
    fractions = np.stack(
        np.meshgrid(*(a / count for a, count in zip(axes, n, strict=True)), indexing="ij"), -1
    ).reshape(-1, 3)
    offsets = fractions - np.linalg.solve(period.T, hole - cube.origin)
    offsets -= np.round(offsets)
    nearest = np.full(len(offsets), np.inf)
    for shift in itertools.product((-1, 0, 1), repeat=3):  # skewed cells: the nearest image
        nearest = np.minimum(nearest, np.linalg.norm((offsets + shift) @ period, axis=1))
    chosen = np.ix_(*axes)
    return (
        float(np.average(nearest, weights=values[chosen].ravel())),
        float(np.average(nearest, weights=even[chosen].ravel())),
    )


__all__ = [
    "DEGENERATE_EV",
    "HOLE_DISTANCE_ANG",
    "ExcitonError",
    "PairWeights",
    "Wavefunction",
    "cells_for",
    "cutoff_ry",
    "hole_position",
    "positive_image",
    "read_wavefunction",
    "read_weights",
    "wavefunction_text",
    "weights_text",
]
