# SPDX-License-Identifier: GPL-3.0-or-later
"""Structure set-up helpers: magnetic orderings (ferro, antiferro by layer or by sublattice),
constraints for relaxations (fix a slab's bottom, fix all but a selection), the 3D view's
editing tools (add an atom, move atoms), and the cell deformations of scans (strain, volume).

Every helper returns a new :class:`Structure` (provenance: the input), and raises
:class:`~pwgui.errors.StructureError` with a suggestion when the request cannot be met.
Moments are in μB; sites are 0-based indices.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections import deque
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pwgui.core.qe.validate import Issue
from pwgui.core.structure.model import Structure
from pwgui.errors import StructureError

#: elements that are usually magnetic in their compounds and pure phases
MAGNETIC_ELEMENTS = ("Cr", "Mn", "Fe", "Co", "Ni")
#: atoms closer than this (Å, along the stacking direction) are in the same layer
LAYER_TOLERANCE = 0.3
#: a gap at least this wide (Å) between layers is vacuum: no coupling across it
VACUUM_GAP = 5.0
#: neighbours within (1 + this) × the shortest distance form the sublattice network
NEIGHBOUR_TOLERANCE = 0.05
_AXES = "abc"
#: atoms closer than this (Å) overlap: an added or moved atom this close gets a warning
MIN_DISTANCE = 0.5


def _derived(original: Structure, new: Structure, op: str) -> Structure:
    """``new`` with one provenance step from ``original`` (helpers chain several edits)."""
    if new.id == original.id:
        return original
    return dataclasses.replace(new, provenance={"parent": original.id, "op": op})


def magnetic_sites(structure: Structure, indices: Sequence[int] | None = None) -> list[int]:
    """The sites a magnetic helper acts on: ``indices`` when given (non-empty); otherwise the
    atoms of usually magnetic elements (Cr, Mn, Fe, Co, Ni); otherwise every atom."""
    if indices:
        return structure.site_indices(indices)
    symbols = structure.symbols
    sites = [i for i, s in enumerate(symbols) if s in MAGNETIC_ELEMENTS]
    return sites or list(range(structure.nat))


def _with_moments(structure: Structure, moments: dict[int, float], op: str) -> Structure:
    """Set these site moments (others keep theirs, 0 if none) and relabel the kinds of the
    touched elements from the moments."""
    values = np.zeros(structure.nat) if structure.magmoms is None else structure.magmoms.copy()
    for i, m in moments.items():
        values[i] = m
    elements = list(dict.fromkeys(structure.symbols[i] for i in moments))
    out = structure.with_magmoms(values.tolist()).with_kinds_from_magmoms(elements=elements)
    return _derived(structure, out, op)


def set_ferromagnetic(
    structure: Structure, moment: float, indices: Sequence[int] | None = None
) -> Structure:
    """Every chosen site (see :func:`magnetic_sites`) gets ``moment``; their elements go back
    to one kind each."""
    sites = magnetic_sites(structure, indices)
    return _with_moments(structure, dict.fromkeys(sites, float(moment)), "ferromagnetic")


def set_moment(structure: Structure, indices: Sequence[int], moment: float) -> Structure:
    """Give the sites ``indices`` this moment. Kinds change only where they must: an element
    is relabelled from its moments when one of its kinds would otherwise carry two moments
    (so hand-made kinds, e.g. for different U values, survive unrelated edits)."""
    sites = structure.site_indices(indices)
    values = np.zeros(structure.nat) if structure.magmoms is None else structure.magmoms.copy()
    values[sites] = float(moment)
    out = structure.with_magmoms(values.tolist())
    symbols = out.symbols
    clashing: list[str] = []
    for kind in dict.fromkeys(out.kinds[i] for i in sites):
        moments = [float(values[i]) for i, k in enumerate(out.kinds) if k == kind]
        if max(moments) - min(moments) > 1e-6:
            clashing.append(symbols[out.kinds.index(kind)])
    if clashing:
        out = out.with_kinds_from_magmoms(elements=list(dict.fromkeys(clashing)))
    if not np.any(values):
        out = dataclasses.replace(out, magmoms=None)
    n = len(sites)
    what = f"atom {sites[0] + 1}" if n == 1 else f"{n} atoms"
    return _derived(structure, out, f"set_moment:{what}")


def set_nonmagnetic(structure: Structure) -> Structure:
    """No initial moments; elements that were split into kinds by moment are merged again."""
    if structure.magmoms is None:
        return structure
    merged = structure.with_magmoms([0.0] * structure.nat).with_kinds_from_magmoms()
    return _derived(structure, dataclasses.replace(merged, magmoms=None), "nonmagnetic")


def _layers(heights: np.ndarray, period: float | None) -> list[list[int]]:
    """Group site heights (Å) into layers, bottom to top. With a period (periodic stacking)
    the heights wrap, and the bottom layer is the one above the widest gap."""
    order = np.argsort(heights)
    groups: list[list[int]] = [[int(order[0])]]
    for a, b in itertools.pairwise(order):
        if heights[b] - heights[a] > LAYER_TOLERANCE:
            groups.append([])
        groups[-1].append(int(b))
    if period is None or len(groups) == 1:
        return groups
    top = [heights[g].max() for g in groups]
    bottom = [heights[g].min() for g in groups]
    wrap = bottom[0] + period - top[-1]
    if wrap <= LAYER_TOLERANCE:  # the first and last group are one layer across the boundary
        groups[0] = groups.pop() + groups[0]
        top, bottom = top[:-1], bottom[:-1]
        wrap = float("inf")
    if len(groups) == 1:
        return groups
    gaps = [bottom[k + 1] - top[k] for k in range(len(groups) - 1)]
    if wrap >= max(gaps) - 1e-6:  # ties keep the natural order: bottom = lowest layer
        return groups
    start = int(np.argmax(gaps)) + 1
    return groups[start:] + groups[:start]


def set_antiferromagnetic_layers(
    structure: Structure,
    moment: float,
    indices: Sequence[int] | None = None,
    axis: int = 2,
) -> Structure:
    """Layered (A-type) antiferromagnet: the chosen sites are grouped into layers along the
    lattice vector ``axis`` (0, 1, 2 = a, b, c) and the layers alternate +moment, −moment from
    the bottom up. Layers are planes of the lattice, so their height is measured along the
    normal to the other two vectors."""
    sites = magnetic_sites(structure, indices)
    if axis not in (0, 1, 2):
        raise StructureError(f"axis must be 0, 1 or 2 (a, b, c), not {axis}.")
    reciprocal = np.linalg.inv(structure.cell).T  # rows b_i with a_i · b_j = δ_ij
    spacing = 1.0 / float(np.linalg.norm(reciprocal[axis]))  # Å between equivalent planes
    frac = structure.scaled_positions[sites, axis]
    periodic = structure.pbc[axis]
    heights = (frac % 1.0 if periodic else frac) * spacing
    layers = _layers(heights, spacing if periodic else None)
    if len(layers) < 2:
        raise StructureError(
            f"The chosen atoms form a single layer along {_AXES[axis]}, so they cannot "
            f"alternate. Choose another axis, or double the cell along {_AXES[axis]}."
        )
    if periodic and len(layers) % 2:
        gap = (float(np.min(heights[layers[0]])) - float(np.max(heights[layers[-1]]))) % spacing
        if gap < VACUUM_GAP:
            raise StructureError(
                f"The chosen atoms form {len(layers)} layers along {_AXES[axis]}: an odd number "
                "cannot alternate across the periodic boundary. Double the cell along "
                f"{_AXES[axis]} (a 1×1×2-type supercell) first."
            )
    moments: dict[int, float] = {}
    for k, layer in enumerate(layers):
        for local in layer:
            moments[sites[local]] = float(moment) if k % 2 == 0 else -float(moment)
    return _with_moments(structure, moments, f"afm_layers:{_AXES[axis]}")


def set_antiferromagnetic_sublattice(
    structure: Structure, moment: float, indices: Sequence[int] | None = None
) -> Structure:
    """Checkerboard (G-type) antiferromagnet: nearest neighbours among the chosen sites get
    opposite moments. Needs a network without odd rings in this cell (bcc with two atoms,
    rock-salt cation sites in a suitable supercell, …): one-atom cells, fcc and triangular
    networks are frustrated and refused."""
    from ase import Atoms
    from ase.neighborlist import neighbor_list

    sites = magnetic_sites(structure, indices)
    atoms = Atoms(
        numbers=structure.numbers[sites],
        positions=structure.positions[sites],
        cell=structure.cell,
        pbc=structure.pbc,
    )
    longest = float(np.max(np.linalg.norm(structure.cell, axis=1)))
    reach = 6.0
    i, j, d = neighbor_list("ijd", atoms, reach)
    while len(d) == 0 and reach < 2 * longest:  # sparse choice: look further
        reach *= 1.5
        i, j, d = neighbor_list("ijd", atoms, reach)
    if len(d) == 0:
        raise StructureError(
            "The chosen atoms have no neighbours among themselves, so there is no sublattice "
            "to alternate. Choose more atoms or use 'by layer'."
        )
    nearest = (1 + NEIGHBOUR_TOLERANCE) * float(d.min())
    bonds = [(int(a), int(b)) for a, b, dist in zip(i, j, d, strict=True) if dist <= nearest]
    neighbours: dict[int, list[int]] = {k: [] for k in range(len(sites))}
    for a, b in bonds:
        neighbours[a].append(b)
    sign: dict[int, int] = {}
    for start in range(len(sites)):
        if start in sign:
            continue
        sign[start] = 1
        queue = deque([start])
        while queue:
            a = queue.popleft()
            for b in neighbours[a]:
                if b not in sign:
                    sign[b] = -sign[a]
                    queue.append(b)
                elif sign[b] == sign[a]:
                    raise StructureError(
                        "The nearest neighbours of the chosen atoms form odd rings in this cell "
                        "(e.g. a one-atom cell, an fcc or a triangular network), so no "
                        "checkerboard order fits. Build a supercell first, or use 'by layer'."
                    )
    moments = {sites[k]: sign[k] * float(moment) for k in range(len(sites))}
    return _with_moments(structure, moments, "afm_sublattice")


def fix_below(structure: Structure, height: float) -> Structure:
    """Freeze every atom whose Cartesian z is below ``height`` (Å), and free all the others:
    the usual set-up for a slab whose bottom layers stay bulk-like."""
    below = structure.positions[:, 2] < height
    if not below.any():
        raise StructureError(
            f"No atom is below z = {height:g} Å (the lowest is at "
            f"{float(np.min(structure.positions[:, 2])):.3f} Å). Choose a higher value."
        )
    fixed = np.repeat(below[:, None], 3, axis=1)
    return _derived(structure, structure.with_fixed(fixed), f"fix_below:{height:g}")


def fix_all_but(structure: Structure, indices: Sequence[int]) -> Structure:
    """Free the sites ``indices`` and freeze every other atom."""
    sites = structure.site_indices(indices)
    if not sites:
        raise StructureError("Select the atoms that may move first.")
    fixed = np.ones((structure.nat, 3), dtype=bool)
    fixed[sites] = False
    return _derived(structure, structure.with_fixed(fixed), "fix_all_but")


def set_fixed(structure: Structure, indices: Sequence[int], fixed: bool) -> Structure:
    """Freeze (``fixed``) or free all three components of the sites ``indices``."""
    sites = structure.site_indices(indices)
    assert structure.fixed is not None
    values = structure.fixed.copy()
    values[sites] = fixed
    return structure.with_fixed(values)


# ============================================================================ adding, moving
def cartesian(
    structure: Structure, position: ArrayLike, fractional: bool = False
) -> NDArray[np.float64]:
    """``position`` in Å: fractional coordinates are converted with the structure's cell."""
    vector = np.asarray(position, dtype=float).reshape(3)
    return vector @ structure.cell if fractional else vector


def add_atom(
    structure: Structure,
    element: str,
    position: ArrayLike,
    fractional: bool = False,
    near: int | None = None,
) -> Structure:
    """``structure`` with one more atom of ``element`` at ``position`` (Å, or fractional);
    with ``near`` (an atom's index), ``position`` is an offset from that atom."""
    where = cartesian(structure, position, fractional)
    if near is not None:
        (site,) = structure.site_indices([near])
        where = structure.positions[site] + where
    return structure.with_atoms_added([element], [where])


def translate(
    structure: Structure, indices: Sequence[int], vector: ArrayLike, fractional: bool = False
) -> Structure:
    """``structure`` with the atoms ``indices`` moved by ``vector`` (Å, or fractional)."""
    sites = structure.site_indices(indices)
    if not sites:
        raise StructureError("Select the atoms to move first.")
    shift = cartesian(structure, vector, fractional)
    positions = structure.positions.copy()
    positions[sites] += shift
    return structure.with_positions(positions)


def set_position(
    structure: Structure, index: int, position: ArrayLike, fractional: bool = False
) -> Structure:
    """``structure`` with atom ``index`` at ``position`` (Å, or fractional)."""
    (site,) = structure.site_indices([index])
    positions = structure.positions.copy()
    positions[site] = cartesian(structure, position, fractional)
    return structure.with_positions(positions)


def closest_atoms(structure: Structure, indices: Sequence[int]) -> list[tuple[int, int, float]]:
    """For each atom in ``indices``: (atom, its closest other atom, distance in Å), periodic
    images included (an atom's own images count: a tiny cell is an overlap too)."""
    from ase.geometry import get_distances

    sites = structure.site_indices(indices)
    result = []
    for i in sites:
        _, dist = get_distances(
            structure.positions[i].reshape(1, 3),
            structure.positions,
            cell=structure.cell,
            pbc=structure.pbc,
        )
        d = dist[0].copy()
        d[i] = np.inf
        own = _shortest_lattice_vector(structure)
        j = int(np.argmin(d))
        if own < d[j]:
            result.append((i, i, own))
        elif np.isfinite(d[j]):
            result.append((i, j, float(d[j])))
    return result


def _shortest_lattice_vector(structure: Structure) -> float:
    periodic = [structure.cell[k] for k in range(3) if structure.pbc[k]]
    if not periodic:
        return float("inf")
    best = float("inf")
    for coefficients in itertools.product((-1, 0, 1), repeat=len(periodic)):
        if any(coefficients):
            vector = sum(c * v for c, v in zip(coefficients, periodic, strict=True))
            best = min(best, float(np.linalg.norm(vector)))
    return best


def placement_issues(structure: Structure, indices: Sequence[int]) -> list[Issue]:
    """Warnings for the atoms ``indices`` (just added or moved) that overlap another atom."""
    issues = []
    symbols = structure.symbols
    for i, j, distance in closest_atoms(structure, indices):
        if distance >= MIN_DISTANCE:
            continue
        other = "its own periodic image" if i == j else f"{symbols[j]}{j + 1}"
        issues.append(
            Issue(
                "warning",
                "edit.overlap",
                f"{symbols[i]}{i + 1} is {distance:.2f} Å from {other}: atoms this close "
                "overlap. Check the position.",
                "position",
            )
        )
    return issues


#: the largest strain component a deformation accepts: scans use about 1 %
MAX_STRAIN = 0.2


def voigt_strain(voigt: ArrayLike) -> NDArray[np.float64]:
    """The symmetric 3×3 strain of a Voigt vector (e1…e6 = xx, yy, zz, 2yz, 2xz, 2xy: shear
    components are engineering strains, as in elastic-constant tables)."""
    e = [float(x) for x in np.ravel(np.asarray(voigt, dtype=float))]
    if len(e) != 6:
        raise StructureError(f"A Voigt strain has 6 components, not {len(e)}.")
    return np.array(
        [[e[0], e[5] / 2, e[4] / 2], [e[5] / 2, e[1], e[3] / 2], [e[4] / 2, e[3] / 2, e[2]]]
    )


def strained(structure: Structure, strain: ArrayLike) -> Structure:
    """The structure with every lattice vector a deformed to (1 + ε)·a and the atoms at the
    same fractional positions. ``strain`` is a symmetric 3×3 tensor (or a Voigt 6-vector)."""
    eps = np.asarray(strain, dtype=float)
    if eps.shape == (6,):
        eps = voigt_strain(eps)
    if eps.shape != (3, 3) or not np.all(np.isfinite(eps)):
        raise StructureError("A strain is a 3×3 tensor or a Voigt 6-vector of numbers.")
    if not np.allclose(eps, eps.T, atol=1e-12):
        raise StructureError("A strain must be symmetric (a rotation is not a deformation).")
    if np.abs(eps).max() > MAX_STRAIN:
        raise StructureError(
            f"Strain components up to {MAX_STRAIN:g} are accepted; this one has "
            f"{np.abs(eps).max():g}. Scans use about 0.01."
        )
    deform = np.eye(3) + eps
    cell = structure.cell @ deform.T
    positions = structure.scaled_positions @ cell
    return structure.replace(op="strain", cell=cell, positions=positions)


def volume_scaled(structure: Structure, factor: float) -> Structure:
    """The structure with its volume times ``factor`` (cell scaled evenly, atoms at the same
    fractional positions)."""
    factor = float(factor)
    if not (1 - MAX_STRAIN) ** 3 <= factor <= (1 + MAX_STRAIN) ** 3:
        raise StructureError(
            f"A volume factor between {(1 - MAX_STRAIN) ** 3:.2f} and "
            f"{(1 + MAX_STRAIN) ** 3:.2f} is accepted, not {factor:g}."
        )
    scale = factor ** (1 / 3)
    return structure.replace(
        op=f"scale_volume:{factor:g}",
        cell=structure.cell * scale,
        positions=structure.positions * scale,
    )


__all__ = [
    "MAGNETIC_ELEMENTS",
    "MAX_STRAIN",
    "MIN_DISTANCE",
    "add_atom",
    "cartesian",
    "closest_atoms",
    "fix_all_but",
    "fix_below",
    "magnetic_sites",
    "placement_issues",
    "set_antiferromagnetic_layers",
    "set_antiferromagnetic_sublattice",
    "set_ferromagnetic",
    "set_fixed",
    "set_moment",
    "set_nonmagnetic",
    "set_position",
    "strained",
    "translate",
    "voigt_strain",
    "volume_scaled",
]
