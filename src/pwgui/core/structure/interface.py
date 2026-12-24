# SPDX-License-Identifier: GPL-3.0-or-later
"""Interfaces of two slabs or layers (M7 WP6): cells that fit both surfaces, and the film stacked
on the substrate in one of them.

- A **match** is a supercell of each surface with almost the same shape. The deformation that takes
  the film's onto the substrate's is a rotation (the *twist*) and a strain; both principal strains
  must be within ``max_strain``. This is the search of Zur and McGill (J. Appl. Phys. 55, 378
  (1984)) over all supercells up to ``max_area``.
- Matches that a symmetry of the slabs maps onto each other are listed once, and so are the
  supercells of a smaller match.
- The film's lattice, the substrate's, or half of each takes the strain (``strained``). Heights do
  not change: relaxing the atoms does that.
- The result has the frame of PWGui's slabs: a along x, b in the xy plane, c along z, centred.
  The substrate's atoms come first.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from ase.data import covalent_radii
from numpy.typing import NDArray

from pwgui.core.qe.validate import Issue
from pwgui.core.structure.model import Structure
from pwgui.core.structure.surface import BULK_GAP, DEFAULT_VACUUM, LARGE_SLAB, MIN_VACUUM
from pwgui.errors import StructureError

Strained = Literal["film", "substrate", "both"]
DEFAULT_MAX_AREA = 150.0
DEFAULT_MAX_STRAIN = 0.03
#: larger searches take minutes, and no DFT run follows
AREA_LIMIT = 1000.0
#: beyond this a "match" is another material
STRAIN_LIMIT = 0.15
#: a strain that changes most properties noticeably (warning)
LARGE_STRAIN = 0.05
MAX_MATCHES = 100
#: atoms of the two slabs closer than this times the sum of their covalent radii: warning
CLOSE_CONTACT = 0.75
#: smallest automatic distance (Å) between the slabs' facing layers
MIN_DISTANCE = 0.5

Array = NDArray[np.float64]


@dataclass(frozen=True)
class InterfaceSpec:
    """How to join two slabs. ``match`` is an index into :func:`find_matches`; ``distance`` (Å,
    None: atoms in covalent contact) is between the facing layers; ``shift`` moves the film, in
    fractions of the substrate's surface vectors; ``flip`` turns the film upside down.
    ``superlattice`` has no vacuum: the film also touches the next substrate."""

    match: int = 0
    max_area: float = DEFAULT_MAX_AREA
    max_strain: float = DEFAULT_MAX_STRAIN
    strained: Strained = "film"
    distance: float | None = None
    shift: tuple[float, float] = (0.0, 0.0)
    flip: bool = False
    vacuum: float = DEFAULT_VACUUM
    superlattice: bool = False


@dataclass(frozen=True)
class Match:
    """Supercells of both surfaces that fit. The rows of ``substrate`` and ``film`` are the common
    cell's vectors in units of each surface's own."""

    index: int
    substrate: tuple[tuple[int, int], tuple[int, int]]
    film: tuple[tuple[int, int], tuple[int, int]]
    area: float  # Å², of the substrate's supercell
    strains: tuple[float, float]  # principal strains of the film if it takes all
    twist: float  # degrees, folded by the slabs' symmetries
    nat: int

    @property
    def strain(self) -> float:
        """The larger principal strain (absolute)."""
        return max(abs(s) for s in self.strains)

    @property
    def description(self) -> str:
        low, high = (f"{100 * s:+.2f}" for s in self.strains)
        return (
            f"{self.nat} atoms, twist {self.twist:.1f}°, strain {low}/{high} %, {self.area:.1f} Å²"
        )


@dataclass(frozen=True)
class _Plate:
    """A slab with its surface in the xy plane: ``basis`` rows are its surface vectors (the first
    along x), ``xy`` fractions of them, ``z`` heights (Å) above its lowest atom."""

    basis: Array
    xy: Array
    z: Array
    gap: float  # vacuum (Å) along the normal

    @property
    def area(self) -> float:
        return abs(float(np.linalg.det(self.basis)))


def _plate(slab: Structure, flip: bool = False) -> _Plate:
    a, b, c = slab.cell
    normal = np.cross(a, b)
    normal /= np.linalg.norm(normal)
    x = a / np.linalg.norm(a)
    y = np.cross(normal, x)
    basis = np.array([[a @ x, a @ y], [b @ x, b @ y]])
    # the slab may cross the cell's boundary: start above its widest gap
    frac = slab.scaled_positions[:, 2] % 1.0
    order = np.sort(frac)
    gaps = np.diff(np.concatenate([order, [order[0] + 1.0]]))
    widest = int(np.argmax(gaps))
    start = order[(widest + 1) % len(order)]
    up = (frac - start) % 1.0
    up[np.isclose(up, 1.0, atol=1e-9)] = 0.0
    scaled = np.column_stack([slab.scaled_positions[:, :2], up])
    positions = scaled @ slab.cell
    z = positions @ normal
    xy = np.column_stack([positions @ x, positions @ y])
    if flip:  # half a turn about x; the basis stays right-handed
        z, xy = -z, xy * [1.0, -1.0]
        basis = np.array([basis[0], [-basis[1, 0], basis[1, 1]]])
    gap = float(gaps[widest]) * abs(float(c @ normal))
    return _Plate(basis, xy @ np.linalg.inv(basis), z - np.min(z), gap)


def is_slab(structure: Structure) -> bool:
    """Whether there is vacuum along the third cell vector: a slab, a layer or a sheet."""
    return _plate(structure).gap >= BULK_GAP


# --------------------------------------------------------------------------- symmetry
@dataclass(frozen=True)
class _Symmetry:
    order: int  # of the rotation axis along the normal
    mirror: float | None  # direction (°) of a mirror line, if there is one


def _symmetry(plate: _Plate, numbers: Sequence[int]) -> _Symmetry:
    """The rotations and mirrors of a slab that keep its top on top."""
    import spglib

    height = float(np.max(plate.z)) + 20.0
    cell = np.zeros((3, 3))
    cell[:2, :2] = plate.basis
    cell[2, 2] = height
    points = np.column_stack([plate.xy, (plate.z + 5.0) / height])
    crystal: Any = (cell, points, list(numbers))
    data = spglib.get_symmetry(crystal, symprec=1e-3)
    if data is None:
        return _Symmetry(1, None)
    turns: set[int] = set()
    mirror = None
    to = np.linalg.inv(plate.basis).T
    for r in data["rotations"]:
        if r[2, 2] != 1:
            continue
        w = plate.basis.T @ r[:2, :2] @ to
        angle = math.degrees(math.atan2(w[1, 0], w[0, 0]))
        if np.linalg.det(w) > 0:
            turns.add(round(angle) % 360)
        elif mirror is None:
            mirror = angle / 2
    return _Symmetry(max(len(turns), 1), mirror)


def _fold(twist: Array, substrate: _Symmetry, film: _Symmetry) -> Array:
    """Twists (°) as the smallest one that gives the same interface."""
    step = 360.0 / math.lcm(substrate.order, film.order)
    folded = twist % step
    if substrate.mirror is not None and film.mirror is not None:
        # a mirror image of the interface: the film's line at f + t goes to 2s − (f + t)
        folded = np.minimum(folded, (2 * (substrate.mirror - film.mirror) - twist) % step)
    folded = np.where(step - folded < 5e-3, 0.0, folded)
    return np.asarray(folded, dtype=float)


# --------------------------------------------------------------------------- matching
def _supercells(basis: Array, max_area: float) -> tuple[NDArray[np.int64], Array]:
    """Every supercell of a surface up to ``max_area``: (integer matrices, cells), each with its
    shortest vectors."""
    largest = int(max_area / abs(np.linalg.det(basis)) + 1e-9)
    found = [
        ((p, q), (0, n // p))
        for n in range(1, largest + 1)
        for p in range(1, n + 1)
        if n % p == 0
        for q in range(n // p)
    ]
    if not found:
        return np.zeros((0, 2, 2), dtype=np.int64), np.zeros((0, 2, 2))
    m = np.array(found, dtype=np.int64)
    for _ in range(200):  # Gauss reduction of all at once, keeping their orientation
        cells = m @ basis
        u, v = cells[:, 0], cells[:, 1]
        uu, vv = (u * u).sum(1), (v * v).sum(1)
        swap = vv < uu - 1e-9
        m[swap] = np.stack([m[swap, 1], -m[swap, 0]], axis=1)
        cells = m @ basis
        u, v = cells[:, 0], cells[:, 1]
        k = np.rint((u * v).sum(1) / (u * u).sum(1) - 1e-9).astype(np.int64)
        m[:, 1] -= k[:, None] * m[:, 0]
        if not swap.any() and not k.any():
            break
    cells = m @ basis
    acute = (cells[:, 0] * cells[:, 1]).sum(1) > 1e-9  # 120° rather than 60°, as slabs have
    m[acute] = np.stack([m[acute, 1], -m[acute, 0]], axis=1)
    return m, np.asarray(m @ basis, dtype=float)


#: changes of basis that keep a reduced cell's vectors short: nearly equal lattices can have
#: different reduced cells
_TURNS = np.array(
    [
        ((a, b), (c, d))
        for a, b, c, d in itertools.product((-1, 0, 1), repeat=4)
        if a * d - b * c == 1
    ],
    dtype=np.int64,
)


def _shape(cells: Array) -> Array:
    """Lengths (log) and angle: strained by a little, they change by little."""
    u, v = cells[:, 0], cells[:, 1]
    lu, lv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
    cos = np.clip((u * v).sum(1) / (lu * lv), -1.0, 1.0)
    return np.column_stack([np.log(lu), np.log(lv), np.arccos(cos) / 2.0])


def find_matches(
    substrate: Structure,
    film: Structure,
    max_area: float = DEFAULT_MAX_AREA,
    max_strain: float = DEFAULT_MAX_STRAIN,
    flip: bool = False,
) -> list[Match]:
    """Common cells of the two surfaces, the smallest first (at most ``MAX_MATCHES``)."""
    area = min(100.0, max_area)
    while True:  # small cells first: the larger ones are often not needed
        found = _search(substrate, film, area, max_strain, flip)
        if len(found) >= MAX_MATCHES or area >= max_area:
            return found
        area = min(2 * area, max_area)


def _search(
    substrate: Structure, film: Structure, max_area: float, max_strain: float, flip: bool
) -> list[Match]:
    from scipy.spatial import cKDTree

    below, above = _plate(substrate), _plate(film, flip)
    ms, cs = _supercells(below.basis, max_area)
    mf, _ = _supercells(above.basis, max_area * (1 + max_strain) ** 2)
    if not len(ms) or not len(mf):
        return []
    mf = (_TURNS[None] @ mf[:, None]).reshape(-1, 2, 2)
    cf = mf @ above.basis
    reach = -math.log(1 - max_strain) * 1.05 + 1e-6
    near = cKDTree(_shape(cs)).query_ball_tree(cKDTree(_shape(cf)), reach, p=np.inf)
    i = np.repeat(np.arange(len(near)), [len(n) for n in near])
    j = np.array(list(itertools.chain.from_iterable(near)), dtype=np.int64)
    if not len(j):
        return []
    # row vectors: film @ D = substrate, with D (transposed) the deformation of the film
    d = np.linalg.inv(cf[j]) @ cs[i]
    stretch = np.linalg.svd(d, compute_uv=False)[:, ::-1] - 1.0
    good = np.abs(stretch).max(axis=1) <= max_strain + 1e-9
    i, j, d, stretch = i[good], j[good], d[good], stretch[good]
    twist = np.degrees(np.arctan2(d[:, 0, 1] - d[:, 1, 0], d[:, 0, 0] + d[:, 1, 1]))
    twist = _fold(
        twist,
        _symmetry(below, substrate.numbers.tolist()),
        _symmetry(above, film.numbers.tolist()),
    )
    size = np.abs(np.rint(np.linalg.det(ms[i]))).astype(np.int64)
    worst = np.round(np.abs(stretch).max(axis=1), 6)
    order = np.lexsort((np.arange(len(i)), np.round(twist, 3), worst, size))
    found: list[Match] = []
    seen = np.zeros((0, 3))
    for k in order:
        key = np.array([twist[k] * 1e-2, *stretch[k]])  # 0.01° counts as 1e-4 of strain
        if len(seen) and (np.abs(seen - key).max(axis=1) < 1e-4).any():
            continue  # the same deformation: an equivalent cell or a supercell of a smaller match
        seen = np.vstack([seen, key])
        s, f = ms[i[k]], mf[j[k]]
        found.append(
            Match(
                len(found),
                _rows(s),
                _rows(f),
                float(size[k]) * below.area,
                (float(stretch[k, 0]), float(stretch[k, 1])),
                float(twist[k]),
                int(size[k]) * substrate.nat + round(abs(float(np.linalg.det(f)))) * film.nat,
            )
        )
        if len(found) == MAX_MATCHES:
            break
    return found


def _rows(m: NDArray[np.int64]) -> tuple[tuple[int, int], tuple[int, int]]:
    return (int(m[0, 0]), int(m[0, 1])), (int(m[1, 0]), int(m[1, 1]))


# --------------------------------------------------------------------------- stacking
def _repeat(plate: _Plate, matrix: Array) -> tuple[Array, NDArray[np.int64]]:
    """In-plane fractions of the supercell's atoms, and which atom of the slab each one is."""
    inverse = np.linalg.inv(matrix)
    reach = int(np.abs(matrix).sum())
    points = np.array(list(itertools.product(range(-reach, reach + 1), repeat=2)), dtype=float)
    inside = points @ inverse
    points = points[((inside > -1e-8) & (inside < 1 - 1e-8)).all(axis=1)]
    n = len(plate.xy)
    frac = ((plate.xy[None] + points[:, None]).reshape(-1, 2) @ inverse) % 1.0
    frac[np.isclose(frac, 1.0, atol=1e-9)] = 0.0
    return frac, np.tile(np.arange(n), len(points))


@dataclass(frozen=True)
class _Facing:
    """The atoms of one side of the contact: in-plane fractions, depths (Å) below their slab's
    surface, covalent radii."""

    xy: Array
    depth: Array
    radius: Array


def _contact(cell: Array, below: _Facing, above: _Facing, scale: float = 1.0) -> float:
    """The smallest distance between the facing layers at which no two atoms of the two slabs are
    closer than ``scale`` times the sum of their covalent radii."""
    reach = 2 * float(max(np.max(below.radius), np.max(above.radius))) * scale
    low, high = below.depth < reach, above.depth < reach
    widths = 1.0 / np.linalg.norm(np.linalg.inv(cell), axis=0)
    images = [range(-math.ceil(reach / w) - 1, math.ceil(reach / w) + 2) for w in widths]
    limit = scale * (below.radius[low][:, None] + above.radius[high][None])
    depth = below.depth[low][:, None] + above.depth[high][None]
    apart = above.xy[high][None] - below.xy[low][:, None]
    best = -math.inf
    for shift in itertools.product(*images):
        r2 = (((apart + shift) @ cell) ** 2).sum(-1)
        close = r2 < limit**2
        if close.any():
            best = max(best, float(np.max(np.sqrt((limit**2 - r2)[close]) - depth[close])))
    return best


@dataclass(frozen=True)
class _Stack:
    cell: Array  # the common in-plane cell, first vector along x
    low: Array  # in-plane fractions of the substrate's atoms
    high: Array
    from_low: NDArray[np.int64]
    from_high: NDArray[np.int64]
    distance: float
    second: float  # between the film's top and the next substrate, if they touch
    contact: float  # the distance at which atoms would be in covalent contact
    close: float  # the distance below which they are too close


def _stack(substrate: Structure, film: Structure, spec: InterfaceSpec, match: Match) -> _Stack:
    below, above = _plate(substrate), _plate(film, spec.flip)
    ms, mf = np.array(match.substrate, float), np.array(match.film, float)
    own, other = ms @ below.basis, mf @ above.basis
    d = np.linalg.inv(other) @ own
    u, _, vt = np.linalg.svd(d)
    turned = other @ (u @ vt)  # the film's cell, rotated only
    cell = {"film": own, "substrate": turned, "both": (own + turned) / 2}[spec.strained]
    a, b = cell
    length = float(np.linalg.norm(a))
    cell = np.array([[length, 0.0], [a @ b / length, float(np.linalg.det(cell)) / length]])
    low, from_low = _repeat(below, ms)
    high, from_high = _repeat(above, mf)
    high = (high + np.array(spec.shift) @ np.linalg.inv(ms)) % 1.0
    z_low, z_high = below.z[from_low], above.z[from_high]
    r_low = covalent_radii[substrate.numbers[from_low]]
    r_high = covalent_radii[film.numbers[from_high]]
    top = _Facing(low, np.max(z_low) - z_low, r_low)
    bottom = _Facing(high, z_high, r_high)
    contact = max(_contact(cell, top, bottom), MIN_DISTANCE)
    close = _contact(cell, top, bottom, CLOSE_CONTACT)
    second = 0.0
    if spec.superlattice:
        far = _Facing(high, np.max(z_high) - z_high, r_high)
        second = max(_contact(cell, far, _Facing(low, z_low, r_low)), MIN_DISTANCE)
        close = max(close, _contact(cell, far, _Facing(low, z_low, r_low), CLOSE_CONTACT))
    distance = contact if spec.distance is None else spec.distance
    if spec.distance is not None:
        second = spec.distance
    return _Stack(cell, low, high, from_low, from_high, distance, second, contact, close)


def _joined_moments(
    substrate: Structure, film: Structure, low: NDArray[np.int64], high: NDArray[np.int64]
) -> Array | None:
    if substrate.magmoms is None and film.magmoms is None:
        return None
    parts = [
        np.zeros(len(rows)) if s.magmoms is None else s.magmoms[rows]
        for s, rows in ((substrate, low), (film, high))
    ]
    return np.concatenate(parts)


# --------------------------------------------------------------------------- checks
def _error(code: str, text: str, where: str | None) -> Issue:
    return Issue("error", f"interface.{code}", text, where)


def spec_issues(substrate: Structure, film: Structure, spec: InterfaceSpec) -> list[Issue]:
    """What is wrong with the slabs and the search, before looking for matches."""
    issues = []
    for slab, what in ((substrate, "substrate"), (film, "film")):
        if not is_slab(slab):
            issues.append(
                _error(
                    "not_slab",
                    f"The {what} ({slab.label or slab.formula}) has no vacuum along its third "
                    "cell vector: it is not a slab. Cut one first (Build → Surface Slab).",
                    what,
                )
            )
    if not 0 < spec.max_area <= AREA_LIMIT:
        issues.append(
            _error("max_area", f"The largest area must be 0–{AREA_LIMIT:g} Å².", "max_area")
        )
    if not 0 < spec.max_strain <= STRAIN_LIMIT:
        issues.append(
            _error(
                "max_strain",
                f"The largest strain must be 0–{100 * STRAIN_LIMIT:g} %.",
                "max_strain",
            )
        )
    if spec.strained not in ("film", "substrate", "both"):
        issues.append(_error("strained", "Strain the film, the substrate or both.", "strained"))
    if spec.distance is not None and spec.distance <= 0:
        issues.append(_error("distance", "The distance must be positive.", "distance"))
    if not spec.superlattice:
        if spec.vacuum <= 0:
            issues.append(_error("vacuum", "The vacuum must be positive.", "vacuum"))
        elif spec.vacuum < MIN_VACUUM:
            issues.append(
                Issue(
                    "warning",
                    "interface.thin_vacuum",
                    f"{spec.vacuum:g} Å of vacuum lets the slabs interact with their periodic "
                    f"image: use at least {MIN_VACUUM:g} Å.",
                    "vacuum",
                )
            )
    return issues


def interface_issues(
    substrate: Structure,
    film: Structure,
    spec: InterfaceSpec,
    matches: Sequence[Match] | None = None,
) -> list[Issue]:
    """What stops or questions this interface. ``matches``: those of the same search, if known."""
    issues = spec_issues(substrate, film, spec)
    if any(i.level == "error" for i in issues):
        return issues
    if matches is None:
        matches = find_matches(substrate, film, spec.max_area, spec.max_strain, spec.flip)
    if not matches:
        return [
            *issues,
            _error(
                "no_match",
                f"No common cell up to {spec.max_area:g} Å² with at most "
                f"{100 * spec.max_strain:g} % strain. Allow a larger area or more strain.",
                "match",
            ),
        ]
    if not 0 <= spec.match < len(matches):
        return [
            *issues,
            _error("match", f"There are {len(matches)} matches: choose 1 to {len(matches)}.",
                   "match"),
        ]  # fmt: skip
    chosen = matches[spec.match]
    if chosen.strain > LARGE_STRAIN and spec.strained != "both":
        issues.append(
            Issue(
                "warning",
                "interface.strain",
                f"{100 * chosen.strain:.1f} % of strain changes the {spec.strained}'s bands and "
                "energies noticeably: compare it with the same slab strained alone.",
                "match",
            )
        )
    if chosen.nat > LARGE_SLAB:
        issues.append(
            Issue(
                "warning",
                "interface.large",
                f"The interface has {chosen.nat} atoms: thinner slabs or a smaller common cell "
                "keep it affordable.",
                "match",
            )
        )
    stack = _stack(substrate, film, spec, chosen)
    if spec.distance is None:
        issues.append(
            Issue(
                "info",
                "interface.contact",
                f"The slabs are {stack.contact:.2f} Å apart, where their atoms are in covalent "
                "contact. Layers held by van der Waals forces are 3–3.5 Å apart: set the "
                "distance, and choose a van der Waals correction.",
                "distance",
            )
        )
    elif spec.distance < stack.close:
        issues.append(
            Issue(
                "warning",
                "interface.too_close",
                f"At {spec.distance:g} Å, atoms of the two slabs nearly overlap: use "
                f"{stack.contact:.2f} Å (covalent contact) or more.",
                "distance",
            )
        )
    return issues


# --------------------------------------------------------------------------- building
def build_interface(
    substrate: Structure,
    film: Structure,
    spec: InterfaceSpec | None = None,
    matches: Sequence[Match] | None = None,
) -> Structure:
    """``film`` on top of ``substrate`` in their common cell, with provenance to the substrate.

    The substrate's fixed atoms stay fixed; the film's are all free (its fixed bottom would be at
    the interface). An element with different moments in the two slabs gets a kind for each."""
    spec = spec or InterfaceSpec()
    errors = [i for i in spec_issues(substrate, film, spec) if i.level == "error"]
    if not errors:
        if matches is None:
            matches = find_matches(substrate, film, spec.max_area, spec.max_strain, spec.flip)
        errors = [i for i in interface_issues(substrate, film, spec, matches) if i.level == "error"]
    if errors or matches is None:
        raise StructureError(errors[0].message if errors else "No match.")
    match = matches[spec.match]
    stack = _stack(substrate, film, spec, match)
    low, high = stack.from_low, stack.from_high
    z_low = _plate(substrate).z[low]
    z_high = _plate(film, spec.flip).z[high] + np.max(z_low) + stack.distance
    space = stack.second if spec.superlattice else spec.vacuum
    cell = np.zeros((3, 3))
    cell[:2, :2] = stack.cell
    cell[2, 2] = np.max(z_high) + space
    xy = np.vstack([stack.low, stack.high]) @ stack.cell
    z = np.concatenate([z_low, z_high]) + space / 2
    assert substrate.fixed is not None
    joined = Structure(
        cell=cell,
        positions=np.column_stack([xy, z]),
        numbers=np.concatenate([substrate.numbers[low], film.numbers[high]]),
        kinds=tuple(substrate.kinds[i] for i in low) + tuple(film.kinds[i] for i in high),
        magmoms=_joined_moments(substrate, film, low, high),
        fixed=np.vstack([substrate.fixed[low], np.zeros((len(high), 3), dtype=bool)]),
    )
    joined = _separate_kinds(joined)
    names = [s.label or s.formula for s in (film, substrate)]
    params: dict[str, Any] = {
        "film": film.id,
        **dataclasses.asdict(spec),
        "shift": list(spec.shift),
        "distance": round(stack.distance, 6),
        "substrate_cell": [list(r) for r in match.substrate],
        "film_cell": [list(r) for r in match.film],
        "strains": [round(s, 8) for s in match.strains],
        "twist": round(match.twist, 4),
    }
    return dataclasses.replace(
        joined,
        label=f"{names[0]} on {names[1]}",
        provenance={"parent": substrate.id, "op": "interface", "params": params},
    )


def _separate_kinds(joined: Structure) -> Structure:
    """New kinds for elements of which one kind has different moments."""
    if joined.magmoms is None:
        return joined
    moments: dict[str, list[float]] = {}
    for kind, moment in zip(joined.kinds, joined.magmoms, strict=True):
        moments.setdefault(kind, []).append(float(moment))
    table = joined.kind_table()
    mixed = {table[k] for k, values in moments.items() if max(values) - min(values) > 0.1}
    return joined.with_kinds_from_magmoms(elements=sorted(mixed)) if mixed else joined


__all__ = [
    "DEFAULT_MAX_AREA",
    "DEFAULT_MAX_STRAIN",
    "InterfaceSpec",
    "Match",
    "build_interface",
    "find_matches",
    "interface_issues",
    "is_slab",
    "spec_issues",
]
