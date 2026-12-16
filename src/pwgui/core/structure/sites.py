# SPDX-License-Identifier: GPL-3.0-or-later
"""Point defects and adsorbates.

- **Inequivalent sites** (spglib's ``equivalent_atoms``): vacancies and substitutions are offered
  once per set of symmetry-equivalent sites.
- **Adsorption sites** on a slab's top or bottom surface: top, bridge and hollow (fcc, hcp or
  four-fold), one per set of symmetry-equivalent sites. They come from a periodic 2D Delaunay
  triangulation of the surface layer (atoms, edge midpoints, circumcentres), each classified by
  how many surface atoms are nearest to it. pymatgen's ``AdsorbateSiteFinder`` labels the
  four-fold hollows of (100) surfaces as bridges, so it is not used.
- **Adsorbates:** single atoms or small molecules (ASE's g2 geometries), the binding atom on the
  site and the molecule pointing away from the surface, at a height from covalent radii.

The slab's surface normal is the cross product of its first two lattice vectors, and its vacuum
must lie along the third (PWGui's slabs do; :mod:`pwgui.core.structure.surface`). scipy (with the
``builders`` extra) is needed for the adsorption sites.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.validate import Issue
from pwgui.core.structure.model import Structure
from pwgui.core.structure.surface import LAYER_TOLERANCE, MIN_VACUUM, group_layers
from pwgui.errors import StructureError

Side = Literal["top", "bottom"]

#: two sites (or a site and an atom) closer than this in the plane (Å) are the same point
SITE_TOLERANCE = 0.1
#: atoms at most this much farther than the nearest one (Å) count in a site's coordination
COORDINATION_TOLERANCE = 0.1
#: an atom of a lower layer within this in-plane distance (Å) of a hollow lies below it
BELOW_TOLERANCE = 0.5
#: new atoms closer than this (Å) to an existing one are an error
MIN_DISTANCE = 0.7
#: smallest gap (Å) along the third vector for a structure to count as a slab
SLAB_GAP = 5.0

#: adsorbates: name → (symbols, the binding atom first). Molecules use ASE's g2 geometries.
ADSORBATES: dict[str, str] = {
    "H": "H",
    "O": "O",
    "N": "N",
    "C": "C",
    "S": "S",
    "OH": "OH",
    "CO": "CO",
    "NO": "NO",
    "H2O": "H2O",
    "NH3": "NH3",
    "CH3": "CH3",
}
#: the atom that binds to the surface, per molecule
BINDING_ATOM = {"OH": "O", "CO": "C", "NO": "N", "H2O": "O", "NH3": "N", "CH3": "C"}


# =========================================================================== defects
@dataclass(frozen=True)
class SiteOrbit:
    """A set of symmetry-equivalent sites: the first one's index, its kind, the Wyckoff letter,
    and every index (0-based) in the set."""

    index: int
    kind: str
    wyckoff: str
    indices: tuple[int, ...]

    @property
    def multiplicity(self) -> int:
        return len(self.indices)

    @property
    def description(self) -> str:
        sites = "1 site" if self.multiplicity == 1 else f"{self.multiplicity} sites"
        return f"{self.kind} {self.index + 1} ({sites}, Wyckoff {self.wyckoff})"


def inequivalent_sites(structure: Structure, symprec: float = 1e-3) -> list[SiteOrbit]:
    """The structure's sites grouped into symmetry-equivalent sets (kinds and moments count:
    an antiferromagnet's two sublattices are different sites)."""
    import spglib

    from pwgui.core.structure.symmetry import _spglib_cell

    cell, _ = _spglib_cell(structure)
    data = spglib.get_symmetry_dataset(cell, symprec=symprec)
    if data is None:
        orbits = {i: [i] for i in range(structure.nat)}
        wyckoffs = ["?"] * structure.nat
    else:
        orbits = {}
        for i, rep in enumerate(data.equivalent_atoms):
            orbits.setdefault(int(rep), []).append(i)
        wyckoffs = list(data.wyckoffs)
    return [
        SiteOrbit(rep, structure.kinds[rep], wyckoffs[rep], tuple(indices))
        for rep, indices in sorted(orbits.items())
    ]


def _defect_label(structure: Structure, text: str) -> str:
    return f"{structure.label or structure.formula}, {text}"


def vacancy(structure: Structure, index: int) -> Structure:
    """``structure`` without atom ``index`` (0-based)."""
    [site] = structure.site_indices([index])
    if structure.nat == 1:
        raise StructureError("Cannot remove the only atom: build a supercell first.")
    kind = structure.kinds[site]
    result = structure.without_atoms([site])
    return dataclasses.replace(
        result,
        label=_defect_label(structure, f"vacancy at {kind} {site + 1}"),
        provenance={"parent": structure.id, "op": "vacancy", "params": {"site": site}},
    )


def substitution(structure: Structure, index: int, element: str) -> Structure:
    """``structure`` with atom ``index`` (0-based) replaced by ``element`` (moment kept)."""
    [site] = structure.site_indices([index])
    kind = structure.kinds[site]
    result = structure.with_element([site], element)
    new = result.symbols[site]
    if new == structure.symbols[site]:
        raise StructureError(f"Atom {site + 1} is already {new}: choose another element.")
    return dataclasses.replace(
        result,
        label=_defect_label(structure, f"{new} on {kind} {site + 1}"),
        provenance={
            "parent": structure.id,
            "op": "substitution",
            "params": {"site": site, "element": new},
        },
    )


def defect_issues(structure: Structure) -> list[Issue]:
    """Notes for a defect in this cell: a small cell makes defects interact with their images."""
    shortest = min(np.linalg.norm(structure.cell, axis=1))
    if shortest < 8.0:
        return [
            Issue(
                "warning",
                "defect.small_cell",
                f"The cell is only {shortest:.1f} Å across: a defect interacts with its periodic "
                "images. Build a supercell first (about 10 Å or more in each direction).",
                "structure",
            )
        ]
    return []


# =========================================================================== slabs
@dataclass(frozen=True)
class SlabFrame:
    """A slab seen from one side: unit normal pointing out of that surface, heights along it
    (unwrapped across the cell boundary), the layers from the surface down, and the vacuum gap."""

    normal: NDArray[np.float64]
    heights: NDArray[np.float64]
    layers: list[list[int]]
    gap: float


def slab_frame(
    slab: Structure, side: Side = "top", tolerance: float = LAYER_TOLERANCE
) -> SlabFrame:
    """The slab's geometry along its normal. StructureError unless the widest vacuum lies along
    the third lattice vector."""
    cell = slab.cell
    normal = np.cross(cell[0], cell[1])
    normal /= np.linalg.norm(normal)
    period = float(abs(cell[2] @ normal))
    frac = slab.scaled_positions[:, 2] % 1.0
    order = np.sort(frac)
    gaps = np.diff(np.concatenate([order, [order[0] + 1.0]]))
    widest = int(np.argmax(gaps))
    gap = float(gaps[widest] * period)
    if gap < SLAB_GAP:
        raise StructureError(
            "This is not a slab: there is no vacuum along the third lattice vector. Build a "
            "slab first (Build → Surface Slab)."
        )
    start = order[(widest + 1) % len(order)]  # the bottom of the slab, in fractions of c
    heights = ((frac - start) % 1.0) * period  # from the slab's bottom layer
    if side == "bottom":
        normal, heights = -normal, heights.max() - heights
    layers = group_layers(heights, tolerance)[::-1]  # from the surface down
    return SlabFrame(normal=normal, heights=heights, layers=layers, gap=gap)


@dataclass(frozen=True)
class AdsorptionSite:
    """A site on a surface: ``kind`` is top, bridge or hollow; ``label`` tells same-kind sites
    apart (``hollow (fcc)``, ``bridge (2.81 Å)``); ``point`` is Cartesian, in the plane of the
    surface layer; ``neighbours`` are the nearest surface atoms; ``multiplicity`` counts the
    equivalent sites in the cell."""

    kind: str
    label: str
    point: tuple[float, float, float]
    neighbours: tuple[int, ...]
    distance: float  # in-plane distance (Å) to the nearest surface atoms
    multiplicity: int


def _inplane(cell: NDArray[np.float64], normal: NDArray[np.float64]) -> NDArray[np.float64]:
    """The first two lattice vectors projected on the surface plane."""
    return np.array([v - (v @ normal) * normal for v in cell[:2]])


def _inplane_distances(
    point: NDArray[np.float64], others: NDArray[np.float64], basis: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Shortest in-plane distances (periodic in a and b) from ``point`` to each of ``others``
    (all already projected on the plane)."""
    inv = np.linalg.pinv(basis.T)
    delta = (others - point) @ inv.T  # fractional in-plane differences
    delta -= np.round(delta)
    best = np.full(len(others), np.inf)
    for i, j in itertools.product((-1, 0, 1), repeat=2):
        cart = (delta + np.array([i, j])) @ basis
        best = np.minimum(best, np.linalg.norm(cart, axis=1))
    return best


def _image_distances(
    point: NDArray[np.float64], others: NDArray[np.float64], basis: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """In-plane distances from ``point`` to every periodic image (a and b, two cells around)
    of each of ``others``, with the index of the atom each image belongs to."""
    shifts = np.array(list(itertools.product(range(-2, 3), repeat=2)), dtype=float) @ basis
    images = (others[:, None, :] + shifts[None, :, :]).reshape(-1, 3)
    owner = np.repeat(np.arange(len(others)), len(shifts))
    return np.linalg.norm(images - point, axis=1), owner


def _same_point(p: NDArray[np.float64], q: NDArray[np.float64], basis: NDArray[np.float64]) -> bool:
    return bool(_inplane_distances(p, np.array([q]), basis)[0] < SITE_TOLERANCE)


def _candidates(
    points: NDArray[np.float64], basis: NDArray[np.float64]
) -> list[NDArray[np.float64]]:
    """Atoms, Delaunay edge midpoints and circumcentres of the periodic 2D triangulation of
    ``points`` (in-plane Cartesian)."""
    from scipy.spatial import Delaunay

    e1 = basis[0] / np.linalg.norm(basis[0])
    e2 = np.cross(np.cross(basis[0], basis[1]), e1)
    e2 /= np.linalg.norm(e2)
    to2d = np.array([e1, e2]).T
    images = np.array(
        [
            p + i * basis[0] + j * basis[1]
            for i, j in itertools.product((-1, 0, 1), repeat=2)
            for p in points
        ]
    )
    flat = images @ to2d
    found = list(points)
    for simplex in Delaunay(flat).simplices:
        corners = images[simplex]
        for a, b in itertools.combinations(corners, 2):
            found.append((a + b) / 2)
        a, b, c = flat[simplex]
        d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
        if abs(d) < 1e-12:
            continue
        ux = ((a @ a) * (b[1] - c[1]) + (b @ b) * (c[1] - a[1]) + (c @ c) * (a[1] - b[1])) / d
        uy = ((a @ a) * (c[0] - b[0]) + (b @ b) * (a[0] - c[0]) + (c @ c) * (b[0] - a[0])) / d
        found.append(ux * e1 + uy * e2)
    return found


def _symmetry_ops(slab: Structure, symprec: float) -> list[tuple[NDArray[Any], NDArray[Any]]]:
    """The slab's symmetry operations that keep each surface in place (fractional)."""
    import spglib

    cell: Any = (slab.cell, slab.scaled_positions, slab.numbers)
    data = spglib.get_symmetry(cell, symprec=symprec)
    if data is None:
        return [(np.eye(3, dtype=int), np.zeros(3))]
    ops = []
    for r, t in zip(data["rotations"], data["translations"], strict=True):
        if list(r[2]) == [0, 0, 1] and abs(t[2] - round(t[2])) < 1e-3:
            ops.append((r, t))
    return ops


def adsorption_sites(
    slab: Structure,
    side: Side = "top",
    tolerance: float = LAYER_TOLERANCE,
    symprec: float = 0.01,
) -> list[AdsorptionSite]:
    """The distinct adsorption sites of the slab's ``side`` surface: tops, then bridges, then
    hollows, each kind sorted by its in-plane distance to the surface atoms."""
    frame = slab_frame(slab, side, tolerance)
    normal = frame.normal
    surface = frame.layers[0]
    basis = _inplane(slab.cell, normal)
    plane = slab.positions - np.outer(slab.positions @ normal, normal)
    surface_points = plane[surface]
    surface_height = float(np.mean(slab.positions[surface] @ normal))
    ops = _symmetry_ops(slab, symprec)
    inv_cell = np.linalg.inv(slab.cell)

    def frac_of(point: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray((point + surface_height * normal) @ inv_cell, dtype=float)

    seen: list[NDArray[np.float64]] = []  # in-plane points already in an orbit
    sites: list[tuple[int, float, str, AdsorptionSite]] = []
    for point in _candidates(surface_points, basis):
        if any(_same_point(point, s, basis) for s in seen):
            continue
        dist, owner = _image_distances(point, surface_points, basis)
        nearest = float(np.min(dist))
        close = owner[dist <= nearest + COORDINATION_TOLERANCE]  # images count: 1×1 cells
        near = tuple(int(surface[i]) for i in close)
        if nearest < SITE_TOLERANCE:
            kind, near = "top", (int(surface[int(owner[np.argmin(dist)])]),)
        elif len(near) == 2:
            kind = "bridge"
        elif len(near) >= 3:
            kind = "hollow"
        else:
            continue  # off-centre point of an obtuse triangle
        orbit: list[NDArray[np.float64]] = []
        f = frac_of(point)
        for r, t in ops:
            g = r @ f + t
            image = g @ slab.cell
            image = image - (image @ normal) * normal
            if not any(_same_point(image, o, basis) for o in orbit):
                orbit.append(image)
        seen.extend(orbit)
        sub = ""
        if kind == "hollow" and len(near) == 4:
            sub = "4-fold"
        elif kind == "hollow" and len(near) == 3:
            sub = _hollow_type(slab, frame, point, basis)
        site = AdsorptionSite(
            kind=kind,
            label="",
            point=tuple(float(x) for x in point + surface_height * normal),  # type: ignore[arg-type]
            neighbours=near,
            distance=nearest,
            multiplicity=len(orbit),
        )
        sites.append(({"top": 0, "bridge": 1, "hollow": 2}[kind], nearest, sub, site))
    sites.sort(key=lambda s: (s[0], round(s[1], 3), s[2]))
    labelled = []
    for order, nearest, sub, site in sites:
        same = [s for s in sites if s[0] == order and s[2] == sub]
        label = site.kind + (f" ({sub})" if sub else "")
        if len(same) > 1:
            detail = f"{2 * nearest:.2f} Å" if site.kind == "bridge" else f"{nearest:.2f} Å"
            label = site.kind + f" ({', '.join(x for x in (sub, detail) if x)})"
        labelled.append(dataclasses.replace(site, label=label))
    return labelled


def _hollow_type(
    slab: Structure, frame: SlabFrame, point: NDArray[np.float64], basis: NDArray[np.float64]
) -> str:
    """``hcp`` with an atom of the second layer below the hollow, ``fcc`` with one of the third
    layer, else empty."""
    plane = slab.positions - np.outer(slab.positions @ frame.normal, frame.normal)
    for depth, name in ((1, "hcp"), (2, "fcc")):
        if depth < len(frame.layers):
            below = plane[frame.layers[depth]]
            if float(np.min(_inplane_distances(point, below, basis))) < BELOW_TOLERANCE:
                return name
    return ""


# =========================================================================== adsorbates
def adsorbate_geometry(name: str) -> tuple[list[str], NDArray[np.float64]]:
    """Symbols and positions (Å) of an adsorbate, the binding atom first at the origin and the
    molecule pointing along +z."""
    from ase.data import atomic_numbers

    key = name.strip()
    if key in atomic_numbers and key not in BINDING_ATOM:
        return [key], np.zeros((1, 3))
    if key not in ADSORBATES:
        raise StructureError(
            f"Unknown adsorbate {name!r}: give an element or one of "
            f"{', '.join(k for k in ADSORBATES if len(k) > 1)}."
        )
    from ase.build import molecule

    mol = molecule(key)
    symbols = mol.get_chemical_symbols()
    binder = symbols.index(BINDING_ATOM[key])
    positions = mol.positions - mol.positions[binder]
    rest = np.delete(positions, binder, axis=0)
    direction = rest.mean(axis=0)
    norm = np.linalg.norm(direction)
    if norm > 1e-8:
        positions = positions @ _rotation_to_z(direction / norm).T
    order = [binder] + [i for i in range(len(symbols)) if i != binder]
    return [symbols[i] for i in order], positions[order]


def _rotation_to_z(v: NDArray[np.float64]) -> NDArray[np.float64]:
    """Rotation matrix taking unit vector ``v`` to +z."""
    z = np.array([0.0, 0.0, 1.0])
    c = float(v @ z)
    if c > 1 - 1e-12:
        return np.eye(3)
    if c < -1 + 1e-12:
        return np.diag([1.0, -1.0, -1.0])
    axis = np.cross(v, z)
    s = float(np.linalg.norm(axis))
    k = axis / s
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.asarray(np.eye(3) + s * kx + (1 - c) * (kx @ kx), dtype=float)


def default_height(slab: Structure, site: AdsorptionSite, element: str) -> float:
    """Height (Å) of the binding atom above the surface layer so that it sits at the sum of
    covalent radii from the site's nearest surface atoms (at least 0.5 Å)."""
    from ase.data import atomic_numbers, covalent_radii

    bond = covalent_radii[atomic_numbers[element]] + max(
        covalent_radii[slab.numbers[i]] for i in site.neighbours
    )
    return max(0.5, math.sqrt(max(bond**2 - site.distance**2, 0.0)))


@dataclass(frozen=True)
class AdsorbateSpec:
    """Which adsorbate on which site (index into :func:`adsorption_sites` of ``side``), at what
    height (Å; None: from covalent radii), turned by ``rotation`` degrees about the normal."""

    adsorbate: str
    site: int = 0
    side: Side = "top"
    height: float | None = None
    rotation: float = 0.0


def _placed(slab: Structure, spec: AdsorbateSpec) -> tuple[Structure, AdsorptionSite, float]:
    symbols, positions = adsorbate_geometry(spec.adsorbate)
    sites = adsorption_sites(slab, spec.side)
    if not 0 <= spec.site < len(sites):
        raise StructureError(f"There are {len(sites)} sites: choose 1 to {len(sites)}.")
    site = sites[spec.site]
    height = default_height(slab, site, symbols[0]) if spec.height is None else spec.height
    frame = slab_frame(slab, spec.side)
    angle = math.radians(spec.rotation)
    cos, sin = math.cos(angle), math.sin(angle)
    turn = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
    local = positions @ turn.T
    e1 = slab.cell[0] - (slab.cell[0] @ frame.normal) * frame.normal
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(frame.normal, e1)
    placed = (
        np.asarray(site.point)
        + height * frame.normal
        + np.outer(local[:, 0], e1)
        + np.outer(local[:, 1], e2)
        + np.outer(local[:, 2], frame.normal)
    )
    from ase.data import atomic_numbers

    assert slab.fixed is not None
    added = Structure(
        cell=slab.cell,
        positions=np.vstack([slab.positions, placed]),
        numbers=np.concatenate([slab.numbers, [atomic_numbers[s] for s in symbols]]),
        kinds=(*slab.kinds, *symbols),
        fixed=np.vstack([slab.fixed, np.zeros((len(symbols), 3), bool)]),
        magmoms=None
        if slab.magmoms is None
        else np.concatenate([slab.magmoms, np.zeros(len(symbols))]),
        label=f"{slab.label or slab.formula} + {spec.adsorbate} at {site.label}",
        provenance={
            "parent": slab.id,
            "op": "adsorbate",
            "params": {
                "adsorbate": spec.adsorbate,
                "site": spec.site,
                "site_label": site.label,
                "side": spec.side,
                "height": height,
                "rotation": spec.rotation,
            },
        },
    )
    return added, site, height


def adsorbate_issues(slab: Structure, spec: AdsorbateSpec) -> list[Issue]:
    """What stops or questions adding this adsorbate."""
    try:
        frame = slab_frame(slab, spec.side)
        adsorbate_geometry(spec.adsorbate)
    except StructureError as exc:
        code = "adsorbate.not_slab" if "not a slab" in str(exc) else "adsorbate.unknown"
        return [Issue("error", code, str(exc), "structure" if "slab" in code else "adsorbate")]
    if spec.height is not None and spec.height <= 0:
        return [Issue("error", "adsorbate.height", "The height must be positive.", "height")]
    try:
        added, _, _ = _placed(slab, spec)
    except StructureError as exc:
        return [Issue("error", "adsorbate.site", str(exc), "site")]
    new = added.positions[slab.nat :]
    from ase.geometry import get_distances

    _, dist = get_distances(new, slab.positions, cell=slab.cell, pbc=slab.pbc)
    issues = []
    closest = float(np.min(dist))
    if closest < MIN_DISTANCE:
        atom = int(np.argmin(dist.min(axis=0))) + 1
        issues.append(
            Issue(
                "error",
                "adsorbate.overlap",
                f"The adsorbate comes {closest:.2f} Å from atom {atom}: raise it or choose "
                "another site.",
                "height",
            )
        )
    surface = float(np.mean(slab.positions[frame.layers[0]] @ frame.normal))
    extent = float(np.max(new @ frame.normal)) - surface  # adsorbate's reach above the surface
    left = frame.gap - extent
    if left < MIN_VACUUM:
        issues.append(
            Issue(
                "error" if left < 2.0 else "warning",
                "adsorbate.vacuum",
                f"Only {left:.1f} Å of vacuum is left above the adsorbate: rebuild the slab with "
                f"more vacuum ({MIN_VACUUM:g} Å or more is needed for a work function).",
                "structure",
            )
        )
    return issues


def add_adsorbate(slab: Structure, spec: AdsorbateSpec) -> Structure:
    """``slab`` with the adsorbate on the chosen site, with provenance back to ``slab``."""
    errors = [i for i in adsorbate_issues(slab, spec) if i.level == "error"]
    if errors:
        raise StructureError(errors[0].message)
    return _placed(slab, spec)[0]


def coverage(slab: Structure, side: Side = "top") -> int:
    """Number of atoms in the surface layer of ``side`` (one adsorbate per cell gives a coverage
    of 1/that, in monolayers)."""
    return len(slab_frame(slab, side).layers[0])


__all__ = [
    "ADSORBATES",
    "AdsorbateSpec",
    "AdsorptionSite",
    "SiteOrbit",
    "SlabFrame",
    "add_adsorbate",
    "adsorbate_geometry",
    "adsorbate_issues",
    "adsorption_sites",
    "coverage",
    "default_height",
    "defect_issues",
    "inequivalent_sites",
    "slab_frame",
    "substitution",
    "vacancy",
]
