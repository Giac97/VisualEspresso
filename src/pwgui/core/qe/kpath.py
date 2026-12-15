# SPDX-License-Identifier: GPL-3.0-or-later
"""High-symmetry k-paths for band structures, on the user's cell.

ASE's ``bandpath`` (Setyawan–Curtarolo paths) recognizes the Bravais lattice and maps its special
points onto the cell *as given*, so the structure never changes for a band structure (decision D5:
no standardized cell, no seekpath). Directions that are not periodic get no k: a slab's path stays
in its plane, and a molecule has no band structure.

The number of points along each leg follows a density in points per Å⁻¹, **including 2π** like
PWGui's k-spacing, so cells of different size are sampled alike. The path is written as
``K_POINTS crystal_b``: each vertex carries the number of points up to the next one; the last
vertex of a segment carries 1, so the next segment starts right after it (a break, ``K|U``).
:meth:`KPath.kpoints` and :meth:`KPath.distances` repeat pw.x's expansion of that card, so band
plots never need the k-points read back from QE.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.kpoints import KList
from pwgui.core.qe.validate import Issue
from pwgui.core.structure.model import Structure
from pwgui.errors import PwguiError

#: points per Å⁻¹ (with 2π) along the path: Γ–X of silicon (1.16 Å⁻¹) gets 24
DEFAULT_PATH_DENSITY = 20.0
#: version of :meth:`KPath.to_dict`
KPATH_FORMAT = 1

_SUBSCRIPTS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


class KPathError(PwguiError):
    """No k-path for this structure, or an invalid custom path."""


@dataclass(frozen=True, eq=False)
class KPath:
    """A band-structure path on a cell: segments of labelled vertices (crystal coordinates of the
    cell's reciprocal lattice) and the number of points along each leg."""

    cell: NDArray[np.float64]  # (3, 3) Å, rows are lattice vectors
    segments: tuple[tuple[str, ...], ...]  # e.g. (("G", "X", "W"), ("U", "X"))
    special_points: Mapping[str, NDArray[np.float64]]  # label → crystal coordinates
    counts: tuple[tuple[int, ...], ...]  # per segment: points from each vertex to the next
    density: float  # points per Å⁻¹, with 2π
    lattice: str = ""  # ASE's Bravais lattice name ("FCC", "HEX2D", …)

    def cartesian(self, frac: Sequence[float] | NDArray[np.float64]) -> NDArray[np.float64]:
        """Crystal → Cartesian coordinates in Å⁻¹, with 2π."""
        icell = np.linalg.inv(np.asarray(self.cell, float)).T
        return np.asarray(2 * math.pi * np.asarray(frac, float) @ icell, dtype=np.float64)

    def vertices(self) -> list[tuple[str, NDArray[np.float64], int]]:
        """(label, crystal coordinates, crystal_b weight) of every vertex, in order."""
        out: list[tuple[str, NDArray[np.float64], int]] = []
        for labels, counts in zip(self.segments, self.counts, strict=True):
            for i, label in enumerate(labels):
                weight = counts[i] if i < len(counts) else 1
                out.append((label, np.asarray(self.special_points[label], float), weight))
        return out

    def to_klist(self) -> KList:
        """The ``K_POINTS crystal_b`` card."""
        vertices = self.vertices()
        return KList(
            np.array([v[1] for v in vertices], float),
            np.array([float(v[2]) for v in vertices]),
            "crystal",
            path=True,
        )

    def kpoints(self) -> NDArray[np.float64]:
        """The k-points pw.x generates from :meth:`to_klist` (crystal coordinates): ``w`` points
        from each vertex towards the next (the vertex included), then the last vertex."""
        vertices = self.vertices()
        points: list[NDArray[np.float64]] = []
        for (_, start, weight), (_, end, _) in itertools.pairwise(vertices):
            for j in range(weight):
                points.append(start + (end - start) * j / weight)
        points.append(vertices[-1][1])
        return np.array(points, float)

    def _breaks(self) -> set[int]:
        """Indices i of :meth:`kpoints` where the step i → i+1 jumps between segments."""
        breaks: set[int] = set()
        index = 0
        for counts in self.counts[:-1]:
            index += sum(counts)
            breaks.add(index)  # the segment's last vertex; the next point starts a new segment
            index += 1
        return breaks

    def distances(self) -> NDArray[np.float64]:
        """Distance along the path (Å⁻¹, with 2π) of every point of :meth:`kpoints`; it does not
        grow across a break between segments."""
        cart = self.cartesian(self.kpoints())
        steps = np.linalg.norm(np.diff(cart, axis=0), axis=1)
        for i in self._breaks():
            steps[i] = 0.0
        return np.concatenate([[0.0], np.cumsum(steps)])

    def ticks(self) -> list[tuple[float, str]]:
        """(distance, pretty label) of every vertex; labels at a break are joined (``K|U``)."""
        x = self.distances()
        ticks: list[tuple[float, str]] = []
        index = 0
        for s, (labels, counts) in enumerate(zip(self.segments, self.counts, strict=True)):
            for i, label in enumerate(labels):
                text = pretty_label(label)
                if i == 0 and s > 0:
                    ticks[-1] = (ticks[-1][0], f"{ticks[-1][1]}|{text}")
                else:
                    ticks.append((float(x[index]), text))
                if i < len(counts):
                    index += counts[i]
            index += 1
        return ticks

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": KPATH_FORMAT,
            "cell": np.asarray(self.cell, float).tolist(),
            "segments": [list(seg) for seg in self.segments],
            "special_points": {
                k: np.asarray(v, float).tolist() for k, v in sorted(self.special_points.items())
            },
            "counts": [list(c) for c in self.counts],
            "density": self.density,
            "lattice": self.lattice,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> KPath:
        if data.get("format") != KPATH_FORMAT:
            raise KPathError(
                f"Unsupported k-path format {data.get('format')!r} (expected {KPATH_FORMAT})."
            )
        return cls(
            cell=np.array(data["cell"], float),
            segments=tuple(tuple(str(x) for x in seg) for seg in data["segments"]),
            special_points={k: np.array(v, float) for k, v in data["special_points"].items()},
            counts=tuple(tuple(int(n) for n in c) for c in data["counts"]),
            density=float(data["density"]),
            lattice=str(data.get("lattice", "")),
        )


def pretty_label(label: str) -> str:
    """Display form of a special-point label: ``G`` → ``Γ``, ``Z1`` → ``Z₁``."""
    return "|".join(
        "Γ" if part == "G" else part[:1] + part[1:].translate(_SUBSCRIPTS)
        for part in label.split("|")
    )


def kpath_issues(structure: Structure) -> list[Issue]:
    """Why ``structure`` has no band structure (empty when it has one)."""
    if not any(structure.pbc):
        return [
            Issue(
                "error",
                "kpath.not_periodic",
                "The structure is not periodic in any direction, so it has no band structure. "
                "Look at its energy levels (DOS) instead, or make it periodic.",
                "structure",
            )
        ]
    return []


def kpath(
    structure: Structure, density: float = DEFAULT_PATH_DENSITY, path: str | None = None
) -> KPath:
    """The high-symmetry path of ``structure``'s Bravais lattice on its own cell.

    ``path`` replaces the standard path with the lattice's special points, e.g. ``"GXL"`` or
    ``"GX,LG"`` (a comma starts a new segment). Raises KPathError for a structure without a
    periodic direction, a density ≤ 0 or an unknown label.
    """
    from ase.cell import Cell
    from ase.dft.kpoints import parse_path_string

    issues = kpath_issues(structure)
    if issues:
        raise KPathError(issues[0].message)
    if not density > 0:
        raise KPathError(f"The path density must be positive (points per Å⁻¹), got {density}.")
    pbc = [bool(p) for p in structure.pbc]
    cell = Cell(np.asarray(structure.cell, float))
    standard = cell.bandpath(npoints=0, pbc=pbc)
    special = {k: np.asarray(v, float) for k, v in standard.special_points.items()}
    segments = tuple(tuple(seg) for seg in parse_path_string(path or standard.path))
    unknown = sorted({label for seg in segments for label in seg} - set(special))
    if unknown:
        raise KPathError(
            f"Unknown special point(s) {', '.join(unknown)} in the path {path!r}: this lattice "
            f"has {', '.join(sorted(special))}."
        )
    if any(len(seg) < 2 for seg in segments):
        raise KPathError(f"Each segment of the path {path!r} needs at least two points.")
    lattice = cell.get_bravais_lattice(pbc=pbc).name
    probe = KPath(cell.array, segments, special, (), density, lattice)
    counts = tuple(
        tuple(
            max(
                1,
                math.ceil(
                    np.linalg.norm(probe.cartesian(special[b] - special[a])) * density - 1e-9
                ),
            )
            for a, b in itertools.pairwise(seg)
        )
        for seg in segments
    )
    return KPath(cell.array.copy(), segments, special, counts, float(density), lattice)


__all__ = [
    "DEFAULT_PATH_DENSITY",
    "KPath",
    "KPathError",
    "kpath",
    "kpath_issues",
    "pretty_label",
]
