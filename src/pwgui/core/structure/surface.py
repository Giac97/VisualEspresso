# SPDX-License-Identifier: GPL-3.0-or-later
"""Surface slabs: a bulk crystal cut along Miller indices into a number of atomic layers, with
vacuum, in every distinct termination.

Conventions every later step relies on:
- Miller indices refer to the bulk's standardized conventional cell (spglib), as is usual;
  hexagonal cells also take four Miller–Bravais indices.
- A **layer** is a plane of atoms: heights along the surface normal within ``tolerance`` (Å).
  ``layers`` counts these, so "3 layers of Pt(111)" is three atomic planes.
- The slab is centred in its cell. The first two lattice vectors lie in the surface (a along x,
  b in the xy plane) and the third is normal to them (along z). ``vacuum`` is the total gap
  between the top layer and the bottom layer's periodic image.

pymatgen (the optional ``builders`` extra) gives the oriented, in-plane-primitive stacking; the
layers, terminations and cell are PWGui's.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.validate import Issue
from pwgui.core.structure.model import Structure
from pwgui.errors import StructureError

#: atoms within this height (Å) along the normal are one layer
LAYER_TOLERANCE = 0.3
#: default vacuum (Å) between a slab and its periodic image
DEFAULT_VACUUM = 15.0
#: a bulk with a gap at least this wide (Å) along some axis is already a slab or a molecule
BULK_GAP = 5.0
#: below this vacuum (Å) a slab interacts with its image (warning)
MIN_VACUUM = 8.0
#: more atoms than this in a slab: warning
LARGE_SLAB = 500


@dataclass(frozen=True)
class SlabSpec:
    """How to cut a slab: Miller indices, atomic layers, total vacuum (Å), which termination
    (index into :func:`terminations`) and how many bottom layers to fix."""

    miller: tuple[int, ...]
    layers: int = 4
    vacuum: float = DEFAULT_VACUUM
    termination: int = 0
    fix_bottom: int = 0
    tolerance: float = LAYER_TOLERANCE


@dataclass(frozen=True)
class Termination:
    """One distinct slab of a spec: its bottom and top layers' compositions, whether a symmetry
    maps one surface onto the other, and whether it has the bulk's composition."""

    index: int
    bottom: str
    top: str
    symmetric: bool
    stoichiometric: bool
    structure: Structure
    #: height (Å) of the top layer above the next one down (0 for a single layer)
    top_spacing: float = 0.0
    #: e.g. "Cl top, Na bottom (asymmetric)"; adds the top spacing when only it tells two
    #: terminations apart
    description: str = ""


def _describe(t: Termination, with_spacing: bool) -> str:
    sides = t.top if t.top == t.bottom else f"{t.top} top, {t.bottom} bottom"
    if with_spacing:
        sides += f", top layer {t.top_spacing:.2f} Å above the next"
    notes = ["symmetric" if t.symmetric else "asymmetric"]
    if not t.stoichiometric:
        notes.append("not stoichiometric")
    return f"{sides} ({', '.join(notes)})"


# --------------------------------------------------------------------------- helpers
def miller_indices(values: Sequence[int] | str) -> tuple[int, int, int]:
    """Three Miller indices from three integers, four Miller–Bravais ones (h k i l, with
    i = −(h + k)), or text such as ``111``, ``1,1,0``, ``1 -1 0`` or ``10-10``."""
    if isinstance(values, str):
        text = values.strip()
        parts = (
            re.findall(r"-?\d+", text) if re.search(r"[\s,]", text) else re.findall(r"-?\d", text)
        )
        values = [int(v) for v in parts]
    indices = [int(v) for v in values]
    if len(indices) == 4:
        h, k, i, l_ = indices
        if i != -(h + k):
            raise StructureError(
                f"In Miller–Bravais indices ({h} {k} {i} {l_}) the third must be −(h + k) = "
                f"{-(h + k)}."
            )
        indices = [h, k, l_]
    if len(indices) != 3:
        raise StructureError("Give three Miller indices (e.g. 1 1 1) or four for hexagonal cells.")
    if not any(indices):
        raise StructureError("Miller indices (0 0 0) name no plane: at least one must be nonzero.")
    divisor = math.gcd(*indices)
    return (indices[0] // divisor, indices[1] // divisor, indices[2] // divisor)


def miller_text(miller: Sequence[int]) -> str:
    """``(111)``, ``(1-10)``: the indices as written in surface science."""
    return "(" + "".join(str(int(m)) for m in miller) + ")"


def group_layers(
    heights: NDArray[np.float64], tolerance: float = LAYER_TOLERANCE
) -> list[list[int]]:
    """Indices of ``heights`` grouped into layers (within ``tolerance`` of their neighbour),
    bottom to top."""
    order = np.argsort(heights, kind="stable")
    groups: list[list[int]] = [[int(order[0])]]
    for a, b in itertools.pairwise(order):
        if heights[b] - heights[a] > tolerance:
            groups.append([])
        groups[-1].append(int(b))
    return groups


def slab_normal(structure: Structure) -> NDArray[np.float64]:
    """Unit normal of the plane of the first two lattice vectors."""
    n = np.cross(structure.cell[0], structure.cell[1])
    return np.asarray(n / np.linalg.norm(n), dtype=float)


def slab_layers(structure: Structure, tolerance: float = LAYER_TOLERANCE) -> list[list[int]]:
    """A slab's atoms grouped into layers along its normal, bottom to top. The slab must not
    cross the cell boundary along the normal (PWGui's slabs are centred)."""
    return group_layers(structure.positions @ slab_normal(structure), tolerance)


def is_symmetric_slab(structure: Structure, symprec: float = 1e-3, axis: int = 2) -> bool:
    """Whether a symmetry of the slab maps its normal (cell vector ``axis``, by default the
    third) onto minus itself, so both surfaces are the same. Kinds and magnetic moments tell
    sites apart."""
    import spglib

    from pwgui.core.structure.symmetry import _spglib_cell

    cell, _ = _spglib_cell(structure)
    data = spglib.get_symmetry(cell, symprec=symprec)
    if data is None:
        return False
    # fractional rotations act on column vectors: column ``axis`` is the image of that vector
    others = [i for i in range(3) if i != axis]
    return any(
        r[axis, axis] == -1 and all(r[i, axis] == 0 for i in others) for r in data["rotations"]
    )


def _formula(symbols: Sequence[str]) -> str:
    from ase.formula import Formula

    return str(Formula("".join(symbols)).reduce()[0].format("metal"))


def _bulk_gaps(structure: Structure) -> float:
    """Widest atom-free gap (Å) along any cell axis, measured normal to the other two."""
    spacing = 1.0 / np.linalg.norm(np.linalg.inv(structure.cell).T, axis=1)
    frac = structure.scaled_positions % 1.0
    widest = 0.0
    for axis in range(3):
        f = np.sort(frac[:, axis])
        gaps = np.diff(np.concatenate([f, [f[0] + 1.0]]))
        widest = max(widest, float(gaps.max() * spacing[axis]))
    return widest


def builders_available() -> bool:
    """Whether pymatgen (the ``builders`` extra) is installed."""
    import importlib.util

    return importlib.util.find_spec("pymatgen") is not None


def _require_pymatgen() -> None:
    if not builders_available():
        raise StructureError(
            "Slabs need pymatgen, which is not installed. Install the builders extra: "
            "pip install 'pwgui[builders]' (or conda install -c conda-forge pymatgen)."
        )


# --------------------------------------------------------------------------- stacking
def _to_pymatgen(structure: Structure) -> Any:
    from pymatgen.core.lattice import Lattice
    from pymatgen.core.structure import Structure as PmgStructure

    s = PmgStructure(
        Lattice(structure.cell),
        structure.symbols,
        structure.positions,
        coords_are_cartesian=True,
        site_properties={"source": list(range(structure.nat))},
    )
    return s


def _stack(
    conventional: Structure, miller: tuple[int, int, int], needed: int, tolerance: float
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.int64],
    list[list[int]],
    int,
]:
    """A thick slab of bulk stacking along ``miller`` with at least ``needed`` layers:
    (in-plane a, b, Cartesian positions, source indices into ``conventional``, layers bottom to
    top, layers per bulk period)."""
    from pymatgen.core.surface import SlabGenerator

    bulk = _to_pymatgen(conventional)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        probe = SlabGenerator(bulk, miller, 1.0, 1.0, primitive=False)
        oriented = probe.oriented_unit_cell
        matrix = oriented.lattice.matrix
        normal = np.cross(matrix[0], matrix[1])
        normal /= np.linalg.norm(normal)
        period = float(abs(matrix[2] @ normal))
        heights = (oriented.cart_coords @ normal) % period
        per_period = len(group_layers(np.concatenate([heights, heights + period]), tolerance)) // 2
        per_period = max(per_period, 1)
        repeats = math.ceil(needed / per_period) + 2
        for _ in range(4):
            gen = SlabGenerator(
                bulk,
                miller,
                period * repeats,
                10.0,
                primitive=True,
                center_slab=False,
                in_unit_planes=False,
            )
            slab = gen.get_slabs(filter_out_sym_slabs=False)[0]
            a, b = slab.lattice.matrix[0], slab.lattice.matrix[1]
            n = np.cross(a, b)
            n /= np.linalg.norm(n)
            positions = slab.cart_coords
            layers = group_layers(positions @ n, tolerance)
            if len(layers) >= needed:
                source = np.asarray(slab.site_properties["source"], dtype=int)
                return a, b, positions, source, layers, per_period
            repeats *= 2
    raise StructureError(f"Could not stack {needed} layers along {miller_text(miller)}.")


def _cut(
    conventional: Structure,
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    positions: NDArray[np.float64],
    source: NDArray[np.int64],
    chosen: list[list[int]],
    vacuum: float,
) -> Structure:
    """The slab of the ``chosen`` layers (bottom to top) in the standard frame: a along x, b in
    the xy plane, c along z, centred."""
    a, b = reduce_2d(a, b)
    n = np.cross(a, b)
    n /= np.linalg.norm(n)
    rows = [i for layer in chosen for i in layer]
    r = positions[rows]
    height = r @ n
    inplane = np.linalg.lstsq(np.array([a, b]).T, (r - np.outer(height, n)).T, rcond=None)[0].T
    inplane %= 1.0
    inplane[np.isclose(inplane, 1.0, atol=1e-9)] = 0.0
    la, lb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    gamma = math.acos(float(np.clip(a @ b / (la * lb), -1.0, 1.0)))
    thickness = float(np.max(height) - np.min(height))
    length = thickness + vacuum
    cell = np.array(
        [[la, 0.0, 0.0], [lb * math.cos(gamma), lb * math.sin(gamma), 0.0], [0.0, 0.0, length]]
    )
    z = height - float(np.min(height)) + vacuum / 2
    cart = inplane @ cell[:2] + np.outer(z, [0.0, 0.0, 1.0])
    src = source[rows]
    return Structure(
        cell=cell,
        positions=cart,
        numbers=conventional.numbers[src],
        kinds=tuple(conventional.kinds[i] for i in src),
        magmoms=None if conventional.magmoms is None else conventional.magmoms[src],
    )


def reduce_2d(
    a: NDArray[np.float64], b: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The shortest basis of the 2D lattice (a, b) (Gauss reduction), same orientation
    (a × b keeps its direction), with an angle of 90° or more (120° for hexagonal lattices)."""
    a, b = np.array(a, float), np.array(b, float)
    for _ in range(100):
        if b @ b < a @ a - 1e-12:
            a, b = b, -a  # swap keeping a × b
        m = round(float(a @ b) / float(a @ a))
        if m == 0:
            break
        b = b - m * a
    if a @ b > 1e-9:  # acute: (b, −a) is the obtuse basis, same orientation
        a, b = b, -a
    return a, b


def _same(x: Structure, y: Structure) -> bool:
    if x.nat != y.nat or sorted(x.kinds) != sorted(y.kinds):
        return False
    from pymatgen.analysis.structure_matcher import StructureMatcher

    matcher = StructureMatcher(primitive_cell=False, scale=False, attempt_supercell=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bool(matcher.fit(_to_pymatgen(x), _to_pymatgen(y)))


# --------------------------------------------------------------------------- slabs
def _spec_issues(bulk: Structure, spec: SlabSpec) -> list[Issue]:
    issues = []
    try:
        miller_indices(spec.miller)
    except StructureError as exc:
        issues.append(Issue("error", "slab.miller", str(exc), "miller"))
    if spec.layers < 1:
        issues.append(Issue("error", "slab.layers", "A slab needs at least one layer.", "layers"))
    if not 0 <= spec.fix_bottom < max(spec.layers, 1):
        issues.append(
            Issue(
                "error",
                "slab.fix_bottom",
                f"Fix fewer layers than the slab has ({spec.layers}): at least the top one "
                "must move.",
                "fix_bottom",
            )
        )
    if spec.vacuum <= 0:
        issues.append(Issue("error", "slab.vacuum", "The vacuum must be positive.", "vacuum"))
    elif spec.vacuum < MIN_VACUUM:
        issues.append(
            Issue(
                "warning",
                "slab.thin_vacuum",
                f"{spec.vacuum:g} Å of vacuum lets the slab interact with its periodic image: "
                f"use at least {MIN_VACUUM:g} Å (a work function needs it).",
                "vacuum",
            )
        )
    if not 0 < spec.tolerance < 1.0:
        issues.append(
            Issue("error", "slab.tolerance", "The layer tolerance must be 0–1 Å.", "tolerance")
        )
    if not all(bulk.pbc) or _bulk_gaps(bulk) >= BULK_GAP:
        issues.append(
            Issue(
                "error",
                "slab.not_bulk",
                "Slabs are cut from a bulk crystal, and this structure already has vacuum. "
                "Start from the bulk.",
                "structure",
            )
        )
    if not builders_available():
        issues.append(
            Issue(
                "error",
                "slab.no_pymatgen",
                "Slabs need pymatgen: install the builders extra "
                "(conda install -c conda-forge pymatgen).",
                None,
            )
        )
    return issues


def terminations(bulk: Structure, spec: SlabSpec) -> list[Termination]:
    """Every distinct slab of ``spec.layers`` layers along ``spec.miller`` (all terminations;
    ``spec.termination`` and ``fix_bottom`` are ignored here)."""
    errors = [i for i in _spec_issues(bulk, spec) if i.level == "error"]
    if errors:
        raise StructureError(errors[0].message)
    _require_pymatgen()
    from pwgui.core.structure.build import conventional_cell

    miller = miller_indices(spec.miller)
    conventional = conventional_cell(bulk)
    a, b, positions, source, layers, per_period = _stack(
        conventional, miller, spec.layers + 2 * len(conventional.kinds) + 2, spec.tolerance
    )
    per_period = min(per_period, len(layers) - spec.layers)
    bulk_formula = _formula(bulk.symbols)
    found: list[Termination] = []
    for start in range(1, per_period + 1):  # skip the thick slab's own bottom layer
        chosen = layers[start : start + spec.layers]
        if len(chosen) < spec.layers:
            break
        slab = _cut(conventional, a, b, positions, source, chosen, spec.vacuum)
        if any(_same(slab, t.structure) for t in found):
            continue
        own = slab_layers(slab, spec.tolerance)
        z = slab.positions[:, 2]
        spacing = float(z[own[-1]].mean() - z[own[-2]].mean()) if len(own) > 1 else 0.0
        found.append(
            Termination(
                index=len(found),
                bottom=_formula([slab.symbols[i] for i in own[0]]),
                top=_formula([slab.symbols[i] for i in own[-1]]),
                symmetric=is_symmetric_slab(slab),
                stoichiometric=_formula(slab.symbols) == bulk_formula,
                structure=slab,
                top_spacing=spacing,
            )
        )
    keys = [_describe(t, False) for t in found]
    return [
        dataclasses.replace(t, description=_describe(t, keys.count(keys[t.index]) > 1))
        for t in found
    ]


def slab_issues(bulk: Structure, spec: SlabSpec) -> list[Issue]:
    """What stops or questions cutting this slab."""
    issues = _spec_issues(bulk, spec)
    if any(i.level == "error" for i in issues):
        return issues
    choices = terminations(bulk, spec)
    if not 0 <= spec.termination < len(choices):
        return [
            *issues,
            Issue(
                "error",
                "slab.termination",
                f"There are {len(choices)} terminations: choose 1 to {len(choices)}.",
                "termination",
            ),
        ]
    chosen = choices[spec.termination]
    if not chosen.stoichiometric:
        issues.append(
            Issue(
                "warning",
                "slab.stoichiometry",
                f"The slab's composition ({_formula(chosen.structure.symbols)}) differs from the "
                "bulk's: its surface energy is not defined without chemical potentials. Change "
                "the number of layers or the termination for a stoichiometric slab.",
                "layers",
            )
        )
    if chosen.structure.nat > LARGE_SLAB:
        issues.append(
            Issue(
                "warning",
                "slab.large",
                f"The slab has {chosen.structure.nat} atoms: fewer layers or a lower-index "
                "surface keep it affordable.",
                "layers",
            )
        )
    return issues


def build_slab(bulk: Structure, spec: SlabSpec) -> Structure:
    """The slab ``spec`` describes, with provenance back to ``bulk``."""
    errors = [i for i in slab_issues(bulk, spec) if i.level == "error"]
    if errors:
        raise StructureError(errors[0].message)
    slab = terminations(bulk, spec)[spec.termination].structure
    if spec.fix_bottom:
        fixed = np.zeros((slab.nat, 3), dtype=bool)
        for layer in slab_layers(slab, spec.tolerance)[: spec.fix_bottom]:
            fixed[layer] = True
        slab = slab.replace(op="fix", fixed=fixed)
    miller = miller_indices(spec.miller)
    label = f"{_formula(bulk.symbols)}{miller_text(miller)}, {spec.layers} layers"
    return dataclasses.replace(
        slab,
        label=label,
        provenance={
            "parent": bulk.id,
            "op": "slab",
            "params": {
                "miller": list(miller),
                "layers": spec.layers,
                "vacuum": spec.vacuum,
                "termination": spec.termination,
                "fix_bottom": spec.fix_bottom,
                "tolerance": spec.tolerance,
            },
        },
    )


__all__ = [
    "DEFAULT_VACUUM",
    "LAYER_TOLERANCE",
    "SlabSpec",
    "Termination",
    "build_slab",
    "builders_available",
    "group_layers",
    "is_symmetric_slab",
    "miller_indices",
    "miller_text",
    "slab_issues",
    "slab_layers",
    "slab_normal",
    "terminations",
]
