# SPDX-License-Identifier: GPL-3.0-or-later
"""Bulk builders: crystals from a space group and their asymmetric unit, supercells and other
integer cell transforms, primitive and conventional cells.

Every builder returns a new :class:`Structure`. Its provenance names the parent (when there is one),
the operation and its parameters, so a built structure can be rebuilt. Each builder has an
``*_issues`` function for forms: error-level issues mean the builder raises
:class:`~pwgui.errors.StructureError` with the same message. Space groups use ASE's setting 1:
monoclinic groups have the unique axis b, rhombohedral groups use hexagonal axes.
"""

from __future__ import annotations

import dataclasses
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pwgui.core.qe.validate import Issue
from pwgui.core.structure.model import Structure, check_kind
from pwgui.core.structure.symmetry import DEFAULT_SYMPREC, crystal_system, standardize
from pwgui.errors import StructureError

#: atoms closer than this (Å) after expanding the asymmetric unit are an error
MIN_DISTANCE = 0.5
#: a supercell with more atoms than this is allowed, with a warning
LARGE_SUPERCELL = 2000
#: loose tolerance (Å) used to tell whether a structure's symmetry depends on the tolerance
LOOSE_SYMPREC = 0.1

PARAMETERS = ("a", "b", "c", "alpha", "beta", "gamma")
#: lattice parameters a user gives per crystal system (the others follow from the group)
FREE_PARAMETERS: dict[str, tuple[str, ...]] = {
    "triclinic": PARAMETERS,
    "monoclinic": ("a", "b", "c", "beta"),
    "orthorhombic": ("a", "b", "c"),
    "tetragonal": ("a", "c"),
    "trigonal": ("a", "c"),
    "hexagonal": ("a", "c"),
    "cubic": ("a",),
}


@dataclass(frozen=True)
class CrystalSite:
    """One site of the asymmetric unit: element, fractional position, optional QE kind label and
    initial moment (μB)."""

    element: str
    position: tuple[float, float, float]
    kind: str = ""
    moment: float | None = None


@dataclass(frozen=True)
class CrystalSpec:
    """A crystal by space group (number or Hermann–Mauguin symbol), lattice parameters (Å,
    degrees; the ones the group fixes may be left out) and its asymmetric unit."""

    spacegroup: int | str
    sites: tuple[CrystalSite, ...]
    lattice: Mapping[str, float] = field(default_factory=dict)
    label: str = ""


# --------------------------------------------------------------------------- space groups
def _compact(symbol: str) -> str:
    return re.sub(r"[\s_]", "", symbol)


@cache
def _symbols() -> dict[str, int]:
    from ase.spacegroup import Spacegroup

    return {_compact(Spacegroup(n).symbol): n for n in range(1, 231)}


def spacegroup_number(spacegroup: int | str) -> int:
    """The number (1–230) of a space group given by number or Hermann–Mauguin symbol, with or
    without spaces (``Fm-3m``, ``P 63 m c``, ``P6_3mc``)."""
    if isinstance(spacegroup, int) or str(spacegroup).strip().isdigit():
        number = int(spacegroup)
        if 1 <= number <= 230:
            return number
        raise StructureError(f"Space group {number} does not exist: they are numbered 1 to 230.")
    number_of = _symbols()
    key = _compact(str(spacegroup))
    if key in number_of:
        return number_of[key]
    raise StructureError(
        f"Unknown space group {spacegroup!r}. Give its number (1–230) or its full "
        "Hermann–Mauguin symbol, e.g. Fm-3m or P6_3mc."
    )


def spacegroup_symbol(number: int) -> str:
    """The short Hermann–Mauguin symbol of space group ``number`` in spglib's style, screw axes
    with an underscore (``P6_3mc``, ``P2_1/c``)."""
    from ase.spacegroup import Spacegroup

    tokens = str(Spacegroup(spacegroup_number(number)).symbol).split()
    return "".join(re.sub(r"^([2346])([1-5])", r"\1_\2", t) for t in tokens)


def free_parameters(spacegroup: int | str) -> tuple[str, ...]:
    """The lattice parameters a user chooses for this space group, e.g. ``("a", "c")``."""
    return FREE_PARAMETERS[crystal_system(spacegroup_number(spacegroup))]


def cell_parameters(
    spacegroup: int | str, lattice: Mapping[str, float]
) -> tuple[float, float, float, float, float, float]:
    """All six lattice parameters, the fixed ones derived from the crystal system. Free
    parameters that are missing raise StructureError."""
    system = crystal_system(spacegroup_number(spacegroup))
    missing = [p for p in FREE_PARAMETERS[system] if lattice.get(p) is None]
    if missing:
        raise StructureError(
            f"A {system} cell needs {', '.join(missing)}: give "
            + ("it." if len(missing) == 1 else "them.")
        )
    a = float(lattice["a"])
    b = float(lattice.get("b") or a) if "b" in FREE_PARAMETERS[system] else a
    c = float(lattice.get("c") or a) if "c" in FREE_PARAMETERS[system] else a
    alpha = beta = gamma = 90.0
    if system == "triclinic":
        alpha, beta, gamma = (float(lattice[p]) for p in ("alpha", "beta", "gamma"))
    elif system == "monoclinic":
        beta = float(lattice["beta"])
    elif system in ("trigonal", "hexagonal"):
        gamma = 120.0
    return a, b, c, alpha, beta, gamma


# --------------------------------------------------------------------------- crystal
def _expand(spec: CrystalSpec) -> Any:
    from ase.spacegroup import crystal
    from ase.spacegroup.spacegroup import SpacegroupValueError

    number = spacegroup_number(spec.spacegroup)
    cellpar = cell_parameters(number, spec.lattice)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return crystal(
                [site.element for site in spec.sites],
                [site.position for site in spec.sites],
                spacegroup=number,
                cellpar=list(cellpar),
                onduplicates="error",
            )
    except SpacegroupValueError as exc:
        pair = [int(n) + 1 for n in re.findall(r"\d+", str(exc))[:2]]
        if len(pair) == 2:
            raise StructureError(
                f"Sites {pair[0]} and {pair[1]} are equivalent in {spacegroup_symbol(number)}: "
                "give each set of equivalent positions once."
            ) from exc
        raise StructureError(f"The sites cannot be expanded: {exc}") from exc
    except (ValueError, KeyError) as exc:
        raise StructureError(f"The crystal cannot be built: {exc}") from exc


def _closest_pair(structure: Structure) -> tuple[float, int, int] | None:
    """(distance, i, j) of the closest two atoms, periodic images included."""
    if structure.nat < 2:
        return None
    from ase.geometry import get_distances

    _, dist = get_distances(structure.positions, cell=structure.cell, pbc=structure.pbc)
    dist[np.diag_indices_from(dist)] = np.inf
    i, j = np.unravel_index(int(np.argmin(dist)), dist.shape)
    return float(dist[i, j]), int(min(i, j)), int(max(i, j))


def _check_sites(spec: CrystalSpec) -> list[Issue]:
    from ase.data import atomic_numbers

    issues: list[Issue] = []
    if not spec.sites:
        issues.append(Issue("error", "build.no_sites", "Add at least one site.", "sites"))
    for n, site in enumerate(spec.sites, start=1):
        where = f"sites.{n}"
        element = site.element.strip()
        if atomic_numbers.get(element, 0) <= 0:
            issues.append(
                Issue(
                    "error",
                    "build.element",
                    f"Site {n}: {site.element!r} is not a chemical element (e.g. Fe, O).",
                    where,
                )
            )
            continue
        if site.kind:
            try:
                check_kind(site.kind, element)
            except StructureError as exc:
                issues.append(Issue("error", "build.kind", f"Site {n}: {exc}", where))
    return issues


def _check_lattice(spec: CrystalSpec) -> list[Issue]:
    try:
        number = spacegroup_number(spec.spacegroup)
    except StructureError as exc:
        return [Issue("error", "build.spacegroup", str(exc), "spacegroup")]
    try:
        cellpar = cell_parameters(number, spec.lattice)
    except StructureError as exc:
        return [Issue("error", "build.lattice", str(exc), "lattice")]
    issues = []
    for name, value in zip(PARAMETERS, cellpar, strict=True):
        if name in ("a", "b", "c") and not value > 0:
            issues.append(
                Issue("error", "build.lattice", f"{name} must be positive.", f"lattice.{name}")
            )
        elif name not in ("a", "b", "c") and not 0 < value < 180:
            issues.append(
                Issue(
                    "error",
                    "build.lattice",
                    f"{name} must be between 0 and 180°.",
                    f"lattice.{name}",
                )
            )
    if not issues:
        alpha, beta, gamma = np.radians(cellpar[3:])
        cos = np.cos([alpha, beta, gamma])
        volume2 = 1 - (cos**2).sum() + 2 * cos.prod()
        if volume2 <= 1e-8:
            issues.append(
                Issue(
                    "error",
                    "build.lattice",
                    "These angles give no cell (zero volume): each angle must be smaller "
                    "than the sum of the other two.",
                    "lattice",
                )
            )
    return issues


def crystal_issues(spec: CrystalSpec) -> list[Issue]:
    """What stops (errors) or questions (warnings) building ``spec``."""
    issues = _check_lattice(spec) + _check_sites(spec)
    if any(i.level == "error" for i in issues):
        return issues
    try:
        structure = _build_crystal(spec)
    except StructureError as exc:
        return [Issue("error", "build.equivalent_sites", str(exc), "sites")]
    closest = _closest_pair(structure)
    if closest is not None and closest[0] < MIN_DISTANCE:
        distance, i, j = closest
        issues.append(
            Issue(
                "error",
                "build.overlap",
                f"Atoms {i + 1} and {j + 1} are {distance:.2f} Å apart after applying the "
                "symmetry: check the positions and the lattice parameters.",
                "sites",
            )
        )
    return issues


def _build_crystal(spec: CrystalSpec) -> Structure:
    atoms = _expand(spec)
    orbit = np.asarray(atoms.arrays["spacegroup_kinds"], dtype=int)
    symbols = atoms.get_chemical_symbols()
    kinds = tuple(spec.sites[k].kind or symbols[i] for i, k in enumerate(orbit))
    moments = [spec.sites[k].moment for k in orbit]
    magmoms = None
    if any(m is not None for m in moments):
        magmoms = np.array([m or 0.0 for m in moments], dtype=float)
    number = spacegroup_number(spec.spacegroup)
    params = {
        "spacegroup": number,
        "lattice": dict(zip(PARAMETERS, cell_parameters(number, spec.lattice), strict=True)),
        "sites": [
            {
                "element": s.element,
                "position": list(s.position),
                **({"kind": s.kind} if s.kind else {}),
                **({"moment": s.moment} if s.moment is not None else {}),
            }
            for s in spec.sites
        ],
    }
    structure = Structure(
        cell=atoms.cell[:],
        positions=atoms.positions,
        numbers=atoms.numbers,
        kinds=kinds,
        magmoms=magmoms,
        provenance={"op": "crystal", "params": params},
    )
    from ase.formula import Formula

    formula = Formula(structure.formula).reduce()[0].format("metal")
    label = spec.label or f"{formula} ({spacegroup_symbol(number)})"
    return dataclasses.replace(structure, label=label)


def build_crystal(spec: CrystalSpec) -> Structure:
    """The crystal ``spec`` describes; StructureError for anything :func:`crystal_issues` calls
    an error."""
    errors = [i for i in crystal_issues(spec) if i.level == "error"]
    if errors:
        raise StructureError(errors[0].message)
    return _build_crystal(spec)


# --------------------------------------------------------------------------- supercells
def supercell_matrix(matrix: ArrayLike) -> NDArray[np.int64]:
    """A 3×3 integer matrix from three integers (a diagonal) or nine values (rows: the new
    lattice vectors in units of the old ones)."""
    values = np.asarray(matrix, dtype=float)
    if values.shape == (3,):
        values = np.diag(values)
    elif values.size == 9:
        values = values.reshape(3, 3)
    else:
        raise StructureError("A supercell needs three integers (e.g. 2 2 1) or a 3×3 matrix.")
    if not np.allclose(values, np.round(values)):
        raise StructureError("Supercell matrix entries must be integers.")
    return np.round(values).astype(np.int64)


def supercell_issues(structure: Structure, matrix: ArrayLike) -> list[Issue]:
    """What stops or questions building this supercell."""
    try:
        m = supercell_matrix(matrix)
    except StructureError as exc:
        return [Issue("error", "build.matrix", str(exc), "matrix")]
    det = round(float(np.linalg.det(m)))
    if det == 0:
        return [
            Issue(
                "error",
                "build.matrix",
                "The matrix is singular: its rows must be three independent lattice vectors.",
                "matrix",
            )
        ]
    if det < 0:
        return [
            Issue(
                "error",
                "build.matrix",
                "The matrix turns the cell inside out (negative determinant): swap two rows "
                "or change the sign of one.",
                "matrix",
            )
        ]
    nat = structure.nat * det
    if nat > LARGE_SUPERCELL:
        return [
            Issue(
                "warning",
                "build.large",
                f"The supercell has {nat} atoms: a plane-wave calculation of that size needs a "
                "cluster.",
                "matrix",
            )
        ]
    return []


def supercell(structure: Structure, matrix: ArrayLike) -> Structure:
    """The supercell whose lattice vectors are ``matrix @ structure.cell``. Kinds, moments and
    fixed components follow their atoms."""
    errors = [i for i in supercell_issues(structure, matrix) if i.level == "error"]
    if errors:
        raise StructureError(errors[0].message)
    from ase.build import make_supercell

    m = supercell_matrix(matrix)
    atoms = structure.to_ase()
    atoms.set_constraint()
    atoms.new_array("source", np.arange(structure.nat))
    big = make_supercell(atoms, m)
    source = np.asarray(big.arrays["source"], dtype=int)
    assert structure.fixed is not None
    return structure.replace(
        op="supercell",
        cell=big.cell[:],
        positions=big.positions,
        numbers=big.numbers,
        kinds=tuple(structure.kinds[i] for i in source),
        fixed=structure.fixed[source],
        magmoms=None if structure.magmoms is None else structure.magmoms[source],
    ).with_params(matrix=m.tolist())


# --------------------------------------------------------------------------- standard cells
def standardize_issues(structure: Structure, symprec: float = DEFAULT_SYMPREC) -> list[Issue]:
    """Notes for primitive/conventional cells: the symmetry found depends on the tolerance, or
    the structure has constrained atoms (standard cells drop the constraints)."""
    from pwgui.core.structure.symmetry import symmetry_info

    issues = []
    try:
        strict = symmetry_info(structure, symprec)
        loose = symmetry_info(structure, max(symprec, LOOSE_SYMPREC))
    except StructureError as exc:
        return [Issue("error", "build.symmetry", str(exc), "symprec")]
    if strict.number != loose.number:
        issues.append(
            Issue(
                "info",
                "build.tolerance",
                f"The space group is {strict} at a {symprec:g} Å tolerance but {loose} at "
                f"{max(symprec, LOOSE_SYMPREC):g} Å: the structure is close to a higher "
                "symmetry. Raise the tolerance to symmetrize it.",
                "symprec",
            )
        )
    assert structure.fixed is not None
    if structure.fixed.any():
        issues.append(
            Issue(
                "warning",
                "build.constraints_dropped",
                "Fixed atoms are freed: the standard cell's atoms are not the same sites.",
                "symprec",
            )
        )
    return issues


def primitive_cell(structure: Structure, symprec: float = DEFAULT_SYMPREC) -> Structure:
    """spglib's standardized primitive cell (rotated to its standard orientation)."""
    return standardize(structure, to_primitive=True, symprec=symprec).with_params(symprec=symprec)


def conventional_cell(structure: Structure, symprec: float = DEFAULT_SYMPREC) -> Structure:
    """spglib's standardized conventional cell (rotated to its standard orientation)."""
    return standardize(structure, to_primitive=False, symprec=symprec).with_params(symprec=symprec)


#: a gas molecule's box has at least this much vacuum on every side (Å)
MIN_BOX_VACUUM = 12.0


def molecule_issues(name: str, vacuum: float = MIN_BOX_VACUUM) -> list[Issue]:
    """What stops or questions building a molecule in a box (``name``: an ASE g2 molecule)."""
    from ase.collections import g2

    issues: list[Issue] = []
    if name not in g2.names:
        issues.append(
            Issue(
                "error",
                "build.molecule",
                f"No molecule {name!r} in the g2 set (e.g. O2, H2, N2, CO, CO2, H2O, NH3, CH4).",
                "name",
            )
        )
    if vacuum < MIN_BOX_VACUUM:
        issues.append(
            Issue(
                "warning",
                "build.vacuum",
                f"{vacuum:g} Å of vacuum is less than {MIN_BOX_VACUUM:g} Å: the molecule's "
                "images may interact.",
                "vacuum",
            )
        )
    return issues


def molecule_in_box(name: str, vacuum: float = MIN_BOX_VACUUM) -> Structure:
    """A gas-phase molecule in a cubic box with ``vacuum`` Å on every side (for gas references of
    the phase diagrams: run it at the Γ point). Open shells carry their initial moments
    (O₂ is a triplet)."""
    errors = [i for i in molecule_issues(name, vacuum) if i.level == "error"]
    if errors:
        raise StructureError(errors[0].message)
    from ase.build import molecule

    atoms = molecule(name)
    extent = float(np.ptp(atoms.positions, axis=0).max())
    side = extent + 2.0 * vacuum
    atoms.set_cell([side, side, side])
    atoms.center()
    atoms.pbc = True
    moments = atoms.get_initial_magnetic_moments()
    return Structure(
        cell=atoms.cell[:],
        positions=atoms.positions,
        numbers=atoms.numbers,
        magmoms=np.asarray(moments, float) if np.any(moments) else None,
        label=f"{name} in a box",
        provenance={"op": "molecule", "params": {"name": name, "vacuum": float(vacuum)}},
    )


def provenance_params(structure: Structure) -> dict[str, Any]:
    """The parameters of the builder that made ``structure`` (empty for other operations)."""
    params = structure.provenance.get("params")
    return dict(params) if isinstance(params, Mapping) else {}


def site_list(values: Sequence[Sequence[Any]]) -> tuple[CrystalSite, ...]:
    """Sites from ``(element, x, y, z)`` rows (for the CLI and tests)."""
    return tuple(
        CrystalSite(str(row[0]), (float(row[1]), float(row[2]), float(row[3]))) for row in values
    )


__all__ = [
    "FREE_PARAMETERS",
    "LARGE_SUPERCELL",
    "MIN_BOX_VACUUM",
    "MIN_DISTANCE",
    "CrystalSite",
    "CrystalSpec",
    "build_crystal",
    "cell_parameters",
    "conventional_cell",
    "crystal_issues",
    "free_parameters",
    "molecule_in_box",
    "molecule_issues",
    "primitive_cell",
    "provenance_params",
    "site_list",
    "spacegroup_number",
    "spacegroup_symbol",
    "standardize_issues",
    "supercell",
    "supercell_issues",
    "supercell_matrix",
]
