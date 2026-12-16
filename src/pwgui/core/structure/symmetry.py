# SPDX-License-Identifier: GPL-3.0-or-later
"""Space-group analysis and standardization with spglib.

Sites are typed by (kind, magnetic moment), so different species labels or an AFM ordering lower
the symmetry exactly as QE will see it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import spglib

from pwgui.core.structure.model import Structure
from pwgui.errors import StructureError

# spglib >= 2.5: raise SpglibError instead of returning None (and silence its deprecation warning)
if hasattr(spglib, "error"):
    spglib.error.OLD_ERROR_HANDLING = False

DEFAULT_SYMPREC = 1e-5  # Å; matches pw.x's default tolerance order of magnitude


@dataclass(frozen=True)
class SymmetryInfo:
    """Space group of a structure, from spglib."""

    number: int  # space-group number, 1–230
    international: str  # Hermann–Mauguin short symbol, e.g. "Fd-3m"
    hall: str
    pointgroup: str
    n_operations: int
    crystal_system: str
    symprec: float

    def __str__(self) -> str:
        return f"{self.international} (#{self.number})"


def crystal_system(number: int) -> str:
    """Crystal system for a space-group number (1–230)."""
    for upper, name in (
        (2, "triclinic"),
        (15, "monoclinic"),
        (74, "orthorhombic"),
        (142, "tetragonal"),
        (167, "trigonal"),
        (194, "hexagonal"),
        (230, "cubic"),
    ):
        if number <= upper:
            return name
    raise ValueError(f"invalid space-group number {number}")


def _spglib_cell(s: Structure) -> tuple[Any, ...]:
    keys = [
        (kind, 0.0 if s.magmoms is None else round(float(m), 3))
        for kind, m in zip(
            s.kinds, s.magmoms if s.magmoms is not None else [0.0] * s.nat, strict=True
        )
    ]
    type_of = {key: i + 1 for i, key in enumerate(dict.fromkeys(keys))}
    types = [type_of[k] for k in keys]
    return (np.array(s.cell), s.scaled_positions % 1.0, types), {v: k for k, v in type_of.items()}


def symmetry_info(s: Structure, symprec: float = DEFAULT_SYMPREC) -> SymmetryInfo:
    """Space group of the structure (kinds and moments distinguish sites)."""
    cell, _ = _spglib_cell(s)
    try:
        data = spglib.get_symmetry_dataset(cell, symprec=symprec)
    except Exception as exc:  # spglib.error.SpglibError
        raise StructureError(f"Symmetry analysis failed: {exc}") from exc
    if data is None:
        raise StructureError("Symmetry analysis failed (spglib returned no result).")
    return SymmetryInfo(
        number=int(data.number),
        international=str(data.international),
        hall=str(data.hall),
        pointgroup=str(data.pointgroup),
        n_operations=len(data.rotations),
        crystal_system=crystal_system(int(data.number)),
        symprec=symprec,
    )


def standardize(
    s: Structure, to_primitive: bool = True, symprec: float = DEFAULT_SYMPREC
) -> Structure:
    """Standardized conventional (or primitive) cell. Constraints are dropped (sites move)."""
    cell, key_of_type = _spglib_cell(s)
    try:
        result = spglib.standardize_cell(cell, to_primitive=to_primitive, symprec=symprec)
    except Exception as exc:
        raise StructureError(f"Standardization failed: {exc}") from exc
    if result is None:
        raise StructureError("Standardization failed (spglib returned no result).")
    lattice, scaled, types = result
    element_of = s.kind_table()
    kinds = tuple(key_of_type[int(t)][0] for t in types)
    from ase.data import atomic_numbers

    numbers = [atomic_numbers[element_of[k]] for k in kinds]
    magmoms = None if s.magmoms is None else [key_of_type[int(t)][1] for t in types]
    basis = np.asarray(lattice, dtype=float)
    return s.replace(
        op="standardize_primitive" if to_primitive else "standardize_conventional",
        cell=basis,
        positions=np.asarray(scaled, dtype=float) @ basis,
        numbers=numbers,
        kinds=kinds,
        fixed=None,
        magmoms=magmoms,
    )


def internal_degrees_of_freedom(s: Structure, symprec: float = DEFAULT_SYMPREC) -> int:
    """How many atomic coordinates the space group leaves free, rigid translations excluded:
    0 for diamond Si or rock salt (forces vanish by symmetry at any volume), 1 for wurtzite's
    u. The dimension of the symmetric displacements (the trace of their projector) minus that
    of the symmetric translations; fixed atoms are not considered."""
    if s.nat < 2:
        return 0
    cell, _ = _spglib_cell(s)
    try:
        data = spglib.get_symmetry(cell, symprec=symprec)
    except Exception as exc:  # spglib.error.SpglibError
        raise StructureError(f"Symmetry analysis failed: {exc}") from exc
    if data is None:
        raise StructureError("Symmetry analysis failed (spglib returned no result).")
    frac = s.scaled_positions % 1.0
    lattice = np.asarray(s.cell, dtype=float)
    rotations = np.asarray(data["rotations"], dtype=float)
    trace_all = 0.0
    for rotation, translation in zip(rotations, data["translations"], strict=True):
        image = frac @ rotation.T + translation
        for i in range(s.nat):  # the atom j that atom i lands on
            diff = frac - image[i]
            diff -= np.round(diff)
            j = int(np.argmin(np.linalg.norm(diff @ lattice, axis=1)))
            if j == i:  # only atoms mapped onto themselves add to the trace
                trace_all += float(np.trace(rotation))
    n_ops = len(rotations)
    symmetric = trace_all / n_ops
    translations = float(np.trace(rotations.sum(axis=0))) / n_ops
    return max(0, round(symmetric - translations))


__all__ = [
    "SymmetryInfo",
    "crystal_system",
    "internal_degrees_of_freedom",
    "standardize",
    "symmetry_info",
]
