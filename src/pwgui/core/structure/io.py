# SPDX-License-Identifier: GPL-3.0-or-later
"""Reading and writing structures (via ASE), keeping QE species labels, constraints and moments.

extXYZ is the lossless canonical format (used by the project store): kinds go to a ``kinds``
column, fixed components to ASE's ``move_mask``, moments to ``initial_magmoms``, the label to
``info['label']``.
"""

from __future__ import annotations

import io
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from numpy.typing import NDArray

from pwgui.core.structure.model import Structure
from pwgui.errors import StructureError

log = logging.getLogger(__name__)

DEFAULT_VACUUM = 10.0  # Å on each side when boxing a cell-less molecule


class MissingCellError(StructureError):
    """The file has no 3D unit cell; read it again with ``vacuum=`` to box it."""


#: ASE format names for QE inputs; their species labels are read separately (ASE drops them)
QE_INPUT_FORMATS = frozenset({"espresso-in"})
_QE_CARD = re.compile(
    r"^\s*(ATOMIC_SPECIES|ATOMIC_POSITIONS|K_POINTS|CELL_PARAMETERS|CONSTRAINTS|OCCUPATIONS|"
    r"ATOMIC_VELOCITIES|ATOMIC_FORCES|ADDITIONAL_K_POINTS|SOLVENTS|HUBBARD)\b",
    re.IGNORECASE,
)


def fixed_from_constraints(atoms: Atoms) -> NDArray[np.bool_]:
    """(nat, 3) mask of frozen cartesian components from FixAtoms / FixCartesian constraints."""
    from ase.constraints import FixAtoms, FixCartesian

    fixed = np.zeros((len(atoms), 3), dtype=bool)
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            fixed[constraint.index] = True
        elif isinstance(constraint, FixCartesian):
            fixed[constraint.index] |= np.asarray(constraint.mask, dtype=bool)
        else:
            log.warning(
                "Constraint %s is not supported and was ignored; only fixed atoms and fixed "
                "cartesian components map to QE's if_pos.",
                type(constraint).__name__,
            )
    return fixed


def magmoms_from_atoms(atoms: Atoms) -> NDArray[np.float64] | None:
    """Initial collinear moments, or None if the atoms carry none."""
    if not atoms.has("initial_magmoms"):
        return None
    moments = np.asarray(atoms.get_initial_magnetic_moments(), dtype=np.float64)
    if moments.ndim != 1:
        raise StructureError(
            "Non-collinear initial moments (3-vectors) are not supported yet; give one collinear "
            "moment per atom."
        )
    return moments


def qe_position_labels(text: str) -> list[str]:
    """Species labels of the ATOMIC_POSITIONS card of a pw.x input, in site order."""
    labels: list[str] = []
    inside = False
    for raw in text.splitlines():
        line = raw.split("!", 1)[0].split("#", 1)[0].strip()
        card = _QE_CARD.match(line)
        if card:
            inside = card.group(1).upper() == "ATOMIC_POSITIONS"
            continue
        if inside and line:
            if line.startswith("&") or line == "/":
                inside = False
                continue
            labels.append(line.split()[0])
    return labels


def _qe_input_as_ibrav0(path: Path) -> str | io.StringIO:
    """A pw.x input with ``ibrav ≠ 0`` rewritten as ``ibrav = 0`` (ASE reads only those), as a
    file object; the path itself otherwise."""
    from pwgui.core.qe.latgen import LatticeError, input_ibrav, to_ibrav0

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return str(path)  # ASE reports it
    try:
        if input_ibrav(text) == 0:
            return str(path)
        return io.StringIO(to_ibrav0(text))
    except LatticeError as exc:
        raise StructureError(f"{path}: {exc}") from None


def _guess_format(path: Path, format: str | None) -> str | None:
    if format:
        return format
    if path.suffix.lower() in {".in", ".pwi"}:
        return "espresso-in"
    if path.suffix.lower() == ".pwo":
        return "espresso-out"
    return None  # ASE decides


def read_structure(
    path: str | Path, format: str | None = None, index: int = -1, vacuum: float | None = None
) -> Structure:
    """Read one frame (default: the last) of a structure file.

    QE species labels (``Fe1``, ``Fe2``) are kept from pw.x inputs. Files without a cell (e.g.
    molecules in .xyz) raise StructureError unless ``vacuum`` (Å) is given, in which case the atoms
    are centered in a box with that much vacuum on each side (pbc off).
    """
    from ase.io import read

    path = Path(path)
    fmt = _guess_format(path, format)
    source: Any = str(path)
    if fmt in QE_INPUT_FORMATS:
        source = _qe_input_as_ibrav0(path)
    try:
        result: Any = read(source, index=index, format=fmt)
    except FileNotFoundError:
        raise StructureError(f"{path}: file not found.") from None
    except Exception as exc:  # ASE raises many types for unreadable input
        hint = f" (format {fmt})" if fmt else ""
        raise StructureError(
            f"{path}: could not read a structure{hint}: {exc}. Check the file or pass the format "
            "explicitly."
        ) from exc
    atoms: Atoms = result[-1] if isinstance(result, list) else result
    if len(atoms) == 0:
        raise StructureError(f"{path}: the file contains no atoms.")
    provenance: dict[str, Any] = {"source": "file", "path": str(path), "format": fmt or "auto"}
    if atoms.cell.rank < 3:
        if vacuum is None:
            raise MissingCellError(
                f"{path}: the structure has no (or an incomplete) unit cell. QE needs a 3D cell: "
                f"read it with a vacuum box (e.g. vacuum={DEFAULT_VACUUM:g} Å)."
            )
        atoms = atoms.copy()
        atoms.center(vacuum=vacuum)
        atoms.pbc = False
        provenance["boxed_vacuum"] = vacuum
    kinds = None
    if fmt in QE_INPUT_FORMATS:
        # ASE maps starting_magnetization by element (wrong for Fe1/Fe2), and it is a calculation
        # parameter (partly a fraction of valence charge), not a moment in μB: do not import it.
        atoms = atoms.copy()
        atoms.arrays.pop("initial_magmoms", None)
        text = (
            source.getvalue()
            if isinstance(source, io.StringIO)
            else path.read_text(encoding="utf-8", errors="replace")
        )
        labels = qe_position_labels(text)
        if len(labels) == len(atoms):
            kinds = labels
        else:
            log.warning("%s: could not match species labels to atoms; using element symbols.", path)
    label = str(atoms.info.get("label", "")) or path.stem
    try:
        return Structure.from_ase(atoms, kinds=kinds, label=label, provenance=provenance)
    except StructureError as exc:
        raise StructureError(f"{path}: {exc}") from exc


def write_structure(structure: Structure, path: str | Path, format: str | None = None) -> Path:
    """Write a structure. extXYZ (the default for .xyz/.extxyz) is lossless; other formats may drop
    species labels, constraints or moments (as the format allows)."""
    from ase.io import write

    path = Path(path)
    atoms = structure.to_ase()
    fmt = format or ("extxyz" if path.suffix.lower() in {".xyz", ".extxyz"} else None)
    if fmt == "extxyz":
        atoms.info["label"] = structure.label
    write(str(path), atoms, format=fmt)
    return path


__all__ = [
    "DEFAULT_VACUUM",
    "MissingCellError",
    "fixed_from_constraints",
    "magmoms_from_atoms",
    "qe_position_labels",
    "read_structure",
    "write_structure",
]
