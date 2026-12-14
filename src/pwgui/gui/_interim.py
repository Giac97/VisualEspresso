# SPDX-License-Identifier: GPL-3.0-or-later
"""Temporary stand-ins for core APIs that do not exist yet.

The GUI skeleton was built before the M0 core work packages. Every function here names the core
API that replaces it. When that work package lands, delete the function and call the core API from
the GUI instead. Do **not** add new logic here: anything non-trivial belongs in ``pwgui.core``.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms


def read_atoms(path: str | Path) -> Atoms:
    """TODO(M0 WP4): replace with ``pwgui.core.structure.io.read_structure``."""
    from ase.io import read

    atoms = read(str(path))
    if isinstance(atoms, list):  # multi-frame files: take the last frame
        atoms = atoms[-1]
    return atoms


def example_structures() -> dict[str, Atoms]:
    """Built-in demo structures (kept after WP4, moved to core as ``structure.examples``)."""
    from ase.build import bulk

    return {
        "Si (diamond)": bulk("Si", "diamond", a=5.431),
        "Al (fcc)": bulk("Al", "fcc", a=4.05),
        "Fe (bcc, magnetic)": bulk("Fe", "bcc", a=2.87),
        "NaCl (rocksalt, conventional)": bulk("NaCl", "rocksalt", a=5.64, cubic=True),
    }


@dataclass(frozen=True)
class StructureSummary:
    formula: str
    nat: int
    lengths: tuple[float, float, float]
    angles: tuple[float, float, float]
    volume: float
    density: float  # g/cm^3
    spacegroup: str
    pbc: tuple[bool, bool, bool]


def structure_summary(atoms: Atoms) -> StructureSummary:
    """TODO(M0 WP4): replace with ``Structure`` properties and ``core.structure.symmetry``."""
    import spglib

    if hasattr(spglib, "error"):  # spglib >= 2.5: raise SpglibError instead of returning None
        spglib.error.OLD_ERROR_HANDLING = False
    cellpar = atoms.cell.cellpar()
    volume = float(atoms.get_volume()) if atoms.cell.rank == 3 else float("nan")
    density = float(atoms.get_masses().sum()) / volume * 1.66053906660 if volume else float("nan")
    try:
        cell = (atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers)
        sg = spglib.get_spacegroup(cell, symprec=1e-5) or "?"
    except Exception:  # degenerate cells, molecules
        sg = "?"
    return StructureSummary(
        formula=atoms.get_chemical_formula(mode="hill"),
        nat=len(atoms),
        lengths=(float(cellpar[0]), float(cellpar[1]), float(cellpar[2])),
        angles=(float(cellpar[3]), float(cellpar[4]), float(cellpar[5])),
        volume=volume,
        density=density,
        spacegroup=sg,
        pbc=(bool(atoms.pbc[0]), bool(atoms.pbc[1]), bool(atoms.pbc[2])),
    )


def kmesh_from_spacing(atoms: Atoms, spacing: float) -> tuple[int, int, int]:
    """TODO(M0 WP4): replace with ``pwgui.core.qe.kpoints.mesh_from_spacing``.

    Spacing in 1/Å *including* 2π (VASP KSPACING convention, not ase.io.espresso's).
    """
    recip = atoms.cell.reciprocal()  # without 2π
    mesh = []
    for i in range(3):
        if not atoms.pbc[i]:
            mesh.append(1)
            continue
        mesh.append(max(1, math.ceil(2 * math.pi * float(np.linalg.norm(recip[i])) / spacing)))
    return (mesh[0], mesh[1], mesh[2])


def default_pseudo_dirs() -> list[Path]:
    """QE's own default: $ESPRESSO_PSEUDO, else ~/espresso/pseudo."""
    env = os.environ.get("ESPRESSO_PSEUDO")
    return [Path(env)] if env else [Path.home() / "espresso" / "pseudo"]


def pseudos_for_element(element: str, dirs: list[Path]) -> list[Path]:
    """TODO(M0 WP5): replace with ``PseudoLibrary.for_element``.

    Matches by filename prefix only; the real library reads the UPF header.
    """
    found: list[Path] = []
    for d in dirs:
        if not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            if f.suffix.lower() != ".upf":
                continue
            stem = f.name
            for sep in (".", "_", "-"):
                stem = stem.split(sep)[0]
            if stem.lower() == element.lower():
                found.append(f)
    return found


def _fortran(value: Any) -> str:
    if isinstance(value, bool):
        return ".true." if value else ".false."
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def format_preview(
    atoms: Atoms,
    parameters: Mapping[str, Mapping[str, Any]],
    kmesh: tuple[int, int, int],
    pseudos: Mapping[str, str],
) -> str:
    """TODO(M0 WP6): replace with ``PwCalculation.to_text()``. Preview only, not a valid writer."""
    lines: list[str] = []
    calc = str(parameters.get("control", {}).get("calculation", "scf"))
    order = ["control", "system", "electrons"]
    if calc in {"relax", "md", "vc-relax", "vc-md"}:
        order.append("ions")
    if calc in {"vc-relax", "vc-md"}:
        order.append("cell")
    species = list(dict.fromkeys(atoms.get_chemical_symbols()))
    managed = {"system": {"ibrav": 0, "nat": len(atoms), "ntyp": len(species)}}
    for nl in order:
        values = {**managed.get(nl, {}), **parameters.get(nl, {})}
        lines.append(f"&{nl.upper()}")
        lines.extend(f"  {k} = {_fortran(v)}" for k, v in values.items())
        lines.append("/")
    from ase.data import atomic_masses, atomic_numbers

    lines.append("ATOMIC_SPECIES")
    for s in species:
        pseudo = pseudos.get(s) or "<choose a pseudopotential>"
        lines.append(f"  {s:<3} {atomic_masses[atomic_numbers[s]]:10.4f}  {pseudo}")
    lines.append("ATOMIC_POSITIONS crystal")
    for s, p in zip(atoms.get_chemical_symbols(), atoms.get_scaled_positions(), strict=True):
        lines.append(f"  {s:<3} {p[0]:14.10f} {p[1]:14.10f} {p[2]:14.10f}")
    lines.append("K_POINTS automatic")
    lines.append(f"  {kmesh[0]} {kmesh[1]} {kmesh[2]} 0 0 0")
    lines.append("CELL_PARAMETERS angstrom")
    for v in atoms.cell[:]:
        lines.append(f"  {v[0]:14.10f} {v[1]:14.10f} {v[2]:14.10f}")
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class Issue:
    """Mirrors the planned ``pwgui.core.qe.validate.Issue`` (M0 WP6)."""

    level: str  # "error" | "warning" | "info"
    code: str
    message: str
    where: str | None = None


def quick_checks(
    parameters: Mapping[str, Mapping[str, Any]], pseudos: Mapping[str, str]
) -> list[Issue]:
    """TODO(M0 WP6): replace with ``PwCalculation.validate()``. A handful of rules for the demo."""
    issues: list[Issue] = []
    system = parameters.get("system", {})
    ecutwfc = float(system.get("ecutwfc", 0) or 0)
    ecutrho = float(system.get("ecutrho", 4 * ecutwfc) or 0)
    if ecutwfc and ecutrho < 4 * ecutwfc:
        issues.append(
            Issue(
                "error",
                "cutoff.ecutrho_too_small",
                f"ecutrho ({ecutrho:g} Ry) must be at least 4 × ecutwfc ({4 * ecutwfc:g} Ry).",
                "system.ecutrho",
            )
        )
    if system.get("occupations") == "smearing" and not system.get("degauss"):
        issues.append(
            Issue(
                "error",
                "smearing.no_degauss",
                "Smearing needs a width (degauss > 0).",
                "system.degauss",
            )
        )
    if system.get("nspin") == 2:
        issues.append(
            Issue(
                "info",
                "magnetism.starting_magnetization",
                "Spin-polarized: per-kind starting magnetization will be set from site moments "
                "(M1).",
                "system.nspin",
            )
        )
    for el, p in pseudos.items():
        if not p:
            issues.append(
                Issue(
                    "error",
                    "pseudo.missing",
                    f"No pseudopotential selected for {el}.",
                    f"kind:{el}",
                )
            )
    return issues
