# SPDX-License-Identifier: GPL-3.0-or-later
"""Boxes filled with molecules (M9 WP3), packed by Packmol: liquids and gases in a box of their own,
or a solvent in the empty space of another structure.

Packmol runs in a temporary directory and gives the same result for the same seed. It places rigid
molecules at least ``tolerance`` Å apart, also across the periodic boundaries; the result is a
start for a relaxation or for molecular dynamics, not an equilibrated liquid.
"""

from __future__ import annotations

import dataclasses
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from pwgui.core.codes.detect import missing_message
from pwgui.core.qe.validate import Issue, has_errors
from pwgui.core.structure import _program
from pwgui.core.structure.model import Structure
from pwgui.errors import StructureError

if TYPE_CHECKING:
    from pwgui.config import Config

DEFAULT_TOLERANCE = 2.0
#: g/cm³ of 1 u/Å³
DENSITY_UNIT = 1.66053906660
#: more atoms than this take hours or days with DFT
MANY_ATOMS = 300
#: seconds after which Packmol is stopped: a box it cannot fill in that time is too full
TIMEOUT_S = 120.0


@dataclass(frozen=True)
class Component:
    """``count`` copies of a molecule, whose atoms lie together (not cut by a cell's faces)."""

    molecule: Structure
    count: int

    @property
    def name(self) -> str:
        return self.molecule.label or self.molecule.formula


@dataclass(frozen=True)
class PackSpec:
    """What to pack and where: ``around`` a structure (in its cell, between the heights
    ``z_range``), or in a new box, given by its ``box`` edges (Å) or, as a cube, by its
    ``density`` (g/cm³)."""

    components: tuple[Component, ...]
    box: tuple[float, float, float] | None = None
    density: float | None = None
    around: Structure | None = None
    z_range: tuple[float, float] | None = None  # Å
    tolerance: float = DEFAULT_TOLERANCE
    seed: int = 1


def molecule(name: str) -> Structure:
    """A molecule by its name in ASE's g2 set."""
    from pwgui.core.structure.build import molecule_in_box

    return molecule_in_box(name).replace(op="molecule", label=name)


def molecule_from_file(path: str | Path) -> Structure:
    """The molecule in a structure file, with or without a cell (packing ignores it)."""
    from pwgui.core.structure.io import DEFAULT_VACUUM, read_structure

    found = read_structure(path, vacuum=DEFAULT_VACUUM)
    return found if found.label else dataclasses.replace(found, label=Path(path).stem)


def _in_pieces(molecule: Structure) -> bool:
    """Atoms without a bond to the rest: usually a molecule cut by the faces of its cell."""
    from ase.neighborlist import build_neighbor_list
    from scipy.sparse.csgraph import connected_components

    atoms = molecule.to_ase()
    atoms.pbc = False
    bonds = build_neighbor_list(atoms, self_interaction=False).get_connectivity_matrix()
    return bool(connected_components(bonds, directed=False)[0] > 1)


def _masses(structure: Structure) -> float:
    from ase.data import atomic_masses

    return float(sum(atomic_masses[z] for z in structure.numbers))


def cell_of(spec: PackSpec) -> np.ndarray | None:
    """The cell the molecules go into (None while the box is not given)."""
    if spec.around is not None:
        return np.asarray(spec.around.cell)
    if spec.box is not None:
        return np.diag(spec.box)
    if spec.density is not None and spec.density > 0:
        mass = sum(_masses(c.molecule) * c.count for c in spec.components)
        return np.eye(3) * float((mass * DENSITY_UNIT / spec.density) ** (1 / 3))
    return None


def density(structure: Structure) -> float:
    """g/cm³."""
    return _masses(structure) * DENSITY_UNIT / structure.volume


def pack_issues(spec: PackSpec) -> list[Issue]:
    """What stops or questions the packing (Packmol itself may still find no room)."""

    def error(code: str, message: str, where: str) -> Issue:
        return Issue("error", f"pack.{code}", message, where)

    if not spec.components or sum(c.count for c in spec.components) < 1:
        return [error("empty", "Add at least one molecule.", "components")]
    issues = []
    if any(c.count < 0 for c in spec.components):
        issues.append(error("count", "The number of molecules cannot be negative.", "components"))
    if not 0.5 <= spec.tolerance <= 10:
        issues.append(
            error(
                "tolerance", "The shortest distance must be 0.5 to 10 Å (2 is usual).", "tolerance"
            )
        )
    for name in dict.fromkeys(
        c.name for c in spec.components if c.count and _in_pieces(c.molecule)
    ):
        text = f"{name}: some atoms are not bonded to the rest. Is the molecule cut by its cell?"
        issues.append(Issue("warning", "pack.pieces", text, "components"))
    if spec.around is None and spec.density is not None and spec.density <= 0:
        issues.append(error("density", "The density must be positive (g/cm³).", "density"))
    cell = cell_of(spec)
    if cell is None:
        if not has_errors(issues):
            issues.append(error("box", "Give the box's edges or a density.", "box"))
        return issues
    edges = np.diag(cell)
    if not np.allclose(cell, np.diag(edges), atol=1e-4) or np.any(edges <= 0):
        issues.append(
            error(
                "cell",
                "Packmol fills rectangular cells with a, b and c along x, y and z only. Make one "
                "with Supercell / Transform first.",
                "around",
            )
        )
        return issues
    low, high = spec.z_range or (0.0, float(edges[2]))
    if not 0 <= low < high <= edges[2] + 1e-6:
        issues.append(
            error("range", f"The heights must lie between 0 and {edges[2]:.2f} Å.", "z_range")
        )
        return issues
    nat = sum(c.count * c.molecule.nat for c in spec.components)
    nat += spec.around.nat if spec.around is not None else 0
    if nat > MANY_ATOMS:
        issues.append(
            Issue(
                "warning",
                "pack.many_atoms",
                f"{nat} atoms: DFT runs of this size take very long.",
                "components",
            )
        )
    if min(edges) < 2 * spec.tolerance:
        issues.append(error("box", "The box is too narrow for the shortest distance.", "box"))
    return issues


def _xyz(structure: Structure) -> str:
    """Element names and positions, all digits; the label is not read by Packmol."""
    rows = [
        f"{symbol} {x:.10f} {y:.10f} {z:.10f}"
        for symbol, (x, y, z) in zip(structure.symbols, structure.positions, strict=True)
    ]
    return "\n".join([str(structure.nat), "PWGui", *rows]) + "\n"


def packmol_input(spec: PackSpec) -> dict[str, str]:
    """The files Packmol reads, by name; ``pack.inp`` is its input."""
    cell = cell_of(spec)
    assert cell is not None
    a, b, c = (float(x) for x in np.diag(cell))
    low, high = spec.z_range or (0.0, c)
    lines = [
        f"tolerance {spec.tolerance:.4f}",
        f"seed {spec.seed}",
        "filetype xyz",
        "output packed.xyz",
        f"pbc 0. 0. 0. {a:.6f} {b:.6f} {c:.6f}",
    ]
    files = {}
    if spec.around is not None:
        # Packmol refuses fixed atoms outside the cell
        inside = np.asarray(spec.around.positions) % np.diag(cell)
        files["around.xyz"] = _xyz(spec.around.replace(op="wrap", positions=inside))
        lines += [
            "structure around.xyz",
            "  number 1",
            "  fixed 0. 0. 0. 0. 0. 0.",
            "end structure",
        ]
    for i, part in enumerate(spec.components, start=1):
        if part.count == 0:
            continue
        files[f"molecule{i}.xyz"] = _xyz(part.molecule)
        lines += [f"structure molecule{i}.xyz", f"  number {part.count}"]
        if spec.z_range is not None:
            lines.append(f"  inside box 0. 0. {low:.6f} {a:.6f} {b:.6f} {high:.6f}")
        lines.append("end structure")
    files["pack.inp"] = "\n".join(lines) + "\n"
    return files


def _read_xyz(path: Path, nat: int) -> np.ndarray:
    try:
        rows = path.read_text(encoding="utf-8").splitlines()
        positions = np.array([[float(x) for x in r.split()[1:4]] for r in rows[2 : 2 + nat]])
    except (OSError, ValueError) as exc:
        raise StructureError(f"Packmol's result cannot be read ({exc}).") from None
    if positions.shape != (nat, 3):
        raise StructureError(f"Packmol wrote {len(positions)} atoms instead of {nat}.")
    return positions


def pack(
    spec: PackSpec,
    cfg: Config,
    timeout_s: float = TIMEOUT_S,
    cancelled: Callable[[], bool] = _program.never,
) -> Structure:
    """Run Packmol. Raises StructureError when it finds no room. Blocks: off the GUI thread."""
    issues = [i for i in pack_issues(spec) if i.level == "error"]
    if has_errors(issues):
        raise StructureError(issues[0].message)
    program = cfg.find_executable("packmol")
    if program is None:
        raise StructureError(missing_message(cfg, "packmol"))
    cell = cell_of(spec)
    assert cell is not None
    parts = [(p.molecule, p.count) for p in spec.components if p.count]
    if spec.around is not None:
        parts.insert(0, (spec.around, 1))
    numbers = np.concatenate([np.tile(s.numbers, n) for s, n in parts])
    with tempfile.TemporaryDirectory(prefix="pwgui-packmol-") as tmp:
        for name, text in packmol_input(spec).items():
            (Path(tmp) / name).write_text(text, encoding="utf-8")
        try:
            code, output = _program.run(
                [str(program)],
                Path(tmp),
                stdin=Path(tmp) / "pack.inp",
                timeout_s=timeout_s,
                cancelled=cancelled,
            )
        except _program.OutOfTime:
            raise StructureError(
                f"Packmol found no room for the molecules in {timeout_s:g} s. Use a larger box, "
                "fewer molecules or a smaller shortest distance."
            ) from None
        if code != 0:
            errors = [x.strip() for x in output.splitlines() if "ERROR" in x]
            if errors and "did not converge" not in output:
                raise StructureError(f"Packmol stopped: {errors[0]}")
            raise StructureError(
                "Packmol found no room for the molecules. Use a larger box, fewer molecules or a "
                "smaller shortest distance."
            )
        positions = _read_xyz(Path(tmp) / "packed.xyz", len(numbers))
    around = spec.around
    kinds = [k for s, n in parts for k in tuple(s.kinds) * n]
    fixed = np.concatenate([np.tile(s.fixed, (n, 1)) for s, n in parts])
    moments = None
    if any(s.magmoms is not None for s, _ in parts):
        moments = np.concatenate(
            [np.tile(np.zeros(s.nat) if s.magmoms is None else s.magmoms, n) for s, n in parts]
        )
    if around is not None:
        positions[: around.nat] = around.positions  # exactly, not with Packmol's digits
    names = " + ".join(f"{p.count} {p.name}" for p in spec.components if p.count)
    provenance: dict[str, object] = {
        "op": "pack",
        "params": {
            "molecules": [[p.name, p.count] for p in spec.components if p.count],
            "tolerance": spec.tolerance,
            "seed": spec.seed,
            "z_range": None if spec.z_range is None else list(spec.z_range),
        },
    }
    if around is not None:
        provenance["parent"] = around.id
    return Structure(
        cell=cell,
        positions=positions,
        numbers=numbers,
        kinds=tuple(kinds),
        fixed=fixed,
        magmoms=moments,
        label=names if around is None else f"{around.label or around.formula} + {names}",
        provenance=provenance,
    )


def parse_components(texts: Sequence[str]) -> tuple[Component, ...]:
    """``H2O:32`` or ``ethanol.xyz:4`` (a name in ASE's g2 set, or a structure file)."""
    from ase.collections import g2

    out = []
    for text in texts:
        name, sep, count = text.rpartition(":")
        if not sep or not count.strip().isdigit():
            raise StructureError(f"{text!r}: give a molecule and its number, e.g. H2O:32.")
        found = molecule(name) if name in g2.names else molecule_from_file(name)
        out.append(Component(found, int(count)))
    return tuple(out)


__all__ = [
    "DEFAULT_TOLERANCE",
    "Component",
    "PackSpec",
    "cell_of",
    "density",
    "molecule",
    "molecule_from_file",
    "pack",
    "pack_issues",
    "packmol_input",
    "parse_components",
]
