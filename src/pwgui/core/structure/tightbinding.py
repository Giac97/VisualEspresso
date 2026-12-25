# SPDX-License-Identifier: GPL-3.0-or-later
"""Quick relaxation with GFN-xTB (M9 WP3), a semi-empirical method: a better start for DFT.

tblite computes the energy and the forces; ASE's optimizer moves the atoms, in a fixed cell. The
optimizer of the ``xtb`` program is not used: it also changes a periodic cell, and took a box of
water from 10 to 4900 Å while it reported success.

Decision G4: xTB gives structures only. Its energies are not kept with the result, so they
never appear beside DFT energies. tblite knows the Γ point only: small cells get a warning.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from pwgui.core.codes.detect import missing_message
from pwgui.core.qe.validate import Issue
from pwgui.core.structure import _program
from pwgui.core.structure.model import Structure
from pwgui.errors import StructureError

if TYPE_CHECKING:
    from pwgui.config import Config

Method = Literal["gfn1", "gfn2"]
METHODS: dict[Method, str] = {
    "gfn2": "GFN2-xTB (molecules, more accurate)",
    "gfn1": "GFN1-xTB (faster in periodic cells)",
}
#: the last element the methods know
LAST_ELEMENT = 86
#: width (Å) of a periodic cell below which the Γ point is not enough
NARROW = 8.0


@dataclass(frozen=True)
class XtbOptions:
    method: Method = "gfn1"
    charge: int = 0
    unpaired: int = 0
    fmax_ev_ang: float = 0.1  # DFT continues from here
    max_steps: int = 200
    threads: int = 1


@dataclass(frozen=True)
class XtbProgress:
    step: int
    fmax_ev_ang: float


@dataclass(frozen=True, eq=False)
class XtbResult:
    structure: Structure
    converged: bool
    steps: int
    fmax_ev_ang: float
    largest_move: float  # Å

    def issues(self) -> list[Issue]:
        if self.converged:
            return []
        text = (
            f"Not converged after {self.steps} steps: the largest force is still "
            f"{self.fmax_ev_ang:.2f} eV/Å. Allow more steps, or let DFT go on from here."
        )
        return [Issue("warning", "xtb.not_converged", text, "steps")]


def options_for(cfg: Config, **changes: Any) -> XtbOptions:
    """The defaults, with as many threads as a calculation of ``cfg`` has processes."""
    return XtbOptions(**{"threads": max(1, cfg.default_nprocs), **changes})


def _bonded_directions(structure: Structure) -> np.ndarray:
    """The cell vectors along which bonds join an atom to its own images: not those of a molecule
    or a liquid, whose bands are flat."""
    from ase.neighborlist import natural_cutoffs, neighbor_list

    atoms = structure.to_ase()
    found = np.zeros(3, bool)
    bonds: dict[int, list[tuple[int, np.ndarray]]] = {}
    cutoffs = [1.1 * radius for radius in natural_cutoffs(atoms)]
    for i, j, shift in zip(*neighbor_list("ijS", atoms, cutoffs), strict=True):
        bonds.setdefault(int(i), []).append((int(j), shift))
    image: dict[int, np.ndarray] = {}  # the cell in which each atom was reached
    for first in range(structure.nat):
        if first in image:
            continue
        image[first] = np.zeros(3, int)
        todo = [first]
        while todo:
            i = todo.pop()
            for j, shift in bonds.get(i, []):
                reached = image[i] + shift
                if j not in image:
                    image[j] = reached
                    todo.append(j)
                else:
                    found |= reached != image[j]
    return found


def xtb_issues(structure: Structure, options: XtbOptions) -> list[Issue]:
    issues = []
    heavy = sorted({s for s, z in zip(structure.symbols, structure.numbers, strict=True)
                    if z > LAST_ELEMENT})  # fmt: skip
    if heavy:
        issues.append(
            Issue("error", "xtb.element", f"GFN-xTB has no parameters for {', '.join(heavy)}.", "")
        )
    if options.fmax_ev_ang <= 0 or options.max_steps < 1:
        issues.append(
            Issue("error", "xtb.settings", "The force and the steps must be positive.", "fmax")
        )
    electrons = int(sum(structure.numbers)) - options.charge
    if (electrons - options.unpaired) % 2 or options.unpaired < 0:
        issues.append(
            Issue(
                "error",
                "xtb.unpaired",
                f"{electrons} electrons cannot have {options.unpaired} unpaired ones: use an "
                f"{'odd' if electrons % 2 else 'even'} number.",
                "unpaired",
            )
        )
    if structure.fixed is not None and bool(np.all(structure.fixed)):
        issues.append(Issue("error", "xtb.fixed", "All atoms are fixed: nothing can move.", ""))
    widths = 1 / np.linalg.norm(np.linalg.inv(structure.cell), axis=0)
    narrow = widths[_bonded_directions(structure) & (widths < NARROW)]
    if len(narrow):
        issues.append(
            Issue(
                "warning",
                "xtb.gamma",
                f"The cell is only {min(narrow):.1f} Å wide and tblite uses the Γ point only: the "
                "forces are not reliable. Relax a supercell, or use DFT.",
                "",
            )
        )
    if options.charge and any(structure.pbc):
        issues.append(
            Issue("warning", "xtb.charge", "A charged cell repeats without end.", "charge")
        )
    return issues


def _gen(structure: Structure) -> str:
    """DFTB+'s format: it keeps the order of the atoms and all digits."""
    periodic = any(structure.pbc)
    symbols = list(structure.symbols)
    elements = list(dict.fromkeys(symbols))
    lines = [f"{structure.nat} {'S' if periodic else 'C'}", " ".join(elements)]
    for i, (s, (x, y, z)) in enumerate(zip(symbols, structure.positions, strict=True), start=1):
        lines.append(f"{i} {elements.index(s) + 1} {x:.12f} {y:.12f} {z:.12f}")
    if periodic:
        lines += ["0 0 0", *(" ".join(f"{x:.12f}" for x in row) for row in structure.cell)]
    return "\n".join(lines) + "\n"


def energy_and_forces(
    structure: Structure,
    options: XtbOptions,
    program: Path,
    workdir: Path,
    cancelled: Callable[[], bool] = _program.never,
) -> tuple[float, np.ndarray]:
    """One run of tblite in ``workdir`` (eV, eV/Å). It starts from the last run's charges there."""
    from ase.units import Bohr, Hartree

    (workdir / "in.gen").write_text(_gen(structure), encoding="ascii")
    out = workdir / "out.json"
    out.unlink(missing_ok=True)
    argv = [str(program), "run", "--method", options.method, "--grad", "grad.txt"]
    argv += ["--charge", str(options.charge), "--spin", str(options.unpaired)]
    argv += ["--restart", "last.npz", "--json", out.name, "in.gen"]
    code, text = _program.run(argv, workdir, threads=options.threads, cancelled=cancelled)
    try:
        data = json.loads(out.read_text(encoding="utf-8")) if code == 0 else None
    except (OSError, ValueError):
        data = None
    if data is None or "gradient" not in data:
        reason = [x.strip() for x in text.splitlines() if x.strip() and not x.startswith("#")]
        raise StructureError(f"tblite stopped: {reason[-1] if reason else 'no message'}")
    forces = -np.asarray(data["gradient"], float).reshape(-1, 3) * Hartree / Bohr
    energy = float(data["energy"]) * Hartree
    if forces.shape != (structure.nat, 3) or not np.all(np.isfinite(forces)):
        raise StructureError("tblite's forces are not usable: the atoms may be too close.")
    return energy, forces


def relax(
    structure: Structure,
    options: XtbOptions,
    cfg: Config,
    progress: Callable[[XtbProgress], None] | None = None,
    cancelled: Callable[[], bool] = _program.never,
) -> XtbResult:
    """Relax the atoms of ``structure`` that are not fixed, in its cell. Blocks for seconds to
    minutes: off the GUI thread. Raises StructureError, ``Cancelled`` when stopped."""
    from ase.calculators.calculator import Calculator, all_changes
    from ase.optimize import FIRE, LBFGS

    for issue in xtb_issues(structure, options):
        if issue.level == "error":
            raise StructureError(issue.message)
    found = cfg.find_executable("tblite")
    if found is None:
        raise StructureError(missing_message(cfg, "tblite"))
    program: Path = found
    with tempfile.TemporaryDirectory(prefix="pwgui-xtb-") as tmp:

        class Tblite(Calculator):
            implemented_properties = ["energy", "forces"]  # noqa: RUF012 - ASE wants a list

            def calculate(
                self, atoms: Any = None, properties: Any = None, system_changes: Any = all_changes
            ) -> None:
                super().calculate(atoms, properties, system_changes)  # type: ignore[no-untyped-call]
                moved = structure.replace(op="xtb", positions=atoms.positions)
                energy, forces = energy_and_forces(moved, options, program, Path(tmp), cancelled)
                self.results = {"energy": energy, "forces": forces}

        atoms = structure.to_ase()
        atoms.calc = Tblite()  # type: ignore[no-untyped-call]

        def largest() -> float:
            return float(np.linalg.norm(atoms.get_forces(), axis=1).max())

        done = 0
        # packed molecules start with large forces: FIRE is safe there, LBFGS fast near the end
        for optimizer, target, share in ((FIRE, 1.0, 0.5), (LBFGS, options.fmax_ev_ang, 1.0)):
            left = int(options.max_steps * share) - done
            target = max(target, options.fmax_ev_ang)
            if left <= 0 or largest() <= target:
                continue
            run = optimizer(atoms, logfile=None)
            for _ in run.irun(fmax=target, steps=left):
                if progress is not None:
                    progress(XtbProgress(done + run.nsteps, largest()))
            done += run.nsteps
        fmax = largest()
        positions = np.array(atoms.positions)
    params = {k: v for k, v in asdict(options).items() if k != "threads"}
    return XtbResult(
        structure.replace(op="xtb", positions=positions).with_params(**params),
        fmax <= options.fmax_ev_ang,
        done,
        fmax,
        float(np.max(np.linalg.norm(positions - structure.positions, axis=1))),
    )


__all__ = [
    "METHODS",
    "XtbOptions",
    "XtbProgress",
    "XtbResult",
    "energy_and_forces",
    "options_for",
    "relax",
    "xtb_issues",
]
