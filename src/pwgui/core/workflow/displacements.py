# SPDX-License-Identifier: GPL-3.0-or-later
"""Phonons by finite displacements with phonopy (M9 WP1).

The study ``phonopy`` runs pw.x on supercells with one atom moved a little; phonopy finds which
displacements the symmetry leaves, and turns the forces into force constants. It needs nothing from
ph.x, so it works where ph.x stops: hybrids, meta-GGAs, any DFT+U. The result is the same
:class:`~pwgui.core.workflow.phonon_data.PhononData` as ph.x's.

The displacements are planned on the root's structure and kept as Cartesian vectors. The runs apply
them to the root's final structure, and so does the analysis, which is done anew on every load
(nothing is stored). There is no long-range (LO-TO) correction: a note says so for polar crystals.

phonopy is the optional extra ``phonons``: imported here only, and only when needed.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.options import CalcOptions, PostOptions, StudyKind
from pwgui.core.qe.phonon import (
    PhononDos,
    PhononError,
    dispersion_points,
    dos_mesh,
    is_metal,
    thermodynamics,
)
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.structure import build
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.model import Step, Study, Workflow
from pwgui.core.workflow.render import moves_atoms
from pwgui.core.workflow.variants import DISPLACED_CONV_THR_RY, VariantOptions
from pwgui.errors import PwguiError, WorkflowError

if TYPE_CHECKING:
    from pwgui.core.qe.results import PwResults
    from pwgui.core.workflow.phonon_data import PhononData, QPointModes

#: a ``phonopy.Phonopy``; the package is optional
Phonopy = Any

KIND: StudyKind = "phonopy"
ROOT = "scf"
THZ_CM1 = 1e12 / 2.99792458e10
MAX_DISPLACEMENT = 0.1  # Å
#: atoms of a supercell above which a run is likely too long: a warning's limit, never a refusal
MANY_ATOMS = 200
#: width (Å) of a supercell below which forces reach the moved atom's own images
NARROW = 5.0
#: forces of the undisplaced crystal (eV/Å) above which it is not at a minimum
MAX_RESIDUAL_FORCE = 0.02


def _phonopy() -> Any:
    try:
        import phonopy
    except ImportError:
        raise WorkflowError(
            "Phonons by finite displacements need phonopy. Install it in PWGui's environment: "
            "conda install -c conda-forge phonopy (or pip install phonopy)."
        ) from None
    return phonopy


def _widths(structure: Structure) -> NDArray[np.float64]:
    """The distances (Å) between the cell's opposite faces."""
    return np.asarray(1 / np.linalg.norm(np.linalg.inv(structure.cell), axis=0))


def supercell_for(structure: Structure, width: float) -> tuple[int, int, int]:
    """The fewest repeats that make the cell at least ``width`` Å wide between opposite faces."""
    if width <= 0:
        raise WorkflowError("The width of the supercell must be positive (Å).")
    widths = _widths(structure)
    n = [
        max(1, math.ceil(width / w - 1e-3)) if periodic else 1
        for w, periodic in zip(widths, structure.pbc, strict=True)
    ]
    return n[0], n[1], n[2]


def _symbols(structure: Structure) -> list[str]:
    """Names that keep atoms of different kinds (moments, U) apart: phonopy takes ``Fe1``."""
    elements = structure.kind_table()
    order: dict[str, list[str]] = {}
    for kind in dict.fromkeys(structure.kinds):
        order.setdefault(elements[kind], []).append(kind)
    return [
        elements[k] + (str(order[elements[k]].index(k) + 1) if len(order[elements[k]]) > 1 else "")
        for k in structure.kinds
    ]


def _model(
    structure: Structure, repeats: tuple[int, int, int], notes: list[str] | None = None
) -> Phonopy:
    phonopy = _phonopy()
    from ase.data import atomic_masses
    from phonopy.structure.atoms import PhonopyAtoms

    unit = PhonopyAtoms(
        symbols=_symbols(structure),
        cell=structure.cell,
        scaled_positions=structure.scaled_positions,
        masses=[float(atomic_masses[z]) for z in structure.numbers],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = phonopy.Phonopy(
            unit,
            supercell_matrix=np.diag(repeats),
            primitive_matrix=np.eye(3),  # the user's cell: its band path and its atoms
            distinguish_symbol_index=True,
        )
    narrow = min(
        n * w for n, w, p in zip(repeats, _widths(structure), structure.pbc, strict=True) if p
    )
    if notes is not None and narrow < NARROW:
        notes.append(
            f"The supercell is only {narrow:.1f} Å wide: away from Γ the frequencies are not "
            "reliable. Use more repeats."
        )
    if notes is not None and any("Point group" in str(w.message) for w in caught):
        notes.append(
            "The supercell has less symmetry than the crystal: directions that should be equal "
            "can differ a little. Repeat equal axes equally often."
        )
    return model


def _start(calc: PwCalculation, options: CalcOptions) -> tuple[int, int, int]:
    """Check what the displacements start from, and return the supercell."""
    calculation = str(calc.get("control", "calculation", "scf"))
    if calculation not in ("scf", "relax", "vc-relax"):
        raise WorkflowError(
            f"Phonons start from a single point or a relaxation, not {calculation}."
        )
    structure = calc.structure
    if not any(structure.pbc):
        raise WorkflowError(
            "Phonons by finite displacements need a crystal or a slab. For a molecule, use the "
            "property 'vibrations'."
        )
    scan = options.scan
    if not 0 < scan.phonon_displacement <= MAX_DISPLACEMENT:
        raise WorkflowError(
            f"The displacement must be between 0 and {MAX_DISPLACEMENT} Å "
            f"(0.01 is usual), not {scan.phonon_displacement:g}."
        )
    repeats = scan.phonon_supercell or supercell_for(structure, scan.phonon_width)
    if len(repeats) != 3 or min(repeats) < 1:
        raise WorkflowError(f"A supercell needs three repeats of at least 1, not {repeats}.")
    if any(n > 1 and not p for n, p in zip(repeats, structure.pbc, strict=True)):
        raise WorkflowError("A supercell cannot repeat a direction that is not periodic.")
    return repeats


def _moves(
    structure: Structure, repeats: tuple[int, int, int], distance: float
) -> list[VariantOptions]:
    """The displacements that symmetry leaves."""
    model = _model(structure, repeats)
    model.generate_displacements(distance=distance)
    unit_atom = list(model.supercell.s2u_map)
    first = {s: u for u, s in enumerate(model.supercell.u2s_map)}
    out = []
    for move in model.dataset["first_atoms"]:
        vector = [round(float(x), 8) for x in move["displacement"]]
        out.append(
            VariantOptions(
                supercell=repeats,
                displaced_atom=first[int(unit_atom[int(move["number"])])],
                displacement=(vector[0], vector[1], vector[2]),
            )
        )
    return out


def _tight(calc: PwCalculation, per_atom: float = DISPLACED_CONV_THR_RY) -> PwCalculation:
    """The root with forces, as well converged as those of the displaced runs: what is left of
    its forces is taken away from theirs."""
    params = calc.params()
    params.setdefault("control", {})["tprnfor"] = True
    electrons = params.setdefault("electrons", {})
    needed = float(f"{per_atom * calc.structure.nat:.2g}")
    value = electrons.get("conv_thr")
    if not isinstance(value, int | float) or value > needed:
        electrons["conv_thr"] = needed
    return dataclasses.replace(calc, parameters=params)


def plan(calc: PwCalculation, options: CalcOptions, label: str) -> Workflow:
    """The study ``phonopy``: the root, then one supercell per displacement."""
    repeats = _start(calc, options)
    distance = options.scan.phonon_displacement
    steps = [Step(ROOT, "pw")]
    names = []
    for i, move in enumerate(_moves(calc.structure, repeats, distance), start=1):
        names.append(f"disp_{i:03d}")
        steps.append(Step(names[-1], "variant", ROOT, move.to_dict()))
    record = {
        "precision": options.precision,
        "supercell": list(repeats),
        "displacement": distance,
        "points": names,
    }
    return Workflow(f"Phonons (phonopy): {label}", _tight(calc), tuple(steps), Study(KIND, record))


# ---------------------------------------------------------------------- results
def _order(model: Phonopy, ours: Structure) -> NDArray[np.int_]:
    """For each atom of phonopy's supercell, its index in ``ours`` (undisplaced)."""
    theirs = np.asarray(model.supercell.scaled_positions)
    delta = theirs[:, None, :] - ours.scaled_positions[None, :, :]
    delta -= np.round(delta)
    distance = np.linalg.norm(delta @ ours.cell, axis=2)
    order = np.argmin(distance, axis=1)
    if len(set(order.tolist())) != ours.nat or np.max(np.min(distance, axis=1)) > 1e-3:
        raise WorkflowError("The supercell's atoms do not match phonopy's.")
    return np.asarray(order)


class Runs:
    """The finished runs of a study of this module, read when asked for."""

    def __init__(self, workdir: Path, kind: StudyKind, what: str) -> None:
        from pwgui.core.workflow.studies import _read_study

        self.workdir = workdir
        self.workflow, self.states, self.entries = _read_study(workdir)
        study = self.workflow.study
        if study is None or study.kind != kind:
            raise WorkflowError(f"{workdir}: the workflow has no {what}.")
        self.options = study.options
        numbers = [int(n) for n in study.options["supercell"]]
        self.repeats = (numbers[0], numbers[1], numbers[2])

    def waiting(self, names: Sequence[str]) -> tuple[str, str]:
        """The state of the runs ``names`` and what is missing ("" when all are done)."""
        left = [n for n in names if self.states.get(n, "pending") != "done"]
        if not left:
            return "done", ""
        counts = Counter(self.states.get(n, "pending") for n in left)
        what = ", ".join(f"{n} {state}" for state, n in counts.items())
        state = next((s for s in ("failed", "cancelled", "running") if counts[s]), "pending")
        return state, f"Not all runs have finished ({what})."

    def read(self, name: str) -> PwResults:
        from pwgui.core.qe.results import read_pw_xml
        from pwgui.core.run.workflow import STEPS_DIR
        from pwgui.core.workflow.analysis import step_xml

        try:
            xml = step_xml(self.workdir / STEPS_DIR / name, self.entries.get(name, {}))
            return read_pw_xml(xml, pbc=self.workflow.root.structure.pbc)
        except (OSError, ValueError, PwguiError) as exc:
            raise WorkflowError(f"Run {name} cannot be read ({exc}).") from None

    def at_rest(self, name: str) -> tuple[Structure, PwResults]:
        """The structure that run ``name`` ended with (its kinds are the input's), and the run."""
        results = self.read(name)
        end = results.structure
        base = self.workflow.root.structure
        if name != self.workflow.root_step.name or moves_atoms(self.workflow, name):
            base = base.replace(op="relaxed", cell=end.cell, positions=end.positions)
        return base, results

    def model(
        self,
        base: Structure,
        forces: Any,
        names: Sequence[str],
        notes: list[str] | None = None,
    ) -> Phonopy:
        """phonopy with the force constants of the displacements ``names`` of ``base``, on whose
        atoms ``forces`` are left."""
        model = _model(base, self.repeats, notes)
        order = _order(model, build.supercell(base, self.repeats))
        residual = np.zeros((base.nat, 3)) if forces is None else np.asarray(forces, float)
        unit_atom = {int(s): u for u, s in enumerate(model.supercell.u2s_map)}
        of_unit = np.array([unit_atom[int(s)] for s in model.supercell.s2u_map])
        moves = []
        for name in names:
            options = VariantOptions.from_dict(self.workflow.step(name).options)
            assert options.displaced_atom is not None
            assert options.displacement is not None
            moved = self.read(name).forces_ev_ang
            if moved is None:
                raise WorkflowError(f"Run {name} has no forces.")
            moves.append(
                {
                    "number": int(model.supercell.u2s_map[options.displaced_atom]),
                    "displacement": np.array(options.displacement),
                    "forces": np.asarray(moved, float)[order] - residual[of_unit],
                }
            )
        model.dataset = {"natom": len(model.supercell), "first_atoms": moves}
        model.produce_force_constants(show_drift=False)
        model.symmetrize_force_constants(show_drift=False)  # the acoustic sum rule
        return model


def _load(workdir: Path) -> tuple[Runs, str, Structure, Phonopy | None, list[str], str]:
    """The runs, their state, the structure, phonopy with its force constants (None until every
    run is done), notes, and why there is no result."""
    runs = Runs(workdir, KIND, "phonons by finite displacements")
    root = runs.workflow.root_step.name
    names = [str(n) for n in runs.options.get("points") or []]
    state, error = runs.waiting([root, *names])
    if error:
        return runs, state, runs.workflow.root.structure, None, [], error
    base, results = runs.at_rest(root)
    notes: list[str] = []
    forces = results.forces_ev_ang
    if forces is not None:
        largest = float(np.max(np.linalg.norm(np.asarray(forces, float), axis=1)))
        if largest > MAX_RESIDUAL_FORCE:
            notes.append(
                f"The crystal is not at a minimum: forces up to {largest:.3f} eV/Å act on its "
                "atoms. Relax it first (Start from: a relaxation)."
            )
    if not is_metal(runs.workflow.root) and len(set(base.numbers.tolist())) > 1:
        notes.append(
            "No LO-TO splitting: in a polar crystal the highest optical modes near Γ are too low."
        )
    return runs, "done", base, runs.model(base, forces, names, notes), notes, ""


def load(workdir: Path) -> PhononData:
    from pwgui.core.qe.kpath import KPathError, kpath
    from pwgui.core.workflow.phonon_data import TEMPERATURES, Dispersion, PhononData

    runs, state, base, model, notes, error = _load(workdir)
    name, mesh = runs.workflow.name, runs.repeats
    kinds = tuple(base.kinds)
    if model is None:
        return PhononData(name, state, kinds, mesh, None, None, None, "", error, (), True)
    dispersion = None
    try:
        path = kpath(base)
    except KPathError as exc:
        notes.append(f"No dispersion: {exc}")
    else:
        points = dispersion_points(path)
        keep = points.keep
        model.run_qpoints(points.q[keep])
        dispersion = Dispersion(
            np.asarray(model.qpoints.frequencies, float) * THZ_CM1,
            points.q[keep],
            points.distances[keep],
            points.segments[keep],
            tuple(path.ticks()),
            None,
            None,
        )
    dos = phonon_dos(model, dos_mesh(base, PostOptions()))
    thermo, note = None, ""
    try:
        thermo = thermodynamics(dos, TEMPERATURES)
    except PhononError as exc:
        note = str(exc)
    return PhononData(
        name, state, kinds, mesh, dispersion, dos, thermo, note, "", tuple(notes), True
    )


def mesh_modes(
    model: Phonopy, mesh: tuple[int, int, int]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Frequencies (cm⁻¹) and weights of all modes on a mesh around Γ, up to symmetry: enough for
    sums over modes, and much faster than a DOS."""
    model.run_mesh(mesh, is_gamma_center=True)
    frequencies = np.asarray(model.mesh.frequencies, float) * THZ_CM1
    weights = np.asarray(model.mesh.weights, float)[:, None]
    return frequencies.ravel(), np.broadcast_to(weights, frequencies.shape).ravel()


def phonon_dos(model: Phonopy, mesh: tuple[int, int, int]) -> PhononDos:
    """The DOS per cm⁻¹ and atom, by the tetrahedron method on a mesh around Γ."""
    model.run_mesh(mesh, with_eigenvectors=True, is_mesh_symmetry=False, is_gamma_center=True)
    model.run_projected_dos(freq_pitch=PostOptions().phonon_dos_step_cm1 / THZ_CM1)
    data = model.projected_dos
    partial = np.asarray(data.projected_dos, float).T / THZ_CM1
    return PhononDos(
        np.asarray(data.frequency_points, float) * THZ_CM1, partial.sum(axis=1), partial
    )


def load_modes(workdir: Path, q: NDArray[np.float64]) -> QPointModes:
    """The modes at ``q`` (crystal coordinates), with matdyn.x's phases: an atom in the cell at R
    moves by u · exp(2πi q·R)."""
    from pwgui.core.workflow.phonon_data import QPointModes

    _, _, base, model, _, error = _load(workdir)
    if model is None:
        raise WorkflowError(error)
    model.run_qpoints([q], with_eigenvectors=True)
    data = model.qpoints
    vectors = np.asarray(data.eigenvectors)[0].T.reshape(-1, base.nat, 3)
    phase = np.exp(2j * np.pi * (base.scaled_positions @ np.asarray(q, float)))
    moved = vectors * phase[None, :, None] / np.sqrt(model.unitcell.masses)[None, :, None]
    moved /= np.linalg.norm(moved.reshape(len(moved), -1), axis=1)[:, None, None]
    return QPointModes(base, np.asarray(q, float), np.asarray(data.frequencies[0]) * THZ_CM1, moved)


__all__ = [
    "KIND",
    "MANY_ATOMS",
    "Runs",
    "load",
    "load_modes",
    "mesh_modes",
    "phonon_dos",
    "plan",
    "supercell_for",
]
