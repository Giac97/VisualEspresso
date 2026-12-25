# SPDX-License-Identifier: GPL-3.0-or-later
"""Phonons of a workflow (M6 WP1): the dispersion, DOS and harmonic thermodynamics, read from
its two matdyn.x steps' analysis arrays when shown. File I/O: off the GUI thread."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.phonon import (
    IMAGINARY_CM1,
    PhononDos,
    PhononError,
    Thermodynamics,
    thermodynamics,
)
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.model import SELF_CONSISTENT, Step, Workflow
from pwgui.errors import WorkflowError

#: temperatures (K) of the thermodynamics table and plot
TEMPERATURES = tuple(float(t) for t in range(0, 1001, 10))


@dataclass(frozen=True, eq=False)
class Dispersion:
    """Frequencies (cm⁻¹, imaginary ones negative) along the path."""

    frequencies_cm1: NDArray[np.float64]  # (nq, 3·nat)
    q: NDArray[np.float64]  # crystal coordinates
    distances: NDArray[np.float64]  # Å⁻¹, with 2π
    segments: NDArray[np.int_]
    ticks: tuple[tuple[float, str], ...]
    epsilon: NDArray[np.float64] | None  # ε∞ (3, 3); None for a metal
    born: NDArray[np.float64] | None  # (nat, 3, 3)

    @property
    def range_cm1(self) -> tuple[float, float]:
        return float(np.min(self.frequencies_cm1)), float(np.max(self.frequencies_cm1))

    @property
    def imaginary(self) -> bool:
        return self.range_cm1[0] < IMAGINARY_CM1

    def branches(self) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
        """(distance, frequency) of every branch, with NaN where the path breaks."""
        cuts = np.flatnonzero(np.diff(self.segments)) + 1
        x = np.insert(self.distances, cuts, np.nan)
        return [(x, np.insert(branch, cuts, np.nan)) for branch in self.frequencies_cm1.T]


@dataclass(frozen=True, eq=False)
class PhononData:
    """A workflow's phonons. ``dispersion`` and ``dos`` are None until their step finished
    (``error`` says why); ``thermo`` also when imaginary modes exclude it (``thermo_note``)."""

    name: str
    state: str
    kinds: tuple[str, ...]
    q_mesh: tuple[int, int, int] | None
    dispersion: Dispersion | None
    dos: PhononDos | None
    thermo: Thermodynamics | None
    thermo_note: str = ""
    error: str = ""
    #: what to keep in mind about the result
    notes: tuple[str, ...] = ()
    #: by finite displacements: ``q_mesh`` is then the supercell
    supercell: bool = False

    def partial_by_kind(self) -> dict[str, NDArray[np.float64]]:
        """The DOS of each kind's atoms, summed."""
        out: dict[str, NDArray[np.float64]] = {}
        if self.dos is not None:
            for i, kind in enumerate(self.kinds):
                out[kind] = out.get(kind, 0.0) + self.dos.partial[:, i]
        return out


def _find(workflow: Workflow, dos: bool) -> Step | None:
    return next(
        (s for s in workflow.steps if s.kind == "matdyn" and bool(s.options.get("dos")) == dos),
        None,
    )


def phonon_parents(workdir: str | Path) -> set[str]:
    """The pw.x steps whose final structure and energy the phonons in ``workdir`` belong to: the
    SCF below ph.x and the relaxation above it (empty without phonons)."""
    from pwgui.core.run.workflow import WORKFLOW_FILE

    try:
        workflow = Workflow.load(Path(workdir) / WORKFLOW_FILE)
    except (OSError, ValueError, KeyError) as exc:
        raise WorkflowError(f"{workdir}: no workflow can be read ({exc}).") from None
    if workflow.study is not None and workflow.study.kind == "phonopy":
        return {workflow.root_step.name}
    found = set()
    for step in workflow.steps:
        if step.kind != "ph":
            continue
        for above in workflow.ancestors(step.name):
            found.add(above.name)
            if above.kind != "scf":  # calculations further up may use another method
                break
    return found


def phonon_structure(workdir: Path, workflow: Workflow, step: Step) -> Structure:
    """The structure ph.x worked on: the one of the SCF above ``step``."""
    from pwgui.core.qe.results import read_pw_xml
    from pwgui.core.run.workflow import STEPS_DIR, attach_workflow
    from pwgui.core.workflow.analysis import step_xml

    scf = next(a for a in workflow.ancestors(step.name) if a.kind in SELF_CONSISTENT)
    job = attach_workflow(workdir)
    entry = job.info().get("steps", {}).get(scf.name) if job is not None else None
    pbc = workflow.root.structure.pbc
    return read_pw_xml(step_xml(workdir / STEPS_DIR / scf.name, entry), pbc=pbc).structure


@dataclass(frozen=True, eq=False)
class QPointModes:
    """The modes at one q-point of the dispersion."""

    structure: Structure
    q: NDArray[np.float64]  # crystal coordinates
    frequencies_cm1: NDArray[np.float64]
    displacements: NDArray[np.complex128]  # (modes, nat, 3)


def load_modes(workdir: str | Path, dispersion: Dispersion, index: int) -> QPointModes:
    """The displacements at the ``index``-th plotted q-point, read from matdyn.x's file."""
    from pwgui.core.qe.kpath import KPath
    from pwgui.core.qe.phonon import dispersion_points, read_displacements
    from pwgui.core.run.workflow import STEPS_DIR, WORKFLOW_FILE
    from pwgui.core.workflow.render import KPATH_FILE

    workdir = Path(workdir)
    try:
        workflow = Workflow.load(workdir / WORKFLOW_FILE)
        if workflow.study is not None and workflow.study.kind == "phonopy":
            from pwgui.core.workflow import displacements

            return displacements.load_modes(workdir, dispersion.q[index])
        step = _find(workflow, False)
        if step is None:
            raise WorkflowError(f"{workflow.name}: no phonon dispersion.")
        stepdir = workdir / STEPS_DIR / step.name
        path = KPath.from_dict(json.loads((stepdir / KPATH_FILE).read_text()))
    except (OSError, ValueError, KeyError) as exc:
        raise WorkflowError(f"{workdir}: the dispersion cannot be read ({exc}).") from None
    files = sorted(stepdir.glob("*.modes"))
    if not files:
        raise WorkflowError(f"{stepdir}: matdyn.x's displacements (.modes) are missing.")
    row = int(np.flatnonzero(dispersion_points(path).keep)[index])
    return QPointModes(
        phonon_structure(workdir, workflow, step),
        dispersion.q[index],
        dispersion.frequencies_cm1[index],
        read_displacements(files[0], row),
    )


def load_phonons(workdir: str | Path) -> PhononData:
    """The phonons of the workflow in ``workdir``."""
    from pwgui.core.qe.options import PostOptions
    from pwgui.core.qe.phonon import q_mesh
    from pwgui.core.run.workflow import STEPS_DIR, WORKFLOW_FILE, attach_workflow
    from pwgui.core.workflow.analysis import StepAnalysisError, load_step_results

    workdir = Path(workdir)
    try:
        workflow = Workflow.load(workdir / WORKFLOW_FILE)
    except (OSError, ValueError, KeyError) as exc:
        raise WorkflowError(f"{workdir}: no workflow can be read ({exc}).") from None
    if workflow.study is not None and workflow.study.kind == "phonopy":
        from pwgui.core.workflow import displacements

        return displacements.load(workdir)
    bands, dos_step = _find(workflow, False), _find(workflow, True)
    if bands is None and dos_step is None:
        raise WorkflowError(f"{workflow.name}: no phonon (matdyn.x) step.")
    job = attach_workflow(workdir)
    states = job.step_states() if job is not None else {}
    errors: list[str] = []

    def results(step: Step | None) -> dict[str, Any] | None:
        if step is None:
            return None
        try:
            return load_step_results(workdir / STEPS_DIR / step.name)
        except StepAnalysisError as exc:
            state = states.get(step.name, "pending")
            errors.append(
                str(exc) if state == "done" else f"Step {step.name} has not finished ({state})."
            )
            return None

    def optional(value: Any) -> NDArray[np.float64] | None:
        return None if value is None else np.asarray(value, float)

    dispersion = None
    if (data := results(bands)) is not None:
        dispersion = Dispersion(
            np.asarray(data["frequencies_cm1"], float),
            np.asarray(data["q"], float),
            np.asarray(data["distances"], float),
            np.asarray(data["segments"], int),
            tuple((float(x), str(label)) for x, label in data["ticks"]),
            optional(data["epsilon"]),
            optional(data["born"]),
        )
    dos, thermo, note = None, None, ""
    if (data := results(dos_step)) is not None:
        dos = PhononDos(
            np.asarray(data["frequencies_cm1"], float),
            np.asarray(data["total"], float),
            np.asarray(data["partial"], float),
        )
        try:
            thermo = thermodynamics(dos, TEMPERATURES)
        except PhononError as exc:
            note = str(exc)
    ph = next((s for s in workflow.steps if s.kind == "ph"), None)
    mesh = None
    if ph is not None and "phonon_qspacing" in ph.options:
        # the root's cell: a vc-relax can change the mesh, which ph.x's input then records
        post = PostOptions(phonon_qspacing=float(ph.options["phonon_qspacing"]))
        mesh = _mesh_from_input(workdir / STEPS_DIR / ph.name / ph.input_name) or q_mesh(
            workflow.root.structure, post
        )
    last = dos_step or bands
    assert last is not None
    return PhononData(
        workflow.name,
        states.get(last.name, "pending"),
        tuple(workflow.root.structure.kinds),
        mesh,
        dispersion,
        dos,
        thermo,
        note,
        " ".join(errors),
    )


def _mesh_from_input(path: Path) -> tuple[int, int, int] | None:
    values: dict[str, int] = {}
    try:
        for line in path.read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip() in ("nq1", "nq2", "nq3"):
                values[key.strip()] = int(value)
        return values["nq1"], values["nq2"], values["nq3"]
    except (OSError, ValueError, KeyError):
        return None


def dispersion_csv(data: Dispersion) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    n = data.frequencies_cm1.shape[1]
    writer.writerow(["distance_1/A", "q1", "q2", "q3", *(f"mode{i + 1}_cm-1" for i in range(n))])
    for x, q, row in zip(data.distances, data.q, data.frequencies_cm1, strict=True):
        writer.writerow([f"{x:.6f}", *(f"{v:.6f}" for v in q), *(f"{v:.4f}" for v in row)])
    return out.getvalue()


def thermo_csv(thermo: Thermodynamics) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["T_K", "F_eV", "U_eV", "S_eV/K", "Cv_eV/K"])
    for row in zip(
        thermo.temperatures,
        thermo.free_energy,
        thermo.energy,
        thermo.entropy,
        thermo.heat_capacity,
        strict=True,
    ):
        writer.writerow([f"{row[0]:g}", *(f"{v:.8g}" for v in row[1:])])
    return out.getvalue()


__all__ = [
    "TEMPERATURES",
    "Dispersion",
    "PhononData",
    "QPointModes",
    "dispersion_csv",
    "load_modes",
    "load_phonons",
    "phonon_parents",
    "phonon_structure",
    "thermo_csv",
]
