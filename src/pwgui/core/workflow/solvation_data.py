# SPDX-License-Identifier: GPL-3.0-or-later
"""The solvation energy and work functions of a workflow (M6 WP6), read from its two Environ runs
when shown. File I/O: off the GUI thread."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pwgui.core.qe.dipole import sides_differ
from pwgui.core.qe.environ import (
    SHE_V,
    WATER,
    EnvironError,
    EnvironTerms,
    cavity_model,
    environ_issues,
    is_slab,
    normal_axis,
    read_terms,
    total_charge,
)
from pwgui.core.qe.options import PostOptions
from pwgui.core.workflow.model import Workflow
from pwgui.errors import PwguiError, WorkflowError

#: eV per molecule → kcal/mol, and eV/Å² → J/m²
KCAL_MOL = 23.060548
J_M2 = 16.0217663

MODEL_TEXT = {
    "sccs": "cavity from the electron density (SCCS)",
    "sscs": "cavity of soft spheres on the atoms (SSCS)",
}


@dataclass(frozen=True)
class EnvironRun:
    """One of the two runs: energies in eV relative to the vacuum, or the bulk solvent."""

    energy_ev: float
    terms: EnvironTerms
    fermi_ev: float | None  # metals and smeared occupations only
    magnetization: float | None


@dataclass(frozen=True, eq=False)
class SolvationData:
    """``vacuum`` and ``solvent`` are None until their steps finished (``error`` says why)."""

    name: str
    slab: bool
    area_ang2: float | None  # of one side of a slab
    model: str  # "sccs" or "sscs"
    permittivity: float
    relaxed: bool  # the atoms were relaxed in vacuum and in the solvent
    vacuum: EnvironRun | None = None
    solvent: EnvironRun | None = None
    notes: tuple[str, ...] = ()
    error: str = ""

    @property
    def solvation_ev(self) -> float | None:
        if self.vacuum is None or self.solvent is None:
            return None
        return self.solvent.energy_ev - self.vacuum.energy_ev

    @property
    def solvation_kcal_mol(self) -> float | None:
        energy = self.solvation_ev
        return None if energy is None else energy * KCAL_MOL

    @property
    def solvation_j_m2(self) -> float | None:
        """Per area of both sides of a slab."""
        energy = self.solvation_ev
        if energy is None or self.area_ang2 is None:
            return None
        return energy / (2 * self.area_ang2) * J_M2

    @property
    def electrostatic_ev(self) -> float | None:
        """The solvation energy without the cavity's terms: the solvent's polarization and what it
        costs to polarize (and deform) the solute."""
        energy = self.solvation_ev
        if energy is None or self.solvent is None:
            return None
        return energy - self.solvent.terms.cavitation_ev - self.solvent.terms.pressure_ev

    @property
    def work_functions_ev(self) -> tuple[float, float] | None:
        """In vacuum and in the solvent: minus the Fermi level (:mod:`pwgui.core.qe.environ`)."""
        if not self.slab or self.vacuum is None or self.solvent is None:
            return None
        if self.vacuum.fermi_ev is None or self.solvent.fermi_ev is None:
            return None
        return -self.vacuum.fermi_ev, -self.solvent.fermi_ev

    @property
    def zero_charge_potential_v(self) -> float | None:
        """Potential of zero charge against the standard hydrogen electrode (in water)."""
        levels = self.work_functions_ev
        if levels is None or abs(self.permittivity - WATER) > 1.0:
            return None
        return levels[1] - SHE_V


def load_solvation(workdir: str | Path) -> SolvationData:
    """The solvation results of the workflow in ``workdir``."""
    from pwgui.core.qe.pw_out import diagnose, read_pw_out
    from pwgui.core.qe.results import read_pw_xml
    from pwgui.core.run.workflow import STEPS_DIR, WORKFLOW_FILE, attach_workflow
    from pwgui.core.workflow.analysis import step_xml
    from pwgui.core.workflow.render import step_options

    workdir = Path(workdir)
    try:
        workflow = Workflow.load(workdir / WORKFLOW_FILE)
    except (OSError, ValueError, KeyError) as exc:
        raise WorkflowError(f"{workdir}: no workflow can be read ({exc}).") from None
    steps = [s for s in workflow.steps if s.kind == "environ"]
    if not steps:
        raise WorkflowError(f"{workflow.name}: no solvation (Environ) steps.")
    root = workflow.calculation_of(steps[0].name)
    post: PostOptions = step_options(steps[-1])
    slab = is_slab(root.structure)
    area = None
    if slab:
        cell = np.asarray(root.structure.cell, float)
        a, b = (cell[i] for i in range(3) if i != normal_axis(root.structure))
        area = float(np.linalg.norm(np.cross(a, b)))
    job = attach_workflow(workdir)
    states = job.step_states() if job is not None else {}
    entries = job.info().get("steps", {}) if job is not None else {}
    runs: dict[str, EnvironRun] = {}
    problems: list[str] = []  # e.g. a relaxation that ran out of steps
    error = ""
    for step in steps:
        state = states.get(step.name, "pending")
        if state != "done":
            error = error or f"Step {step.name} has not finished ({state})."
            continue
        stepdir = workdir / STEPS_DIR / step.name
        try:
            terms = read_terms(stepdir / step.output_name)
            xml = step_xml(stepdir, entries.get(step.name))
            result = read_pw_xml(xml, pbc=root.structure.pbc)
            found = diagnose(read_pw_out(stepdir / step.output_name))
        except (OSError, EnvironError, PwguiError) as exc:
            error = error or str(exc)
            continue
        problems += [f"{step.name}: {d.message}" for d in found]
        runs["vacuum" if step.options.get("vacuum") else "solvent"] = EnvironRun(
            result.energy_ev, terms, result.fermi_ev, result.total_magnetization
        )
    vacuum, solvent = runs.get("vacuum"), runs.get("solvent")
    notes = [i.message for i in environ_issues(root, post) if i.level != "error"]
    notes += problems
    if vacuum is not None and solvent is not None:
        before, after = vacuum.magnetization, solvent.magnetization
        if before is not None and after is not None and abs(before - after) > 0.1:
            notes.append(
                f"The magnetization differs: {before:.2f} μB in vacuum and {after:.2f} μB in the "
                "solvent. The energies are of two magnetic states."
            )
    if slab and sides_differ(root.structure):
        notes.append("The slab's two sides differ: the work functions are the mean of both sides.")
    if total_charge(root):
        notes.append(
            "The energy of an ion is relative to the ion in vacuum, without the solvent's surface "
            "potential."
        )
    return SolvationData(
        name=workflow.name,
        slab=slab,
        area_ang2=area,
        model=cavity_model(root, post),
        permittivity=post.solvent_permittivity,
        relaxed=post.solvent_relax,
        vacuum=vacuum,
        solvent=solvent,
        notes=tuple(notes),
        error=error,
    )


def solvation_rows(data: SolvationData) -> list[tuple[str, str]]:
    """The results as (what, value) for the document and the command line."""
    energy, electrostatic = data.solvation_ev, data.electrostatic_ev
    if energy is None or electrostatic is None or data.solvent is None:
        return []
    value = f"{energy:.4f} eV"
    if data.solvation_j_m2 is not None:
        value += f" per cell, {data.solvation_j_m2:.4f} J/m² of both sides"
    else:
        value += f" ({data.solvation_kcal_mol:.2f} kcal/mol)"
    rows = [
        ("Solvation energy", value),
        ("  electrostatic", f"{electrostatic:.4f} eV"),
        ("  surface tension", f"{data.solvent.terms.cavitation_ev:.4f} eV"),
        ("  pressure × volume", f"{data.solvent.terms.pressure_ev:.4f} eV"),
    ]
    if (levels := data.work_functions_ev) is not None:
        rows += [
            ("Work function in vacuum", f"{levels[0]:.3f} eV"),
            ("Work function in the solvent", f"{levels[1]:.3f} eV"),
        ]
    if (potential := data.zero_charge_potential_v) is not None:
        rows.append(
            ("Potential of zero charge", f"{potential:.3f} V vs SHE (absolute SHE at {SHE_V} V)")
        )
    return rows


def solvation_summary(data: SolvationData) -> str:
    parts = [f"Permittivity {data.permittivity:g}", MODEL_TEXT[data.model]]
    if data.relaxed:
        parts.append("atoms relaxed in vacuum and in the solvent")
    return ", ".join(parts)


def solvation_csv(data: SolvationData) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["run", "energy_eV", "embedding_eV", "cavitation_eV", "PV_eV", "fermi_eV"])
    for name, run in (("vacuum", data.vacuum), ("solvent", data.solvent)):
        if run is not None:
            numbers = [run.energy_ev, *vars(run.terms).values()]
            fermi = "" if run.fermi_ev is None else f"{run.fermi_ev:.6f}"
            writer.writerow([name, *(f"{x:.8f}" for x in numbers), fermi])
    return out.getvalue()


__all__ = [
    "EnvironRun",
    "SolvationData",
    "load_solvation",
    "solvation_csv",
    "solvation_rows",
    "solvation_summary",
]
