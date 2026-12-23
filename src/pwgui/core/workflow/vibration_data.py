# SPDX-License-Identifier: GPL-3.0-or-later
"""The vibrations of a workflow's molecule (M6 WP3), read when shown. File I/O: off the GUI
thread."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pwgui.core.qe.vibrations import MolecularModes
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.model import Step, Workflow
from pwgui.errors import WorkflowError


@dataclass(frozen=True, eq=False)
class VibrationData:
    """``modes`` and ``structure`` are None until ph.x finished (``error`` says why)."""

    name: str
    state: str
    structure: Structure | None
    modes: MolecularModes | None
    error: str = ""


def vibration_step(workflow: Workflow) -> Step | None:
    return next((s for s in workflow.steps if s.kind == "ph" and s.options.get("vibrations")), None)


def load_vibrations(workdir: str | Path) -> VibrationData:
    """The vibrations of the workflow in ``workdir``."""
    from pwgui.core.run.workflow import STEPS_DIR, WORKFLOW_FILE, attach_workflow
    from pwgui.core.workflow.analysis import StepAnalysisError, load_step_results
    from pwgui.core.workflow.phonon_data import phonon_structure

    workdir = Path(workdir)
    try:
        workflow = Workflow.from_dict(json.loads((workdir / WORKFLOW_FILE).read_text()))
    except (OSError, ValueError, KeyError) as exc:
        raise WorkflowError(f"{workdir}: no workflow can be read ({exc}).") from None
    step = vibration_step(workflow)
    if step is None:
        raise WorkflowError(f"{workflow.name}: no vibrations (ph.x at Γ) step.")
    job = attach_workflow(workdir)
    state = job.step_states().get(step.name, "pending") if job is not None else "pending"
    try:
        data = load_step_results(workdir / STEPS_DIR / step.name)
    except StepAnalysisError as exc:
        error = str(exc) if state == "done" else f"Step {step.name} has not finished ({state})."
        return VibrationData(workflow.name, state, None, None, error)
    infrared = data["infrared_km_mol"]
    modes = MolecularModes(
        np.asarray(data["frequencies_cm1"], float),
        np.asarray(data["displacements"], float),
        None if infrared is None else np.asarray(infrared, float),
        np.asarray(data["rigid_cm1"], float),
    )
    return VibrationData(workflow.name, state, phonon_structure(workdir, workflow, step), modes)


def vibrations_csv(modes: MolecularModes) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["mode", "frequency_cm-1", "infrared_km/mol"])
    for i, f in enumerate(modes.frequencies_cm1):
        ir = "" if modes.infrared is None else f"{modes.infrared[i]:.4f}"
        writer.writerow([i + 1, f"{f:.4f}", ir])
    return out.getvalue()


__all__ = ["VibrationData", "load_vibrations", "vibration_step", "vibrations_csv"]
