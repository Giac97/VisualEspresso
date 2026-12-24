# SPDX-License-Identifier: GPL-3.0-or-later
"""Optical spectra from a workflow's ``eps`` step (M5 WP8), read from the step's analysis arrays
when shown. File I/O: off the GUI thread."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pwgui.core.workflow.model import Workflow
from pwgui.errors import WorkflowError


@dataclass(frozen=True)
class OpticsData:
    """A workflow's epsilon.x results; ``energies_ev`` is None until the step was analyzed."""

    name: str
    step: str
    state: str
    energies_ev: NDArray[np.float64] | None
    eps1: NDArray[np.float64] | None  # (nw, 3)
    eps2: NDArray[np.float64] | None
    loss: NDArray[np.float64] | None
    ieps: NDArray[np.float64] | None
    metal: bool = False
    error: str = ""
    note: str = ""  # a correction made to the program's output

    @property
    def static(self) -> NDArray[np.float64] | None:
        """ε₁ at ω = 0 along x, y, z."""
        return None if self.eps1 is None else np.asarray(self.eps1[0], dtype=float)


def load_optics(workdir: str | Path, step: str | None = None) -> OpticsData:
    """The epsilon.x step (``step``, or the only one) of the workflow in ``workdir``."""
    from pwgui.core.run.workflow import STEPS_DIR, WORKFLOW_FILE, attach_workflow
    from pwgui.core.workflow.analysis import StepAnalysisError, load_step_results

    workdir = Path(workdir)
    try:
        workflow = Workflow.load(workdir / WORKFLOW_FILE)
    except (OSError, ValueError, KeyError) as exc:
        raise WorkflowError(f"{workdir}: no workflow can be read ({exc}).") from None
    found = [s for s in workflow.steps if s.kind == "eps" and step in (None, s.name)]
    if not found:
        raise WorkflowError(f"{workflow.name}: no optical-spectra (epsilon.x) step.")
    eps = found[0]
    job = attach_workflow(workdir)
    state = (job.step_states() if job is not None else {}).get(eps.name, "pending")
    occupations = str(workflow.calculation_of(eps.name).get("system", "occupations", ""))
    metal = occupations == "smearing" or occupations.startswith("tetrahedra")
    try:
        data = load_step_results(workdir / STEPS_DIR / eps.name)
    except StepAnalysisError as exc:
        error = str(exc) if state == "done" else f"The epsilon.x step has not finished ({state})."
        return OpticsData(workflow.name, eps.name, state, None, None, None, None, None, error=error)

    def arr(key: str) -> NDArray[np.float64]:
        return np.asarray(data[key], dtype=float)

    return OpticsData(
        workflow.name,
        eps.name,
        state,
        arr("energies_ev"),
        arr("eps1"),
        arr("eps2"),
        arr("loss"),
        arr("ieps"),
        metal,
        note=str(data.get("note", "")),
    )


__all__ = ["OpticsData", "load_optics"]
