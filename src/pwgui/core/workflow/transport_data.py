# SPDX-License-Identifier: GPL-3.0-or-later
"""BoltzTraP2 transport coefficients from a workflow's ``btp2t`` step (M5 WP10), read from the
step's analysis arrays when shown. File I/O: off the GUI thread."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pwgui.core.workflow.model import Workflow
from pwgui.errors import WorkflowError


@dataclass(frozen=True)
class TransportData:
    """Coefficients per relaxation time; ``mu_ev`` is None until the step was analyzed.

    Arrays are (temperature, chemical potential) with a trailing x, y, z axis for the tensors'
    diagonals. ``mu_ev`` is relative to the Fermi energy of the nscf run."""

    name: str
    step: str
    state: str
    temperatures: NDArray[np.float64] | None = None
    mu_ev: NDArray[np.float64] | None = None
    n: NDArray[np.float64] | None = None  # e/cell relative to neutrality (positive: holes)
    sigma: NDArray[np.float64] | None = None  # σ/τ, 1/(Ω m s)
    seebeck: NDArray[np.float64] | None = None  # V/K
    kappa: NDArray[np.float64] | None = None  # κe/τ, W/(m K s)
    fermi_ev: float = 0.0
    error: str = ""

    def power_factor(self) -> NDArray[np.float64] | None:
        """S²σ/τ, W/(m K² s)."""
        if self.seebeck is None or self.sigma is None:
            return None
        return np.asarray(self.seebeck**2 * self.sigma, dtype=float)


def load_transport(workdir: str | Path, step: str | None = None) -> TransportData:
    """The ``btp2t`` step (``step``, or the only one) of the workflow in ``workdir``."""
    from pwgui.core.run.workflow import STEPS_DIR, WORKFLOW_FILE, attach_workflow
    from pwgui.core.workflow.analysis import StepAnalysisError, load_step_results

    workdir = Path(workdir)
    try:
        workflow = Workflow.from_dict(json.loads((workdir / WORKFLOW_FILE).read_text()))
    except (OSError, ValueError, KeyError) as exc:
        raise WorkflowError(f"{workdir}: no workflow can be read ({exc}).") from None
    found = [s for s in workflow.steps if s.kind == "btp2t" and step in (None, s.name)]
    if not found:
        raise WorkflowError(f"{workflow.name}: no BoltzTraP2 transport step.")
    btp = found[0]
    job = attach_workflow(workdir)
    state = (job.step_states() if job is not None else {}).get(btp.name, "pending")
    try:
        data = load_step_results(workdir / STEPS_DIR / btp.name)
    except StepAnalysisError as exc:
        error = str(exc) if state == "done" else f"The transport step has not finished ({state})."
        return TransportData(workflow.name, btp.name, state, error=error)

    def arr(key: str) -> NDArray[np.float64]:
        return np.asarray(data[key], dtype=float)

    return TransportData(
        workflow.name,
        btp.name,
        state,
        arr("temperatures"),
        arr("mu_ev"),
        arr("n"),
        arr("sigma"),
        arr("seebeck"),
        arr("kappa"),
        float(data["fermi_ev"]),
    )


__all__ = ["TransportData", "load_transport"]
