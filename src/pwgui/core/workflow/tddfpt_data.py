# SPDX-License-Identifier: GPL-3.0-or-later
"""TDDFPT spectra from a workflow's ``tds`` step (M5 WP8): the molecular absorption or the EELS
loss function, read from the step's analysis arrays when shown. File I/O: off the GUI thread."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pwgui.core.workflow.model import Workflow
from pwgui.errors import WorkflowError


@dataclass(frozen=True)
class TddfptData:
    """A workflow's turbo_spectrum.x results (``energies_ev`` is None until analyzed)."""

    name: str
    step: str
    mode: str  # "molecule" or "eels"
    state: str
    energies_ev: NDArray[np.float64] | None
    strength: NDArray[np.float64] | None = None  # molecules: oscillator-strength density (1/eV)
    chi_re: NDArray[np.float64] | None = None
    chi_im: NDArray[np.float64] | None = None
    eps1: NDArray[np.float64] | None = None  # EELS
    eps2: NDArray[np.float64] | None = None
    loss: NDArray[np.float64] | None = None
    q: tuple[float, float, float] | None = None
    error: str = ""


def load_tddfpt(workdir: str | Path, step: str | None = None) -> TddfptData:
    """The turbo_spectrum.x step (``step``, or the only one) of the workflow in ``workdir``."""
    from pwgui.core.run.workflow import STEPS_DIR, WORKFLOW_FILE, attach_workflow
    from pwgui.core.workflow.analysis import StepAnalysisError, load_step_results

    workdir = Path(workdir)
    try:
        workflow = Workflow.from_dict(json.loads((workdir / WORKFLOW_FILE).read_text()))
    except (OSError, ValueError, KeyError) as exc:
        raise WorkflowError(f"{workdir}: no workflow can be read ({exc}).") from None
    found = [s for s in workflow.steps if s.kind == "tds" and step in (None, s.name)]
    if not found:
        raise WorkflowError(f"{workflow.name}: no TDDFPT spectrum (turbo_spectrum.x) step.")
    tds = found[0]
    mode = str(tds.options.get("mode", "molecule"))
    q = tuple(tds.options["eels_q"]) if mode == "eels" and "eels_q" in tds.options else None
    job = attach_workflow(workdir)
    state = (job.step_states() if job is not None else {}).get(tds.name, "pending")
    try:
        data = load_step_results(workdir / STEPS_DIR / tds.name)
    except StepAnalysisError as exc:
        error = str(exc) if state == "done" else f"The spectrum step has not finished ({state})."
        return TddfptData(workflow.name, tds.name, mode, state, None, error=error)

    def arr(key: str) -> NDArray[np.float64] | None:
        return np.asarray(data[key], dtype=float) if key in data else None

    energies = arr("energies_ev")
    return TddfptData(
        workflow.name,
        tds.name,
        mode,
        state,
        energies,
        arr("strength"),
        arr("chi_re"),
        arr("chi_im"),
        arr("eps1"),
        arr("eps2"),
        arr("loss"),
        None if q is None else (float(q[0]), float(q[1]), float(q[2])),
    )


__all__ = ["TddfptData", "load_tddfpt"]
