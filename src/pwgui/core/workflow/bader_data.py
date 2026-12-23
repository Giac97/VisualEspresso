# SPDX-License-Identifier: GPL-3.0-or-later
"""Bader charges from a workflow's ``bader`` step (M5 WP9), read from the step's analysis arrays
when shown. File I/O: off the GUI thread."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.bader import ELECTRON_TOLERANCE
from pwgui.core.workflow.model import Workflow
from pwgui.errors import WorkflowError


@dataclass(frozen=True)
class BaderData:
    """Per-atom Bader results; ``charge`` is None until the step was analyzed."""

    name: str
    step: str
    state: str
    all_electron: bool  # PAW partition (else the valence pseudo-density)
    kinds: tuple[str, ...] = ()
    valence: NDArray[np.float64] | None = None
    charge: NDArray[np.float64] | None = None  # electrons in each basin
    net: NDArray[np.float64] | None = None  # valence − charge: positive = cation
    volume: NDArray[np.float64] | None = None
    min_distance: NDArray[np.float64] | None = None
    vacuum_charge: float = 0.0
    vacuum_volume: float = 0.0
    electrons: float = 0.0
    tot_charge: float = 0.0  # of the cell: a charged cell holds fewer (or more) electrons
    error: str = ""

    @property
    def grid_error(self) -> float:
        """Integrated electrons relative to the expected valence count."""
        expected = 0.0 if self.valence is None else float(self.valence.sum()) - self.tot_charge
        return (self.electrons - expected) / expected if expected else 0.0

    @property
    def coarse(self) -> bool:
        return abs(self.grid_error) > ELECTRON_TOLERANCE


def load_bader(workdir: str | Path, step: str | None = None) -> BaderData:
    """The ``bader`` step (``step``, or the only one) of the workflow in ``workdir``."""
    from pwgui.core.run.workflow import STEPS_DIR, WORKFLOW_FILE, attach_workflow
    from pwgui.core.workflow.analysis import StepAnalysisError, load_step_results

    workdir = Path(workdir)
    try:
        workflow = Workflow.from_dict(json.loads((workdir / WORKFLOW_FILE).read_text()))
    except (OSError, ValueError, KeyError) as exc:
        raise WorkflowError(f"{workdir}: no workflow can be read ({exc}).") from None
    found = [s for s in workflow.steps if s.kind == "bader" and step in (None, s.name)]
    if not found:
        raise WorkflowError(f"{workflow.name}: no Bader step.")
    bader = found[0]
    all_electron = bool(bader.options.get("reference_step"))
    job = attach_workflow(workdir)
    state = (job.step_states() if job is not None else {}).get(bader.name, "pending")
    try:
        data = load_step_results(workdir / STEPS_DIR / bader.name)
    except StepAnalysisError as exc:
        error = str(exc) if state == "done" else f"The bader step has not finished ({state})."
        return BaderData(workflow.name, bader.name, state, all_electron, error=error)

    def arr(key: str) -> NDArray[np.float64]:
        return np.asarray(data[key], dtype=float)

    return BaderData(
        workflow.name,
        bader.name,
        state,
        all_electron,
        tuple(data["kinds"]),
        arr("valence"),
        arr("charge"),
        arr("net"),
        arr("volume"),
        arr("min_distance"),
        float(data["vacuum_charge"]),
        float(data["vacuum_volume"]),
        float(data["electrons"]),
        float(bader.options.get("tot_charge", 0.0)),
    )


__all__ = ["BaderData", "load_bader"]
