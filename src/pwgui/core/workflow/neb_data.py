# SPDX-License-Identifier: GPL-3.0-or-later
"""A transition-state search as it stands (M6 WP5): neb.x's files are read when shown, also while
it runs or after it ran out of steps. File I/O: off the GUI thread."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pwgui.core.qe.neb import (
    END_FORCE_FACTOR,
    Band,
    NebError,
    NebIteration,
    parse_output,
    read_band,
)
from pwgui.core.qe.options import NebOptions
from pwgui.core.qe.pw_input import DEFAULT_PREFIX
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.model import Workflow
from pwgui.errors import WorkflowError


@dataclass(frozen=True, eq=False)
class NebData:
    """``band`` is None until neb.x finished its first step (``notes`` says why)."""

    name: str
    state: str  # of the neb step
    options: NebOptions
    structure: Structure  # the initial one: labels, cell, constraints
    band: Band | None
    iterations: tuple[NebIteration, ...]
    converged: bool
    notes: tuple[str, ...] = ()

    def image(self, index: int) -> Structure:
        """An image (0-based) as a structure."""
        if self.band is None:
            raise WorkflowError(f"{self.name}: no path yet.")
        n = len(self.band.positions)
        out = self.structure.replace(op="NEB image", positions=self.band.positions[index])
        return out.with_params(image=index + 1, images=n)


def load_neb(workdir: str | Path) -> NebData:
    """The transition-state search in ``workdir``."""
    from pwgui.core.run.workflow import (
        STEPS_DIR,
        WORKFLOW_FILE,
        attach_workflow,
        earlier_outputs,
    )

    workdir = Path(workdir)
    try:
        workflow = Workflow.from_dict(json.loads((workdir / WORKFLOW_FILE).read_text()))
    except (OSError, ValueError, KeyError) as exc:
        raise WorkflowError(f"{workdir}: no workflow can be read ({exc}).") from None
    step = next((s for s in workflow.steps if s.kind == "neb"), None)
    if step is None:
        raise WorkflowError(f"{workflow.name}: no neb.x step.")
    job = attach_workflow(workdir)
    states = job.step_states() if job is not None else {}
    state = states.get(step.name, "pending")
    stepdir = workdir / STEPS_DIR / step.name
    options = NebOptions.from_mapping(step.options)
    notes: list[str] = []
    band = None
    try:
        band = read_band(stepdir, str(workflow.root.get("control", "prefix", DEFAULT_PREFIX)))
    except NebError as exc:
        failed = [n for n, s in states.items() if s in ("failed", "cancelled", "timeout")]
        if state == "done":
            notes.append(str(exc))
        elif failed:
            notes.append(f"Step {failed[0]} did not finish ({states[failed[0]]}).")
        else:
            notes.append(f"No path yet: step {step.name} is {state}.")
    output = stepdir / step.output_name
    lines: list[str] = []
    for path in (*earlier_outputs(output), output):
        if path.exists():
            lines += path.read_text(errors="replace").splitlines()
    log = parse_output(lines)
    if band is not None:
        if not log.converged:
            notes.append(
                "The path is not converged: the barrier can still change."
                + (" Resume the workflow to go on." if state not in ("running", "pending") else "")
            )
        elif not options.climbing:
            notes.append(
                "No climbing image: the highest image lies below the saddle point. The "
                "interpolated profile estimates it."
            )
        ends = max(band.errors_ev_ang[0], band.errors_ev_ang[-1])
        if ends > END_FORCE_FACTOR * options.fmax_ev_ang:
            notes.append(
                f"The ends are not relaxed (forces up to {ends:.2f} eV/Å): barriers are "
                "measured from structures that are not minima."
            )
    return NebData(
        workflow.name,
        state,
        options,
        workflow.root.structure,
        band,
        tuple(log.iterations),
        log.converged,
        tuple(notes),
    )


def neb_csv(band: Band) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["image", "coordinate", "energy_eV", "relative_eV", "error_eV/A"])
    rows = zip(band.coordinate, band.energies_ev, band.relative_ev, band.errors_ev_ang, strict=True)
    for i, (x, e, de, err) in enumerate(rows):
        writer.writerow([i + 1, f"{x:.6f}", f"{e:.7f}", f"{de:.7f}", f"{err:.6f}"])
    return out.getvalue()


def path_length(band: Band) -> float:
    """Å, in the space of all atoms' coordinates."""
    return float(np.linalg.norm(np.diff(band.positions, axis=0), axis=(1, 2)).sum())


__all__ = ["NebData", "load_neb", "neb_csv", "path_length"]
