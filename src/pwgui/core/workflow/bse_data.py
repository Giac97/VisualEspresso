# SPDX-License-Identifier: GPL-3.0-or-later
"""Absorption with excitons from a workflow's ``bse`` step (M6 WP8), with the GW gap its excitons
are bound against. File I/O: off the GUI thread."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pwgui.core.qe.bse import Excitons, Spectrum
from pwgui.core.workflow.model import Step, Workflow
from pwgui.errors import PwguiError, WorkflowError


@dataclass(frozen=True)
class BseData:
    """``spectrum`` is None until the step has finished and could be read (``error`` says why)."""

    name: str
    state: str
    spectrum: Spectrum | None = None
    excitons: Excitons | None = None  # None with the Haydock solver
    direct_gap_ev: float | None = None  # G₀W₀, on the mesh the excitons are built on
    notes: tuple[str, ...] = ()
    error: str = ""

    @property
    def binding_ev(self) -> float | None:
        """Direct quasiparticle gap minus the lowest exciton."""
        if self.excitons is None or self.direct_gap_ev is None:
            return None
        return self.direct_gap_ev - self.excitons.lowest

    @property
    def peak_ev(self) -> float:
        assert self.spectrum is not None
        return float(self.spectrum.energies_ev[int(np.argmax(self.spectrum.imaginary))])

    @property
    def peak_ip_ev(self) -> float:
        assert self.spectrum is not None
        return float(self.spectrum.energies_ev[int(np.argmax(self.spectrum.imaginary_ip))])


def load_bse(workdir: str | Path) -> BseData:
    from pwgui.core.run.workflow import STEPS_DIR, WORKFLOW_FILE, attach_workflow
    from pwgui.core.workflow.analysis import analyze_step, load_step_results

    workdir = Path(workdir)
    try:
        workflow = Workflow.from_dict(json.loads((workdir / WORKFLOW_FILE).read_text()))
    except (OSError, ValueError, KeyError) as exc:
        raise WorkflowError(f"{workdir}: no workflow can be read ({exc}).") from None
    main = next((s for s in workflow.steps if s.kind == "bse"), None)
    if main is None:
        raise WorkflowError(f"{workflow.name}: no absorption (BSE) step.")
    job = attach_workflow(workdir)
    states = job.step_states() if job is not None else {}
    entries = job.info().get("steps", {}) if job is not None else {}
    steps, kinds = workdir / STEPS_DIR, list(workflow.root.structure.kinds)
    state = states.get(main.name, "pending")
    if state != "done":
        return BseData(workflow.name, state, error=f"The BSE step has not finished ({state}).")

    def results(step: Step) -> dict[str, Any]:
        try:
            return load_step_results(steps / step.name)
        except PwguiError:
            analyze_step(steps, step, kinds, entries)
            return load_step_results(steps / step.name)

    try:
        data = results(main)
    except (OSError, PwguiError) as exc:
        return BseData(workflow.name, state, error=str(exc))
    columns = ("energies_ev", "imaginary", "real", "imaginary_ip", "real_ip")
    spectrum = Spectrum(str(data["quantity"]), *(np.asarray(data[c], float) for c in columns))
    notes: list[str] = []
    gap = None
    excitons = None
    for step in workflow.steps:
        if step.kind != "excitons" and step.name != "gw":
            continue
        if states.get(step.name) != "done":
            notes.append(f"Step {step.name}: {states.get(step.name, 'pending')}.")
            continue
        try:
            found = results(step)
        except (OSError, PwguiError) as exc:
            notes.append(f"Step {step.name}: {exc}")
            continue
        if step.kind == "excitons":
            excitons = Excitons(
                np.asarray(found["energies_ev"], float), np.asarray(found["strengths"], float)
            )
        else:
            from pwgui.core.qe import gw
            from pwgui.core.workflow.gw_data import energies

            qp = energies(found)
            gap = gw.gap(qp.qp_ev, qp.bands, qp.occupied).direct_ev
    return BseData(workflow.name, state, spectrum, excitons, gap, tuple(notes))


def bse_csv(data: BseData) -> str:
    """The spectrum, one energy per line."""
    if data.spectrum is None:
        raise WorkflowError(f"{data.name}: no spectrum to export.")
    s = data.spectrum
    name = "eps" if s.quantity == "epsilon" else "alpha_bohr"
    lines = [f"energy_ev,im_{name},re_{name},im_{name}_no_excitons,re_{name}_no_excitons"]
    for row in zip(s.energies_ev, s.imaginary, s.real, s.imaginary_ip, s.real_ip, strict=True):
        lines.append(",".join(f"{x:.6g}" for x in row))
    return "\n".join(lines) + "\n"


__all__ = ["BseData", "bse_csv", "load_bse"]
