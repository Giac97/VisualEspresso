# SPDX-License-Identifier: GPL-3.0-or-later
"""Hubbard U from a workflow's hp.x step (M5 WP5): what it computed, and a new calculation's
options with that U ("Use Computed U").

U is read from hp.x's table (``steps/<hp>/<prefix>.Hubbard_parameters.dat``) when it is shown,
like the studies' fits, so nothing but hp.x's own files is needed. File I/O: off the GUI thread.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

from pwgui.core.qe.hp import SCF_CONV_THR_RY, HpOutputError, HubbardResult, read_hubbard_parameters
from pwgui.core.qe.options import CalcOptions
from pwgui.core.qe.pw_input import HubbardSpec, PwCalculation
from pwgui.core.workflow.model import Workflow
from pwgui.errors import WorkflowError
from pwgui.units import RY_EV


@dataclass(frozen=True)
class HubbardData:
    """A workflow's hp.x results: ``result`` is None until the step has finished (``error``
    says why). ``calculation`` is the SCF hp.x read (Hubbard atoms first, seeded U)."""

    name: str
    step: str
    state: str
    calculation: PwCalculation
    q_mesh: tuple[int, int, int] | None
    result: HubbardResult | None
    error: str = ""

    @property
    def hubbard(self) -> HubbardSpec | None:
        """The SCF's HUBBARD card with the computed U (None without a result)."""
        if self.result is None or self.calculation.hubbard is None:
            return None
        return self.result.hubbard(self.calculation.hubbard)

    @property
    def notes(self) -> tuple[str, ...]:
        if self.result is None:
            return ()
        return tuple(
            f"hp.x found sites of {kind} that are not equivalent (different occupations) and "
            "gave them different U; the mean is used. Give them different kinds to use each."
            for kind in self.result.split_kinds()
        )


def load_hubbard(workdir: str | Path, step: str | None = None) -> HubbardData:
    """The hp.x step (``step``, or the only one) of the workflow in ``workdir``. Raises
    WorkflowError if the workflow has no hp.x step."""
    from pwgui.core.run.workflow import STEPS_DIR, WORKFLOW_FILE, attach_workflow

    workdir = Path(workdir)
    try:
        workflow = Workflow.from_dict(json.loads((workdir / WORKFLOW_FILE).read_text()))
    except (OSError, ValueError, KeyError) as exc:
        raise WorkflowError(f"{workdir}: no workflow can be read ({exc}).") from None
    steps = [s for s in workflow.steps if s.kind == "hp" and step in (None, s.name)]
    if not steps:
        raise WorkflowError(f"{workflow.name}: no Hubbard U (hp.x) step.")
    hp = steps[0]
    job = attach_workflow(workdir)
    state = (job.step_states() if job is not None else {}).get(hp.name, "pending")
    q_mesh: tuple[int, int, int] | None = None
    try:
        text = (workdir / STEPS_DIR / hp.name / hp.input_name).read_text()
        nq = [int(_value(text, f"nq{i}")) for i in (1, 2, 3)]
        q_mesh = (nq[0], nq[1], nq[2])
    except (OSError, ValueError):
        pass
    result: HubbardResult | None = None
    error = ""
    try:
        result = read_hubbard_parameters(workdir / STEPS_DIR / hp.name)
    except HpOutputError as exc:
        error = str(exc) if state == "done" else f"The hp.x step has not finished ({state})."
    return HubbardData(workflow.name, hp.name, state, workflow.root, q_mesh, result, error)


def _value(text: str, name: str) -> str:
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip().lower() == name:
            return value.strip().rstrip(",")
    raise ValueError(name)


def computed_u_options(options: CalcOptions, data: HubbardData) -> CalcOptions:
    """``options`` with the computed U on the HUBBARD card, without the Hubbard U property and
    without the tight conv_thr that hp.x needed. Unchanged without a result."""
    hubbard = data.hubbard
    if hubbard is None:
        return options
    scf = options.scf
    tight = scf.conv_thr_ev is not None and scf.conv_thr_ev <= SCF_CONV_THR_RY * RY_EV * 1.0001
    return dataclasses.replace(
        options,
        hubbard=hubbard,
        properties=tuple(p for p in options.properties if p != "hubbard_u"),
        scf=dataclasses.replace(scf, conv_thr_ev=None) if tight else scf,
    )


__all__ = ["HubbardData", "computed_u_options", "load_hubbard"]
