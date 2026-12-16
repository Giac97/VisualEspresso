# SPDX-License-Identifier: GPL-3.0-or-later
"""A workflow step's input, from its recipe and its parent's outputs.

The supervisor renders each step just before it runs, with the final structures of the steps
that finished (``structures``). Before submitting, :func:`render_all` renders every step with
the structures known then (the root's), which validates the whole workflow and gives the inputs
for previews. The two differ only below a relaxation, whose final structure is known at run time.
"""

from __future__ import annotations

import dataclasses
import posixpath
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pwgui.core.qe.hp import DEFAULT_CONV_THR_CHI, DEFAULT_Q_SPACING, hp_parameters
from pwgui.core.qe.kpath import KPath, KPathError, kpath, kpath_issues
from pwgui.core.qe.options import RELAX_CALCULATIONS, PostOptions, build_bands, build_nscf
from pwgui.core.qe.post import NamelistInput, work_function_issues
from pwgui.core.qe.pw_input import DEFAULT_OUTDIR, PwCalculation
from pwgui.core.qe.validate import Issue, has_errors
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.model import STARTS_FROM_PARENT, Step, Workflow
from pwgui.core.workflow.variants import variant_calculation
from pwgui.errors import WorkflowError
from pwgui.units import RY_EV

#: the band path of a bands step (KPath.to_dict), next to its input: plots use its distances and
#: labels instead of reading the points back from QE
KPATH_FILE = "kpath.json"
#: control variables of a relaxation that an SCF does not use
_RELAX_ONLY_CONTROL = frozenset({"forc_conv_thr", "etot_conv_thr", "nstep", "dt"})


@dataclass(frozen=True, eq=False)
class RenderedStep:
    """A step's input text, its issues, and what its directory starts with."""

    step: Step
    text: str | None  # None when no input can be written (the issues say why)
    issues: tuple[Issue, ...]
    copy_from: str | None  # the step whose outdir is copied into this step's directory first
    calculation: PwCalculation | None = None  # for pw.x steps
    kpath: KPath | None = None  # for bands steps: written next to the input as KPATH_FILE
    #: rendered before a relaxation's final structure exists: at run time the input is
    #: written again on that structure
    provisional: bool = False

    @property
    def ok(self) -> bool:
        return self.text is not None and not has_errors(self.issues)


def scf_after(relaxed: PwCalculation, structure: Structure) -> PwCalculation:
    """An SCF of ``relaxed``'s settings on its final ``structure`` (no &IONS/&CELL)."""
    params = relaxed.params()
    control = {k: v for k, v in params.get("control", {}).items() if k not in _RELAX_ONLY_CONTROL}
    control["calculation"] = "scf"
    params = {nl: v for nl, v in params.items() if nl not in ("ions", "cell")}
    params["control"] = control
    return dataclasses.replace(relaxed, structure=structure, parameters=params)


def moves_atoms(workflow: Workflow, name: str) -> bool:
    """Whether step ``name`` ends on another structure than it started with (a relaxation, or a
    variant that relaxes its ions): its children need its final structure."""
    step = workflow.step(name)
    if step.kind == "pw":
        calculation = str(workflow.root.get("control", "calculation", "scf"))
        return calculation in RELAX_CALCULATIONS
    if step.kind == "variant":
        return bool(step.options.get("relax_ions"))
    return False


def _post(options: Mapping[str, Any]) -> PostOptions:
    fields = {f.name for f in dataclasses.fields(PostOptions)}
    return PostOptions(**{k: v for k, v in options.items() if k in fields})


class _Renderer:
    def __init__(self, workflow: Workflow, structures: Mapping[str, Structure]) -> None:
        self.workflow = workflow
        self.structures = structures
        self._calcs: dict[str, PwCalculation] = {}
        self._paths: dict[str, KPath] = {}

    def calculation(self, name: str) -> PwCalculation:
        """The pw.x calculation of a pw.x step (raises KPathError for an impossible path)."""
        if name in self._calcs:
            return self._calcs[name]
        step = self.workflow.step(name)
        if step.kind == "pw":
            calc = self.workflow.root
        else:
            if step.parent is None:
                raise WorkflowError(f"Step {name!r} has no parent to read from.")
            parent = self.calculation(step.parent)
            if step.kind == "scf":
                calc = scf_after(parent, self.structures.get(step.parent, parent.structure))
            elif step.kind == "variant":
                # a parent that keeps its atoms: its exact input, not the XML's copy in bohr
                structure = parent.structure
                if moves_atoms(self.workflow, step.parent):
                    structure = self.structures.get(step.parent, structure)
                calc = variant_calculation(parent, structure, step.options)
            elif step.kind == "bands":
                post = _post(step.options)
                path = kpath(parent.structure, post.path_density, post.path)
                self._paths[name] = path
                calc = build_bands(parent, path.to_klist(), post)
            elif step.kind == "nscf":
                calc = build_nscf(parent, _post(step.options))
            else:
                raise WorkflowError(f"Step {name!r} ({step.kind}) does not run pw.x.")
        self._calcs[name] = calc
        return calc

    def render(self, name: str) -> RenderedStep:
        step = self.workflow.step(name)
        rendered = self._render_pw(step) if step.program == "pw.x" else self._render_post(step)
        chain = [step, *self.workflow.ancestors(name)]
        waiting = any(self._needs_final_structure(s) for s in chain)
        return dataclasses.replace(rendered, provisional=waiting) if waiting else rendered

    def _needs_final_structure(self, step: Step) -> bool:
        """Whether ``step`` reads a final structure that is not known yet: an SCF below a
        relaxation, or a variant of a relaxation (a variant of an SCF uses its input structure)."""
        if step.parent is None or step.parent in self.structures:
            return False
        if step.kind == "scf":
            return True
        if step.kind == "variant":
            return moves_atoms(self.workflow, step.parent)
        return False

    def _render_pw(self, step: Step) -> RenderedStep:
        issues: list[Issue] = []
        if step.kind == "bands" and step.parent is not None:
            issues += kpath_issues(self.calculation(step.parent).structure)
            if issues:
                return RenderedStep(step, None, tuple(issues), None)
        try:
            calc = self.calculation(step.name)
        except KPathError as exc:
            issue = Issue("error", "kpath.invalid", str(exc), "path")
            return RenderedStep(step, None, (issue,), None)
        except WorkflowError as exc:
            if step.kind != "variant":
                raise
            issue = Issue("error", "variant.invalid", str(exc), "variant")
            return RenderedStep(step, None, (issue,), None)
        issues += calc.validate()
        copy_from = step.parent if step.kind in STARTS_FROM_PARENT else None
        text = calc.to_text(force=True)
        return RenderedStep(step, text, tuple(issues), copy_from, calc, self._paths.get(step.name))

    def _render_post(self, step: Step) -> RenderedStep:
        if step.parent is None:
            raise WorkflowError(f"Step {step.name!r} has no parent to read from.")
        parent = self.calculation(step.parent)
        outdir = str(parent.get("control", "outdir", DEFAULT_OUTDIR))
        where = posixpath.normpath(posixpath.join("..", step.parent, outdir))
        params: dict[str, dict[str, Any]] = {}
        system = parent.params().get("system", {})
        if step.kind in ("dos", "projwfc") and system.get("occupations") == "smearing":
            # the parent's broadening (Ry); with tetrahedra the programs integrate as pw.x did
            params[step.kind] = {"degauss": system.get("degauss", 0.01)}
        broadening = step.options.get("dos_broadening_ev")
        if step.kind in ("dos", "projwfc") and broadening is not None:
            params[step.kind] = {"degauss": float(broadening) / RY_EV}  # Ry, as the .def says
        step_ev = step.options.get("dos_step_ev")
        if step.kind in ("dos", "projwfc") and step_ev is not None:
            params.setdefault(step.kind, {})["DeltaE"] = float(step_ev)  # eV
        if step.kind == "pp":
            params["inputpp"] = {"plot_num": step.options.get("plot_num")}
        if step.kind == "hp":
            params.update(
                hp_parameters(
                    parent.structure,
                    float(step.options.get("q_spacing", DEFAULT_Q_SPACING)),
                    float(step.options.get("conv_thr_chi", DEFAULT_CONV_THR_CHI)),
                )
            )
        for namelist, values in (step.options.get("parameters") or {}).items():
            params.setdefault(namelist, {}).update(values)
        inp = NamelistInput(
            step.kind,  # type: ignore[arg-type]
            params,
            parent=parent,
            qe_version=parent.qe_version,
            outdir_override=where,
        )
        issues = list(inp.validate())
        if step.options.get("work_function"):
            axis = step.options.get("axis")
            issues += work_function_issues(parent.structure, axis, parent.params())
        return RenderedStep(step, inp.to_text(force=True), tuple(issues), None)


def render_step(
    workflow: Workflow, name: str, structures: Mapping[str, Structure] | None = None
) -> RenderedStep:
    """The input of step ``name``, given the final structures of finished steps (by name)."""
    return _Renderer(workflow, structures or {}).render(name)


def render_all(
    workflow: Workflow, structures: Mapping[str, Structure] | None = None
) -> dict[str, RenderedStep]:
    """Every step's input (in run order) with the structures known now."""
    renderer = _Renderer(workflow, structures or {})
    return {s.name: renderer.render(s.name) for s in workflow.steps}


def workflow_issues(workflow: Workflow) -> list[tuple[str, Issue]]:
    """(step name, issue) for every step, as planned before running."""
    return [(name, i) for name, r in render_all(workflow).items() for i in r.issues]


__all__ = [
    "KPATH_FILE",
    "RenderedStep",
    "moves_atoms",
    "render_all",
    "render_step",
    "scf_after",
    "workflow_issues",
]
