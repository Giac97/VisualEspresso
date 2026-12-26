# SPDX-License-Identifier: GPL-3.0-or-later
"""One setup over many structures (M7 WP1).

:func:`plan_batch` builds one calculation or workflow per structure from one
:class:`~pwgui.core.qe.options.CalcOptions`. Energies of the runs are meant to be compared, so every
element has one pseudopotential in the whole batch and all runs use the same cutoffs: those of the
most demanding element. A structure whose input has errors is left out; the others run.

:func:`batch_options` turns the settings made for one structure into settings for any: a k-mesh
becomes the spacing that gives it, and cutoffs that only follow from that structure's elements
are worked out again.

A batch is no job of its own: :func:`add_batch` records independent calculations in a project, and
:func:`run_batch` runs those that wait, a few at a time (the GUI has its own queue).
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from pwgui.config import Config
from pwgui.core.qe.families import default_family, family_issues, load_family
from pwgui.core.qe.kpoints import KList, KMesh
from pwgui.core.qe.options import (
    CalcOptions,
    build_pw,
    cutoffs,
    prefer_norm_conserving,
    pseudo_functional,
    spacing_for_mesh,
)
from pwgui.core.qe.pseudos import PseudoInfo, PseudoLibrary
from pwgui.core.qe.pw_input import HubbardSpec, PwCalculation
from pwgui.core.qe.pw_setup import apply_settings, select_pseudos
from pwgui.core.qe.validate import Issue, has_errors
from pwgui.core.run.local import RunSpec, spec_from_dict, submit
from pwgui.core.structure.model import Structure
from pwgui.errors import PseudoError, PwguiError

if TYPE_CHECKING:
    from pwgui.core.project.store import CalculationRecord, Project, WorkflowRecord
    from pwgui.core.workflow.flow import Flow
    from pwgui.core.workflow.model import Workflow

#: overrides whose right value depends on the structure
_ONE_STRUCTURE = ("nbnd", "tot_magnetization")
POLL_S = 0.5


class BatchError(PwguiError):
    """The settings cannot be used for more than one structure; ``code`` is stable."""

    def __init__(self, message: str, code: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class BatchItem:
    """A structure's part of a batch: what would run, or why it cannot."""

    structure: Structure
    calculation: PwCalculation | None = None
    workflow: Workflow | None = None  # with properties or a study; its root is ``calculation``
    issues: tuple[tuple[str, Issue], ...] = ()  # (step or "", issue)

    @property
    def label(self) -> str:
        return self.structure.label or self.structure.formula

    @property
    def ok(self) -> bool:
        return self.calculation is not None and not has_errors([i for _, i in self.issues])


@dataclass(frozen=True)
class BatchPlan:
    items: tuple[BatchItem, ...]
    options: CalcOptions  # with the cutoffs all runs share
    pseudos: Mapping[str, PseudoInfo]  # element → the file every run uses

    @property
    def runnable(self) -> tuple[BatchItem, ...]:
        return tuple(i for i in self.items if i.ok)


def _same(a: float | None, b: float) -> bool:
    return a is not None and abs(a - b) < 1e-6


def batch_options(options: CalcOptions, template: PwCalculation) -> CalcOptions:
    """``options`` set up for ``template``'s structure, for use with any structure."""
    if options.study == "neb":
        raise BatchError(
            "A transition-state search needs two structures: set it up for each pair.",
            "batch.neb",
        )
    if isinstance(options.kpoints, KList):
        raise BatchError(
            "A list of k-points belongs to one cell. Choose a k-point spacing for a batch.",
            "batch.kpoints",
        )
    if isinstance(options.kpoints, KMesh):
        mesh = options.kpoints
        spacing = None if any(mesh.shift) else spacing_for_mesh(template.structure, mesh.mesh)
        if spacing is None:
            raise BatchError(
                "No k-point spacing gives this k-mesh, so it cannot be carried over to other "
                "cells. Choose a k-point spacing for a batch.",
                "batch.kpoints",
            )
        options = dataclasses.replace(options, kpoints=None, kspacing=spacing)
    repeats = options.scan.phonon_supercell
    if (
        options.study in ("phonopy", "qha", "phono3py") and repeats is not None
    ):  # as wide for every cell
        s = template.structure
        faces = 1 / np.linalg.norm(np.linalg.inv(s.cell), axis=0)
        width = min(n * w for n, w, p in zip(repeats, faces, s.pbc, strict=True) if p)
        scan = dataclasses.replace(
            options.scan, phonon_supercell=None, phonon_width=round(float(width), 3)
        )
        options = dataclasses.replace(options, scan=scan)
    automatic = dataclasses.replace(options, ecutwfc_ry=None, ecutrho_ry=None)
    wfc, rho, _missing = cutoffs(template.pseudos, automatic)
    if _same(options.ecutwfc_ry, wfc) and _same(options.ecutrho_ry, rho):
        options = automatic
    table = template.structure.kind_table()
    hubbard = options.hubbard
    if hubbard is not None:  # also by element, for structures with other labels
        u = dict(hubbard.u)
        for (kind, manifold), value in hubbard.u.items():
            u.setdefault((table.get(kind, kind), manifold), value)
        options = dataclasses.replace(options, hubbard=HubbardSpec(hubbard.projector, u))
    per_kind = {}
    for var, values in options.per_kind.items():
        by_element = {
            table.get(kind, kind): value for kind, value in reversed(list(values.items()))
        }
        per_kind[var] = {**by_element, **values}
    # the title was the template's name
    return dataclasses.replace(options, per_kind=per_kind, title="")


def _for_structure(options: CalcOptions, structure: Structure) -> CalcOptions:
    """``options`` with its values by label or element given to ``structure``'s labels."""
    table = structure.kind_table()
    hubbard = options.hubbard
    if hubbard is not None:
        manifolds = list(dict.fromkeys(m for _, m in hubbard.u))
        u = {}
        for kind in structure.species:
            for manifold in manifolds:
                value = hubbard.u.get((kind, manifold), hubbard.u.get((table[kind], manifold)))
                if value is not None:
                    u[(kind, manifold)] = value
        hubbard = HubbardSpec(hubbard.projector, u) if u else None
    per_kind = {}
    for var, values in options.per_kind.items():
        found = {k: values.get(k, values.get(table[k])) for k in structure.species}
        own = {k: v for k, v in found.items() if v is not None}
        if own or not values:  # {} removes the variable
            per_kind[var] = own
    return dataclasses.replace(options, hubbard=hubbard, per_kind=per_kind)


def _choose(
    structures: Sequence[Structure],
    options: CalcOptions,
    library: PseudoLibrary,
    explicit: Mapping[str, str],
    functional: str,
    use_family: bool,
) -> tuple[dict[str, PseudoInfo], dict[str, str], str | None]:
    """The file of each element, why others have none, and the family followed."""
    elements = sorted({e for s in structures for e in s.elements})
    prefer_nc = prefer_norm_conserving(options)
    wanted = pseudo_functional(options, default=functional)
    unknown = sorted({e.capitalize() for e in explicit} - set(elements))
    if unknown:
        raise PseudoError(
            f"A pseudopotential was given for {', '.join(unknown)}, which no structure contains."
        )
    family = (
        load_family(options.pseudo_family)
        if options.pseudo_family
        else default_family(library, elements, wanted, prefer_nc)
        if use_family
        else None
    )
    chosen: dict[str, PseudoInfo] = {}
    missing: dict[str, str] = {}
    by_element = {e: next(s for s in structures if e in s.elements) for e in elements}
    for element, structure in by_element.items():
        own = {k: v for k, v in explicit.items() if k.capitalize() == element}
        atoms = [k for k, e in enumerate(structure.symbols) if e == element]
        alone = Structure(
            structure.cell, structure.positions[atoms[:1]], structure.numbers[atoms[:1]]
        )
        try:
            (choice,) = select_pseudos(alone, library, own, wanted, prefer_nc, family)
        except PseudoError as exc:
            if own:
                raise
            missing[element] = str(exc)
        else:
            chosen[element] = choice.info
    return chosen, missing, family.spec.key if family is not None else None


def _plan_item(
    structure: Structure,
    options: CalcOptions,
    pseudos: Mapping[str, PseudoInfo],
    missing: Mapping[str, str],
    settings: Sequence[str],
    qe_version: str | None,
    flow: Flow | None = None,
    common: Mapping[str, PseudoInfo] | None = None,
    own_cutoffs: bool = False,
) -> BatchItem:
    from pwgui.core.workflow.flow import plan_flow
    from pwgui.core.workflow.recipes import plan_from_options
    from pwgui.core.workflow.render import workflow_issues

    lacking = [missing[e] for e in structure.elements if e in missing]
    if lacking:
        issue = Issue("error", "batch.pseudo", lacking[0], "pseudos")
        return BatchItem(structure, issues=(("", issue),))
    label = structure.label or structure.formula
    own = dataclasses.replace(_for_structure(options, structure), title=label)
    calc: PwCalculation | None = None
    try:
        files = {e: pseudos[e] for e in structure.elements}
        workflow = None
        if flow is not None:
            workflow = plan_flow(
                flow,
                structure,
                files,
                own,
                name=label,
                settings=settings,
                qe_version=qe_version,
                cutoffs_of=None if own_cutoffs else common,
            )
            calc = workflow.root
        else:
            calc = apply_settings(build_pw(structure, files, own, qe_version=qe_version), settings)
        issues = [("", i) for i in calc.validate()]
        if own.pseudo_family:
            issues += [("", i) for i in family_issues(calc, load_family(own.pseudo_family))]
        if workflow is None and (own.properties or own.study is not None):
            workflow = plan_from_options(calc, own, label)
        if workflow is not None:
            root = workflow.root_step.name
            issues += [(step, i) for step, i in workflow_issues(workflow) if step != root]
    except PwguiError as exc:
        return BatchItem(
            structure, calc, issues=(("", Issue("error", "batch.setup", str(exc), None)),)
        )
    names = {name.lower() for values in own.overrides.values() for name in values}
    names |= {s.partition("=")[0].strip().rpartition(".")[2].lower() for s in settings}
    for name in _ONE_STRUCTURE:
        if name in names:
            text = f"{name} is set by hand to the same value for every structure of the batch."
            issues.append(("", Issue("warning", "batch.one_value", text, f"system.{name}")))
    return BatchItem(structure, calc, workflow, tuple(issues))


def plan_batch(
    structures: Sequence[Structure],
    options: CalcOptions,
    library: PseudoLibrary,
    *,
    pseudos: Mapping[str, str] | None = None,
    functional: str = "PBE",
    use_family: bool = True,
    settings: Sequence[str] = (),
    own_cutoffs: bool = False,
    qe_version: str | None = None,
    flow: Flow | None = None,
) -> BatchPlan:
    """One run per structure (each once) with ``options`` (from :func:`batch_options` if they were
    made for one structure).

    ``pseudos`` maps elements to files chosen by hand, and ``functional`` is that of the files to
    prefer. ``use_family`` follows a pseudopotential family that covers every element.
    ``settings`` are ``namelist.variable=value`` texts for every run. ``own_cutoffs`` gives each
    structure the cutoffs of its own elements: their energies cannot be compared. ``flow`` runs a
    custom flow on each; ``options`` are then what it does not set."""
    from pwgui.core.workflow.flow import outline_options, require

    if flow is not None:
        if options.properties or options.study is not None:
            raise BatchError(
                "The flow says what to compute: leave out properties and studies.", "batch.flow"
            )
        require(flow)
    if options.study == "neb":
        raise BatchError(
            "A transition-state search needs two structures: set it up for each pair.",
            "batch.neb",
        )
    unique = list({s.id: s for s in structures}.values())
    if not unique:
        raise BatchError("Choose at least one structure.", "batch.empty")
    outline = options if flow is None else outline_options(flow, options)
    chosen, missing, family = _choose(
        unique, outline, library, pseudos or {}, functional, use_family
    )
    options = dataclasses.replace(options, pseudo_family=family)
    usable = {e for s in unique if not set(s.elements) & set(missing) for e in s.elements}
    common = {e: chosen[e] for e in sorted(usable)}
    if usable and not own_cutoffs and flow is None:  # a flow's calculations each have theirs
        wfc, rho, _missing = cutoffs(common, options)
        options = dataclasses.replace(options, ecutwfc_ry=wfc, ecutrho_ry=rho)
    items = tuple(
        _plan_item(s, options, chosen, missing, settings, qe_version, flow, common, own_cutoffs)
        for s in unique
    )
    return BatchPlan(items, options, chosen)


def item_summary(item: BatchItem) -> dict[str, str]:
    """What a table of the plan shows: atoms, cutoffs, k-points and steps."""
    out = {"atoms": str(item.structure.nat), "cutoffs": "", "kpoints": "", "steps": ""}
    if item.calculation is None:
        return out
    system = item.calculation.params().get("system", {})
    out["cutoffs"] = f"{float(system['ecutwfc']):g} / {float(system['ecutrho']):g} Ry"
    kpoints = item.calculation.kpoints
    out["kpoints"] = "×".join(map(str, kpoints.mesh)) if isinstance(kpoints, KMesh) else "Γ"
    calculation = str(item.calculation.params().get("control", {}).get("calculation", "scf"))
    steps = [s.name for s in item.workflow.steps] if item.workflow is not None else [calculation]
    out["steps"] = ", ".join(steps) if len(steps) <= 6 else f"{len(steps)} steps"
    return out


# --------------------------------------------------------------------------- running
def add_batch(
    project: Project,
    name: str,
    plan: BatchPlan,
    spec: RunSpec,
    md5: Callable[[PseudoInfo], str] | None = None,
) -> str:
    """Record the runnable items in ``project`` as waiting (queued); returns the batch's id."""
    calcs, workflows = [], []
    for item in plan.runnable:
        if item.workflow is not None:
            wf_id = project.add_workflow(item.workflow, item.label, md5=md5)
            project.mark_workflow_submitted(wf_id, spec, "queued")
            workflows.append(wf_id)
        elif item.calculation is not None:
            calc_id = project.add_calculation(item.calculation, item.label, md5=md5)
            project.mark_submitted(calc_id, spec, "queued")
            calcs.append(calc_id)
    if not calcs and not workflows:
        raise BatchError("No structure of the batch can run.", "batch.empty")
    return project.add_batch(name, calcs, workflows)


def _start(
    project: Project,
    record: CalculationRecord | WorkflowRecord,
    cfg: Config,
    library: PseudoLibrary,
) -> str:
    """Start a waiting member; returns what went wrong, else ""."""
    from pwgui.core.project.store import WorkflowRecord
    from pwgui.core.run.workflow import submit_workflow

    spec = spec_from_dict((record.job or {}).get("spec", {}))
    is_workflow = isinstance(record, WorkflowRecord)
    try:
        if is_workflow:
            workflow = project.load_workflow(record.id, library)
            submit_workflow(workflow, record.workdir, cfg, spec, name=record.label)
            project.mark_workflow_submitted(record.id, spec, "running")
        else:
            calc = project.load_calculation(record.id, library)
            submit(calc, record.workdir, cfg, spec, name=record.label)
            project.mark_submitted(record.id, spec, "running")
    except (PwguiError, OSError) as exc:
        if is_workflow:
            project.set_workflow_status(record.id, "failed")
        else:
            project.set_status(record.id, "failed")
        return str(exc)
    return ""


def run_batch(
    project: Project,
    batch_id: str,
    cfg: Config,
    library: PseudoLibrary,
    on_change: Callable[[Any, str], None] | None = None,
    poll_s: float = POLL_S,
) -> None:
    """Run the batch's waiting members, at most ``run.max_parallel`` at once, and record each as
    it ends. ``on_change(record, error)`` is called whenever a member's status changes. The runs
    are detached: if this is interrupted, those started go on, and calling it again continues."""
    seen = {r.id: r.status for r in project.batch_members(batch_id)}
    limit = max(1, cfg.max_parallel)
    errors: dict[str, str] = {}
    while True:
        project.sync_jobs()
        members = project.batch_members(batch_id)
        running = sum(1 for r in members if r.status == "running")
        waiting = [r for r in members if r.status == "queued"]
        for record in waiting[: max(0, limit - running)]:
            error = _start(project, record, cfg, library)
            if error:
                errors[record.id] = error
        members = project.batch_members(batch_id)
        for record in members:
            if seen.get(record.id) != record.status:
                seen[record.id] = record.status
                if on_change is not None:
                    on_change(record, errors.get(record.id, ""))
        if not any(r.status in ("queued", "running") for r in members):
            return
        time.sleep(poll_s)


__all__ = [
    "BatchError",
    "BatchItem",
    "BatchPlan",
    "add_batch",
    "batch_options",
    "item_summary",
    "plan_batch",
    "run_batch",
]
