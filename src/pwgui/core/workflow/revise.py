# SPDX-License-Identifier: GPL-3.0-or-later
"""Changing a workflow that stopped (M6 WP11): its settings as options, what a diagnosis suggests,
and which finished steps a changed workflow can keep.

- :func:`workflow_options` is the inverse of ``plan_from_options``: the options are read back from
  the root calculation and the steps, so runs of any age can be changed.
- :func:`suggested_fix` turns diagnoses into changed options. It only proposes: the caller shows
  what changed, and nothing runs by itself.
- :func:`plan_retry` compares two workflows step by step. A finished step is kept when its input
  is the same and so are all the steps it reads from.
"""

from __future__ import annotations

import dataclasses
import difflib
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pwgui.core.qe.kpoints import KGamma, KMesh, KPoints
from pwgui.core.qe.options import (
    PROPERTIES,
    CalcOptions,
    NebOptions,
    PostOptions,
    Property,
    ScanOptions,
    build_pw,
    options_from,
    parse_temperatures,
    with_leftovers,
)
from pwgui.core.qe.pseudos import file_md5
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.pw_out import Diagnosis
from pwgui.core.run.local import RunSpec
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.model import Step, Workflow
from pwgui.core.workflow.recipes import plan_from_options, step_properties
from pwgui.core.workflow.render import RenderedStep, render_all
from pwgui.errors import PwguiError, WorkflowError

#: step options that are named otherwise than their :class:`PostOptions` field, by step kind
_RENAMED: Mapping[str, Mapping[str, str]] = {
    "hp": {"q_spacing": "hp_q_spacing", "conv_thr_chi": "hp_conv_thr_chi"},
    "pp": {"axis": "work_function_axis"},
}
#: step options that say how steps connect, not what the user chose
_WIRING = frozenset({"arguments", "needs", "reference_step", "dft_step", "cube", "reference"})
#: input lines that a stopped program can take a new value for when it goes on from where it was
_RESUMABLE: Mapping[str, re.Pattern[str]] = {
    "ph.x": re.compile(r"^\s*(alpha_mix\(\d+\)|niter_ph)\s*=.*\n?", re.MULTILINE),
    "neb.x": re.compile(r"^\s*nstep_path\s*=.*\n?", re.MULTILINE),
}


# ====================================================================== settings of a workflow
def _post_options(workflow: Workflow) -> PostOptions:
    fields = {f.name: f for f in dataclasses.fields(PostOptions)}
    found: dict[str, Any] = {}
    for step in workflow.steps:
        renamed = _RENAMED.get(step.kind, {})
        for key, value in step.options.items():
            name = renamed.get(key, key)
            if name in fields:
                found[name] = tuple(value) if isinstance(value, list) else value
        if step.kind in ("dos", "projwfc") and "wannier" not in step.options:
            found.setdefault("dos_step_ev", None)  # None is left out of the step's options
    return PostOptions(**found)


def _is_default(step: Step, key: str, value: Any) -> bool:
    """Whether ``value`` is what a step has that was planned before ``key`` was a setting."""
    name = _RENAMED.get(step.kind, {}).get(key, key)
    if name not in {f.name for f in dataclasses.fields(PostOptions)}:
        return False
    default = getattr(PostOptions(), name)
    return bool(value == (list(default) if isinstance(default, tuple) else default))


def _same_steps(old: Workflow, planned: Workflow) -> bool:
    if len(old.steps) != len(planned.steps):
        return False
    for a, b in zip(old.steps, planned.steps, strict=True):
        x, y = a.to_dict(), b.to_dict()
        options = dict(y.get("options") or {})
        for key in set(options) - set(x.get("options") or {}):
            if _is_default(b, key, options[key]):
                del options[key]
        if {**x, "options": x.get("options") or {}} != {**y, "options": options}:
            return False
    return True


def _properties(workflow: Workflow) -> tuple[Property, ...]:
    found: set[Property] = set()
    for step in workflow.steps:
        served = step_properties(step)
        if len(served) == 1:  # the nscf run of DOS and PDOS says nothing about which was asked for
            found.update(served)
    return tuple(p for p in PROPERTIES if p in found)


def _scan_options(workflow: Workflow, explicit: bool) -> ScanOptions:
    """The settings of the workflow's study. ``explicit`` lists the scanned values instead of
    leaving them to the defaults around the calculation's own."""
    study = workflow.study
    assert study is not None
    data = study.options
    if study.kind == "neb":
        final = next(s for s in workflow.steps if s.kind == "final")
        return ScanOptions(
            neb=NebOptions.from_mapping(data),
            neb_final=Structure.from_dict(final.options["structure"]),
            neb_keep_order=True,  # paired when it was planned
        )
    if study.kind == "convergence":
        scans = data["scans"]
        root = workflow.root_step.name

        def values(parameter: str) -> tuple[float, ...]:
            points = scans.get(parameter, []) if explicit else []
            return tuple(float(v) for name, v, _ in points if name != root)

        return ScanOptions(
            convergence=tuple(scans),
            ecutwfc_ry=values("ecutwfc"),
            duals=values("ecutrho"),
            kspacings=values("kspacing"),
        )
    if study.kind == "eos":
        factors = [float(f) for _, f in data["points"]]
        return ScanOptions(
            volume_range=round(1 - min(factors), 6),
            volume_points=len(factors),
            relax_ions=bool(data["relax_ions"]),
        )
    if study.kind == "phono3py":
        a, b, c = (int(n) for n in data["supercell"])
        return ScanOptions(
            phonon_supercell=(a, b, c),
            conductivity_displacement=float(data["displacement"]),
            conductivity_runs=len(data["points"]),
        )
    if study.kind in ("phonopy", "qha"):
        a, b, c = (int(n) for n in data["supercell"])
        scan = ScanOptions(
            phonon_supercell=(a, b, c), phonon_displacement=float(data["displacement"])
        )
        if study.kind == "phonopy":
            return scan
        factors = [float(f) for _, f, _ in data["volumes"]]
        return dataclasses.replace(
            scan,
            volume_range=round(1 - min(factors), 6),
            volume_points=len(factors),
            relax_ions=bool(data["relax_ions"]),
        )
    relaxed = set(data["relax_ions"].values())
    return ScanOptions(
        strain_magnitudes=tuple(sorted({abs(float(m)) for _, _, m in data["points"]})),
        relax_ions=relaxed.pop() if len(relaxed) == 1 else None,
    )


def workflow_options(workflow: Workflow) -> tuple[CalcOptions, list[str]]:
    """The options that plan ``workflow`` again, and notes on what they cannot carry over."""
    if workflow.flow is not None or any(s.kind == "calc" for s in workflow.steps):
        raise WorkflowError(
            "This workflow comes from a custom flow, whose calculations each have their own "
            "settings: change the flow and run it anew. (Resuming it as it is works.)"
        )
    calc = workflow.root
    options, notes = options_from(calc)
    if workflow.study is None:
        candidates = [
            dataclasses.replace(
                options, properties=_properties(workflow), post=_post_options(workflow)
            )
        ]
    else:
        precision = workflow.study.options.get("precision", options.precision)
        base = dataclasses.replace(options, precision=precision, study=workflow.study.kind)
        candidates = [
            dataclasses.replace(base, scan=_scan_options(workflow, explicit))
            for explicit in (False, True)
        ]
    chosen = candidates[-1]
    for candidate in candidates:
        complete = with_leftovers(calc, candidate)
        chosen = complete
        try:
            planned = plan_from_options(rebuild(calc, complete), complete)
        except PwguiError:
            continue
        if _same_steps(workflow, planned):
            return complete, notes
    notes.append("Some settings of the steps could not be read back: check them before retrying.")
    return chosen, notes


def rebuild(calc: PwCalculation, options: CalcOptions) -> PwCalculation:
    """``calc``'s structure and pseudopotentials with ``options``."""
    return build_pw(calc.structure, calc.pseudos, options, qe_version=calc.qe_version)


def with_setting(options: CalcOptions, assignment: str) -> CalcOptions:
    """``options`` with one setting of its steps or study changed: ``gw_nbnd=200``,
    ``mobility_temperatures=100,300``, ``images=9`` (the field names of :class:`PostOptions`,
    :class:`NebOptions` and :class:`ScanOptions`; ``default`` goes back to PWGui's choice)."""
    name, equals, text = (part.strip() for part in assignment.partition("="))
    if not equals:
        raise WorkflowError(f"{assignment!r}: expected NAME=VALUE, e.g. gw_nbnd=200.")
    for owner in (options.post, options.scan.neb, options.scan):
        found = {f.name: f for f in dataclasses.fields(owner)}.get(name)
        if found is None or name in ("neb", "neb_final"):
            continue
        default = getattr(type(owner)(), name)
        value = default if text == "default" else _parsed(name, text, default)
        changed = dataclasses.replace(owner, **{name: value})
        if isinstance(changed, PostOptions):
            return dataclasses.replace(options, post=changed)
        if isinstance(changed, NebOptions):
            return dataclasses.replace(options, scan=dataclasses.replace(options.scan, neb=changed))
        return dataclasses.replace(options, scan=changed)
    known = [f.name for f in dataclasses.fields(PostOptions)]
    known += [f.name for f in (*dataclasses.fields(NebOptions), *dataclasses.fields(ScanOptions))]
    close = difflib.get_close_matches(name, known, 3)
    hint = f" Did you mean {', '.join(close)}?" if close else ""
    raise WorkflowError(f"No setting is called {name!r}.{hint}")


def _parsed(name: str, text: str, default: Any) -> Any:
    """``text`` as the type of a setting's default."""
    try:
        if isinstance(default, bool):
            return {"yes": True, "true": True, "no": False, "false": False}[text.lower()]
        if isinstance(default, int):
            return int(text)
        if isinstance(default, float):
            return float(text)
        if name.endswith("_temperatures"):
            return parse_temperatures(text)
        if isinstance(default, tuple):
            return tuple(_scalar(part) for part in text.split(",") if part.strip())
    except (KeyError, ValueError):
        raise WorkflowError(f"{name}: {text!r} is not a value for it (now {default}).") from None
    return text if isinstance(default, str) else _scalar(text)


def _scalar(text: str) -> Any:
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            continue
    return text.strip()


# ====================================================================== fixes
@dataclass(frozen=True)
class Fix:
    """Changed settings that may help, and what they are for (one line each)."""

    options: CalcOptions
    spec: RunSpec
    notes: tuple[str, ...] = ()


def suggested_fix(
    diagnoses: Iterable[Diagnosis], options: CalcOptions, spec: RunSpec | None = None
) -> Fix:
    """The change each diagnosis asks for, where a setting expresses it. Without one, options and
    run settings come back as they are."""
    spec = spec or RunSpec()
    notes: list[str] = []
    for code in dict.fromkeys(d.code for d in diagnoses):
        scf, post = options.scf, options.post
        if code in ("scf.not_converged", "neb.scf_not_converged"):
            beta = 0.3 if scf.mixing_beta > 0.3 else round(max(scf.mixing_beta / 2, 0.05), 3)
            steps = max(scf.max_steps, 200)
            changed = dataclasses.replace(scf, mixing_beta=beta, max_steps=steps)
            options = dataclasses.replace(options, scf=changed)
            notes.append(f"The SCF did not converge: mixing β {beta:g}, up to {steps} iterations.")
        elif code == "scf.cholesky" and scf.diagonalization != "cg":
            changed = dataclasses.replace(scf, diagonalization="cg")
            options = dataclasses.replace(options, scf=changed)
            notes.append("The diagonalization failed: conjugate gradients instead of Davidson.")
        elif code == "bands.too_few":
            system = {
                k: v for k, v in options.overrides.get("system", {}).items() if k.lower() != "nbnd"
            }
            options = dataclasses.replace(
                options,
                overrides={**options.overrides, "system": system},
                post=dataclasses.replace(post, nbnd=None),
            )
            notes.append("Too few bands: their number is left to PWGui.")
        elif code == "relax.max_steps":
            steps = 2 * options.relax.max_steps
            relax = dataclasses.replace(options.relax, max_steps=steps)
            options = dataclasses.replace(options, relax=relax)
            notes.append(
                f"The relaxation ran out of steps: up to {steps}. It starts again from its first "
                "geometry."
            )
        elif code == "relax.bfgs_failed" and options.relax.algorithm != "fire":
            relax = dataclasses.replace(options.relax, algorithm="fire")
            options = dataclasses.replace(options, relax=relax)
            notes.append("BFGS stopped without converging: FIRE instead.")
        elif code == "neb.not_converged":
            neb = dataclasses.replace(options.scan.neb, max_steps=2 * options.scan.neb.max_steps)
            options = dataclasses.replace(options, scan=dataclasses.replace(options.scan, neb=neb))
            notes.append(f"The path ran out of steps: up to {neb.max_steps} in all.")
        elif code == "phonon.not_converged":
            mixing = 0.3 if (post.phonon_mixing or 0.7) > 0.3 else 0.1
            if post.phonon_mixing is None or mixing < post.phonon_mixing:
                options = dataclasses.replace(
                    options, post=dataclasses.replace(post, phonon_mixing=mixing)
                )
                notes.append(f"ph.x did not converge: mixing {mixing:g}.")
        elif code == "environ.not_converged" and post.solvent_model != "sscs":
            options = dataclasses.replace(
                options, post=dataclasses.replace(post, solvent_model="sscs")
            )
            notes.append("The SCF in the solvent did not converge: a cavity of soft spheres.")
        elif code == "mobility.no_states":
            fine = round(post.mobility_fine_kspacing * 0.6, 4)
            options = dataclasses.replace(
                options, post=dataclasses.replace(post, mobility_fine_kspacing=fine)
            )
            notes.append(f"Too few states at the band edge: fine mesh spacing {fine:g} Å⁻¹.")
        elif code == "run.out_of_memory" and (spec.npool or 1) > 1:
            spec = dataclasses.replace(spec, npool=None)
            notes.append("Out of memory: one k-point pool.")
        elif code == "run.time_limit" and spec.timeout_s is not None:
            spec = dataclasses.replace(spec, timeout_s=2 * spec.timeout_s)
            notes.append("The time limit was reached: twice as long.")
    return Fix(options, spec, tuple(notes))


# ====================================================================== what changed
def _value(value: Any) -> str:
    if value is None:
        return "default"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, (list, tuple)):
        return ", ".join(_value(v) for v in value) or "none"
    if isinstance(value, Mapping):
        return ", ".join(f"{k} {_value(v)}" for k, v in value.items()) or "none"
    return str(value)


def _kpoints(kpoints: KPoints) -> str:
    if isinstance(kpoints, KMesh):
        shift = f" shifted by {_value(kpoints.shift)}" if any(kpoints.shift) else ""
        return "×".join(str(n) for n in kpoints.mesh) + shift
    if isinstance(kpoints, KGamma):
        return "Γ"
    return f"a list of {len(kpoints.kpts)}"


def _pseudo_key(calc: PwCalculation) -> dict[str, tuple[str, str]]:
    out = {}
    for kind, info in calc.pseudos.items():
        try:
            md5 = info.md5 or file_md5(info.path)
        except OSError:
            md5 = ""
        out[kind] = (info.filename, md5)
    return out


def _changes(old: Workflow, new: Workflow) -> list[str]:
    lines: list[str] = []

    def add(name: str, before: Any, after: Any) -> None:
        line = f"{name}: {_value(before)} → {_value(after)}"
        if line not in lines:
            lines.append(line)

    a, b = old.root.params(), new.root.params()
    for namelist in sorted({*a, *b}):
        x, y = a.get(namelist, {}), b.get(namelist, {})
        for name in sorted({*x, *y} - {"pseudo_dir"}):
            if x.get(name) != y.get(name):
                add(f"{namelist}.{name}", x.get(name), y.get(name))
    for name in sorted({*old.root.per_kind, *new.root.per_kind}):
        before, after = old.root.per_kind.get(name), new.root.per_kind.get(name)
        if before != after:
            add(name, before, after)
    if (before_k := _kpoints(old.root.kpoints)) != (after_k := _kpoints(new.root.kpoints)):
        add("k-points", before_k, after_k)
    if old.root.hubbard != new.root.hubbard:
        lines.append("Hubbard corrections changed")
    files, others = _pseudo_key(old.root), _pseudo_key(new.root)
    for kind in sorted(files):
        if files[kind] != others.get(kind):
            add(f"pseudopotential of {kind}", files[kind][0], others.get(kind, ("none", ""))[0])
    before_steps = {s.name: s for s in old.steps}
    for step in new.steps:
        previous = before_steps.get(step.name)
        if previous is None or previous.kind != step.kind:
            continue
        for key in sorted({*previous.options, *step.options} - _WIRING):
            x_value, y_value = previous.options.get(key), step.options.get(key)
            if x_value == y_value:
                continue
            if key not in previous.options and _is_default(step, key, y_value):
                continue
            if key == "structure":
                lines.append("final structure changed")
            else:
                add(_RENAMED.get(step.kind, {}).get(key, key), x_value, y_value)
    return lines


def _spec_changes(old: RunSpec, new: RunSpec) -> list[str]:
    names = {
        "nprocs": "MPI processes",
        "npool": "k-point pools",
        "omp_threads": "OpenMP threads",
        "timeout_s": "time limit (s)",
    }
    return [
        f"{label}: {_value(getattr(old, f))} → {_value(getattr(new, f))}"
        for f, label in names.items()
        if getattr(old, f) != getattr(new, f)
    ]


# ====================================================================== what runs again
@dataclass(frozen=True)
class RetryPlan:
    """What running a changed workflow in the old one's directory does with each step."""

    kept: tuple[str, ...]  # finished, with the same input
    again: tuple[str, ...]  # every step that runs, in run order
    #: of ``again``: steps that start from nothing. The others go on where they stopped (as a
    #: resumed workflow does), or never started
    fresh: tuple[str, ...]
    added: tuple[str, ...]  # of ``again``: new steps
    removed: tuple[str, ...]  # steps the workflow no longer has (their files stay)
    #: of ``kept``: steps whose results are read again, as settings of their analysis changed
    reread: tuple[str, ...]
    changes: tuple[str, ...]  # "electrons.mixing_beta: 0.7 → 0.3"

    @property
    def repeated(self) -> tuple[str, ...]:
        """Steps that had started or finished and lose what they computed."""
        return tuple(n for n in self.fresh if n not in self.added)

    def record(self) -> dict[str, Any]:
        """For the job record and the project."""
        return {
            "changes": list(self.changes),
            "kept": list(self.kept),
            "again": list(self.again),
            "removed": list(self.removed),
        }


def _sources(step: Step, rendered: RenderedStep) -> set[str]:
    """Every step ``step`` reads from."""
    names = {step.parent, *step.needs, rendered.copy_from}
    names |= {step.options.get(k) for k in ("reference_step", "dft_step")}
    names |= {source for source, _ in rendered.copy_files}
    names |= {source.split("/", 1)[0] for source, _ in rendered.links}
    if step.options.get("wannier_compare"):
        names.add("w90")
    return {str(n) for n in names if n is not None}


def _same_input(a: RenderedStep, b: RenderedStep, resumable: bool = False) -> bool:
    """Whether two rendered steps run alike. ``resumable``: apart from what a stopped run can take
    a new value for."""
    if a.step.kind != b.step.kind or a.step.arguments != b.step.arguments:
        return False
    if a.files != b.files:
        return False
    if a.copy_files != b.copy_files or a.links != b.links or a.copy_from != b.copy_from:
        return False
    if a.text is None or b.text is None:  # known only when it runs
        return a.text == b.text and a.step.to_dict() == b.step.to_dict()
    pattern = _RESUMABLE.get(a.step.program) if resumable else None
    if pattern is not None:
        return pattern.sub("", a.text) == pattern.sub("", b.text)
    return a.text == b.text


def plan_retry(
    old: Workflow,
    new: Workflow,
    states: Mapping[str, str],
    started: Collection[str] = (),
    specs: tuple[RunSpec, RunSpec] | None = None,
) -> RetryPlan:
    """Compare ``new`` with ``old``, whose steps ended in ``states`` (``started``: those that ran at
    all). Raises WorkflowError for a change that needs a workflow of its own: another structure or
    another kind of calculation."""
    if new.root.structure.id != old.root.structure.id:
        raise WorkflowError(
            "A retry keeps the structure (and the order of its atoms): start a new calculation for "
            "another one."
        )
    if new.root_step.name != old.root_step.name or (
        (new.study.kind if new.study else None) != (old.study.kind if old.study else None)
    ):
        raise WorkflowError(
            "A retry keeps the type of the calculation: start a new calculation for another one."
        )
    # where the pseudopotentials are is no change; which they are is
    root = dataclasses.replace(new.root, pseudos=old.root.pseudos, pseudo_dir=old.root.pseudo_dir)
    same_pseudos = _pseudo_key(old.root) == _pseudo_key(new.root)
    compared = dataclasses.replace(new, root=root) if same_pseudos else new
    before, after = render_all(old), render_all(compared)
    kept: list[str] = []
    again: list[str] = []
    fresh: list[str] = []
    added: list[str] = []
    reread: list[str] = []
    for step in new.steps:
        name, rendered = step.name, after[step.name]
        sources = _sources(step, rendered)
        if name not in before:
            added.append(name)
            again.append(name)
            fresh.append(name)
            continue
        sources_kept = sources <= set(kept)
        root_changed = step.parent is None and not same_pseudos
        alike = not root_changed and _same_input(before[name], rendered)
        if alike and sources_kept and states.get(name) == "done":
            kept.append(name)
            if old.step(name).to_dict() != step.to_dict():
                reread.append(name)
            continue
        again.append(name)
        goes_on = states.get(name) != "done" and sources_kept and not root_changed
        if goes_on and (alike or _same_input(before[name], rendered, resumable=True)):
            continue
        if name in started:
            fresh.append(name)
    names = {s.name for s in new.steps}
    changes = _changes(old, new)
    if specs is not None:
        changes += _spec_changes(*specs)
    return RetryPlan(
        kept=tuple(kept),
        again=tuple(again),
        fresh=tuple(fresh),
        added=tuple(added),
        removed=tuple(s.name for s in old.steps if s.name not in names),
        reread=tuple(reread),
        changes=tuple(changes),
    )


def plan_lines(plan: RetryPlan) -> list[str]:
    """The plan in words, for the dialog and the command line."""

    def names(steps: Sequence[str]) -> str:
        return ", ".join(steps) if steps else "none"

    lines = [f"Changed: {'; '.join(plan.changes) if plan.changes else 'nothing yet'}"]
    lines.append(f"Kept: {names(plan.kept)}")
    lines.append(f"Run again: {names(plan.again)}")
    if plan.repeated:
        lines.append(
            f"Computed anew: {names(plan.repeated)} (their earlier inputs and outputs are kept, "
            "other files are deleted)"
        )
    if plan.removed:
        lines.append(f"No longer part of the workflow: {names(plan.removed)} (files stay)")
    return lines


__all__ = [
    "Fix",
    "RetryPlan",
    "plan_lines",
    "plan_retry",
    "rebuild",
    "suggested_fix",
    "with_setting",
    "workflow_options",
]
