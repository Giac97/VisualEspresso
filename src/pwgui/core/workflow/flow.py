# SPDX-License-Identifier: GPL-3.0-or-later
"""Custom flows (M7 WP4): a saved tree of steps for any structure.

A :class:`Flow` is what a user builds: *calculations* (an SCF, a relaxation, MD), each starting
from the final structure of the one above it, and *properties* below them (bands, a DOS, phonons).
It names no atoms, files or meshes, so one flow serves many structures. :func:`plan_flow` makes
the :class:`~pwgui.core.workflow.model.Workflow` of one structure from it, with the same steps as
the recipes (:mod:`pwgui.core.workflow.recipes`).

- Settings are option names (``kspacing``, ``relax.fmax_ev_ang``, ``path``), those of
  :class:`CalcOptions` for calculations and of :class:`PostOptions` for properties, or variables of
  pw.x (``electrons.mixing_beta``). :func:`step_settings` lists them.
- A calculation has the caller's options, the flow's common settings, then its own. It does not
  take settings from the calculation above it.
- Bands, DOS and cube files can be there any number of times. The other properties have steps that
  find each other by name, so each can be there once.

:func:`check_flow` finds what is wrong with a flow whatever the structure; the rest are the issues
of the planned steps (:func:`~pwgui.core.workflow.render.workflow_issues`).
"""

from __future__ import annotations

import dataclasses
import difflib
import json
import re
import types
import typing
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ase.data import atomic_numbers

from pwgui.config import default_config_path
from pwgui.core.qe.options import (
    CALCULATIONS,
    MD_CALCULATIONS,
    PROPERTIES,
    CalcOptions,
    MdOptions,
    PostOptions,
    Property,
    RelaxOptions,
    ScfOptions,
    build_pw,
    cutoffs,
)
from pwgui.core.qe.pseudos import PseudoInfo
from pwgui.core.qe.pw_input import HubbardSpec, PwCalculation
from pwgui.core.qe.pw_rules import is_managed
from pwgui.core.qe.pw_setup import apply_settings
from pwgui.core.qe.schema.registry import load_schema
from pwgui.core.qe.validate import Issue, has_errors
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.model import Step, Workflow
from pwgui.core.workflow.recipes import PP_PROPERTIES, plan_workflow
from pwgui.errors import PwguiError, WorkflowError

#: version of :meth:`Flow.to_dict`
FLOW_FORMAT = 1
#: properties whose steps are found by their parents, not by fixed names
REPEATABLE: frozenset[str] = frozenset({"bands", "dos", "pdos", *PP_PROPERTIES})
_ELEMENT = re.compile(r"[A-Z][a-z]?(?![a-z])")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
#: options a calculation of a flow can set (not those of one structure, or that the flow decides)
_CALC_FIELDS = (
    "precision",
    "kspacing",
    "ecutwfc_ry",
    "ecutrho_ry",
    "functional",
    "vdw",
    "spin",
    "occupations",
    "smearing",
    "degauss_ev",
    "charge",
    "dipole_correction",
)
_GROUPS: Mapping[str, type] = {"scf": ScfOptions, "relax": RelaxOptions, "md": MdOptions}
_NAMELISTS = ("control", "system", "electrons", "ions", "cell")
#: variables that say what runs and where: a flow's tree decides them
_RESERVED = frozenset({"calculation", "prefix", "outdir", "restart_mode", "title"})
_PATH = ("path", "path_density")
#: PostOptions fields of each property: names, or the beginning of names
_PROPERTY_FIELDS: Mapping[str, tuple[str, ...]] = {
    "bands": ("nbnd", *_PATH),
    "dos": ("nbnd", "nscf_", "dos_"),
    "pdos": ("nbnd", "nscf_", "dos_"),
    "work_function": ("work_function_axis",),
    "hubbard_u": ("hp_",),
    "wannier": ("nbnd", *_PATH, "wannier_"),
    "optics": ("optics_",),
    "tddfpt": ("tddfpt_",),
    "eels": ("tddfpt_", "eels_"),
    "bader": ("bader_",),
    "transport": ("transport_",),
    "fermi_surface": ("fermi_",),
    "phonons": ("phonon_", *_PATH),
    "vibrations": ("phonon_tr2", "phonon_mixing"),
    "gw": ("gw_", *_PATH),
    "bse": ("gw_", "bse_", *_PATH),
    "mobility": ("mobility_", "nbnd", "wannier_", "phonon_", *_PATH),
    "superconductivity": ("supercond_", "nbnd", "wannier_", "phonon_", *_PATH),
    "solvation": ("solvent_",),
}


class FlowError(WorkflowError):
    """A flow that cannot be used; ``issues`` are (step or "", issue)."""

    def __init__(self, message: str, issues: Sequence[tuple[str, Issue]] = ()) -> None:
        super().__init__(message)
        self.issues = tuple(issues)


@dataclass(frozen=True)
class FlowStep:
    """A calculation (``kind`` one of ``CALCULATIONS``) or a property (one of ``PROPERTIES``) and
    the calculation it comes after (None: the first one)."""

    name: str
    kind: str
    after: str | None = None
    settings: Mapping[str, Any] = field(default_factory=dict)

    @property
    def is_calculation(self) -> bool:
        return self.kind in CALCULATIONS

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "kind": self.kind}
        if self.after is not None:
            out["after"] = self.after
        if self.settings:
            out["settings"] = dict(self.settings)
        return out


@dataclass(frozen=True)
class Flow:
    """Steps in the order they run (each after the one it comes after), and the settings that all
    its calculations share."""

    name: str
    steps: tuple[FlowStep, ...]
    settings: Mapping[str, Any] = field(default_factory=dict)
    description: str = ""

    def step(self, name: str) -> FlowStep:
        for step in self.steps:
            if step.name == name:
                return step
        raise WorkflowError(f"No step {name!r} in flow {self.name!r}.")

    def after(self, name: str | None) -> list[FlowStep]:
        """The steps directly below ``name`` (None: the first calculation)."""
        return [s for s in self.steps if s.after == name]

    @property
    def calculations(self) -> tuple[FlowStep, ...]:
        return tuple(s for s in self.steps if s.is_calculation)

    @property
    def properties(self) -> tuple[Property, ...]:
        """Every property of the flow, in the usual order."""
        kinds = {s.kind for s in self.steps}
        return tuple(p for p in PROPERTIES if p in kinds)

    def lines(self) -> Iterator[tuple[int, FlowStep]]:
        """The tree from the top: (depth, step)."""

        def below(name: str | None, depth: int) -> Iterator[tuple[int, FlowStep]]:
            for step in self.after(name):
                yield depth, step
                yield from below(step.name, depth + 1)

        yield from below(None, 0)

    # ------------------------------------------------------------------ serialization
    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"format": FLOW_FORMAT, "name": self.name}
        if self.description:
            out["description"] = self.description
        if self.settings:
            out["settings"] = dict(self.settings)
        out["steps"] = [s.to_dict() for s in self.steps]
        return out

    @classmethod
    def from_dict(cls, data: Any) -> Flow:
        """Inverse of :meth:`to_dict`. Files are written by hand too, so what is not a flow is a
        FlowError that says why; :func:`check_flow` judges the steps."""
        if not isinstance(data, Mapping) or data.get("format") != FLOW_FORMAT:
            found = data.get("format") if isinstance(data, Mapping) else None
            raise FlowError(
                f"Not a flow, or one of another PWGui version (format {found!r}, expected "
                f"{FLOW_FORMAT})."
            )
        _only(data, ("format", "name", "description", "settings", "steps"), "The flow")
        steps = data.get("steps")
        if not isinstance(steps, list):
            raise FlowError("The flow has no list of steps.")
        found_steps = []
        for i, raw in enumerate(steps, 1):
            if not isinstance(raw, Mapping):
                raise FlowError(f"Step {i} of the flow is not an object with a name and a kind.")
            _only(raw, ("name", "kind", "after", "settings"), f"Step {raw.get('name', i)!r}")
            after = raw.get("after")
            found_steps.append(
                FlowStep(
                    str(raw.get("name", "")),
                    str(raw.get("kind", "")),
                    None if after is None else str(after),
                    _mapping(raw.get("settings"), f"Step {raw.get('name', i)!r}"),
                )
            )
        return cls(
            str(data.get("name", "")),
            tuple(found_steps),
            _mapping(data.get("settings"), "The flow"),
            str(data.get("description", "")),
        )


def _only(data: Mapping[str, Any], known: Sequence[str], what: str) -> None:
    unknown = sorted(set(map(str, data)) - set(known))
    if unknown:
        raise FlowError(f"{what} has unknown entries: {', '.join(unknown)} (use {known}).")


def _mapping(value: Any, what: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise FlowError(f"{what}: settings must be an object of names and values.")
    return {str(k): v for k, v in value.items()}


# ====================================================================== settings
def _fields(cls: type) -> dict[str, tuple[Any, Any]]:
    """name → (type, default) of an options class."""
    hints = typing.get_type_hints(cls)
    defaults = cls()
    return {f.name: (hints[f.name], getattr(defaults, f.name)) for f in dataclasses.fields(cls)}


def _calculation_settings() -> dict[str, tuple[Any, Any]]:
    own = _fields(CalcOptions)
    out = {name: own[name] for name in _CALC_FIELDS}
    out["hubbard"] = (Mapping, None)
    out["hubbard_projector"] = (str, HubbardSpec().projector)
    for group, cls in _GROUPS.items():
        out |= {f"{group}.{name}": value for name, value in _fields(cls).items()}
    return out


def step_settings(kind: str) -> dict[str, tuple[Any, Any]]:
    """The settings a step of ``kind`` takes: name → (type, default). Calculations also take
    ``namelist.variable`` of pw.x."""
    if kind in CALCULATIONS:
        found = _calculation_settings()
        if kind not in ("relax", "vc-relax"):
            keep = {"relax.cell", "relax.press_gpa"} if kind == "vc-md" else set()
            found = {k: v for k, v in found.items() if not k.startswith("relax.") or k in keep}
        if kind not in MD_CALCULATIONS:
            found = {k: v for k, v in found.items() if not k.startswith("md.")}
        return found
    names = _PROPERTY_FIELDS.get(kind, ())
    return {
        name: value
        for name, value in _fields(PostOptions).items()
        if any(name == n or (n.endswith("_") and name.startswith(n)) for n in names)
    }


def describe_type(hint: Any) -> str:
    """A setting's type in words: "number", "auto | on | off", "numbers"."""
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin is Literal:
        return " | ".join(map(str, args))
    if origin in (typing.Union, types.UnionType):
        return " or ".join("none" if a is type(None) else describe_type(a) for a in args)
    if origin is tuple:
        return f"list of {describe_type(args[0])}s"
    if hint in (float, int):
        return "number" if hint is float else "whole number"
    return {bool: "true | false", str: "text"}.get(hint, "object")


def _coerce(hint: Any, value: Any) -> Any:
    """``value`` (from JSON) as ``hint``; ValueError if it is not one."""
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin is Literal:
        if value in args:
            return value
    elif origin in (typing.Union, types.UnionType):
        for arg in args:
            try:
                return _coerce(arg, value)
            except ValueError:
                continue
    elif hint is type(None):
        if value is None:
            return None
    elif origin is tuple:
        fixed = len(args) if Ellipsis not in args else None
        if isinstance(value, list | tuple) and fixed in (None, len(value)):
            return tuple(_coerce(args[0], v) for v in value)
    elif hint is float:
        if isinstance(value, int | float) and not isinstance(value, bool):
            return float(value)
    elif hint is int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    elif isinstance(hint, type):
        if isinstance(value, hint):
            return value
    elif isinstance(value, Mapping):
        return dict(value)
    raise ValueError(f"expected {describe_type(hint)}, not {value!r}")


def _hubbard(value: Any, projector: str) -> HubbardSpec | None:
    """``{"Fe-3d": 4.0}``: U (eV) by kind or element and manifold."""
    if value is None:
        return None
    u: dict[tuple[str, str], float] = {}
    for key, number in value.items():
        kind, dash, manifold = str(key).partition("-")
        if not (kind and dash and manifold):
            raise ValueError(f'{key!r}: expected a name like "Fe-3d"')
        if _element(kind) not in atomic_numbers:
            raise ValueError(f"{key!r}: {kind!r} is no element or label of one")
        u[(kind, manifold)] = _coerce(float, number)
    return HubbardSpec(projector, u) if u else None


def _element(label: str) -> str:
    found = _ELEMENT.match(label)
    return found.group() if found else ""


def _hubbard_for(spec: HubbardSpec | None, structure: Structure) -> HubbardSpec | None:
    """``spec`` for the labels of ``structure``: a label's own U, else its element's. Elements that
    the structure does not have are left out."""
    if spec is None:
        return None
    table = structure.kind_table()
    u = {}
    for kind in structure.species:
        for manifold in dict.fromkeys(m for _, m in spec.u):
            value = spec.u.get((kind, manifold), spec.u.get((table[kind], manifold)))
            if value is not None:
                u[(kind, manifold)] = value
    return HubbardSpec(spec.projector, u) if u else None


def variable_of(name: str) -> tuple[str, str] | None:
    """(namelist, variable) of a pw.x variable, else None."""
    namelist, dot, variable = name.partition(".")
    if dot and namelist.lower() in _NAMELISTS and variable:
        return namelist.lower(), variable.lower()
    return None


def _checked(kind: str, settings: Mapping[str, Any]) -> tuple[dict[str, Any], list[Issue]]:
    """The settings with their types, and what is wrong with the others."""
    known = step_settings(kind)
    values: dict[str, Any] = {}
    issues = []

    def wrong(name: str, text: str) -> None:
        issues.append(Issue("error", "flow.setting", f"{name}: {text}", name))

    for name, value in settings.items():
        variable = variable_of(name) if kind in CALCULATIONS else None
        if variable is not None:
            namelist, var = variable
            base = var.partition("(")[0]
            if is_managed(var) or base in _RESERVED:
                wrong(name, "PWGui sets it from the flow and the structure.")
            elif load_schema("pw").find(base, namelist) is None:
                wrong(name, f"pw.x has no such variable in &{namelist.upper()}.")
            elif isinstance(value, Mapping | list):
                wrong(name, "expected one value.")
            else:
                values[name] = value
            continue
        if name not in known:
            close = difflib.get_close_matches(name, known, 3)
            hint = f" Did you mean {', '.join(close)}?" if close else ""
            wrong(name, f"not a setting of a step of kind {kind}.{hint}")
            continue
        try:
            values[name] = _coerce(known[name][0], value) if value is not None else None
            if value is None and name != "hubbard" and known[name][1] is not None:
                raise ValueError("needs a value")
            if name == "hubbard":
                _hubbard(value, "")
        except (ValueError, AttributeError) as exc:
            wrong(name, f"{exc}.")
    return values, issues


def _common(flow: Flow, kind: str) -> dict[str, Any]:
    """The flow's common settings that a calculation of ``kind`` can have."""
    known = step_settings(kind)
    return {k: v for k, v in flow.settings.items() if k in known or variable_of(k) is not None}


def _with_settings(options: CalcOptions, values: Mapping[str, Any]) -> CalcOptions:
    changes: dict[str, Any] = {}
    groups: dict[str, dict[str, Any]] = {}
    overrides = {nl: dict(v) for nl, v in options.overrides.items()}
    for name, value in values.items():
        variable = variable_of(name)
        group, dot, inner = name.partition(".")
        if variable is not None:
            overrides.setdefault(variable[0], {})[variable[1]] = value
        elif dot:
            groups.setdefault(group, {})[inner] = value
        elif name not in ("hubbard", "hubbard_projector"):
            changes[name] = value
    for group, inner_values in groups.items():
        changes[group] = dataclasses.replace(getattr(options, group), **inner_values)
    if "ecutwfc_ry" in changes and "ecutrho_ry" not in changes:
        changes["ecutrho_ry"] = None  # keeps the dual of the pseudopotentials
    if "hubbard" in values or "hubbard_projector" in values:
        old = options.hubbard or HubbardSpec()
        projector = str(values.get("hubbard_projector", old.projector))
        changes["hubbard"] = (
            _hubbard(values["hubbard"], projector)
            if "hubbard" in values
            else dataclasses.replace(old, projector=projector)
            if options.hubbard is not None
            else None
        )
    return dataclasses.replace(options, **changes, overrides=overrides)


def calculation_options(flow: Flow, name: str, base: CalcOptions | None = None) -> CalcOptions:
    """The options of calculation ``name``: ``base``, the flow's common settings, its own."""
    step = flow.step(name)
    values, issues = _checked(step.kind, {**_common(flow, step.kind), **step.settings})
    if issues:
        raise FlowError(f"Step {name!r}: {issues[0].message}", [(name, i) for i in issues])
    return dataclasses.replace(
        _with_settings(base or CalcOptions(), values),
        calculation=step.kind,  # type: ignore[arg-type]
        properties=tuple(p for p in PROPERTIES if p in {s.kind for s in flow.after(name)}),
        study=None,
    )


def property_options(flow: Flow, name: str, base: PostOptions | None = None) -> PostOptions:
    """The settings of property step ``name`` over ``base``."""
    step = flow.step(name)
    values, issues = _checked(step.kind, step.settings)
    if issues:
        raise FlowError(f"Step {name!r}: {issues[0].message}", [(name, i) for i in issues])
    return dataclasses.replace(base or PostOptions(), **values)


def outline_options(flow: Flow, base: CalcOptions | None = None) -> CalcOptions:
    """Options that stand for the whole flow, to choose pseudopotentials and cutoffs with: those of
    its first calculation, with every property of the flow."""
    require(flow)
    first = calculation_options(flow, flow.steps[0].name, base)
    return dataclasses.replace(first, properties=flow.properties)


# ====================================================================== checks
def check_flow(flow: Flow) -> list[tuple[str, Issue]]:
    """(step or "", issue): what is wrong with the flow for any structure."""
    out: list[tuple[str, Issue]] = []

    def error(step: str, code: str, text: str, where: str | None = None) -> None:
        out.append((step, Issue("error", f"flow.{code}", text, where)))

    if not flow.steps:
        error("", "empty", "The flow has no steps: start it with a calculation.")
        return out
    seen: dict[str, FlowStep] = {}
    owners: dict[str, str] = {}
    for i, step in enumerate(flow.steps):
        name = step.name
        if not _NAME.fullmatch(name):
            error(name, "name", f"{name!r}: use letters, digits, - and _ for a step's name.")
        elif name in seen:
            error(name, "name", f"Two steps are named {name!r}.")
        if step.kind not in CALCULATIONS and step.kind not in PROPERTIES:
            known = ", ".join((*CALCULATIONS, *PROPERTIES))
            error(name, "kind", f"Step {name!r}: unknown kind {step.kind!r}; use {known}.")
            seen.setdefault(name, step)
            continue
        above = seen.get(step.after) if step.after is not None else None
        if i == 0:
            if step.after is not None or not step.is_calculation:
                error(name, "root", "The first step must be a calculation that follows no other.")
        elif step.after is None:
            error(name, "after", f"Step {name!r} follows no step: say which one with 'after'.")
        elif above is None:
            error(
                name,
                "after",
                f"Step {name!r} follows {step.after!r}, which is not listed before it.",
            )
        elif above.kind in PROPERTIES:
            error(
                name,
                "after",
                f"Step {name!r} follows {above.name!r} ({above.kind}): steps follow calculations. "
                f"Put it after {above.after!r}.",
            )
        elif not step.is_calculation and above.kind in MD_CALCULATIONS:
            error(
                name,
                "after_md",
                f"{step.kind} cannot be computed directly after molecular dynamics: put an SCF or "
                f"a relaxation after {above.name!r} first.",
            )
        if step.kind in PROPERTIES and step.kind not in REPEATABLE:
            if step.kind in owners:
                error(
                    name,
                    "once",
                    f"{step.kind} is already in the flow ({owners[step.kind]!r}), and it can be "
                    "there only once. Make a second flow for the other one.",
                )
            owners.setdefault(step.kind, name)
        for issue in _checked(step.kind, step.settings)[1]:
            out.append((name, issue))
        seen.setdefault(name, step)
    kinds = {s.kind for s in flow.calculations}
    for name, value in flow.settings.items():
        takers = [k for k in kinds if name in step_settings(k) or variable_of(name) is not None]
        found = _checked(takers[0] if takers else "scf", {name: value})[1]
        if found:
            out += [("", i) for i in found]
        elif not takers:
            error("", "setting", f"{name}: no calculation of the flow has this setting.", name)
    return out


def require(flow: Flow) -> None:
    """Raise FlowError if :func:`check_flow` finds an error."""
    issues = check_flow(flow)
    if has_errors([i for _, i in issues]):
        more = f" (and {len(issues) - 1} more)" if len(issues) > 1 else ""
        raise FlowError(f"Flow {flow.name!r}: {issues[0][1].message}{more}", issues)


# ====================================================================== planning
def _joint_options(
    flow: Flow, steps: Sequence[FlowStep], base: PostOptions | None
) -> tuple[list[Property], PostOptions]:
    """The settings of properties that are planned together because they share steps. A setting that
    two of them have must be the same in both."""
    options = {s.name: property_options(flow, s.name, base) for s in steps}
    values: dict[str, tuple[str, Any]] = {}
    for step in steps:
        for name in step_settings(step.kind):
            value = getattr(options[step.name], name)
            other, before = values.setdefault(name, (step.name, value))
            if before != value:
                text = (
                    f"{other!r} and {step.name!r} share steps, but {name} is {before} in one and "
                    f"{value} in the other. Give both the same value."
                )
                issue = Issue("error", "flow.conflict", text, name)
                raise FlowError(f"Flow {flow.name!r}: {text}", [(step.name, issue)])
    post = dataclasses.replace(base or PostOptions(), **{k: v for k, (_, v) in values.items()})
    return [s.kind for s in steps], post  # type: ignore[misc]


def _property_steps(
    flow: Flow, step: FlowStep, calc: PwCalculation, base: PostOptions | None
) -> tuple[PwCalculation, list[Step]]:
    """The steps below calculation ``step``, and the calculation as they need it (phonons converge
    it tightly, hp.x wants the Hubbard atoms first)."""
    below = [s for s in flow.after(step.name) if not s.is_calculation]
    if not below:
        return calc, []
    scf = step.name  # the density the properties read
    steps: list[Step] = []
    if step.kind in ("relax", "vc-relax"):
        scf = f"{step.name}-scf"
        steps.append(Step(scf, "scf", step.name))
    joint = [s for s in below if s.kind not in REPEATABLE]
    shared: list[Step] = []
    if joint:
        kinds, post = _joint_options(flow, joint, base)
        planned = plan_workflow(calc, kinds, post)
        calc = planned.root
        for s in planned.steps:
            if s.kind not in ("pw", "scf"):
                parent = scf if s.parent in ("scf", planned.root_step.name) else s.parent
                shared.append(dataclasses.replace(s, parent=parent))
    helpers: list[Step] = []  # the denser runs that DOS and PDOS read
    for own in below:
        if own.kind not in REPEATABLE:
            continue
        options = property_options(flow, own.name, base)
        for s in plan_workflow(calc, [own.kind], options).steps:  # type: ignore[list-item]
            if s.kind in ("pw", "scf"):
                continue
            if s.kind == "nscf":
                same = [h for h in helpers if h.options == s.options]
                if not same:
                    name = f"{step.name}-nscf" if not helpers else f"{own.name}-nscf"
                    same = [Step(name, "nscf", scf, s.options)]
                    helpers += same
                    steps += same
                dense = same[0].name
                continue
            parent = dense if s.parent == "nscf" else scf
            steps.append(Step(own.name, s.kind, parent, s.options))
    return calc, steps + shared  # ph.x writes into the SCF's outdir, which the others copy


def plan_flow(
    flow: Flow,
    structure: Structure,
    pseudos: Mapping[str, PseudoInfo],
    base: CalcOptions | None = None,
    *,
    name: str = "",
    settings: Iterable[str] = (),
    qe_version: str | None = None,
    cutoffs_of: Mapping[str, PseudoInfo] | None = None,
) -> Workflow:
    """The workflow of ``flow`` for ``structure``. ``base`` are the options that the flow does not
    set, and ``settings`` are ``namelist.variable=value`` texts for all its calculations. A batch
    gives the pseudopotentials of all its structures as ``cutoffs_of``: automatic cutoffs then suit
    them all, and energies can be compared.

    Raises FlowError when the flow is wrong; problems of the structure are the steps' issues."""
    require(flow)
    base = base or CalcOptions()
    label = name or structure.label or structure.formula
    settings = tuple(settings)
    for _ in range(4):
        steps: list[Step] = []
        root: PwCalculation | None = None
        moved: Structure | None = None
        for step in flow.calculations:
            options = calculation_options(flow, step.name, base)
            if "hubbard" in {**flow.settings, **step.settings}:
                spec = _hubbard_for(options.hubbard, structure)
                options = dataclasses.replace(options, hubbard=spec)
            if cutoffs_of:
                wfc, rho, _missing = cutoffs(cutoffs_of, options)
                options = dataclasses.replace(options, ecutwfc_ry=wfc, ecutrho_ry=rho)
            calc = build_pw(structure, pseudos, options, qe_version=qe_version)
            calc, below = _property_steps(flow, step, apply_settings(calc, settings), base.post)
            if calc.structure.id != structure.id:
                moved = calc.structure  # its atoms in another order, or the layer elsewhere
                break
            if root is None:
                root = calc
                steps.append(Step(step.name, "pw"))
            else:
                data = {"calculation": calc.settings_dict()}
                steps.append(Step(step.name, "calc", step.after, data))
            steps += below
        if moved is None:
            break
        structure = moved
    else:
        text = "Its properties need the atoms in different orders: use a flow for each."
        raise FlowError(f"Flow {flow.name!r}: {text}")
    names = [s.name for s in steps]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        text = (
            f"Two steps would be named {twice[0]!r}. Either a step of the flow has the name of one "
            "that PWGui adds (rename it), or two properties below different calculations need the "
            "same steps (make a flow for each)."
        )
        issue = Issue("error", "flow.steps", text, None)
        raise FlowError(f"Flow {flow.name!r}: {text}", [(twice[0], issue)])
    assert root is not None
    return Workflow(label, root, tuple(steps), flow=flow.to_dict())


# ====================================================================== saved flows
def _built_in(name: str, description: str, *steps: FlowStep) -> Flow:
    return Flow(name, steps, description=description)


#: flows to use as they are or to start from
EXAMPLES: tuple[Flow, ...] = (
    _built_in(
        "relax-twice",
        "Relax quickly, relax again accurately, then bands and DOS",
        FlowStep("coarse", "vc-relax", settings={"precision": "low"}),
        FlowStep("fine", "vc-relax", "coarse", {"precision": "high"}),
        FlowStep("bands", "bands", "fine"),
        FlowStep("dos", "dos", "fine"),
    ),
    _built_in(
        "spin-orbit",
        "The bands without and with spin-orbit coupling (fully relativistic pseudopotentials)",
        FlowStep("scalar", "scf", settings={"spin": "none"}),
        FlowStep("scalar-bands", "bands", "scalar"),
        FlowStep("soc", "scf", "scalar", {"spin": "soc"}),
        FlowStep("soc-bands", "bands", "soc"),
    ),
    _built_in(
        "anneal",
        "Heat with molecular dynamics, then relax and compute the DOS",
        FlowStep(
            "heat",
            "md",
            settings={
                "precision": "low",
                "md.thermostat": "svr",
                "md.temperature_k": 1000,
                "md.steps": 500,
            },
        ),
        FlowStep("cool", "relax", "heat"),
        FlowStep("dos", "dos", "cool"),
    ),
)


def flows_dir() -> Path:
    """Where flows are kept by name: ``flows`` beside the configuration file."""
    return default_config_path().parent / "flows"


def _file(name: str, directory: Path | None) -> Path:
    if not _NAME.fullmatch(name):
        raise FlowError(f"{name!r}: use letters, digits, - and _ for a flow's name.")
    return (directory or flows_dir()) / f"{name}.json"


def read_flow(path: Path) -> Flow:
    try:
        return Flow.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except OSError as exc:
        raise FlowError(f"{path}: cannot be read ({exc.strerror or exc}).") from None
    except ValueError as exc:
        raise FlowError(f"{path}: not JSON ({exc}).") from None
    except FlowError as exc:
        raise FlowError(f"{path}: {exc}") from None


def write_flow(flow: Flow, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(flow.to_dict(), indent=2, ensure_ascii=False) + "\n"
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def save_flow(flow: Flow, directory: Path | None = None, *, overwrite: bool = False) -> Path:
    """Keep a correct flow under its name."""
    require(flow)
    path = _file(flow.name, directory)
    if path.exists() and not overwrite:
        raise FlowError(f"There is already a flow named {flow.name!r} ({path}).")
    write_flow(flow, path)
    return path


def saved_flows(directory: Path | None = None) -> tuple[list[Flow], list[str]]:
    """The saved flows by name, and what is wrong with files that are none."""
    flows, problems = [], []
    for path in sorted((directory or flows_dir()).glob("*.json")):
        try:
            flows.append(dataclasses.replace(read_flow(path), name=path.stem))
        except PwguiError as exc:
            problems.append(str(exc))
    return flows, problems


def find_flow(name: str, directory: Path | None = None) -> Flow:
    """A flow by file, else by the name of a saved one, else of an example."""
    path = Path(name).expanduser()
    if path.suffix == ".json" or path.is_file():
        return read_flow(path)
    if _NAME.fullmatch(name):
        saved = _file(name, directory)
        if saved.is_file():
            return dataclasses.replace(read_flow(saved), name=name)
        for flow in EXAMPLES:
            if flow.name == name:
                return flow
    known = [f.name for f in (*saved_flows(directory)[0], *EXAMPLES)]
    raise FlowError(f"No flow {name!r}: give a .json file or one of {', '.join(known)}.")


__all__ = [
    "EXAMPLES",
    "FLOW_FORMAT",
    "REPEATABLE",
    "Flow",
    "FlowError",
    "FlowStep",
    "calculation_options",
    "check_flow",
    "describe_type",
    "find_flow",
    "flows_dir",
    "outline_options",
    "plan_flow",
    "property_options",
    "read_flow",
    "require",
    "save_flow",
    "saved_flows",
    "step_settings",
    "variable_of",
    "write_flow",
]
