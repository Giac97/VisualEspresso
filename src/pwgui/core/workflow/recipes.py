# SPDX-License-Identifier: GPL-3.0-or-later
"""Recipes: the steps that compute electronic properties from a root SCF or relaxation.

``plan_workflow(calc, properties)`` builds the tree. Properties that need the same intermediate
share it: DOS and PDOS read one ``nscf``, and every property reads one SCF. After a relaxation
(``relax``/``vc-relax``), an SCF on the final structure comes first:

- ``bands``: SCF → pw.x ``bands`` along the high-symmetry path;
- ``dos``, ``pdos``: SCF → ``nscf`` (denser mesh) → ``dos.x`` / ``projwfc.x``;
- ``charge_density``, ``spin_density``, ``elf``: SCF → ``pp.x`` (plot_num 0, 6, 8), a cube file;
- ``work_function``: SCF → ``pp.x`` (plot_num 11, the electrostatic potential); the planar
  average and the vacuum level are computed in core from the cube (decision D6).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping
from typing import Any, Literal, get_args

from pwgui.core.qe.options import PostOptions
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.workflow.model import Step, Workflow
from pwgui.errors import WorkflowError

Property = Literal["bands", "dos", "pdos", "charge_density", "spin_density", "elf", "work_function"]
PROPERTIES: tuple[Property, ...] = get_args(Property)

#: pp.x steps: property → (step name, plot_num)
PP_PROPERTIES: Mapping[str, tuple[str, int]] = {
    "charge_density": ("density", 0),
    "spin_density": ("spin", 6),
    "elf": ("elf", 8),
    "work_function": ("potential", 11),
}
_ROOT_CALCULATIONS = frozenset({"scf", "relax", "vc-relax"})


def plan_workflow(
    calc: PwCalculation,
    properties: Iterable[Property],
    post: PostOptions | None = None,
    name: str = "",
    work_function_axis: int | None = None,
) -> Workflow:
    """The workflow that computes ``properties`` from ``calc`` (an SCF or a relaxation).

    With no properties it is ``calc`` alone. Raises WorkflowError for an unknown property or a
    root calculation that properties cannot follow (MD, a bands or nscf run)."""
    post = post or PostOptions()
    wanted = list(dict.fromkeys(properties))
    unknown = [p for p in wanted if p not in PROPERTIES]
    if unknown:
        raise WorkflowError(
            f"Unknown propert{'ies' if len(unknown) > 1 else 'y'} {', '.join(unknown)}: use "
            f"{', '.join(PROPERTIES)}."
        )
    calculation = str(calc.get("control", "calculation", "scf"))
    root_name = "relax" if calculation in ("relax", "vc-relax") else calculation
    steps = [Step(root_name, "pw")]
    label = name or calc.structure.label or calc.structure.formula
    if not wanted:
        return Workflow(label, calc, tuple(steps))
    if calculation not in _ROOT_CALCULATIONS:
        raise WorkflowError(
            f"Properties are computed after an SCF or a relaxation, not after "
            f"calculation='{calculation}'. Start from an SCF."
        )
    scf = "scf"
    if root_name == "relax":
        steps.append(Step("scf", "scf", "relax"))
    post_options = {f.name: getattr(post, f.name) for f in dataclasses.fields(post)}
    if "bands" in wanted:
        steps.append(
            Step("bands", "bands", scf, _pick(post_options, "nbnd", "path_density", "path"))
        )
    if "dos" in wanted or "pdos" in wanted:
        steps.append(
            Step(
                "nscf",
                "nscf",
                scf,
                _pick(post_options, "nbnd", "nscf_kspacing", "nscf_occupations"),
            )
        )
        if "dos" in wanted:
            steps.append(Step("dos", "dos", "nscf"))
        if "pdos" in wanted:
            steps.append(Step("pdos", "projwfc", "nscf"))
    for prop in wanted:
        if prop in PP_PROPERTIES:
            step_name, plot_num = PP_PROPERTIES[prop]
            options: dict[str, Any] = {"plot_num": plot_num}
            if prop == "work_function":
                options["work_function"] = True
                if work_function_axis is not None:
                    options["axis"] = work_function_axis
            steps.append(Step(step_name, "pp", scf, options))
    return Workflow(label, calc, tuple(steps))


#: other names for properties (the CLI's short forms)
ALIASES: Mapping[str, Property] = {
    "density": "charge_density",
    "charge": "charge_density",
    "spin": "spin_density",
    "workfunction": "work_function",
    "wf": "work_function",
}


def parse_properties(text: str | Iterable[str]) -> list[Property]:
    """Properties from ``"bands,dos,work-function"`` (or a list of names): case and ``-``/``_``
    are ignored and :data:`ALIASES` accepted. Raises WorkflowError for an unknown name."""
    items = text.split(",") if isinstance(text, str) else list(text)
    out: list[Property] = []
    unknown: list[str] = []
    for item in items:
        key = item.strip().lower().replace("-", "_")
        if not key:
            continue
        prop = ALIASES.get(key.replace("_", ""), key)
        if prop in PROPERTIES:
            out.append(prop)
        else:
            unknown.append(item.strip())
    if unknown:
        raise WorkflowError(
            f"Unknown propert{'ies' if len(unknown) > 1 else 'y'} {', '.join(unknown)}: use "
            f"{', '.join(PROPERTIES)} (or density, spin, workfunction)."
        )
    return list(dict.fromkeys(out))


def _pick(values: Mapping[str, Any], *names: str) -> dict[str, Any]:
    return {n: values[n] for n in names if values.get(n) is not None}


__all__ = [
    "ALIASES",
    "PP_PROPERTIES",
    "PROPERTIES",
    "Property",
    "parse_properties",
    "plan_workflow",
]
