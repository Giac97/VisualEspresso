# SPDX-License-Identifier: GPL-3.0-or-later
"""Building a :class:`PwCalculation` from user choices: pseudopotential selection,
``namelist.variable=value`` settings, and continuing a relaxation from its last geometry.
Shared by the CLI (``input``, ``export``, ``run``) and the GUI.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pwgui.core.qe.families import PseudoFamily, family_file
from pwgui.core.qe.pseudos import PseudoInfo, PseudoLibrary, read_upf_header
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.pw_out import IonicStep
from pwgui.core.qe.pw_rules import is_managed, run_targets
from pwgui.core.structure.model import Structure
from pwgui.errors import PseudoError, PwguiError, SchemaError

_ASSIGNMENT = re.compile(
    r"^\s*(?:&?(?P<nl>[A-Za-z]+)\.)?(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
    r"(?:\((?P<index>[^)]*)\))?\s*=(?P<value>.*)$"
)


@dataclass(frozen=True)
class PseudoChoice:
    """The pseudopotential picked for an element, and whether the user named it."""

    element: str
    info: PseudoInfo
    explicit: bool  # given by the user rather than chosen from the library


def select_pseudos(
    structure: Structure,
    library: PseudoLibrary,
    explicit: Mapping[str, str] | None = None,
    functional: str = "PBE",
    prefer_nc: bool = False,
    family: PseudoFamily | None = None,
) -> list[PseudoChoice]:
    """A pseudopotential per element: ``explicit`` (element → file name, md5 or path) first,
    otherwise :meth:`PseudoLibrary.choose`. Raises PseudoError naming every element without one.
    ``functional`` and ``prefer_nc`` come from the options (:func:`~pwgui.core.qe.options.
    pseudo_functional`, :func:`~pwgui.core.qe.options.prefer_norm_conserving`). With a
    ``family``, its file (md5 match in the library) wins over the library's own preference.
    """
    explicit = {k.capitalize(): v for k, v in (explicit or {}).items()}
    unknown = sorted(set(explicit) - set(structure.elements))
    if unknown:
        raise PseudoError(
            f"--pseudo given for {', '.join(unknown)}, which is not in the structure "
            f"({', '.join(structure.elements)})."
        )
    choices: list[PseudoChoice] = []
    missing: list[str] = []
    for element in structure.elements:
        if element in explicit:
            ref = explicit[element]
            path = Path(ref).expanduser()
            info = read_upf_header(path) if path.is_file() else library.get(ref)
            if info.element != element:
                raise PseudoError(
                    f"{info.filename} is a {info.element} pseudopotential, not {element}."
                )
            choices.append(PseudoChoice(element, info, True))
            continue
        best = family_file(library, family, element) if family is not None else None
        if best is None:
            best = library.choose(element, functional=functional, prefer_nc=prefer_nc)
        if best is None:
            missing.append(element)
        else:
            choices.append(PseudoChoice(element, best, False))
    if missing:
        dirs = ", ".join(str(d) for d in library.dirs) or "(no directories configured)"
        raise PseudoError(
            f"No pseudopotential for {', '.join(missing)} in {dirs}. Add UPF files there, set "
            "the directories with 'pwgui config set pseudos.dirs …', or pass --pseudo EL=FILE."
        )
    return choices


def apply_settings(calc: PwCalculation, assignments: Iterable[str]) -> PwCalculation:
    """Apply ``namelist.var=value`` settings (namelist optional; values typed by the schema).

    ``var(3)=…`` sets an array element; ``var(Fe1)=…`` sets a per-kind value by kind label (or by
    element, for every kind of it). Setting ``ecutwfc`` without ``ecutrho`` scales ecutrho by the
    same factor, so the dual (ecutrho/ecutwfc) of the defaults is kept. Raises SchemaError for
    unknown variables or bad values.
    """
    schema = calc.schema
    params = calc.params()
    per_kind = {k: dict(v) for k, v in calc.per_kind.items()}
    table = calc.structure.kind_table()
    system = params.get("system", {})
    old_wfc, old_rho = system.get("ecutwfc"), system.get("ecutrho")
    assigned: set[str] = set()
    for text in assignments:
        m = _ASSIGNMENT.match(text)
        if m is None:
            raise SchemaError(
                f"{text!r}: expected namelist.variable=value, e.g. system.ecutwfc=50."
            )
        namelist, name, index = m.group("nl"), m.group("name"), m.group("index")
        var = schema.find(name, namelist)
        if var is None or var.namelist is None:
            from pwgui.core.qe.schema.registry import suggest

            where = f"&{namelist.upper()}" if namelist else "pw.x"
            close = suggest("pw", name, qe_version=schema.qe_version)
            hint = f" Did you mean {', '.join(close)}?" if close else ""
            raise SchemaError(f"{text!r}: {name} is not a variable of {where}.{hint}")
        if is_managed(var.name):
            raise SchemaError(f"{text!r}: {var.name} is computed by PWGui and cannot be set.")
        value: Any = var.parse_value(m.group("value"))
        section = params.setdefault(var.namelist.lower(), {})
        if index is not None and not re.fullmatch(r"[\d\s,]+", index):
            kinds = [k for k in calc.species if k == index or table[k] == index]
            if not kinds:
                raise SchemaError(
                    f"{text!r}: {index!r} is not a kind of the structure "
                    f"({', '.join(calc.species)})."
                )
            for kind in kinds:
                per_kind.setdefault(var.name.lower(), {})[kind] = value
            continue
        key = var.name.lower() + (f"({index.replace(' ', '')})" if index is not None else "")
        section[key] = value
        assigned.add(key)
    new_wfc = params.get("system", {}).get("ecutwfc")
    if (
        "ecutwfc" in assigned
        and "ecutrho" not in assigned
        and isinstance(old_wfc, int | float)
        and isinstance(old_rho, int | float)
        and isinstance(new_wfc, int | float)
        and old_wfc > 0
    ):
        params["system"]["ecutrho"] = float(round(old_rho / old_wfc * new_wfc, 6))
    return dataclasses.replace(calc, parameters=params, per_kind=per_kind)


def structure_from_step(original: Structure, step: IonicStep) -> Structure:
    """The geometry of an ionic step (from pw.out) as a new version of the run's input
    structure: same atoms, kinds, constraints and initial moments; the step's cell and positions.
    Raises PwguiError if the step has no geometry or its atoms are not the input's."""
    if step.positions_ang is None:
        raise PwguiError(f"Ionic step {step.index + 1} has no atomic positions in pw.out.")
    species = tuple(step.species)
    if len(step.positions_ang) != original.nat or (species and species != tuple(original.kinds)):
        raise PwguiError(
            f"The run's atoms ({len(step.positions_ang)}: {' '.join(species[:8])}…) are not "
            f"those of its input structure ({original.nat}: {original.formula}); was pw.out "
            "overwritten by another run?"
        )
    cell = original.cell if step.cell_ang is None else np.array(step.cell_ang, dtype=float)
    return original.replace(
        op=f"pw.x ionic step {step.index + 1}",
        cell=cell,
        positions=np.array(step.positions_ang, dtype=float),
    )


def continue_relaxation(calc: PwCalculation, last: IonicStep | Structure) -> PwCalculation:
    """The same relaxation, started again from its last geometry (an ionic step from pw.out, or
    the final structure from the XML). Raises PwguiError for other calculation types."""
    targets = run_targets(calc.params())
    if not targets.relaxes:
        raise PwguiError(
            f"Only relaxations can be continued; this is a {targets.calculation} calculation."
        )
    structure = last if isinstance(last, Structure) else structure_from_step(calc.structure, last)
    if isinstance(last, Structure) and last.nat != calc.structure.nat:
        raise PwguiError(
            f"The final structure has {last.nat} atoms but the calculation has "
            f"{calc.structure.nat}; it cannot be continued from it."
        )
    parameters = {nl: dict(values) for nl, values in calc.params().items()}
    parameters.get("control", {}).pop("restart_mode", None)  # a new run, from scratch
    return dataclasses.replace(calc, structure=structure, parameters=parameters)


__all__ = [
    "PseudoChoice",
    "apply_settings",
    "continue_relaxation",
    "select_pseudos",
    "structure_from_step",
]
