# SPDX-License-Identifier: GPL-3.0-or-later
"""Access to the committed per-version QE input schemas (``schema/data/qe-<version>/*.json``)."""

from __future__ import annotations

import difflib
import json
import logging
from functools import lru_cache
from importlib import resources
from typing import Literal

from pwgui.core.qe.schema.model import ProgramSchema, Variable
from pwgui.core.qe.version import parse_version
from pwgui.errors import SchemaError

log = logging.getLogger(__name__)

Program = Literal[
    "pw", "ph", "pp", "bands", "dos", "projwfc", "hp", "pw2wannier90", "q2r", "matdyn", "neb"
]
PROGRAMS: tuple[Program, ...] = (
    "pw",
    "ph",
    "pp",
    "bands",
    "dos",
    "projwfc",
    "hp",
    "pw2wannier90",
    "q2r",
    "matdyn",
    "neb",
)
#: .def file of each program inside a QE source tree / our vendored defs directory
DEF_FILES: dict[Program, str] = {
    "pw": "INPUT_PW.def",
    "ph": "INPUT_PH.def",
    "pp": "INPUT_PP.def",
    "bands": "INPUT_BANDS.def",
    "dos": "INPUT_DOS.def",
    "projwfc": "INPUT_PROJWFC.def",
    "hp": "INPUT_HP.def",
    "pw2wannier90": "INPUT_pw2wannier90.def",
    "q2r": "INPUT_Q2R.def",
    "matdyn": "INPUT_MATDYN.def",
    "neb": "INPUT_NEB.def",
}

_DATA = "pwgui.core.qe.schema"


def _data_dir() -> resources.abc.Traversable:
    return resources.files(_DATA) / "data"


@lru_cache(maxsize=1)
def available_versions() -> tuple[str, ...]:
    """QE versions with a bundled schema, oldest first (e.g. ``("7.4", "7.5")``)."""
    root = _data_dir()
    versions = [
        entry.name.removeprefix("qe-")
        for entry in root.iterdir()
        if entry.is_dir() and entry.name.startswith("qe-")
    ]
    return tuple(sorted(versions, key=parse_version))


def resolve_version(qe_version: str | None = None) -> str:
    """Bundled schema version to use for ``qe_version``.

    Exact match first, else the nearest lower bundled version. Newer than all bundled versions
    (or None) gives the newest one; older than all gives the oldest. Mismatches are logged.
    """
    versions = available_versions()
    if not versions:
        raise SchemaError("No QE input schemas are bundled. Run tools/build_schema.py.")
    if qe_version is None:
        return versions[-1]
    wanted = parse_version(qe_version)
    if not wanted:
        log.warning(
            "Unrecognized QE version %r; using the schema for QE %s.", qe_version, versions[-1]
        )
        return versions[-1]
    lower = [v for v in versions if parse_version(v) <= wanted]
    chosen = lower[-1] if lower else versions[0]
    if parse_version(chosen) != wanted:
        log.warning(
            "No input schema for QE %s; using the one for QE %s. Variables added or removed "
            "in between may be reported incorrectly.",
            qe_version,
            chosen,
        )
    return chosen


def load_schema(program: Program, qe_version: str | None = None) -> ProgramSchema:
    """Input schema of ``program`` (one of :data:`PROGRAMS`) for a QE version."""
    if program not in PROGRAMS:
        raise SchemaError(f"Unknown program {program!r}; expected one of {', '.join(PROGRAMS)}.")
    return _load(program, resolve_version(qe_version))


@lru_cache(maxsize=32)
def _load(program: Program, version: str) -> ProgramSchema:
    path = _data_dir() / f"qe-{version}" / f"{program}.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SchemaError(f"No {program}.x input schema for QE {version} ({path}).") from None
    return ProgramSchema.from_json(data)


def lookup(
    program: Program, name: str, qe_version: str | None = None, namelist: str | None = None
) -> Variable:
    """Namelist variable by name (case-insensitive; ``celldm(1)`` finds ``celldm``).

    Raises SchemaError with spelling suggestions when it does not exist.
    """
    schema = load_schema(program, qe_version)
    var = schema.find(name, namelist)
    if var is not None:
        return var
    where = f"&{namelist.upper().lstrip('&')}" if namelist else f"{program}.x input"
    hints = suggest(program, name, qe_version=qe_version)
    hint = f" Did you mean {', '.join(hints)}?" if hints else ""
    raise SchemaError(f"{name!r} is not a variable of {where} (QE {schema.qe_version}).{hint}")


def suggest(program: Program, name: str, n: int = 3, qe_version: str | None = None) -> list[str]:
    """Closest variable names to a (misspelled) ``name``."""
    schema = load_schema(program, qe_version)
    names = {v.name.lower(): v.name for v in schema.variables()}
    base = name.split("(", 1)[0].strip().lower()
    return [names[m] for m in difflib.get_close_matches(base, list(names), n=n, cutoff=0.6)]
