# SPDX-License-Identifier: GPL-3.0-or-later
"""Data model of a QE program's input schema (namelists, variables, cards).

Built from QE's helpdoc ``.def`` files by :mod:`pwgui.core.qe.schema.defparser` and stored as JSON
(``schema_format`` 1) under ``schema/data/qe-<version>/<program>.json``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from pwgui.errors import SchemaError

SCHEMA_FORMAT = 1

VariableKind = Literal["scalar", "array", "multiarray", "card-item"]
DefaultValue = bool | int | float | str | None

_FORTRAN_REAL = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([dDeEqQ][+-]?\d+)?(_dp|_DP)?$")
_FORTRAN_INT = re.compile(r"^[+-]?\d+$")
_BARE_WORD = re.compile(r"^[A-Za-z0-9_+\-./]+$")
_LOGICAL = {
    ".true.": True,
    ".false.": False,
    ".t.": True,
    ".f.": False,
    "true": True,
    "false": False,
}


@dataclass(frozen=True)
class Option:
    """One allowed value (with aliases) of a variable or card flag."""

    values: tuple[str, ...]  # first is canonical, the rest are accepted aliases
    info: str = ""

    def to_json(self) -> dict[str, Any]:
        return {"values": list(self.values), "info": self.info}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Option:
        return cls(tuple(d["values"]), d.get("info", ""))


@dataclass(frozen=True)
class Variable:
    """A namelist variable or card item, with type, default, options and help."""

    name: str
    type: str  # "CHARACTER" | "INTEGER" | "REAL" | "LOGICAL" (card items may use other labels)
    kind: VariableKind = "scalar"
    namelist: str | None = None  # upper case, e.g. "SYSTEM"; None for card items
    card: str | None = None  # for card items
    default: DefaultValue = None  # typed default when the text is a plain literal
    default_text: str | None = None  # default exactly as documented
    units: str | None = None  # as documented since QE 7.6, e.g. "Ry bohr^-1"
    status: str | None = None  # e.g. "REQUIRED"
    info: str = ""
    options: tuple[Option, ...] = ()
    options_info: str = ""  # text preceding/following the option list
    see: tuple[str, ...] = ()
    refs: tuple[str, ...] = ()  # names referenced with @ref in the help text
    start: tuple[str, ...] = ()  # array lower bounds (may be symbolic)
    end: tuple[str, ...] = ()  # array upper bounds (e.g. "ntyp", "nat", "2*lmax+1")
    indexes: tuple[str, ...] = ()  # index names of multidimensional arrays
    condition: str | None = None  # context condition (choose/when) as documented
    group: str | None = None  # label of the documentation group it belongs to

    @property
    def allowed_values(self) -> tuple[str, ...]:
        """All accepted spellings (canonical values and aliases); empty if unrestricted."""
        return tuple(v for o in self.options for v in o.values)

    def canonical(self, value: str) -> str | None:
        """Canonical spelling of an option value (case-insensitive), None if not an option."""
        low = value.strip().lower()
        for o in self.options:
            if any(low == v.lower() for v in o.values):
                return o.values[0]
        return None

    def parse_value(self, text: str) -> bool | int | float | str:
        """Parse user text according to the variable type. Raises SchemaError when invalid."""
        raw = text.strip()
        t = self.type.upper()
        if t == "LOGICAL":
            value = _LOGICAL.get(raw.lower())
            if value is None:
                raise SchemaError(f"{self.name}: expected .true. or .false., got {text!r}.")
            return value
        if t == "INTEGER":
            if not _FORTRAN_INT.match(raw):
                raise SchemaError(f"{self.name}: expected an integer, got {text!r}.")
            return int(raw)
        if t == "REAL":
            number = parse_fortran_real(raw)
            if number is None:
                raise SchemaError(f"{self.name}: expected a real number, got {text!r}.")
            return number
        unquoted = raw[1:-1] if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"" else raw
        if self.options and not _options_are_open(self):
            canonical = self.canonical(unquoted)
            if canonical is None:
                allowed = ", ".join(o.values[0] for o in self.options)
                raise SchemaError(f"{self.name}: {unquoted!r} is not one of: {allowed}.")
            return canonical
        return unquoted

    def to_json(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name, "type": self.type, "kind": self.kind}
        optional: dict[str, Any] = {
            "namelist": self.namelist,
            "card": self.card,
            "default": self.default,
            "default_text": self.default_text,
            "units": self.units,
            "status": self.status,
            "info": self.info,
            "options": [o.to_json() for o in self.options],
            "options_info": self.options_info,
            "see": list(self.see),
            "refs": list(self.refs),
            "start": list(self.start),
            "end": list(self.end),
            "indexes": list(self.indexes),
            "condition": self.condition,
            "group": self.group,
        }
        d.update({k: v for k, v in optional.items() if v not in (None, "", [])})
        return d

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Variable:
        return cls(
            name=d["name"],
            type=d["type"],
            kind=d.get("kind", "scalar"),
            namelist=d.get("namelist"),
            card=d.get("card"),
            default=d.get("default"),
            default_text=d.get("default_text"),
            units=d.get("units"),
            status=d.get("status"),
            info=d.get("info", ""),
            options=tuple(Option.from_json(o) for o in d.get("options", [])),
            options_info=d.get("options_info", ""),
            see=tuple(d.get("see", [])),
            refs=tuple(d.get("refs", [])),
            start=tuple(d.get("start", [])),
            end=tuple(d.get("end", [])),
            indexes=tuple(d.get("indexes", [])),
            condition=d.get("condition"),
            group=d.get("group"),
        )


def _options_are_open(var: Variable) -> bool:
    """Some CHARACTER options document examples rather than a closed set (e.g. input_dft)."""
    return var.name.lower() in OPEN_OPTION_VARIABLES


#: CHARACTER variables whose documented options are not exhaustive.
OPEN_OPTION_VARIABLES = frozenset({"input_dft", "title", "prefix", "outdir", "pseudo_dir"})


@dataclass(frozen=True)
class Namelist:
    """A namelist and its variables, in the order of the ``.def`` file."""

    name: str  # upper case
    variables: tuple[Variable, ...] = ()

    def get(self, name: str) -> Variable | None:
        low = name.lower()
        return next((v for v in self.variables if v.name.lower() == low), None)

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "variables": [v.to_json() for v in self.variables]}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Namelist:
        return cls(d["name"], tuple(Variable.from_json(v) for v in d.get("variables", [])))


@dataclass(frozen=True)
class Flag:
    """Option of a card header, e.g. ``ATOMIC_POSITIONS {crystal}``."""

    name: str
    use: str | None = None  # "optional", "required", "conditional"
    values: tuple[str, ...] = ()
    default_text: str | None = None
    options: tuple[Option, ...] = ()

    def to_json(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name, "values": list(self.values)}
        if self.use:
            d["use"] = self.use
        if self.default_text:
            d["default_text"] = self.default_text
        if self.options:
            d["options"] = [o.to_json() for o in self.options]
        return d

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Flag:
        return cls(
            d["name"],
            d.get("use"),
            tuple(d.get("values", [])),
            d.get("default_text"),
            tuple(Option.from_json(o) for o in d.get("options", [])),
        )


@dataclass(frozen=True)
class Card:
    """An input card: its flags (e.g. ``ATOMIC_POSITIONS {crystal}``) and description."""

    name: str  # e.g. "ATOMIC_POSITIONS"; "" for nameless line cards
    nameless: bool = False
    flags: tuple[Flag, ...] = ()
    info: str = ""
    items: tuple[Variable, ...] = ()  # documented fields of the card body

    def to_json(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name}
        if self.nameless:
            d["nameless"] = True
        if self.flags:
            d["flags"] = [f.to_json() for f in self.flags]
        if self.info:
            d["info"] = self.info
        if self.items:
            d["items"] = [v.to_json() for v in self.items]
        return d

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Card:
        return cls(
            d["name"],
            d.get("nameless", False),
            tuple(Flag.from_json(f) for f in d.get("flags", [])),
            d.get("info", ""),
            tuple(Variable.from_json(v) for v in d.get("items", [])),
        )


@dataclass(frozen=True)
class ParseWarning:
    """Something the ``.def`` parser recovered from or didn't understand, with its line."""

    message: str
    line: int

    def __str__(self) -> str:
        return f"line {self.line}: {self.message}"


@dataclass(frozen=True)
class ProgramSchema:
    """The input schema of one QE program for one QE version (namelists and cards)."""

    program: str  # executable, e.g. "pw.x"
    package: str  # e.g. "PWscf"
    qe_version: str
    namelists: tuple[Namelist, ...] = ()
    cards: tuple[Card, ...] = ()
    intro: str = ""
    source: dict[str, str] = field(default_factory=dict)  # file name, sha256
    warnings: tuple[ParseWarning, ...] = ()

    # ------------------------------------------------------------------ queries
    def namelist(self, name: str) -> Namelist | None:
        up = name.upper().lstrip("&")
        return next((n for n in self.namelists if n.name == up), None)

    def card(self, name: str) -> Card | None:
        up = name.upper()
        return next((c for c in self.cards if c.name.upper() == up), None)

    def variables(self) -> tuple[Variable, ...]:
        return tuple(v for n in self.namelists for v in n.variables)

    def find(self, name: str, namelist: str | None = None) -> Variable | None:
        """Namelist variable by name, case-insensitive; ``celldm(1)`` finds ``celldm``."""
        base = name.split("(", 1)[0].strip().lower()
        for nl in self.namelists:
            if namelist is not None and nl.name != namelist.upper().lstrip("&"):
                continue
            var = nl.get(base)
            if var is not None:
                return var
        return None

    # ------------------------------------------------------------------ JSON
    def to_json(self) -> dict[str, Any]:
        return {
            "schema_format": SCHEMA_FORMAT,
            "program": self.program,
            "package": self.package,
            "qe_version": self.qe_version,
            "source": dict(self.source),
            "intro": self.intro,
            "namelists": [n.to_json() for n in self.namelists],
            "cards": [c.to_json() for c in self.cards],
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> ProgramSchema:
        fmt = d.get("schema_format")
        if fmt != SCHEMA_FORMAT:
            raise SchemaError(
                f"Unsupported schema format {fmt!r} (expected {SCHEMA_FORMAT}). "
                "Regenerate it with tools/build_schema.py."
            )
        return cls(
            program=d["program"],
            package=d.get("package", ""),
            qe_version=d["qe_version"],
            namelists=tuple(Namelist.from_json(n) for n in d.get("namelists", [])),
            cards=tuple(Card.from_json(c) for c in d.get("cards", [])),
            intro=d.get("intro", ""),
            source=dict(d.get("source", {})),
        )


def parse_fortran_real(text: str) -> float | None:
    """``1.D-6`` → 1e-6, ``0.5d0`` → 0.5, ``3`` → 3.0; None if not a plain Fortran real literal."""
    raw = text.strip()
    if not _FORTRAN_REAL.match(raw):
        return None
    raw = re.sub(r"(_dp|_DP)$", "", raw)
    return float(re.sub(r"[dDqQ]", "e", raw))


def parse_default(text: str, type_: str) -> DefaultValue:
    """Typed default if ``text`` is a single literal of the variable's type, else None."""
    raw = text.strip()
    t = type_.upper()
    if t == "LOGICAL":
        return _LOGICAL.get(raw.lower())
    if t == "INTEGER":
        return int(raw) if _FORTRAN_INT.match(raw) else None
    if t == "REAL":
        return parse_fortran_real(raw)
    if t == "CHARACTER":
        if len(raw) >= 2 and raw[0] == raw[-1] == "'" and "'" not in raw[1:-1]:
            return raw[1:-1]
        if _BARE_WORD.match(raw) and not raw.lower().startswith(("see", "none")):
            return raw
    return None
