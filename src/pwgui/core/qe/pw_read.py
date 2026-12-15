# SPDX-License-Identifier: GPL-3.0-or-later
"""Read pw.x input files back into a :class:`~pwgui.core.qe.pw_input.PwCalculation` (M1 WP6).

The structure comes from :func:`~pwgui.core.structure.io.read_structure` (which keeps species
labels); this module reads the rest: namelists (typed with QE's own schema), per-type arrays
mapped to kinds through ``ATOMIC_SPECIES`` order, ``K_POINTS`` and the ``HUBBARD`` card.

Variables PWGui computes (``ibrav``, ``nat``, ``ntyp``, ``pseudo_dir``, ``celldm``, …) are dropped:
``ibrav ≠ 0`` cells are rebuilt by :mod:`~pwgui.core.qe.latgen` and written with ``ibrav = 0``.
What cannot be represented is reported as notes rather than silently lost.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pwgui.core.qe.fortran import parse_value
from pwgui.core.qe.kpoints import KGamma, KList, KMesh, KPoints
from pwgui.core.qe.latgen import input_alat_bohr
from pwgui.core.qe.options import CalcOptions, kpoints_for
from pwgui.core.qe.pseudos import PseudoInfo, PseudoLibrary
from pwgui.core.qe.pw_input import HubbardSpec, PwCalculation
from pwgui.core.qe.pw_rules import is_managed
from pwgui.core.qe.schema.registry import load_schema
from pwgui.core.structure.io import read_structure
from pwgui.errors import PseudoError, PwguiError, SchemaError
from pwgui.units import BOHR_ANG

_CARD = re.compile(r"^\s*([A-Z_]+)\s*(?:[{(]\s*([\w-]+)\s*[})]|([\w-]+))?", re.IGNORECASE)
_ASSIGN = re.compile(
    r"([A-Za-z_]\w*(?:\s*\([^)]*\))?)\s*=\s*('(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|[^,\s]+)"
)


class PwReadError(PwguiError):
    """A pw.x input that cannot be read (no namelists, a broken card, …)."""


@dataclass(frozen=True)
class PwInputParameters:
    """Everything of a pw.x input except the structure."""

    parameters: dict[str, dict[str, Any]]  # namelist (lower case) → variable → value
    per_kind: dict[str, dict[str, float]]  # per-type array → kind → value
    kpoints: KPoints | None  # None: not given, or not representable (see notes)
    hubbard: HubbardSpec | None
    species: tuple[tuple[str, str], ...]  # (kind, pseudopotential file) in ATOMIC_SPECIES order
    pseudo_dir: str | None
    notes: tuple[str, ...]


def _strip_comment(line: str) -> str:
    """Drop a ``!`` (or ``#``) comment that is not inside quotes."""
    quote = ""
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
        elif ch in "!#":
            return line[:i]
    return line


def _split(text: str) -> tuple[list[tuple[str, str]], list[str]]:
    """(namelist name, body) blocks and the remaining card lines."""
    namelists: list[tuple[str, str]] = []
    cards: list[str] = []
    current: str | None = None
    body: list[str] = []
    for raw in text.splitlines():
        line = _strip_comment(raw).rstrip()
        stripped = line.strip()
        if current is None:
            if stripped.startswith("&"):
                name, _, rest = stripped[1:].partition(" ")
                current, body = name.lower(), [rest]
                if rest.strip().endswith("/"):
                    namelists.append((current, rest.strip()[:-1]))
                    current = None
            elif stripped:
                cards.append(line)
            continue
        if stripped == "/" or (stripped.endswith("/") and not stripped.endswith("'/")):
            body.append(stripped[:-1])
            namelists.append((current, "\n".join(body)))
            current = None
        else:
            body.append(line)
    if current is not None:
        raise PwReadError(f"The namelist &{current.upper()} is not closed with '/'.")
    return namelists, cards


def _cards(lines: Sequence[str]) -> dict[str, tuple[str, list[list[str]]]]:
    """Card name → (option, rows of whitespace-separated fields)."""
    out: dict[str, tuple[str, list[list[str]]]] = {}
    name: str | None = None
    for line in lines:
        match = _CARD.match(line)
        word = match.group(1).upper() if match else ""
        if match and word in _CARD_NAMES:
            name = word
            out[name] = ((match.group(2) or match.group(3) or "").lower(), [])
        elif name is not None:
            out[name][1].append(line.split())
    return out


_CARD_NAMES = frozenset(
    {
        "ATOMIC_SPECIES",
        "ATOMIC_POSITIONS",
        "K_POINTS",
        "CELL_PARAMETERS",
        "CONSTRAINTS",
        "OCCUPATIONS",
        "ATOMIC_VELOCITIES",
        "ATOMIC_FORCES",
        "ADDITIONAL_K_POINTS",
        "SOLVENTS",
        "HUBBARD",
    }
)
#: cards the structure reader handles
_STRUCTURE_CARDS = frozenset({"ATOMIC_SPECIES", "ATOMIC_POSITIONS", "CELL_PARAMETERS"})


def _kpoints(option: str, rows: list[list[str]], notes: list[str]) -> KPoints | None:
    try:
        if option == "gamma":
            return KGamma()
        if option == "automatic":
            values = [int(v) for v in rows[0][:6]]
            return KMesh((values[0], values[1], values[2]), (values[3], values[4], values[5]))
        if option in ("tpiba", "crystal", "", "tpiba_b", "crystal_b"):
            n = int(rows[0][0])
            data = np.array([[float(v) for v in row[:4]] for row in rows[1 : n + 1]])
            path = option.endswith("_b")
            if option.startswith("crystal"):
                return KList(data[:, :3], data[:, 3], "crystal", path=path)
            return KList(data[:, :3], data[:, 3], "tpiba", path=path)
    except (IndexError, ValueError) as exc:
        raise PwReadError(
            f"The K_POINTS {option} card is incomplete or not numeric ({exc})."
        ) from None
    notes.append(f"K_POINTS {option} is not supported here; a mesh from the k-spacing is used.")
    return None


def _hubbard(option: str, rows: list[list[str]], notes: list[str]) -> HubbardSpec | None:
    u: dict[tuple[str, str], float] = {}
    for row in rows:
        if len(row) == 3 and row[0].upper() == "U" and "-" in row[1]:
            kind, manifold = row[1].split("-", 1)
            u[(kind, manifold)] = float(row[2].replace("d", "e").replace("D", "e"))
        else:
            notes.append(
                f"HUBBARD line {' '.join(row)!r} is not supported (only U) and was left out."
            )
    return HubbardSpec(projector=option or "atomic", u=u) if u else None


def read_pw_parameters(text: str, qe_version: str | None = None) -> PwInputParameters:
    """The namelists and cards of a pw.x input (everything except the structure)."""
    schema = load_schema("pw", qe_version)
    namelists, card_lines = _split(text)
    if not namelists:
        raise PwReadError("No namelists (&CONTROL, &SYSTEM, …): this is not a pw.x input.")
    cards = _cards(card_lines)
    notes: list[str] = []
    species = tuple(
        (row[0], row[2]) for row in cards.get("ATOMIC_SPECIES", ("", []))[1] if len(row) >= 3
    )
    kinds = [kind for kind, _ in species]
    params: dict[str, dict[str, Any]] = {}
    per_kind: dict[str, dict[str, float]] = {}
    pseudo_dir: str | None = None
    for namelist, body in namelists:
        section = params.setdefault(namelist, {})
        for match in _ASSIGN.finditer(body):
            name = re.sub(r"\s+", "", match.group(1)).lower()
            raw = match.group(2)
            var = schema.find(name.split("(", 1)[0], namelist)
            try:
                value = var.parse_value(raw) if var is not None else parse_value(raw)
                if isinstance(value, str):  # as written ('mv' stays 'mv'), not canonical
                    value = parse_value(raw) if raw[0] in "'\"" else raw
            except (SchemaError, ValueError) as exc:
                raise PwReadError(f"&{namelist.upper()} {name}: {exc}") from None
            if name == "pseudo_dir":
                pseudo_dir = str(value)
            if is_managed(name):
                continue
            if var is None:
                notes.append(f"&{namelist.upper()} {name} is not a pw.x variable; it is kept.")
            index = name[name.find("(") + 1 : -1] if "(" in name else ""
            if var is not None and var.kind == "array" and var.end == ("ntyp",) and index:
                i = int(index)
                if not 1 <= i <= len(kinds):
                    raise PwReadError(
                        f"{name} refers to species {i}; ATOMIC_SPECIES has {len(kinds)}."
                    )
                per_kind.setdefault(var.name.lower(), {})[kinds[i - 1]] = float(value)
                continue
            section[name] = value
    params = {k: v for k, v in params.items() if v}

    kpoints = None
    if "K_POINTS" in cards:
        kpoints = _kpoints(*cards["K_POINTS"], notes)
    hubbard = _hubbard(*cards["HUBBARD"], notes) if "HUBBARD" in cards else None
    for name in sorted(set(cards) - _STRUCTURE_CARDS - {"K_POINTS", "HUBBARD"}):
        notes.append(f"The {name} card is not supported yet and was left out.")
    return PwInputParameters(params, per_kind, kpoints, hubbard, species, pseudo_dir, tuple(notes))


def _tpiba_for_written_alat(kpoints: KPoints, alat_bohr: float | None, cell: np.ndarray) -> KPoints:
    """``tpiba`` lists are in units of 2π/alat. PWGui writes ibrav = 0 without celldm, so pw.x
    then takes alat = |a1|; when the input's alat differs, the list becomes ``crystal`` (the
    same points, independent of alat)."""
    if not isinstance(kpoints, KList) or kpoints.units != "tpiba" or alat_bohr is None:
        return kpoints
    alat_ang = alat_bohr * BOHR_ANG
    if abs(alat_ang - float(np.linalg.norm(cell[0]))) <= 1e-9 * alat_ang:
        return kpoints
    # k_cart = k_tpiba · 2π/alat; crystal component i = k_cart · a_i / 2π
    crystal = kpoints.kpts @ np.asarray(cell).T / alat_ang
    return KList(crystal, kpoints.weights, "crystal", path=kpoints.path)


def _pseudo_dirs(path: Path, pseudo_dir: str | None) -> list[Path]:
    dirs = []
    if pseudo_dir:
        d = Path(pseudo_dir).expanduser()
        dirs.append(d if d.is_absolute() else path.parent / d)
    dirs.append(path.parent)
    return [d for d in dirs if d.is_dir()]


def read_pw_input(
    path: str | Path, library: PseudoLibrary | None = None, qe_version: str | None = None
) -> tuple[PwCalculation, list[str]]:
    """A pw.x input file as a calculation, and notes on what was left out.

    Pseudopotentials are looked up by file name in the input's ``pseudo_dir`` (relative paths
    from the input's directory, as when pw.x runs there), then in ``library``. A kind whose
    file is not found has no pseudopotential (the setup dialog picks a default) and gets a note.
    """
    path = Path(path)
    try:
        text = path.read_text()
    except OSError as exc:
        raise PwReadError(f"Cannot read {path}: {exc.strerror or exc}.") from None
    parsed = read_pw_parameters(text, qe_version)
    structure = read_structure(path, format="espresso-in")
    notes = list(parsed.notes)
    local = PseudoLibrary(_pseudo_dirs(path, parsed.pseudo_dir))
    local.refresh()
    pseudos: dict[str, PseudoInfo] = {}
    for kind, filename in parsed.species:
        if kind not in structure.species:
            continue
        info = None
        for lib in (local, library):
            if lib is None:
                continue
            try:
                info = lib.get(filename)
                break
            except PseudoError:
                continue
        if info is None:
            notes.append(
                f"No pseudopotential file {filename} for {kind} in the input's pseudo_dir or "
                "the library; choose one, or add its directory in Preferences."
            )
        else:
            pseudos[kind] = info
    order = [kind for kind, _ in parsed.species if kind in structure.species]
    if order != structure.species and any("(" in n for v in parsed.parameters.values() for n in v):
        notes.append(
            "ATOMIC_SPECIES lists the species in another order than ATOMIC_POSITIONS; check the "
            "indexed variables in the Expert section."
        )
    kpoints = parsed.kpoints
    if kpoints is None:
        kpoints = kpoints_for(structure, CalcOptions())
    kpoints = _tpiba_for_written_alat(kpoints, input_alat_bohr(text), structure.cell)
    calc = PwCalculation(
        structure,
        pseudos,
        kpoints,
        parsed.parameters,
        parsed.per_kind,
        hubbard=parsed.hubbard,
        qe_version=qe_version,
    )
    return calc, notes


__all__ = ["PwInputParameters", "PwReadError", "read_pw_input", "read_pw_parameters"]
