# SPDX-License-Identifier: GPL-3.0-or-later
"""pw.x Bravais lattices (``ibrav``): a port of QE's ``latgen_lib`` and ``abc2celldm``
(``Modules/latgen.f90``), and the rewrite of an ``ibrav ≠ 0`` input into the equivalent
``ibrav = 0`` one (``CELL_PARAMETERS angstrom``), which is what ASE and PWGui's writer use.

The lattice vectors are QE's own choice of axes for each ``ibrav`` (all right-handed), so a
rewritten input describes exactly the cell pw.x would build. ``celldm(1)`` (alat) is in bohr;
``A``, ``B``, ``C`` are in Å with ``cosAB``, ``cosAC``, ``cosBC``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.fortran import parse_value
from pwgui.errors import PwguiError
from pwgui.units import BOHR_ANG

#: ibrav values pw.x accepts (QE 7.5)
IBRAVS = frozenset({0, 1, 2, 3, -3, 4, 5, -5, 6, 7, 8, 9, -9, 91, 10, 11, 12, -12, 13, -13, 14})
#: QE's own rounded constants (latgen.f90), so vectors match pw.x's to the last digit
_SR2 = 1.414213562373
_SR3 = 1.732050807569
_ABC = ("a", "b", "c", "cosab", "cosac", "cosbc")
_CARDS = (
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
)
_CARD = re.compile(r"^\s*(" + "|".join(_CARDS) + r")\b\s*[{(]?\s*([\w-]*)", re.IGNORECASE)
_ASSIGN = re.compile(
    r"([A-Za-z_]\w*(?:\s*\(\s*\d+\s*\))?)\s*=\s*('(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|[^,\s/]+)"
)


class LatticeError(PwguiError):
    """An ``ibrav``/``celldm`` combination pw.x would refuse (QE's latgen messages)."""


def latgen(ibrav: int, celldm: Sequence[float]) -> NDArray[np.float64]:
    """Lattice vectors (rows, bohr) of Bravais lattice ``ibrav`` with ``celldm(1..6)``."""
    c = [float(x) for x in celldm] + [0.0] * (6 - len(celldm))
    a = c[0]
    if ibrav not in IBRAVS or ibrav == 0:
        raise LatticeError(f"ibrav = {ibrav} is not a Bravais lattice pw.x knows.")
    if a <= 0:
        raise LatticeError(f"ibrav = {ibrav} needs celldm(1) > 0 (or A > 0).")

    def need(i: int, ok: bool) -> None:
        if not ok:
            raise LatticeError(f"celldm({i}) = {c[i - 1]:g} is not valid for ibrav = {ibrav}.")

    a1, a2, a3 = np.zeros(3), np.zeros(3), np.zeros(3)
    if ibrav == 1:
        a1[0], a2[1], a3[2] = a, a, a
    elif ibrav == 2:
        t = a / 2
        a1[:] = (-t, 0, t)
        a2[:] = (0, t, t)
        a3[:] = (-t, t, 0)
    elif abs(ibrav) == 3:
        t = a / 2
        a1[:] = a2[:] = a3[:] = t
        if ibrav < 0:
            a1[0], a2[1], a3[2] = -t, -t, -t
        else:
            a2[0], a3[0], a3[1] = -t, -t, -t
    elif ibrav == 4:
        need(3, c[2] > 0)
        a1[0] = a
        a2[0], a2[1] = -a / 2, a * _SR3 / 2
        a3[2] = a * c[2]
    elif abs(ibrav) == 5:
        need(4, -0.5 < c[3] < 1.0)
        term1 = math.sqrt(1 + 2 * c[3])
        term2 = math.sqrt(1 - c[3])
        if ibrav == 5:
            a2[1] = _SR2 * a * term2 / _SR3
            a2[2] = a * term1 / _SR3
            a1[0] = a * term2 / _SR2
            a1[1] = -a1[0] / _SR3
            a1[2] = a2[2]
            a3[:] = (-a1[0], a1[1], a2[2])
        else:
            x = a * (term1 - 2 * term2) / 3
            y = a * (term1 + term2) / 3
            a1[:] = (x, y, y)
            a2[:] = (y, x, y)
            a3[:] = (y, y, x)
    elif ibrav == 6:
        need(3, c[2] > 0)
        a1[0], a2[1], a3[2] = a, a, a * c[2]
    elif ibrav == 7:
        need(3, c[2] > 0)
        h, z = a / 2, c[2] * a / 2
        a2[:] = (h, h, z)
        a1[:] = (h, -h, z)
        a3[:] = (-h, -h, z)
    elif ibrav == 8:
        need(2, c[1] > 0)
        need(3, c[2] > 0)
        a1[0], a2[1], a3[2] = a, a * c[1], a * c[2]
    elif abs(ibrav) == 9:
        need(2, c[1] > 0)
        need(3, c[2] > 0)
        h = a / 2
        if ibrav == 9:
            a1[0], a1[1] = h, h * c[1]
            a2[0], a2[1] = -h, h * c[1]
        else:
            a1[0], a1[1] = h, -h * c[1]
            a2[0], a2[1] = h, h * c[1]
        a3[2] = a * c[2]
    elif ibrav == 91:
        need(2, c[1] > 0)
        need(3, c[2] > 0)
        a1[0] = a
        a2[1], a2[2] = a * c[1] / 2, -a * c[2] / 2
        a3[1], a3[2] = a2[1], -a2[2]
    elif ibrav == 10:
        need(2, c[1] > 0)
        need(3, c[2] > 0)
        h = a / 2
        a2[0], a2[1] = h, h * c[1]
        a1[0], a1[2] = h, h * c[2]
        a3[1], a3[2] = h * c[1], h * c[2]
    elif ibrav == 11:
        need(2, c[1] > 0)
        need(3, c[2] > 0)
        h = a / 2
        a1[:] = (h, h * c[1], h * c[2])
        a2[:] = (-h, h * c[1], h * c[2])
        a3[:] = (-h, -h * c[1], h * c[2])
    elif ibrav == 12:
        need(2, c[1] > 0)
        need(3, c[2] > 0)
        need(4, abs(c[3]) < 1)
        sen = math.sqrt(1 - c[3] ** 2)
        a1[0] = a
        a2[0], a2[1] = a * c[1] * c[3], a * c[1] * sen
        a3[2] = a * c[2]
    elif ibrav == -12:
        need(2, c[1] > 0)
        need(3, c[2] > 0)
        need(5, abs(c[4]) < 1)
        sen = math.sqrt(1 - c[4] ** 2)
        a1[0] = a
        a2[1] = a * c[1]
        a3[0], a3[2] = a * c[2] * c[4], a * c[2] * sen
    elif ibrav == 13:
        need(2, c[1] > 0)
        need(3, c[2] > 0)
        need(4, abs(c[3]) < 1)
        sen = math.sqrt(1 - c[3] ** 2)
        a1[0], a1[2] = a / 2, -a / 2 * c[2]
        a2[0], a2[1] = a * c[1] * c[3], a * c[1] * sen
        a3[0], a3[2] = a1[0], -a1[2]
    elif ibrav == -13:
        need(2, c[1] > 0)
        need(3, c[2] > 0)
        need(5, abs(c[4]) < 1)
        sen = math.sqrt(1 - c[4] ** 2)
        a1[0], a1[1] = a / 2, a / 2 * c[1]
        a2[0], a2[1] = -a1[0], a1[1]
        a3[0], a3[2] = a * c[2] * c[4], a * c[2] * sen
    elif ibrav == 14:
        need(2, c[1] > 0)
        need(3, c[2] > 0)
        for i in (4, 5, 6):
            need(i, abs(c[i - 1]) < 1)
        singam = math.sqrt(1 - c[5] ** 2)
        term = 1 + 2 * c[3] * c[4] * c[5] - c[3] ** 2 - c[4] ** 2 - c[5] ** 2
        if term < 0:
            raise LatticeError(
                "celldm(4..6) (the cosines of α, β, γ) do not make a triclinic cell."
            )
        term = math.sqrt(term / (1 - c[5] ** 2))
        a1[0] = a
        a2[0], a2[1] = a * c[1] * c[5], a * c[1] * singam
        a3[0] = a * c[2] * c[4]
        a3[1] = a * c[2] * (c[3] - c[4] * c[5]) / singam
        a3[2] = a * c[2] * term
    return np.array([a1, a2, a3])


def abc_to_celldm(ibrav: int, abc: Mapping[str, float]) -> list[float]:
    """celldm(1..6) from ``A``, ``B``, ``C`` (Å) and the cosines, as QE's ``abc2celldm``."""
    a = float(abc.get("a", 0.0))
    b, c = float(abc.get("b", 0.0)), float(abc.get("c", 0.0))
    cosab, cosac, cosbc = (float(abc.get(k, 0.0)) for k in ("cosab", "cosac", "cosbc"))
    if a <= 0:
        raise LatticeError("A (the lattice parameter in Å) must be positive.")
    celldm = [a / BOHR_ANG, b / a, c / a, 0.0, 0.0, 0.0]
    if ibrav in (14, 0):
        celldm[3:] = [cosbc, cosac, cosab]
    elif ibrav in (-12, -13):
        celldm[4] = cosac
    elif ibrav in (5, -5, 12, 13):
        celldm[3] = cosab
    return celldm


def celldm_of(system: Mapping[str, Any]) -> list[float] | None:
    """celldm(1..6) from &SYSTEM values (``celldm(i)`` or ``A``…``cosBC``), None if neither.

    ``system`` maps lower-case names (``celldm(1)``, ``a``, ``cosab``) to numbers."""
    celldm = [0.0] * 6
    has_celldm = False
    for name, value in system.items():
        match = re.fullmatch(r"celldm\s*\(\s*([1-6])\s*\)", name)
        if match:
            celldm[int(match.group(1)) - 1] = float(value)
            has_celldm = True
    abc = {k: float(system[k]) for k in _ABC if k in system}
    if has_celldm and abc:
        raise LatticeError(
            "Both celldm and A, B, C, cosAB, cosAC, cosBC are given; pw.x accepts only one."
        )
    if abc:
        return abc_to_celldm(int(system.get("ibrav", 0)), abc)
    return celldm if has_celldm else None


# ------------------------------------------------------------------ input rewrite
def _strip(line: str) -> str:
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


def _end(code: str) -> int:
    """Index of the namelist-closing ``/`` outside quotes, or -1."""
    quote = ""
    for i, ch in enumerate(code):
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
        elif ch == "/":
            return i
    return -1


def _system_values(lines: Sequence[str]) -> dict[str, Any]:
    """&SYSTEM assignments (lower-case names, values parsed) of a pw.x input."""
    values: dict[str, Any] = {}
    inside = False
    for raw in lines:
        line = _strip(raw)
        rest = line
        if not inside:
            match = re.match(r"\s*&system\b", line, re.IGNORECASE)
            if not match:
                continue
            inside, rest = True, line[match.end() :]
        end = _end(rest)
        body = rest if end < 0 else rest[:end]
        for m in _ASSIGN.finditer(body):
            name = re.sub(r"\s+", "", m.group(1)).lower()
            try:
                values[name] = parse_value(m.group(2))
            except ValueError:
                values[name] = m.group(2)
        if end >= 0:
            break
    return values


def input_ibrav(text: str) -> int:
    """The ``ibrav`` of a pw.x input (0 when it is not given; pw.x requires it)."""
    value = _system_values(text.splitlines()).get("ibrav", 0)
    try:
        return int(value)
    except (TypeError, ValueError):
        raise LatticeError(f"ibrav = {value!r} is not an integer.") from None


def input_alat_bohr(text: str) -> float | None:
    """alat (bohr) as pw.x defines it for this input: celldm(1) or A; None if neither (then pw.x
    takes |a1| of CELL_PARAMETERS)."""
    celldm = celldm_of(_system_values(text.splitlines()))
    return celldm[0] if celldm else None


def _fmt(x: float) -> str:
    return f"{x + 0.0:.12f}"


def to_ibrav0(text: str) -> str:
    """The same pw.x input with ``ibrav = 0``: the cell as ``CELL_PARAMETERS angstrom`` and
    ``alat``/``bohr`` positions in Å; everything else unchanged. Inputs that already have
    ``ibrav = 0`` are returned as they are."""
    lines = text.splitlines()
    system = _system_values(lines)
    ibrav = input_ibrav(text)
    if ibrav == 0:
        return text
    celldm = celldm_of(system)
    if celldm is None:
        raise LatticeError(f"ibrav = {ibrav} needs celldm(1) or A to set the lattice parameter.")
    cell_ang = latgen(ibrav, celldm) * BOHR_ANG
    alat_ang = celldm[0] * BOHR_ANG
    managed = r"ibrav|celldm\s*\(\s*\d\s*\)|a|b|c|cosab|cosac|cosbc"
    drop = re.compile(r"\b(?:" + managed + r")\s*=\s*('(?:[^']|'')*'|[^,\s/]+)\s*,?", re.IGNORECASE)
    out: list[str] = []
    in_system = False
    card = ""
    positions_scale = 1.0
    for raw in lines:
        line = raw
        stripped = _strip(raw).strip()
        if not in_system and re.match(r"&system\b", stripped, re.IGNORECASE):
            in_system = True
            head = re.match(r"(\s*&system\b)(.*)", raw, re.IGNORECASE)
            assert head is not None
            out.append("&SYSTEM")
            out.append("  ibrav = 0")
            line = head.group(2)
            stripped = _strip(line).strip()
            if not stripped:
                continue
        if in_system:
            code, comment = _strip(line), line[len(_strip(line)) :]
            code = drop.sub("", code)
            if _end(code) >= 0:
                in_system = False
            if code.strip() or comment.strip():
                out.append(code.rstrip() + (f" {comment.strip()}" if comment.strip() else ""))
            continue
        match = _CARD.match(stripped)
        if match and stripped[: len(match.group(1))].upper() == match.group(1).upper():
            card = match.group(1).upper()
            option = match.group(2).lower()
            if card == "CELL_PARAMETERS":
                continue  # pw.x ignores it for ibrav ≠ 0; the computed cell replaces it
            if card == "ATOMIC_POSITIONS":
                if option == "crystal_sg":
                    raise LatticeError(
                        "ATOMIC_POSITIONS crystal_sg (space-group positions) is not supported."
                    )
                scale = {"alat": alat_ang, "": alat_ang, "bohr": BOHR_ANG}.get(option)
                if scale is not None:
                    card = "POSITIONS_TO_ANG"
                    positions_scale = scale
                    out.append("ATOMIC_POSITIONS angstrom")
                    continue
            out.append(raw)
            continue
        if card == "CELL_PARAMETERS":
            continue
        if card == "POSITIONS_TO_ANG" and stripped:
            fields = stripped.split()
            xyz = [
                float(v.replace("d", "e").replace("D", "e")) * positions_scale for v in fields[1:4]
            ]
            out.append("  " + " ".join([fields[0], *map(_fmt, xyz), *fields[4:]]))
            continue
        out.append(raw)
    out.append("CELL_PARAMETERS angstrom")
    out.extend("  " + " ".join(map(_fmt, row)) for row in cell_ang)
    return "\n".join(out) + "\n"


__all__ = [
    "IBRAVS",
    "LatticeError",
    "abc_to_celldm",
    "celldm_of",
    "input_alat_bohr",
    "input_ibrav",
    "latgen",
    "to_ibrav0",
]
