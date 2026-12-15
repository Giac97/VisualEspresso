# SPDX-License-Identifier: GPL-3.0-or-later
"""pw.x input facts shared by the GUI and (from M0 WP6) the input writer and validator."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

#: Variables the writer computes (lower case). Users must not set them: PWGui writes cells with
#: ``ibrav=0`` + ``CELL_PARAMETERS``, so the ibrav-based cell descriptions are excluded too.
MANAGED_VARIABLES = frozenset(
    {"ibrav", "nat", "ntyp", "pseudo_dir", "celldm", "a", "b", "c", "cosab", "cosac", "cosbc"}
)

#: calculation types for which pw.x reads &IONS / &CELL
IONS_CALCULATIONS = frozenset({"relax", "md", "vc-relax", "vc-md"})
CELL_CALCULATIONS = frozenset({"vc-relax", "vc-md"})


def is_managed(name: str) -> bool:
    """True for variables computed by PWGui (``celldm(1)`` counts as ``celldm``)."""
    return name.split("(", 1)[0].strip().lower() in MANAGED_VARIABLES


def namelists_read(parameters: Mapping[str, Mapping[str, Any]]) -> tuple[str, ...]:
    """Namelists pw.x reads for these parameters, in input order (upper case).

    &CONTROL, &SYSTEM and &ELECTRONS always; &IONS and &CELL depending on ``calculation``;
    &FCP and &RISM when ``lfcp`` / ``trism`` are enabled in &CONTROL.
    """
    control = {k.lower(): v for k, v in parameters.get("control", {}).items()}
    calculation = str(control.get("calculation", "scf")).strip("'\"").lower()
    names = ["CONTROL", "SYSTEM", "ELECTRONS"]
    if calculation in IONS_CALCULATIONS:
        names.append("IONS")
    if calculation in CELL_CALCULATIONS:
        names.append("CELL")
    if control.get("lfcp") is True:
        names.append("FCP")
    if control.get("trism") is True:
        names.append("RISM")
    return tuple(names)
