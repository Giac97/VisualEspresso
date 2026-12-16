# SPDX-License-Identifier: GPL-3.0-or-later
"""The dipole correction for slabs (Bengtsson, PRB 59, 12301 (1999)), as pw.x implements it.

pw.x adds a sawtooth to the bare ionic potential (``tefield``) and sets its slope from the slab's
dipole (``dipfield``). Along cell vector ``edir`` (in fractions of it) the potential rises up to
``emaxpos`` and falls back over ``eopreg``, so the drop spans [emaxpos, emaxpos + eopreg],
modulo 1 (INPUT_PW.def). That drop must lie in the vacuum, "or else unphysical forces will
result". ``eamp`` is an external field added on top, 0.001 Ha a.u. unless set: a pure dipole
correction writes ``eamp = 0``.

Without the correction, an asymmetric slab (an adsorbate on one side) has an artificial field in
the vacuum, and its two work functions are averaged into one wrong value (M3 §0: Pt(111) with O
on one side, Φ = 5.79 and 6.09 eV, read as 5.94 eV without it).

:func:`sawtooth` places the drop in the middle of the vacuum, at least :data:`MARGIN` from any
atom; ``CalcOptions.dipole_correction`` decides when (``build_pw``); ``pw_checks`` checks any
input's placement.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from pwgui.core.structure.model import Structure

#: An axis with at least this much vacuum (Å, between nuclei) makes a structure a slab.
MIN_SLAB_VACUUM = 5.0
#: Distance (Å) kept between the sawtooth's drop and any atom.
MARGIN = 1.0
#: The drop's width as a fraction of the cell vector: pw.x's default ``eopreg``, when it fits.
DROP_FRACTION = 0.1
#: The drop is never narrower than this (Å): the FFT grid must sample it.
MIN_DROP = 0.5
#: Decimals written for ``emaxpos`` and ``eopreg``.
DECIMALS = 4
#: pw.x's default ``eamp`` (Ha a.u.): an external field, unless set to 0.
DEFAULT_EAMP = 0.001

#: Variables a dipole correction sets (namelist, name). ``CalcOptions.dipole_correction``
#: writes them; Expert overrides win, as everywhere.
DIPOLE_VARIABLES = (
    ("control", "tefield"),
    ("control", "dipfield"),
    ("system", "edir"),
    ("system", "emaxpos"),
    ("system", "eopreg"),
    ("system", "eamp"),
)


@dataclass(frozen=True)
class VacuumGap:
    """The widest atom-free stretch along one cell vector, between nuclei."""

    axis: int  # 0, 1, 2
    start: float  # fractional coordinate of the atom plane below the gap, in [0, 1)
    width: float  # fraction of the cell vector
    spacing: float  # Å per unit fraction: the distance between the planes of the other vectors

    @property
    def width_ang(self) -> float:
        return self.width * self.spacing

    @property
    def middle(self) -> float:
        return (self.start + self.width / 2) % 1.0


def vacuum_gaps(structure: Structure) -> tuple[VacuumGap, VacuumGap, VacuumGap]:
    """The widest gap along each cell vector. With one atom plane along a vector, the gap is
    that vector's whole period."""
    cell = np.asarray(structure.cell, float)
    spacing = 1.0 / np.linalg.norm(np.linalg.inv(cell).T, axis=1)
    frac = np.asarray(structure.scaled_positions, float) % 1.0
    gaps = []
    for axis in range(3):
        f = np.sort(frac[:, axis])
        widths = np.diff(np.concatenate([f, [f[0] + 1.0]]))
        i = int(np.argmax(widths))
        gaps.append(VacuumGap(axis, float(f[i]), float(widths[i]), float(spacing[axis])))
    return gaps[0], gaps[1], gaps[2]


def slab_axis(structure: Structure) -> int | None:
    """The slab normal: the one cell vector with at least :data:`MIN_SLAB_VACUUM` of vacuum.
    None for bulk, and for wires and molecules (vacuum along more than one vector)."""
    axes = [g.axis for g in vacuum_gaps(structure) if g.width_ang >= MIN_SLAB_VACUUM]
    return axes[0] if len(axes) == 1 else None


def sides_differ(structure: Structure) -> bool:
    """Whether a slab's two surfaces differ (no symmetry maps its normal onto minus itself);
    False for anything that is not a slab."""
    from pwgui.core.structure.surface import is_symmetric_slab

    axis = slab_axis(structure)
    return axis is not None and not is_symmetric_slab(structure, axis=axis)


@dataclass(frozen=True)
class Sawtooth:
    axis: int  # 0, 1, 2; pw.x's edir is axis + 1
    emaxpos: float
    eopreg: float
    eamp: float = 0.0

    @property
    def edir(self) -> int:
        return self.axis + 1

    def parameters(self) -> dict[str, dict[str, Any]]:
        return {
            "control": {"tefield": True, "dipfield": True},
            "system": {
                "edir": self.edir,
                "emaxpos": self.emaxpos,
                "eopreg": self.eopreg,
                "eamp": self.eamp,
            },
        }


def drop_distance(structure: Structure, saw: Sawtooth) -> float:
    """The distance (Å) from the drop region to the nearest atom plane; 0 when an atom is
    inside it."""
    gap = vacuum_gaps(structure)[saw.axis]
    frac = np.asarray(structure.scaled_positions, float)[:, saw.axis] % 1.0
    # distance of each atom above the drop's start, modulo the period
    above = (frac - saw.emaxpos) % 1.0
    inside = above <= saw.eopreg + 1e-9
    if inside.any():
        return 0.0
    below_end = np.min(above - saw.eopreg)  # atoms past the drop's end
    before_start = np.min(1.0 - above)  # atoms before the drop's start
    return float(min(below_end, before_start) * gap.spacing)


def sawtooth(structure: Structure) -> Sawtooth | None:
    """The sawtooth for a dipole correction: the drop centred in the slab's vacuum, as wide as
    pw.x's default (a tenth of the cell vector) unless that would come within
    :data:`MARGIN` of an atom. None for anything that is not a slab, or a vacuum too thin."""
    axis = slab_axis(structure)
    if axis is None:
        return None
    gap = vacuum_gaps(structure)[axis]
    room = gap.width_ang - 2 * MARGIN
    if room < MIN_DROP:
        return None
    eopreg = min(DROP_FRACTION, room / gap.spacing)
    eopreg = np.floor(eopreg * 10**DECIMALS) / 10**DECIMALS
    emaxpos = round((gap.middle - eopreg / 2) % 1.0, DECIMALS) % 1.0
    if emaxpos <= 0.0:
        emaxpos = 10.0**-DECIMALS  # pw.x wants 0 < emaxpos < 1
    saw = Sawtooth(axis, float(emaxpos), float(eopreg))
    if drop_distance(structure, saw) < MARGIN - 10.0**-DECIMALS * gap.spacing:
        return None  # rounding cannot do this with a gap this wide; defensive
    return saw


def sawtooth_from(parameters: Mapping[str, Mapping[str, Any]]) -> Sawtooth | None:
    """The sawtooth a pw.x input asks for (``tefield`` and ``dipfield`` on, ``edir`` set),
    with pw.x's defaults for what is not set."""
    control = {k.lower(): v for k, v in parameters.get("control", {}).items()}
    system = {k.lower(): v for k, v in parameters.get("system", {}).items()}
    if not (control.get("tefield") is True and control.get("dipfield") is True):
        return None
    edir = system.get("edir")
    if not isinstance(edir, int) or edir not in (1, 2, 3):
        return None
    return Sawtooth(
        edir - 1,
        float(system.get("emaxpos", 0.5)),
        float(system.get("eopreg", 0.1)),
        float(system.get("eamp", DEFAULT_EAMP)),
    )


__all__ = [
    "DIPOLE_VARIABLES",
    "MARGIN",
    "MIN_SLAB_VACUUM",
    "Sawtooth",
    "VacuumGap",
    "drop_distance",
    "sawtooth",
    "sawtooth_from",
    "sides_differ",
    "slab_axis",
    "vacuum_gaps",
]
