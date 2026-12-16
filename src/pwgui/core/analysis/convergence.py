# SPDX-License-Identifier: GPL-3.0-or-later
"""Convergence scans (M5 WP2): how far each run of a scan is from the best-converged one, and
the cheapest value whose energy, pressure and forces stay within the precision level's
thresholds (decision D6).

A scan is a list of :class:`ScanPoint`, one per value of one parameter (``ecutwfc``, a dual
``ecutrho``/``ecutwfc``, or a k-spacing). The most converged run (highest cutoff, smallest
spacing) is the reference. The suggestion is the least converged value from which every more
converged run is within the thresholds of the reference: a value whose neighbours above still
move is not suggested. Pure functions: the runs' results are read elsewhere.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pwgui.core.qe.options import PrecisionName, ScanParameter


@dataclass(frozen=True)
class Thresholds:
    """How close to the reference a converged run is."""

    energy_mev_per_atom: float
    pressure_gpa: float
    force_mev_ang: float


#: decision D6 (M5): per precision level
THRESHOLDS: Mapping[PrecisionName, Thresholds] = {
    "low": Thresholds(5.0, 1.0, 25.0),
    "normal": Thresholds(1.0, 0.5, 10.0),
    "high": Thresholds(0.5, 0.2, 5.0),
    "accurate": Thresholds(0.1, 0.1, 2.0),
}


@dataclass(frozen=True)
class ScanPoint:
    """One run of a scan: the scanned value, a label for tables (a k-mesh, …), and its
    results. ``max_force_ev_ang`` is None when the run has no forces."""

    step: str
    value: float
    label: str
    energy_ev_per_atom: float
    pressure_gpa: float | None = None
    max_force_ev_ang: float | None = None


@dataclass(frozen=True)
class PointDelta:
    """A run's distance from the reference (absolute values; None when not computed)."""

    point: ScanPoint
    energy_mev_per_atom: float
    pressure_gpa: float | None
    force_mev_ang: float | None
    within: bool


@dataclass(frozen=True)
class ScanResult:
    """A finished scan. ``deltas`` run from the least to the most converged value.
    ``suggested`` is None when the scan has fewer than two runs. ``converged`` is False when
    only the reference itself meets the thresholds: the scan must go further."""

    parameter: ScanParameter
    thresholds: Thresholds
    deltas: tuple[PointDelta, ...]
    reference: ScanPoint
    suggested: ScanPoint | None
    converged: bool
    message: str


def _more_converged_last(parameter: ScanParameter, points: Sequence[ScanPoint]) -> list[ScanPoint]:
    # cutoffs and duals: higher is better; k-spacing: smaller is better
    reverse = parameter == "kspacing"
    return sorted(points, key=lambda p: p.value, reverse=reverse)


def _what(parameter: ScanParameter, point: ScanPoint) -> str:
    if parameter == "kspacing":
        return f"k-spacing {point.value:g} Å⁻¹ ({point.label})"
    if parameter == "ecutrho":
        return f"dual {point.value:g} ({point.label})"
    return f"ecutwfc {point.value:g} Ry"


def analyze_scan(
    parameter: ScanParameter, points: Sequence[ScanPoint], thresholds: Thresholds
) -> ScanResult:
    """The deltas of ``points`` from the most converged one, and the suggested value. Raises
    ValueError for an empty scan or two runs with the same value."""
    if not points:
        raise ValueError(f"The {parameter} scan has no finished runs.")
    ordered = _more_converged_last(parameter, points)
    if len({p.value for p in ordered}) != len(ordered):
        raise ValueError(f"The {parameter} scan has two runs with the same value.")
    ref = ordered[-1]
    # Forces count only when some run has them above the threshold. Below it they are noise
    # (a symmetric cell's are 0 up to SCF accuracy), and two max forces in [0, threshold)
    # differ by less than the threshold anyway.
    forces = any(
        p.max_force_ev_ang is not None and p.max_force_ev_ang * 1000 > thresholds.force_mev_ang
        for p in ordered
    )
    deltas: list[PointDelta] = []
    for p in ordered:
        de = abs(p.energy_ev_per_atom - ref.energy_ev_per_atom) * 1000
        dp = (
            abs(p.pressure_gpa - ref.pressure_gpa)
            if p.pressure_gpa is not None and ref.pressure_gpa is not None
            else None
        )
        df = (
            abs(p.max_force_ev_ang - ref.max_force_ev_ang) * 1000
            if forces and p.max_force_ev_ang is not None and ref.max_force_ev_ang is not None
            else None
        )
        within = (
            de <= thresholds.energy_mev_per_atom
            and (dp is None or dp <= thresholds.pressure_gpa)
            and (df is None or df <= thresholds.force_mev_ang)
        )
        deltas.append(PointDelta(p, de, dp, df, within))
    if len(ordered) < 2:
        return ScanResult(
            parameter, thresholds, tuple(deltas), ref, None, False,
            "One run only: a scan needs at least two values.",
        )  # fmt: skip
    # the least converged run from which every run above is within the thresholds
    first = len(deltas) - 1
    while first > 0 and deltas[first - 1].within:
        first -= 1
    suggested = ordered[first]
    if first == len(deltas) - 1:
        message = (
            f"Not converged within the scan: only the reference ({_what(parameter, ref)}) "
            "meets the thresholds. Extend the scan to "
            + ("smaller spacings." if parameter == "kspacing" else "higher values.")
        )
        return ScanResult(parameter, thresholds, tuple(deltas), ref, suggested, False, message)
    message = (
        f"Suggested: {_what(parameter, suggested)}, within "
        f"{thresholds.energy_mev_per_atom:g} meV/atom, {thresholds.pressure_gpa:g} GPa"
        + (f" and {thresholds.force_mev_ang:g} meV/Å" if forces else "")
        + f" of {_what(parameter, ref)}."
    )
    return ScanResult(parameter, thresholds, tuple(deltas), ref, suggested, True, message)


__all__ = [
    "THRESHOLDS",
    "PointDelta",
    "ScanPoint",
    "ScanResult",
    "Thresholds",
    "analyze_scan",
]
