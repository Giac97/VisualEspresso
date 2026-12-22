# SPDX-License-Identifier: GPL-3.0-or-later
"""Are the runs of a phase diagram comparable? (M5 WP6a, decision E4: errors, not warnings.)

Energies compare only for the same method, so a mismatch blocks the diagram. Codes are stable
(tests use them): ``thermo.settings_differ``, ``thermo.cell_differs``, ``thermo.unconverged``,
``thermo.asymmetric_slab``, ``thermo.missing_reference``, ``thermo.composition_unreachable``,
``thermo.run_missing``, ``thermo.reference_mismatch``, ``thermo.kpoints_differ`` (warning).
"""

from __future__ import annotations

from pwgui.core.qe.validate import Issue
from pwgui.core.thermo.diagram import check_ranges
from pwgui.core.thermo.gases import load_gases
from pwgui.core.thermo.phases import Phase, System

LATERAL_TOL_ANG = 0.01
SETTINGS_KEYS = ("functional", "ecutwfc", "ecutrho", "nspin", "vdw_corr", "hubbard")


def _differences(a: Phase, b: Phase, ignore: tuple[str, ...] = ()) -> list[str]:
    out = [k for k in SETTINGS_KEYS if k not in ignore and a.settings.get(k) != b.settings.get(k)]
    pa, pb = a.settings.get("pseudos", {}), b.settings.get("pseudos", {})
    out += [f"pseudopotential of {el}" for el in sorted(set(pa) & set(pb)) if pa[el] != pb[el]]
    return out


def _same_lateral(a: Phase, b: Phase) -> bool:
    return all(
        abs(x - y) <= LATERAL_TOL_ANG * max(1.0, abs(x))
        for x, y in zip(a.lateral, b.lateral, strict=True)
    )


def check(system: System) -> list[Issue]:
    """Every problem with the diagram, errors first. No errors: ``evaluate`` may run."""
    issues: list[Issue] = list(check_ranges(system))
    spec = system.spec
    for rid, why in system.missing:
        issues.append(Issue("error", "thermo.run_missing", why, rid))
    reservoirs = {r.species: r for r in spec.reservoirs}
    gases = load_gases()
    for r in spec.reservoirs:
        where = f"reservoir.{r.species}"
        ref = system.references.get(r.species)
        if r.reference is None or (
            ref is None and not any(i == r.reference for i, _ in system.missing)
        ):
            issues.append(
                Issue(
                    "error",
                    "thermo.missing_reference",
                    f"The {r.species} reservoir needs a finished reference run.",
                    where,
                )
            )
        if ref is not None and r.kind == "gas" and r.gas in gases:
            if dict(ref.composition) != gases[r.gas].elements:
                issues.append(
                    Issue(
                        "error",
                        "thermo.reference_mismatch",
                        f"The reference run is {_formula(ref)}, not {r.gas}.",
                        where,
                    )
                )
        elif ref is not None and r.kind != "gas" and set(ref.composition) != {r.species}:
            issues.append(
                Issue(
                    "error",
                    "thermo.reference_mismatch",
                    f"The reference run for {r.species} must be the pure element "
                    f"(it is {_formula(ref)}).",
                    where,
                )
            )
    members = [*system.phases, *system.limits]
    for p in system.phases:
        for el in p.composition:
            if el not in reservoirs:
                issues.append(
                    Issue(
                        "error",
                        "thermo.composition_unreachable",
                        f"{p.label} contains {el}, which has no reservoir.",
                        p.id,
                    )
                )
    for p in {q.id: q for q in [*members, *system.references.values()]}.values():
        if not p.converged:
            issues.append(
                Issue(
                    "error",
                    "thermo.unconverged",
                    f"{p.label} did not finish converged (status {p.status}).",
                    p.id,
                )
            )
    everything = {q.id: q for q in [*members, *system.references.values()]}.values()
    first = next(iter(everything), None)
    refs = {q.id for q in system.references.values()}
    phase_ids = {q.id for q in members}
    for p in everything:
        if first is not None and p is not first:
            is_reference = p.id in refs and p.id not in phase_ids
            # a gas reference may be spin-polarized (O₂) while the slabs are not: a warning
            diff = _differences(first, p, ("nspin",) if is_reference else ())
            if is_reference and first.settings.get("nspin") != p.settings.get("nspin"):
                issues.append(
                    Issue(
                        "warning",
                        "thermo.spin_differs",
                        f"{p.label} is run with nspin = {p.settings.get('nspin')} but "
                        f"{first.label} with {first.settings.get('nspin')}.",
                        p.id,
                    )
                )
            if diff:
                issues.append(
                    Issue(
                        "error",
                        "thermo.settings_differ",
                        f"{p.label} differs from {first.label} in {', '.join(diff)}; "
                        "energies of different methods cannot be compared.",
                        p.id,
                    )
                )
    slabs = [p for p in system.phases if p.surfaces > 0]
    for p in slabs:
        if not _same_lateral(slabs[0], p):
            issues.append(
                Issue(
                    "error",
                    "thermo.cell_differs",
                    f"{p.label} has a different lateral cell than {slabs[0].label}; "
                    "surface energies need the same cell.",
                    p.id,
                )
            )
        if p.surfaces == 2 and p.slab_symmetric is False:
            issues.append(
                Issue(
                    "error",
                    "thermo.asymmetric_slab",
                    f"{p.label} has two different surfaces, so γ is ill-defined; "
                    "use one surface with a dipole correction.",
                    p.id,
                )
            )
        if p.surfaces == 1 and not p.dipole_correction:
            issues.append(
                Issue(
                    "error",
                    "thermo.asymmetric_slab",
                    f"{p.label} counts one surface but its run has no dipole correction.",
                    p.id,
                )
            )
        if slabs[0].kpoints != p.kpoints:
            issues.append(
                Issue(
                    "warning",
                    "thermo.kpoints_differ",
                    f"{p.label} uses a different k-point mesh than {slabs[0].label}.",
                    p.id,
                )
            )
    if not system.phases and not system.missing:
        issues.append(Issue("error", "thermo.no_phases", "Pick at least two phases.", "phases"))
    issues.sort(key=lambda i: i.level != "error")
    return issues


def _formula(p: Phase) -> str:
    return "".join(f"{el}{n if n > 1 else ''}" for el, n in sorted(p.composition.items()))
