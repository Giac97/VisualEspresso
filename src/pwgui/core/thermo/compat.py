# SPDX-License-Identifier: GPL-3.0-or-later
"""Are the runs of a phase diagram comparable? (M5 WP6a, decision E4: errors, not warnings.)

Energies compare only for the same method, so a mismatch blocks the diagram. Codes are stable
(tests use them): ``thermo.settings_differ``, ``thermo.cell_differs``, ``thermo.unconverged``,
``thermo.asymmetric_slab``, ``thermo.missing_reference``, ``thermo.composition_unreachable``,
``thermo.run_missing``, ``thermo.reference_mismatch``, ``thermo.gas_elements``,
``thermo.kpoints_differ``, ``thermo.no_vibrations`` and ``thermo.gas_zero_point`` (warnings).
"""

from __future__ import annotations

from collections.abc import Mapping

from pwgui.core.qe.validate import Issue
from pwgui.core.thermo.diagram import check_ranges
from pwgui.core.thermo.gases import load_gases
from pwgui.core.thermo.phases import Phase, ReservoirSpec, System

LATERAL_TOL_ANG = 0.01
SETTINGS_KEYS = ("functional", "ecutwfc", "ecutrho", "nspin", "vdw_corr")


def _differences(a: Phase, b: Phase, ignore: tuple[str, ...] = ()) -> list[str]:
    return [k for k in SETTINGS_KEYS if k not in ignore and a.settings.get(k) != b.settings.get(k)]


def _element_differences(runs: list[Phase]) -> list[tuple[Phase, Phase, str]]:
    """(run, first run with the element, what differs) for the settings that belong to an
    element: its pseudopotential and Hubbard U. Each run is compared with the first one that
    contains the element: a clean surface says nothing about the oxygen of the others."""
    out = []
    first: dict[str, Phase] = {}
    for p in runs:
        for el in sorted(p.settings.get("pseudos", {})):
            other = first.setdefault(el, p)
            if other is p:
                continue
            if other.settings["pseudos"][el] != p.settings["pseudos"][el]:
                out.append((p, other, f"the pseudopotential of {el}"))
            ua, ub = ((q.settings.get("hubbard") or {}).get(el) for q in (other, p))
            if ua != ub:
                out.append((p, other, f"Hubbard U on {el}: {ub or 'none'}, not {ua or 'none'}"))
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
        for other in gases[r.gas].elements if r.kind == "gas" and r.gas in gases else ():
            if other != r.species and not _independent(reservoirs, other, r.species):
                issues.append(
                    Issue(
                        "error",
                        "thermo.gas_elements",
                        f"{r.gas} sets the chemical potential of {r.species} only together with "
                        f"{other}: give {other} a reservoir that does not depend on {r.species}.",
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
    for p, other_run, what in _element_differences(list(everything)):
        issues.append(
            Issue(
                "error",
                "thermo.settings_differ",
                f"{p.label} differs from {other_run.label} in {what}; energies of different "
                "methods cannot be compared.",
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
    if spec.vibrations:
        issues += _vibration_issues(system)
    if not system.phases and not system.missing:
        issues.append(Issue("error", "thermo.no_phases", "Pick at least two phases.", "phases"))
    issues.sort(key=lambda i: i.level != "error")
    return issues


def _vibration_issues(system: System) -> list[Issue]:
    """What a diagram with F_vib leaves out: solids without phonons, and the zero-point energy
    of the gas molecules (their tables start from the molecule at 0 K)."""
    solids = [system.references.get(r.species) for r in system.spec.reservoirs if r.kind == "solid"]
    runs = {q.id: q for q in [*system.phases, *system.limits, *solids] if q is not None}
    issues = []
    without = [q.label for q in runs.values() if q.phonons is None]
    if without:
        what = "No phase has" if len(without) == len(runs) else "Some phases have"
        lacking = "phonons" if len(without) == len(runs) else "no phonons"
        issues.append(
            Issue(
                "warning",
                "thermo.no_vibrations",
                f"{what} {lacking}: the vibrational free energy of {', '.join(without)} counts "
                "as zero. Run their phonons in the workflow that gives the energy.",
                "vibrations",
            )
        )
    if len(without) < len(runs):
        issues += [
            Issue(
                "warning",
                "thermo.gas_zero_point",
                f"The phases include zero-point energies but the {r.gas} reference does not: "
                "run its vibrations with the molecule's SCF, or enter its zero-point energy as "
                "the reservoir's shift.",
                f"reservoir.{r.species}",
            )
            for r in system.spec.reservoirs
            if r.kind == "gas"
            and not r.shift_ev
            and (ref := system.references.get(r.species)) is not None
            and ref.zero_point_ev is None
        ]
    return issues


def _independent(
    reservoirs: Mapping[str, ReservoirSpec],
    species: str,
    of: str,
    seen: frozenset[str] = frozenset(),
) -> bool:
    """Whether ``species`` has a reservoir whose chemical potential does not need ``of``'s."""
    r = reservoirs.get(species)
    if r is None or species == of or species in seen:
        return False
    gases = load_gases()
    if r.kind != "gas" or r.gas not in gases:
        return True
    others = [el for el in gases[r.gas].elements if el != species]
    return all(_independent(reservoirs, el, of, seen | {species}) for el in others)


def _formula(p: Phase) -> str:
    return "".join(f"{el}{n if n > 1 else ''}" for el, n in sorted(p.composition.items()))
