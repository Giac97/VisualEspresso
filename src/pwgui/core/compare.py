# SPDX-License-Identifier: GPL-3.0-or-later
"""The runs of a project side by side (M7 WP2).

:func:`load_runs` reads one :class:`Run` per calculation or workflow from the stored results: no
output is parsed again. A custom flow has one for each of its calculations, with the properties
below it. :func:`compare` adds what depends on the other runs of the table: the
energy relative to the lowest of the same composition, and the formation energy from the
pure elements that are among them. Both compare runs of one method only (functional, cutoffs,
pseudopotentials, Hubbard U); where the methods differ the value is left out and a note says why.
"""

from __future__ import annotations

import csv
import dataclasses
import io
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pwgui.core.qe.kpoints import effective_spacing
from pwgui.core.structure.model import Structure
from pwgui.core.thermo.phases import method_settings
from pwgui.errors import PwguiError

if TYPE_CHECKING:
    from pwgui.core.project.store import CalculationRecord, Project, WorkflowRecord

Value = float | str
ROOM_K = 300.0


@dataclass(frozen=True)
class Quantity:
    key: str
    label: str
    unit: str = ""
    decimals: int = 4
    group: str = "Results"
    default: bool = False  # shown unless the user chooses columns

    @property
    def title(self) -> str:
        return f"{self.label} ({self.unit})" if self.unit else self.label


def _q(group: str, *rows: tuple[Any, ...]) -> list[Quantity]:
    return [
        Quantity(key, label, unit, decimals, group, default)
        for key, label, unit, decimals, default in rows
    ]


QUANTITIES: dict[str, Quantity] = {
    q.key: q
    for q in [
        *_q(
            "Energy",
            ("energy_ev", "Total energy", "eV", 6, False),
            ("energy_atom_ev", "Energy per atom", "eV", 5, True),
            ("relative_ev", "ΔE per atom", "eV", 4, True),
            ("formation_ev", "Formation energy per atom", "eV", 4, True),
        ),
        *_q(
            "Structure",
            ("nat", "Atoms", "", 0, True),
            ("volume_atom", "Volume per atom", "Å³", 3, True),
            ("density", "Density", "g/cm³", 3, False),
            ("a", "a", "Å", 4, False),
            ("b", "b", "Å", 4, False),
            ("c", "c", "Å", 4, False),
            ("alpha", "α", "°", 2, False),
            ("beta", "β", "°", 2, False),
            ("gamma", "γ", "°", 2, False),
        ),
        *_q(
            "pw.x",
            ("gap_ev", "Gap on the k-mesh", "eV", 3, True),
            ("fermi_ev", "Fermi energy", "eV", 4, False),
            ("max_force", "Largest force", "eV/Å", 4, True),
            ("pressure_gpa", "Pressure", "GPa", 2, True),
            ("magnetization", "Magnetization", "μB/cell", 3, True),
            ("abs_magnetization", "Absolute magnetization", "μB/cell", 3, False),
            ("ionic_steps", "Ionic steps", "", 0, False),
            ("wall_s", "Wall time", "s", 0, False),
        ),
        *_q(
            "Properties",
            ("path_gap_ev", "Gap along the path", "eV", 3, True),
            ("path_direct_gap_ev", "Direct gap along the path", "eV", 3, False),
            ("work_function_ev", "Work function", "eV", 3, True),
            ("solvation_ev", "Solvation energy", "eV", 4, True),
            ("phonon_min", "Lowest phonon", "cm⁻¹", 1, True),
            ("phonon_max", "Highest phonon", "cm⁻¹", 1, False),
            ("zero_point_ev", "Zero-point energy", "eV", 4, False),
            ("barrier_ev", "Barrier", "eV", 3, True),
            ("reaction_ev", "Reaction energy", "eV", 3, True),
            ("gw_gap_ev", "GW gap", "eV", 3, True),
            ("gw_direct_gap_ev", "GW direct gap", "eV", 3, False),
            ("exciton_ev", "Lowest bright exciton", "eV", 3, True),
            ("mobility_electrons", "Electron mobility near 300 K", "cm²/Vs", 1, True),
            ("mobility_holes", "Hole mobility near 300 K", "cm²/Vs", 1, True),
            ("lambda", "Electron–phonon λ", "", 3, True),
            ("tc_k", "Allen–Dynes Tc", "K", 2, True),
            ("wannier_spread", "Wannier spread", "Å²", 3, False),
        ),
        *_q(
            "Settings",
            ("functional", "Functional", "", 0, False),
            ("ecutwfc", "ecutwfc", "Ry", 0, True),
            ("ecutrho", "ecutrho", "Ry", 0, False),
            ("kpoints", "k-points", "", 0, True),
            ("kspacing", "k-spacing", "1/Å", 3, False),
            ("smearing", "Occupations", "", 0, False),
            ("nspin", "Spin channels", "", 0, False),
            ("hubbard", "Hubbard U", "", 0, False),
        ),
    ]
}  # fmt: skip

#: values that come from the other runs of the table
DERIVED = ("relative_ev", "formation_ev")

#: analysis kind → {key of the stored analysis: quantity}
_ANALYSIS: dict[str, dict[str, str]] = {
    "bands": {"gap_ev": "path_gap_ev", "direct_gap_ev": "path_direct_gap_ev"},
    "work_function": {"work_function_ev": "work_function_ev"},
    "phonons": {"min_cm1": "phonon_min", "max_cm1": "phonon_max"},
    "phonon_dos": {"zero_point_ev": "zero_point_ev"},
    "vibrations": {
        "min_cm1": "phonon_min",
        "max_cm1": "phonon_max",
        "zero_point_ev": "zero_point_ev",
    },
    "neb": {"forward_ev": "barrier_ev", "reaction_ev": "reaction_ev"},
    "gw": {"gap_ev": "gw_gap_ev", "direct_gap_ev": "gw_direct_gap_ev"},
    "excitons": {"lowest_bright_ev": "exciton_ev"},
    "a2f": {"lambda": "lambda", "tc_k": "tc_k"},
    "wannier": {"total_spread": "wannier_spread"},
}
#: settings that make total energies incomparable when they differ
_METHOD = {
    "functional": "the functional",
    "ecutwfc": "ecutwfc",
    "ecutrho": "ecutrho",
    "vdw_corr": "the van der Waals correction",
}


@dataclass(frozen=True)
class Run:
    """One row: a calculation, or a workflow with the results of its steps. The later calculations
    of a custom flow are rows of their own (``id`` is the step's)."""

    id: str
    kind: str  # "calculation" or "workflow"
    label: str
    formula: str
    status: str
    composition: Mapping[str, int]
    values: Mapping[str, Value]
    settings: Mapping[str, Any] = field(default_factory=dict)
    batch_id: str | None = None
    created_at: str = ""
    comparable: bool = False  # finished and converged: its energy counts

    @property
    def reduced(self) -> tuple[tuple[str, int], ...]:
        divisor = math.gcd(*self.composition.values()) if self.composition else 1
        return tuple(sorted((e, n // divisor) for e, n in self.composition.items()))


@dataclass(frozen=True)
class Comparison:
    runs: tuple[Run, ...]
    reference: str | None = None  # the run ΔE is relative to; None: the lowest of each composition
    notes: tuple[str, ...] = ()

    def available(self) -> list[Quantity]:
        """The quantities at least one run has, in their usual order."""
        return [q for q in QUANTITIES.values() if any(q.key in r.values for r in self.runs)]


# --------------------------------------------------------------------------- reading
def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def _analysis_values(data: Mapping[str, Any]) -> dict[str, Value]:
    """The quantities in a step's stored analysis."""
    kind = str(data.get("kind"))
    out: dict[str, Value] = {}
    for name, key in _ANALYSIS.get(kind, {}).items():
        value = _number(data.get(name))
        if value is not None:
            out[key] = value
    if kind == "bands" and data.get("metal"):
        out["path_gap_ev"] = "metal"
    if kind == "work_function" and data.get("sides"):  # one per surface
        sides = [_number(s.get("work_function_ev")) for s in data["sides"].values()]
        out["work_function_ev"] = " / ".join(f"{s:.3f}" for s in sides if s is not None)
    if kind == "mobility" and data.get("temperatures"):
        temperatures = [float(t) for t in data["temperatures"]]
        nearest = min(range(len(temperatures)), key=lambda i: abs(temperatures[i] - ROOM_K))
        value = _number(data["mobility"][nearest])
        if value is not None and abs(temperatures[nearest] - ROOM_K) <= 10:
            out[f"mobility_{data.get('carrier')}"] = value
    return out


def _pw_values(results: Mapping[str, Any], structure: Structure) -> dict[str, Value]:
    out: dict[str, Value] = {}
    named = {
        "energy_ev": results.get("energy_ev"),
        "gap_ev": results.get("gap_ev"),
        "fermi_ev": results.get("fermi_ev"),
        "max_force": results.get("max_force_ev_ang"),
        "pressure_gpa": results.get("pressure_gpa"),
        "magnetization": results.get("total_magnetization"),
        "abs_magnetization": results.get("absolute_magnetization"),
        "ionic_steps": len(results.get("steps") or []) or None,
    }
    for key, raw in named.items():
        value = _number(raw)
        if value is not None:
            out[key] = value
    if "energy_ev" in out:
        out["energy_atom_ev"] = float(out["energy_ev"]) / structure.nat
    out["nat"] = float(structure.nat)
    names = ("a", "b", "c", "alpha", "beta", "gamma")
    out |= dict(zip(names, map(float, structure.cellpar()), strict=True))
    if all(structure.pbc):  # the volume of a box around a molecule says nothing
        out |= {"volume_atom": structure.volume / structure.nat, "density": structure.density}
    return out


def _setting_values(
    data: Mapping[str, Any], settings: Mapping[str, Any], structure: Structure
) -> dict[str, Value]:
    system = {k.lower(): v for k, v in (data.get("parameters") or {}).get("system", {}).items()}
    out: dict[str, Value] = {}
    for key in ("functional", "ecutwfc", "ecutrho", "nspin"):
        value = settings.get(key)
        if value is not None:
            out[key] = float(value) if isinstance(value, int | float) else str(value)
    if system.get("noncolin"):
        out["nspin"] = "noncollinear"
    occupations = str(system.get("occupations", ""))
    if occupations == "smearing":
        width = system.get("degauss")
        occupations = f"{system.get('smearing', 'gaussian')} {width} Ry"
    if occupations:
        out["smearing"] = occupations
    kpoints = data.get("kpoints") or {}
    if kpoints.get("type") == "automatic":
        mesh = [int(n) for n in kpoints["mesh"]]
        out["kpoints"] = "×".join(map(str, mesh))
        spacing = effective_spacing(structure.cell, mesh, structure.pbc)
        if math.isfinite(spacing):
            out["kspacing"] = spacing
    elif kpoints.get("type") == "gamma":
        out["kpoints"] = "Γ"
    elif kpoints:
        out["kpoints"] = f"{len(kpoints.get('kpts', []))} listed"
    if settings.get("hubbard"):
        out["hubbard"] = "; ".join(f"{e} {u}" for e, u in settings["hubbard"].items())
    return out


def _run(
    project: Project,
    record: CalculationRecord | WorkflowRecord,
    root: CalculationRecord,
    others: Sequence[CalculationRecord],
    label: str = "",
) -> Run:
    results = root.results or {}
    structure = project.get_structure(results.get("final_structure_id") or root.structure_id)
    data = project.calculation_input(root.id)
    settings = method_settings(data, results)
    values = _setting_values(data, settings, structure)
    if results.get("energy_ev") is not None:
        values |= _pw_values(results, structure)
    else:
        values["nat"] = float(structure.nat)
    wall = [_number((c.results or {}).get("elapsed_s")) for c in (root, *others)]
    if any(w is not None for w in wall):
        values["wall_s"] = sum(w for w in wall if w is not None)
    for step in others:
        values |= _analysis_values((step.results or {}).get("electronic") or {})
    energies = {c.step: c.energy_ev for c in others if c.status == "finished"}
    vacuum, solvent = energies.get("solvvac"), energies.get("solvent")
    if vacuum is not None and solvent is not None:
        values["solvation_ev"] = solvent - vacuum
    return Run(
        id=record.id,
        kind="calculation" if record is root else "workflow",
        label=label or record.label or record.id[:8],
        formula=structure.formula,
        status=record.status,
        composition=dict(Counter(structure.symbols)),
        values=values,
        settings=settings,
        batch_id=record.batch_id,
        created_at=record.created_at,
        comparable=root.status == "finished"
        and root.energy_ev is not None
        and bool(results.get("converged", True)),
    )


def load_runs(project: Project, ids: Iterable[str] | None = None) -> list[Run]:
    """The project's calculations and workflows (or those of ``ids``) in creation order. Drafts
    and runs that have not started are left out."""
    wanted = None if ids is None else set(ids)
    steps: dict[str, list[CalculationRecord]] = {}
    records: list[
        tuple[CalculationRecord | WorkflowRecord, list[CalculationRecord], str, str | None]
    ] = []  # the row's record, its calculation and the steps below, its label and batch
    for calc in project.list_calculations():
        if calc.workflow_id is not None:
            steps.setdefault(calc.workflow_id, []).append(calc)
        elif calc.results is not None:
            records.append((calc, [calc], "", calc.batch_id))
    for wf in project.list_workflows():
        order = {name: i for i, name in enumerate(wf.step_names)}
        own = sorted(steps.get(wf.id, []), key=lambda c: order.get(c.step or "", 0))
        groups = _by_calculation(wf.recipe, own)
        for i, group in enumerate(groups):
            if not any(c.results is not None for c in group):
                continue
            if wanted is not None and not {wf.id, group[0].id} & wanted:
                continue
            label = f"{wf.label} · {group[0].step}" if len(groups) > 1 else ""
            records.append((group[0] if i else wf, group, label, wf.batch_id))
    chosen = [r for r in records if wanted is None or r[1][0].workflow_id or r[0].id in wanted]
    chosen.sort(key=lambda r: r[1][0].created_at)
    return [
        dataclasses.replace(_run(project, record, own[0], own[1:], label), batch_id=batch)
        for record, own, label, batch in chosen
    ]


def _by_calculation(
    recipe: Mapping[str, Any], steps: Sequence[CalculationRecord]
) -> list[list[CalculationRecord]]:
    """A workflow's steps, each group headed by the root or by a calculation of a custom flow."""
    kinds = {s["name"]: s.get("kind") for s in recipe.get("steps", [])}
    parents = {s["name"]: s.get("parent") for s in recipe.get("steps", [])}
    groups: dict[str, list[CalculationRecord]] = {}
    for step in steps:
        head = step.step or ""
        while kinds.get(head) != "calc" and parents.get(head):
            head = parents[head]
        groups.setdefault(head, []).append(step)
    return list(groups.values())


# --------------------------------------------------------------------------- comparing
def method_differences(a: Run, b: Run) -> list[str]:
    """What keeps the total energies of ``a`` and ``b`` from being compared (empty: nothing)."""
    out = [text for key, text in _METHOD.items() if (a.settings.get(key) != b.settings.get(key))]
    pa, pb = a.settings.get("pseudos", {}), b.settings.get("pseudos", {})
    ua, ub = a.settings.get("hubbard") or {}, b.settings.get("hubbard") or {}
    for element in sorted(set(pa) & set(pb)):
        if pa[element] != pb[element]:
            out.append(f"the pseudopotential of {element}")
        if ua.get(element) != ub.get(element):
            out.append(f"the Hubbard U on {element}")
    return out


def _atom_energy(run: Run) -> float:
    return float(run.values["energy_atom_ev"])


def _lowest(run: Run, runs: Sequence[Run], reduced: tuple[tuple[str, int], ...]) -> Run | None:
    same = [r for r in runs if r.reduced == reduced and not method_differences(run, r)]
    return min(same, key=_atom_energy, default=None)


def _derived(run: Run, runs: Sequence[Run], reference: Run | None) -> dict[str, Value]:
    """ΔE and the formation energy of ``run``, as far as the table allows."""
    out: dict[str, Value] = {}
    if not run.comparable:
        return out
    base = reference if reference is not None else _lowest(run, runs, run.reduced)
    if base is not None and base.reduced == run.reduced and not method_differences(run, base):
        out["relative_ev"] = _atom_energy(run) - _atom_energy(base)
    atoms = sum(run.composition.values())
    total = _atom_energy(run)
    for element, n in run.composition.items():
        pure = _lowest(run, runs, ((element, 1),))
        if pure is None:
            return out
        total -= n / atoms * _atom_energy(pure)
    if len(run.composition) > 1:
        out["formation_ev"] = total
    return out


def compare(runs: Sequence[Run], reference: str | None = None) -> Comparison:
    """The table of ``runs``. ``reference`` is the id of the run ΔE is relative to (default: the
    lowest energy per atom of each composition)."""
    usable = [r for r in runs if r.comparable]
    base = None
    if reference is not None:
        base = next((r for r in runs if r.id == reference), None)
        if base is None:
            raise PwguiError(f"The reference {reference[:8]} is not among the runs compared.")
        if not base.comparable:
            raise PwguiError(f"{base.label} has no converged energy to refer to.")
    out = []
    for run in runs:
        plain = {k: v for k, v in run.values.items() if k not in DERIVED}
        values = {**plain, **_derived(run, usable, base)}
        out.append(
            Run(**{**{f: getattr(run, f) for f in run.__dataclass_fields__}, "values": values})
        )
    return Comparison(tuple(out), reference, tuple(_notes(runs, usable, base)))


def _notes(runs: Sequence[Run], usable: Sequence[Run], base: Run | None) -> list[str]:
    notes = []
    bad = [r.label for r in runs if r.values.get("energy_ev") is not None and not r.comparable]
    if bad:
        notes.append(f"Not converged or not finished, so not compared: {_names(bad)}.")
    first = base or (usable[0] if usable else None)
    different: dict[str, list[str]] = {}
    for run in usable:
        found = method_differences(run, first) if first is not None else []
        if found:
            different.setdefault(", ".join(found), []).append(run.label)
    for what, labels in different.items():
        verb = "differs" if len(labels) == 1 else "differ"
        notes.append(
            f"{_names(labels)} {verb} from {first.label if first else ''} in {what}: total "
            "energies are compared only between runs of the same method."
        )
    if base is not None:
        others = [r.label for r in usable if r.reduced != base.reduced]
        if others:
            notes.append(
                f"No ΔE for {_names(others)}: another composition than {base.label}. Formation "
                "energies need a run of each pure element."
            )
    return notes


def _names(labels: Sequence[str]) -> str:
    unique = list(dict.fromkeys(labels))
    text = ", ".join(unique[:4])
    return f"{text} and {len(unique) - 4} more" if len(unique) > 4 else text


# --------------------------------------------------------------------------- showing
def value_text(quantity: Quantity, value: Value | None) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else f"{value:.{quantity.decimals}f}"


def default_quantities(table: Comparison) -> list[Quantity]:
    """The columns shown at first: the usual ones that have values. ΔE and the magnetization
    only if one is not zero."""
    out = []
    for q in table.available():
        values = [r.values.get(q.key) for r in table.runs]
        trivial = q.key in ("relative_ev", "magnetization") and all(
            v is None or (isinstance(v, float) and abs(v) < 5e-5) for v in values
        )
        if q.default and not trivial:
            out.append(q)
    return out


def parse_quantities(text: str) -> list[Quantity]:
    """Quantities by key, comma-separated."""
    keys = [k.strip() for k in text.split(",") if k.strip()]
    unknown = [k for k in keys if k not in QUANTITIES]
    if unknown:
        raise PwguiError(
            f"Unknown quantity {', '.join(unknown)}; use one of {', '.join(QUANTITIES)}."
        )
    return [QUANTITIES[k] for k in dict.fromkeys(keys)]


def sort_key(value: Value | None) -> tuple[int, float, str]:
    """Numbers first, then texts, then what is missing."""
    if value is None:
        return (2, 0.0, "")
    return (1, 0.0, value) if isinstance(value, str) else (0, value, "")


def comparison_csv(table: Comparison, quantities: Sequence[Quantity]) -> str:
    """The table with full precision; the header carries the units."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["id", "run", "formula", "status", *(q.title for q in quantities)])
    for run in table.runs:
        cells = [run.values.get(q.key) for q in quantities]
        texts = ["" if v is None else v if isinstance(v, str) else f"{v:.10g}" for v in cells]
        writer.writerow([run.id, run.label, run.formula, run.status, *texts])
    return out.getvalue()


__all__ = [
    "QUANTITIES",
    "Comparison",
    "Quantity",
    "Run",
    "compare",
    "comparison_csv",
    "default_quantities",
    "load_runs",
    "method_differences",
    "parse_quantities",
    "sort_key",
    "value_text",
]
