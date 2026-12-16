# SPDX-License-Identifier: GPL-3.0-or-later
"""Studies (M5): scans of one calculation as one workflow of variant steps (decision D1).

:func:`plan_study` builds the workflow for :attr:`CalcOptions.study`; its root is the calculation
itself, which is also one point of each scan. The :class:`~pwgui.core.workflow.model.Study`
records the precision level and, per scanned parameter, each point's step, value and label, so
the analysis needs nothing but the workflow folder.

- ``convergence`` (WP2): ``ecutwfc`` at the calculation's dual, the dual (ecutrho/ecutwfc, for
  US/PAW files) at its ecutwfc, and the k-spacing (each distinct mesh once).

:func:`load_convergence` reads a convergence study's finished runs from its folder (file I/O:
off the GUI thread) and :func:`suggested_options` turns its suggestions into calculation options.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pwgui.core.analysis.convergence import (
    THRESHOLDS,
    ScanPoint,
    ScanResult,
    analyze_scan,
)
from pwgui.core.qe.kpoints import KMesh, effective_spacing, mesh_from_spacing
from pwgui.core.qe.options import CalcOptions, ScanParameter
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.workflow.model import Step, Study, Workflow
from pwgui.core.workflow.variants import VariantOptions
from pwgui.errors import WorkflowError

#: factors of the calculation's ecutwfc in a default cutoff scan (rounded to 5 Ry)
ECUT_FACTORS = (0.6, 0.8, 1.2, 1.4, 1.6, 2.0)
#: duals of a default ecutrho scan (US/PAW files)
DUALS = (4.0, 6.0, 8.0, 10.0, 12.0)
#: k-spacings tried by a default k-point scan (Å⁻¹ incl. 2π); each distinct mesh runs once
KSPACINGS = (0.6, 0.5, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.12, 0.1, 0.08, 0.06)
#: a default k-point scan stays within these factors of the calculation's own spacing
KSPACING_RANGE = (0.4, 2.5)
ROOT = "scf"
#: a scan point before it runs: step name, scanned value, label, variant options
Point = tuple[str, float, str, dict[str, Any]]


def _round5(x: float) -> float:
    return float(max(5, round(x / 5) * 5))


def _ecut_scan(calc: PwCalculation, values: Sequence[float]) -> list[Point]:
    e0 = float(calc.get("system", "ecutwfc"))
    rho0 = float(calc.get("system", "ecutrho", 4 * e0))
    dual = rho0 / e0
    defaults = {_round5(e0 * f) for f in ECUT_FACTORS}
    chosen = sorted({float(v) for v in values} if values else defaults)
    points: list[Point] = [(ROOT, e0, f"{e0:g} Ry", {})]
    for v in chosen:
        if abs(v - e0) < 1e-9:
            continue
        options = VariantOptions(ecutwfc_ry=v, ecutrho_ry=float(f"{dual * v:.6g}"))
        points.append((f"ecutwfc_{v:g}", v, f"{v:g} Ry", options.to_dict()))
    return points


def _dual_scan(calc: PwCalculation, values: Sequence[float]) -> list[Point]:
    e0 = float(calc.get("system", "ecutwfc"))
    rho0 = float(calc.get("system", "ecutrho", 4 * e0))
    d0 = float(f"{rho0 / e0:.6g}")
    chosen = sorted({float(v) for v in values} if values else set(DUALS))
    points: list[Point] = [(ROOT, d0, f"ecutrho {rho0:g} Ry", {})]
    for d in chosen:
        if abs(d - d0) < 1e-6:
            continue
        if d < 4:
            raise WorkflowError(f"A dual of {d:g} is below 4: ecutrho must be ≥ 4·ecutwfc.")
        options = VariantOptions(ecutrho_ry=float(f"{d * e0:.6g}"))
        points.append((f"dual_{d:g}", d, f"ecutrho {d * e0:g} Ry", options.to_dict()))
    return points


def _mesh_label(mesh: Sequence[int]) -> str:
    return "×".join(str(n) for n in mesh)


def _kspacing_scan(calc: PwCalculation, values: Sequence[float], own: float) -> list[Point]:
    """``own``: the spacing the calculation's mesh came from (its value in the scan, when it
    gives that mesh)."""
    s = calc.structure
    if not isinstance(calc.kpoints, KMesh):
        raise WorkflowError(
            "A k-point scan needs an automatic mesh (K_POINTS automatic); this calculation has "
            "explicit k-points or Γ only."
        )
    mesh0 = calc.kpoints.mesh
    spacing0 = own if mesh_from_spacing(s.cell, own, s.pbc) == mesh0 else None
    if spacing0 is None:
        spacing0 = effective_spacing(s.cell, mesh0, s.pbc)
    points: list[Point] = [(ROOT, spacing0, _mesh_label(mesh0), {})]
    if values:
        candidates = sorted({float(v) for v in values}, reverse=True)
    else:
        low, high = KSPACING_RANGE
        candidates = [k for k in KSPACINGS if low * spacing0 <= k <= high * spacing0]
    seen = {mesh0}
    for k in candidates:
        mesh = mesh_from_spacing(s.cell, k, s.pbc)
        if mesh in seen:
            continue
        seen.add(mesh)
        name = "k_" + "x".join(str(n) for n in mesh)
        points.append((name, k, _mesh_label(mesh), VariantOptions(kspacing=k).to_dict()))
    return points


def plan_study(calc: PwCalculation, options: CalcOptions, name: str = "") -> Workflow:
    """The workflow of ``options.study`` for ``calc`` (built from ``options``). Raises
    WorkflowError when the study cannot follow this calculation."""
    study = options.study
    if study is None:
        raise WorkflowError("No study was asked for (CalcOptions.study is None).")
    if options.properties:
        raise WorkflowError(
            "A study is a calculation of its own: untick the properties, or compute them in a "
            "separate calculation."
        )
    calculation = str(calc.get("control", "calculation", "scf"))
    label = name or calc.structure.label or calc.structure.formula
    if study == "convergence":
        if calculation != "scf":
            raise WorkflowError(
                "A convergence test scans an SCF: set the calculation to Single point (scf)."
            )
        scans: dict[str, list[list[Any]]] = {}
        steps = [Step(ROOT, "pw")]
        names = {ROOT}
        for parameter in options.scan.convergence:
            if parameter == "ecutwfc":
                points = _ecut_scan(calc, options.scan.ecutwfc_ry)
            elif parameter == "ecutrho":
                if not any(p.is_ultrasoft_or_paw for p in calc.pseudos.values()):
                    continue  # norm-conserving files: ecutrho = 4·ecutwfc is exact
                points = _dual_scan(calc, options.scan.duals)
            elif parameter == "kspacing":
                own = options.kspacing if options.kspacing is not None else options.level.kspacing
                points = _kspacing_scan(calc, options.scan.kspacings, own)
            else:
                raise WorkflowError(f"Unknown scan parameter {parameter!r}.")
            for step_name, _value, _label, variant in points:
                if step_name not in names:
                    steps.append(Step(step_name, "variant", ROOT, variant))
                    names.add(step_name)
            scans[parameter] = [[n, v, lab] for n, v, lab, _ in points]
        if len(steps) == 1:
            raise WorkflowError("The convergence test has nothing to scan.")
        e0 = float(calc.get("system", "ecutwfc"))
        dual = float(calc.get("system", "ecutrho", 4 * e0)) / e0
        record = {"precision": options.precision, "dual": dual, "scans": scans}
        return Workflow(f"Convergence: {label}", calc, tuple(steps), Study("convergence", record))
    raise WorkflowError(f"The {study} study is not available yet.")


# ---------------------------------------------------------------------- results
@dataclass(frozen=True)
class ConvergenceData:
    """A convergence study's scans (parameter → result) as far as its runs finished."""

    name: str
    precision: str
    scans: Mapping[ScanParameter, ScanResult]
    notes: tuple[str, ...]
    dual: float = 4.0  # the calculation's ecutrho / ecutwfc
    #: the calculation the study scanned (what "use these values" starts from)
    calculation: PwCalculation | None = None


def _point(
    stepdir: Path, entry: Mapping[str, Any], name: str, value: float, label: str
) -> ScanPoint:
    from pwgui.core.qe.results import read_pw_xml
    from pwgui.core.workflow.analysis import step_xml

    results = read_pw_xml(step_xml(stepdir, entry))
    nat = results.structure.nat
    return ScanPoint(
        name,
        float(value),
        str(label),
        results.energy_ev / nat,
        results.pressure_gpa,
        results.max_force_ev_ang,
    )


def load_convergence(workdir: str | Path) -> ConvergenceData:
    """The convergence study in ``workdir`` (a workflow folder), from the runs that finished.
    Raises WorkflowError if the folder holds no convergence study."""
    from pwgui.core.run.workflow import STEPS_DIR, WORKFLOW_FILE, attach_workflow
    from pwgui.errors import PwguiError

    workdir = Path(workdir)
    try:
        workflow = Workflow.from_dict(json.loads((workdir / WORKFLOW_FILE).read_text()))
    except (OSError, ValueError, KeyError) as exc:
        raise WorkflowError(f"{workdir}: no workflow can be read ({exc}).") from None
    study = workflow.study
    if study is None or study.kind != "convergence":
        raise WorkflowError(f"{workdir}: the workflow is not a convergence test.")
    job = attach_workflow(workdir)
    states = job.step_states() if job is not None else {}
    entries: Mapping[str, Mapping[str, Any]] = (job.info().get("steps", {}) if job else {}) or {}
    precision = str(study.options.get("precision", "normal"))
    thresholds = THRESHOLDS.get(precision, THRESHOLDS["normal"])  # type: ignore[call-overload]
    scans: dict[ScanParameter, ScanResult] = {}
    notes: list[str] = []
    for parameter, rows in (study.options.get("scans") or {}).items():
        points = []
        for name, value, label in rows:
            state = states.get(name, "pending")
            if state != "done":
                if state not in ("pending", "running"):
                    notes.append(f"{parameter}: run {name} {state}; left out.")
                continue
            try:
                points.append(
                    _point(workdir / STEPS_DIR / name, entries.get(name, {}), name, value, label)
                )
            except (OSError, ValueError, PwguiError) as exc:
                notes.append(f"{parameter}: run {name} cannot be read ({exc}).")
        if points:
            scans[parameter] = analyze_scan(parameter, points, thresholds)
    dual = float(study.options.get("dual", 4.0))
    return ConvergenceData(workflow.name, precision, scans, tuple(notes), dual, workflow.root)


def suggested_options(options: CalcOptions, data: ConvergenceData) -> CalcOptions:
    """``options`` with the converged values of ``data`` (cutoffs, k-spacing) and no study. A
    scan without a converged suggestion changes nothing."""
    changes: dict[str, Any] = {"study": None}
    ecut = data.scans.get("ecutwfc")
    dual_scan = data.scans.get("ecutrho")
    ecutwfc = options.ecutwfc_ry
    if ecut is not None and ecut.converged and ecut.suggested is not None:
        ecutwfc = ecut.suggested.value
        changes["ecutwfc_ry"] = ecutwfc
    dual = data.dual
    if dual_scan is not None and dual_scan.converged and dual_scan.suggested is not None:
        dual = dual_scan.suggested.value
    if ecutwfc is not None and (len(changes) > 1 or dual != data.dual):
        changes["ecutrho_ry"] = float(f"{dual * ecutwfc:.6g}")
    k = data.scans.get("kspacing")
    if k is not None and k.converged and k.suggested is not None:
        changes["kspacing"] = k.suggested.value
        changes["kpoints"] = None  # the mesh comes from the spacing
    return dataclasses.replace(options, **changes)


__all__ = [
    "ConvergenceData",
    "load_convergence",
    "plan_study",
    "suggested_options",
]
