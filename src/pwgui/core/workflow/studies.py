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
from typing import TYPE_CHECKING, Any

import numpy as np

from pwgui.core.analysis.convergence import (
    THRESHOLDS,
    ScanPoint,
    ScanResult,
    analyze_scan,
)
from pwgui.core.analysis.elastic import ElasticFit
from pwgui.core.analysis.eos import MIN_POINTS, EosFit, fit_birch_murnaghan
from pwgui.core.qe.kpoints import KMesh, effective_spacing, mesh_from_spacing
from pwgui.core.qe.options import CalcOptions, ScanParameter
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.structure.edit import volume_scaled
from pwgui.core.structure.model import Structure
from pwgui.core.structure.path import match_final
from pwgui.core.structure.symmetry import internal_degrees_of_freedom, standard_frame
from pwgui.core.workflow.model import Step, Study, Workflow
from pwgui.core.workflow.neb_data import NebData, load_neb
from pwgui.core.workflow.variants import VariantOptions
from pwgui.errors import StructureError, WorkflowError

if TYPE_CHECKING:
    from pwgui.core.workflow.conductivity import ConductivityData
    from pwgui.core.workflow.quasiharmonic import QhaData

#: factors of the calculation's ecutwfc in a default cutoff scan (rounded to 5 Ry)
ECUT_FACTORS = (0.6, 0.8, 1.2, 1.4, 1.6, 2.0)
#: duals of a default ecutrho scan (US/PAW files)
DUALS = (4.0, 6.0, 8.0, 10.0, 12.0)
#: k-spacings tried by a default k-point scan (Å⁻¹ incl. 2π); each distinct mesh runs once
KSPACINGS = (0.6, 0.5, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.12, 0.1, 0.08, 0.06)
#: a default k-point scan stays within these factors of the calculation's own spacing
KSPACING_RANGE = (0.4, 2.5)
ROOT = "scf"
#: an equation of state's largest volume change, and most points
MAX_VOLUME_RANGE = 0.2
MAX_VOLUME_POINTS = 15
#: an elastic study's largest strain
MAX_STRAIN_MAGNITUDE = 0.05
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
    label = name or calc.structure.label or calc.structure.formula
    if study == "convergence":
        return _plan_convergence(calc, options, label)
    if study == "eos":
        return _plan_eos(calc, options, label)
    if study == "elastic":
        return _plan_elastic(calc, options, label)
    if study == "phonopy":
        from pwgui.core.workflow import displacements

        return displacements.plan(calc, options, label)
    if study == "qha":
        from pwgui.core.workflow import quasiharmonic

        return quasiharmonic.plan(calc, options, label)
    if study == "phono3py":
        from pwgui.core.workflow import conductivity

        return conductivity.plan(calc, options, label)
    return _plan_neb(calc, options, label)


def _plan_neb(calc: PwCalculation, options: CalcOptions, label: str) -> Workflow:
    """Both ends by the same calculation (relaxed, or as they are), then neb.x between them."""
    calculation = _starting_calculation(calc, "A transition-state search")
    if calculation == "vc-relax":
        raise WorkflowError(
            "A path moves atoms in a fixed cell: relax the ends at fixed cell (relax), or use "
            "them as they are (scf)."
        )
    scan = options.scan
    if scan.neb_final is None:
        raise WorkflowError("Choose the final structure of the path.")
    try:
        final = match_final(calc.structure, scan.neb_final, scan.neb_keep_order)
    except StructureError as exc:
        raise WorkflowError(str(exc)) from None
    settings = dataclasses.asdict(scan.neb)
    return Workflow(
        label,
        calc,
        (
            Step("initial", "pw"),
            Step("final", "final", "initial", {"structure": final.to_dict()}),
            Step("neb", "neb", "final", settings),
        ),
        Study("neb", settings),
    )


def _plan_convergence(calc: PwCalculation, options: CalcOptions, label: str) -> Workflow:
    if str(calc.get("control", "calculation", "scf")) != "scf":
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


def eos_scales(volume_range: float, points: int) -> list[float]:
    """Volume factors of an equation of state: ``points`` evenly spaced over 1 ± range."""
    if not 0 < volume_range <= MAX_VOLUME_RANGE:
        raise WorkflowError(
            f"The volume range must be between 0 and ±{MAX_VOLUME_RANGE:.0%} "
            f"(not ±{volume_range:.1%})."
        )
    if not MIN_POINTS <= points <= MAX_VOLUME_POINTS:
        raise WorkflowError(
            f"An equation of state needs {MIN_POINTS} to {MAX_VOLUME_POINTS} volumes, not {points}."
        )
    return [round(1 - volume_range + 2 * volume_range * i / (points - 1), 6) for i in range(points)]


def _plan_eos(calc: PwCalculation, options: CalcOptions, label: str) -> Workflow:
    calculation = str(calc.get("control", "calculation", "scf"))
    if calculation not in ("scf", "relax", "vc-relax"):
        raise WorkflowError(
            f"An equation of state starts from a single point or a relaxation, not {calculation}."
        )
    scan = options.scan
    relax_ions = scan.relax_ions
    if relax_ions is None:
        try:
            relax_ions = internal_degrees_of_freedom(calc.structure) > 0
        except StructureError:
            relax_ions = True  # unknown: relaxing is the safe choice
    root_is_point = calculation == "scf" and not relax_ions
    steps = [Step(ROOT, "pw")]
    points: list[list[Any]] = []
    for factor in eos_scales(scan.volume_range, scan.volume_points):
        if root_is_point and factor == 1.0:
            points.append([ROOT, factor])
            continue
        step_name = f"V_{factor:.3f}"
        variant = VariantOptions(volume_scale=factor, relax_ions=relax_ions).to_dict()
        steps.append(Step(step_name, "variant", ROOT, variant))
        points.append([step_name, factor])
    record = {"precision": options.precision, "relax_ions": relax_ions, "points": points}
    return Workflow(f"EOS: {label}", calc, tuple(steps), Study("eos", record))


def _starting_calculation(calc: PwCalculation, what: str) -> str:
    calculation = str(calc.get("control", "calculation", "scf"))
    if calculation not in ("scf", "relax", "vc-relax"):
        raise WorkflowError(
            f"{what} starts from a single point or a relaxation, not {calculation}."
        )
    return calculation


def _plan_elastic(calc: PwCalculation, options: CalcOptions, label: str) -> Workflow:
    from pwgui.core.analysis.elastic import (
        PATTERN_NAMES,
        strain_patterns,
        strain_tensor,
        symmetric_basis,
    )
    from pwgui.core.structure.edit import strained

    _starting_calculation(calc, "An elastic-constant study")
    structure = calc.structure
    if not all(structure.pbc):
        raise WorkflowError(
            "Elastic constants need a crystal periodic in all three directions; this structure "
            "is not (a slab, wire or molecule)."
        )
    magnitudes = sorted({float(m) for m in options.scan.strain_magnitudes})
    if not magnitudes or not all(0 < m <= MAX_STRAIN_MAGNITUDE for m in magnitudes):
        raise WorkflowError(
            f"Strain magnitudes must be between 0 and {MAX_STRAIN_MAGNITUDE:.0%} "
            f"(e.g. 0.005 and 0.01), not {options.scan.strain_magnitudes}."
        )
    try:
        frame = standard_frame(structure)
    except StructureError as exc:
        raise WorkflowError(str(exc)) from None
    rotation = np.asarray(frame.rotation)
    patterns = strain_patterns(symmetric_basis(frame.point_group))
    steps = [Step(ROOT, "pw")]
    points: list[list[Any]] = []
    relaxed: dict[str, bool] = {}
    for j in patterns:
        name = PATTERN_NAMES[j]

        def user_strain(m: float, j: int = j) -> np.ndarray:
            voigt = np.zeros(6)
            voigt[j] = m
            # the standard frame's strain, in the structure's frame
            return np.asarray(rotation.T @ strain_tensor(voigt) @ rotation, dtype=float)

        relax = options.scan.relax_ions
        if relax is None:
            try:
                deformed = strained(structure, user_strain(magnitudes[-1]))
                relax = internal_degrees_of_freedom(deformed) > 0
            except StructureError:
                relax = True
        relaxed[name] = relax
        for m in [-x for x in reversed(magnitudes)] + magnitudes:
            step_name = f"{name}_{m:+.4f}"
            eps = user_strain(m)
            variant = VariantOptions(
                strain=tuple(tuple(float(x) for x in row) for row in eps),  # type: ignore[arg-type]
                relax_ions=relax,
            )
            steps.append(Step(step_name, "variant", ROOT, variant.to_dict()))
            points.append([step_name, j, m])
    record = {
        "precision": options.precision,
        "rotation": [list(row) for row in frame.rotation],
        "laue_class": frame.laue_class,
        "space_group": frame.space_group,
        "relax_ions": relaxed,
        "points": points,
    }
    return Workflow(f"Elastic: {label}", calc, tuple(steps), Study("elastic", record))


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


def _read_study(workdir: Path) -> tuple[Workflow, Mapping[str, str], Mapping[str, Any]]:
    """The workflow in ``workdir``, its steps' states and their job entries."""
    from pwgui.core.run.workflow import WORKFLOW_FILE, attach_workflow

    try:
        workflow = Workflow.load(workdir / WORKFLOW_FILE)
    except (OSError, ValueError, KeyError) as exc:
        raise WorkflowError(f"{workdir}: no workflow can be read ({exc}).") from None
    job = attach_workflow(workdir)
    states = job.step_states() if job is not None else {}
    entries: Mapping[str, Any] = (job.info().get("steps", {}) if job else {}) or {}
    return workflow, states, entries


def study_kind(workdir: str | Path) -> str | None:
    """The kind of study in a workflow folder (None: a workflow without one). Reads one file."""
    from pwgui.core.run.workflow import WORKFLOW_FILE

    try:
        data = json.loads((Path(workdir) / WORKFLOW_FILE).read_text())
    except (OSError, ValueError):
        return None
    study = data.get("study") if isinstance(data, dict) else None
    return str(study["kind"]) if isinstance(study, dict) and "kind" in study else None


def load_convergence(workdir: str | Path) -> ConvergenceData:
    """The convergence study in ``workdir`` (a workflow folder), from the runs that finished.
    Raises WorkflowError if the folder holds no convergence study."""
    from pwgui.core.run.workflow import STEPS_DIR
    from pwgui.errors import PwguiError

    workdir = Path(workdir)
    workflow, states, entries = _read_study(workdir)
    study = workflow.study
    if study is None or study.kind != "convergence":
        raise WorkflowError(f"{workdir}: the workflow is not a convergence test.")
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


# ---------------------------------------------------------------------- equation of state
@dataclass(frozen=True)
class EosPoint:
    """One volume of an equation of state, as its run finished."""

    step: str
    scale: float  # volume factor
    volume: float  # Å³ per cell
    energy_ev: float  # per cell
    pressure_gpa: float | None
    structure: Structure  # the run's final structure (relaxed ions, if they were)


@dataclass(frozen=True)
class EosData:
    """An equation of state as far as its runs finished, and its fit (None: too few runs, or
    no minimum; ``fit_error`` says why)."""

    name: str
    precision: str
    relax_ions: bool
    points: tuple[EosPoint, ...]
    fit: EosFit | None
    fit_error: str
    notes: tuple[str, ...]
    #: the structure the volumes scale (the calculation's, or its relaxation's result)
    base: Structure

    @property
    def nat(self) -> int:
        return self.base.nat


def load_eos(workdir: str | Path) -> EosData:
    """The equation of state in ``workdir`` (a workflow folder): its finished runs and the BM3
    fit. Raises WorkflowError if the folder holds no equation of state."""
    from pwgui.core.qe.results import read_pw_xml
    from pwgui.core.run.workflow import STEPS_DIR
    from pwgui.core.workflow.analysis import step_xml
    from pwgui.errors import PwguiError

    workdir = Path(workdir)
    workflow, states, entries = _read_study(workdir)
    study = workflow.study
    if study is None or study.kind != "eos":
        raise WorkflowError(f"{workdir}: the workflow is not an equation of state.")
    root = workflow.root_step.name
    base = workflow.root.structure
    notes: list[str] = []
    relaxed = str(workflow.root.get("control", "calculation", "scf")) != "scf"
    if relaxed and states.get(root) == "done":  # the volumes scale the relaxed structure
        try:
            xml = step_xml(workdir / STEPS_DIR / root, entries.get(root, {}))
            base = read_pw_xml(xml).structure
        except (OSError, ValueError, PwguiError) as exc:
            notes.append(f"The relaxation's result cannot be read ({exc}).")
    points: list[EosPoint] = []
    for name, scale in study.options.get("points") or []:
        state = states.get(name, "pending")
        if state != "done":
            if state not in ("pending", "running"):
                notes.append(f"Run {name} {state}; left out.")
            continue
        try:
            results = read_pw_xml(step_xml(workdir / STEPS_DIR / name, entries.get(name, {})))
        except (OSError, ValueError, PwguiError) as exc:
            notes.append(f"Run {name} cannot be read ({exc}).")
            continue
        final = results.structure
        points.append(
            EosPoint(
                name,
                float(scale),
                float(abs(np.linalg.det(final.cell))),
                float(results.energy_ev),
                results.pressure_gpa,
                final,
            )
        )
    fit: EosFit | None = None
    fit_error = ""
    try:
        fit = fit_birch_murnaghan(
            [p.volume for p in points], [p.energy_ev for p in points], base.nat
        )
    except ValueError as exc:
        fit_error = str(exc)
    return EosData(
        workflow.name,
        str(study.options.get("precision", "normal")),
        bool(study.options.get("relax_ions", False)),
        tuple(points),
        fit,
        fit_error,
        tuple(notes),
        base,
    )


# ---------------------------------------------------------------------- elastic constants
@dataclass(frozen=True)
class ElasticPoint:
    """One strained run: its pattern (Voigt index), signed strain and stress (Voigt, GPa, in
    the standard frame)."""

    step: str
    pattern: int
    strain: float
    stress: tuple[float, ...]


@dataclass(frozen=True)
class ElasticData:
    """An elastic-constant study as far as its runs finished, and its fit (None:
    ``fit_error`` says why)."""

    name: str
    precision: str
    laue_class: str
    space_group: str
    relax_ions: Mapping[str, bool]
    points: tuple[ElasticPoint, ...]
    fit: ElasticFit | None
    fit_error: str
    notes: tuple[str, ...]


def load_elastic(workdir: str | Path) -> ElasticData:
    """The elastic-constant study in ``workdir``: its finished runs' stresses, rotated to the
    standard frame, and the fit. Raises WorkflowError if the folder holds no such study."""
    from pwgui.core.analysis.elastic import fit_elastic, stress_voigt, symmetric_basis
    from pwgui.core.qe.results import read_pw_xml
    from pwgui.core.run.workflow import STEPS_DIR
    from pwgui.core.workflow.analysis import step_xml
    from pwgui.errors import PwguiError

    workdir = Path(workdir)
    workflow, states, entries = _read_study(workdir)
    study = workflow.study
    if study is None or study.kind != "elastic":
        raise WorkflowError(f"{workdir}: the workflow is not an elastic-constant study.")
    options = study.options
    rotation = np.asarray(options.get("rotation") or np.eye(3), dtype=float)
    notes: list[str] = []
    points: list[ElasticPoint] = []
    for name, pattern, strain in options.get("points") or []:
        state = states.get(name, "pending")
        if state != "done":
            if state not in ("pending", "running"):
                notes.append(f"Run {name} {state}; left out.")
            continue
        try:
            results = read_pw_xml(step_xml(workdir / STEPS_DIR / name, entries.get(name, {})))
        except (OSError, ValueError, PwguiError) as exc:
            notes.append(f"Run {name} cannot be read ({exc}).")
            continue
        if results.stress_gpa is None:
            notes.append(f"Run {name} has no stress; left out.")
            continue
        stress = rotation @ np.asarray(results.stress_gpa) @ rotation.T
        voigt = tuple(float(x) for x in stress_voigt(stress))
        points.append(ElasticPoint(name, int(pattern), float(strain), voigt))
    # the point group in the frame the strains were applied in
    try:
        frame = standard_frame(workflow.root.structure)
        to_stored = rotation @ np.asarray(frame.rotation).T
        group = [to_stored @ np.asarray(g) @ to_stored.T for g in frame.point_group]
    except StructureError as exc:
        notes.append(f"Symmetry analysis failed ({exc}); no symmetry imposed.")
        group = [np.eye(3)]
    fit: ElasticFit | None = None
    fit_error = ""
    strains = []
    for p in points:
        e = np.zeros(6)
        e[p.pattern] = p.strain
        strains.append(e)
    try:
        fit = fit_elastic(strains, [p.stress for p in points], symmetric_basis(group))
    except ValueError as exc:
        fit_error = str(exc)
    return ElasticData(
        workflow.name,
        str(options.get("precision", "normal")),
        str(options.get("laue_class", "")),
        str(options.get("space_group", "")),
        dict(options.get("relax_ions") or {}),
        tuple(points),
        fit,
        fit_error,
        tuple(notes),
    )


def load_study(
    workdir: str | Path,
) -> ConvergenceData | EosData | ElasticData | NebData | QhaData | ConductivityData:
    """The study in a workflow folder, by its kind. Raises WorkflowError for a workflow
    without a study (or one whose results cannot be shown yet)."""
    kind = study_kind(workdir)
    if kind == "convergence":
        return load_convergence(workdir)
    if kind == "eos":
        return load_eos(workdir)
    if kind == "elastic":
        return load_elastic(workdir)
    if kind == "neb":
        return load_neb(workdir)
    if kind == "qha":
        from pwgui.core.workflow import quasiharmonic

        return quasiharmonic.load(workdir)
    if kind == "phono3py":
        from pwgui.core.workflow import conductivity

        return conductivity.load_apart(workdir)
    raise WorkflowError(
        f"{workdir}: not a study" if kind is None else f"{workdir}: {kind} results come later."
    )


def eos_structure(data: EosData) -> Structure:
    """The structure at the fitted V₀: the base structure scaled evenly (a child of it). With
    relaxed ions, the fractional positions come from the run nearest V₀. Raises WorkflowError
    without a fit."""
    fit = data.fit
    if fit is None:
        raise WorkflowError(f"No equation of state was fitted: {data.fit_error}")
    base = data.base
    factor = fit.v0 / float(abs(np.linalg.det(base.cell)))
    try:
        scaled = volume_scaled(base, factor)
    except StructureError as exc:
        raise WorkflowError(f"V₀ is too far from the scanned structure: {exc}") from None
    if not data.relax_ions or not data.points:
        return scaled
    nearest = min(data.points, key=lambda p: abs(p.volume - fit.v0))
    if nearest.structure.nat != base.nat:
        return scaled
    # one edit of the base: the scaled cell, with the relaxed fractional positions
    return base.replace(
        op=str(scaled.provenance["op"]),
        cell=scaled.cell,
        positions=nearest.structure.scaled_positions @ scaled.cell,
    )


__all__ = [
    "ConvergenceData",
    "ElasticData",
    "ElasticPoint",
    "EosData",
    "EosPoint",
    "eos_scales",
    "eos_structure",
    "load_convergence",
    "load_elastic",
    "load_eos",
    "load_study",
    "plan_study",
    "study_kind",
    "suggested_options",
]
