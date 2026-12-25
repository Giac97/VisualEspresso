# SPDX-License-Identifier: GPL-3.0-or-later
"""Thermal expansion of a crystal (M9 WP1), the study ``qha``: an equation of state whose every
volume also has its phonons by finite displacements (:mod:`.displacements`).

A volume is a variant of the root (cell scaled evenly, ions relaxed when symmetry leaves them free);
its displaced supercells are variants of that. The analysis is done anew on every load. The cell
keeps its shape: for crystals that are not cubic, only the volume's expansion is meaningful.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pwgui.core.analysis.quasiharmonic import (
    QuasiHarmonic,
    bulk_modulus_of_stress,
    quasi_harmonic,
)
from pwgui.core.qe.options import CalcOptions, PostOptions, StudyKind
from pwgui.core.qe.phonon import PhononError, Thermodynamics, dos_mesh, mode_thermodynamics
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.structure.model import Structure
from pwgui.core.structure.symmetry import internal_degrees_of_freedom, symmetry_info
from pwgui.core.workflow import displacements
from pwgui.core.workflow.model import Step, Study, Workflow
from pwgui.core.workflow.variants import VariantOptions
from pwgui.errors import StructureError, WorkflowError

KIND: StudyKind = "qha"
ROOT = displacements.ROOT
#: relative difference of the bulk moduli from energies and from stress above which E(V) is noisy
MAX_MODULUS_DIFFERENCE = 0.05


@dataclass(frozen=True, eq=False)
class VolumePoint:
    """One volume: its energy, and its phonons' thermodynamics (None with imaginary modes)."""

    step: str
    volume: float  # Å³ per cell
    energy_ev: float
    thermo: Thermodynamics | None
    max_frequency_cm1: float
    pressure_gpa: float | None = None


@dataclass(frozen=True, eq=False)
class QhaData:
    """A thermal-expansion study. ``result`` is None until enough volumes are done (``error``)."""

    name: str
    state: str
    base: Structure
    supercell: tuple[int, int, int]
    points: tuple[VolumePoint, ...]
    result: QuasiHarmonic | None
    error: str
    notes: tuple[str, ...]


def plan(calc: PwCalculation, options: CalcOptions, label: str) -> Workflow:
    from pwgui.core.workflow.studies import eos_scales

    repeats = displacements._start(calc, options)
    if not all(calc.structure.pbc):
        raise WorkflowError("Thermal expansion needs a crystal, periodic in all directions.")
    scan = options.scan
    relax_ions = scan.relax_ions
    if relax_ions is None:
        try:
            relax_ions = internal_degrees_of_freedom(calc.structure) > 0
        except StructureError:
            relax_ions = True  # unknown: relaxing is the safe choice
    calculation = str(calc.get("control", "calculation", "scf"))
    moves = displacements._moves(calc.structure, repeats, scan.phonon_displacement)
    steps = [Step(ROOT, "pw")]
    volumes: list[list[Any]] = []
    for factor in eos_scales(scan.volume_range, scan.volume_points):
        name = f"V_{factor:.3f}"
        parent = name
        if factor == 1.0 and calculation == "scf" and not relax_ions:
            parent = ROOT
        else:
            scaled = VariantOptions(volume_scale=factor, relax_ions=relax_ions)
            steps.append(Step(name, "variant", ROOT, scaled.to_dict()))
        names = [f"{name}_d{i:03d}" for i in range(1, len(moves) + 1)]
        steps += [
            Step(n, "variant", parent, move.to_dict()) for n, move in zip(names, moves, strict=True)
        ]
        volumes.append([parent, factor, names])
    record = {
        "precision": options.precision,
        "supercell": list(repeats),
        "displacement": scan.phonon_displacement,
        "relax_ions": relax_ions,
        "volumes": volumes,
    }
    root = displacements._tight(calc)
    return Workflow(f"Thermal expansion: {label}", root, tuple(steps), Study(KIND, record))


def load(workdir: str | Path) -> QhaData:
    """The study in ``workdir``, from the volumes whose runs are all done."""
    from pwgui.core.workflow.phonon_data import TEMPERATURES

    runs = displacements.Runs(Path(workdir), KIND, "thermal expansion")
    base = runs.workflow.root.structure
    notes: list[str] = []
    points: list[VolumePoint] = []
    volumes = runs.options.get("volumes") or []
    state, waiting = runs.waiting([n for parent, _, names in volumes for n in (parent, *names)])
    if waiting:
        notes.append(waiting)
    for parent, _factor, names in volumes:
        if runs.waiting([parent, *names])[1]:
            continue
        structure, results = runs.at_rest(parent)
        if parent == ROOT:
            base = structure
        seen = notes if not points else None  # the same at every volume: said once
        model = runs.model(structure, results.forces_ev_ang, names, seen)
        modes, weights = displacements.mesh_modes(model, dos_mesh(structure, PostOptions()))
        thermo = None
        try:
            thermo = mode_thermodynamics(modes, weights, structure.nat, TEMPERATURES)
        except PhononError as exc:
            notes.append(f"{parent} is left out: {exc}")
        volume = float(abs(np.linalg.det(structure.cell)))
        highest = float(np.max(modes))
        points.append(
            VolumePoint(
                parent, volume, float(results.energy_ev), thermo, highest, results.pressure_gpa
            )
        )
    result, error = None, ""
    good = [(p, p.thermo) for p in points if p.thermo is not None]
    try:
        result = quasi_harmonic(
            [p.volume for p, _ in good], [p.energy_ev for p, _ in good], [h for _, h in good],
            base.nat,
        )  # fmt: skip
    except ValueError as exc:
        error = str(exc)
    if result is not None:
        if result.stopped:
            notes.append(result.stopped)
        notes += _noisy_energies(result, [p for p, _ in good])
    if not _cubic(base):
        notes.append(
            "The cell keeps its shape at every volume: the expansion of its single axes is not "
            "calculated."
        )
    if len({int(z) for z in base.numbers}) > 1:
        notes.append("No LO-TO splitting: its share of the free energy is left out.")
    return QhaData(
        runs.workflow.name, state, base, runs.repeats, tuple(points), result, error, tuple(notes)
    )


def _noisy_energies(result: QuasiHarmonic, points: list[VolumePoint]) -> list[str]:
    pressures = [p.pressure_gpa for p in points if p.pressure_gpa is not None]
    if len(pressures) != len(points):
        return []
    energy = result.static_bulk_modulus
    stress = bulk_modulus_of_stress([p.volume for p in points], pressures, result.static_volume)
    if abs(energy / stress - 1) <= MAX_MODULUS_DIFFERENCE:
        return []
    return [
        f"The bulk modulus from the energies ({energy:.0f} GPa) and from the stress ({stress:.0f} "
        "GPa) differ: the energies are too noisy for a reliable expansion. Raise the cutoff."
    ]


def _cubic(structure: Structure) -> bool:
    try:
        return symmetry_info(structure).crystal_system == "cubic"
    except StructureError:
        return False


def qha_csv(result: QuasiHarmonic) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["T_K", "V_A3", "alpha_V_1_K", "B_T_GPa", "F_eV", "Cv_eV_K", "Cp_eV_K"])
    for row in zip(
        result.temperatures, result.volume, result.expansion, result.bulk_modulus,
        result.free_energy, result.heat_capacity_v, result.heat_capacity_p, strict=True,
    ):  # fmt: skip
        writer.writerow([f"{x:.8g}" for x in row])
    return out.getvalue()


__all__ = ["KIND", "QhaData", "VolumePoint", "load", "plan", "qha_csv"]
