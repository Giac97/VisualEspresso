# SPDX-License-Identifier: GPL-3.0-or-later
"""Carrier mobilities of a workflow's EPW steps (M6 WP9). File I/O: off the GUI thread."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pwgui.core.qe import epw
from pwgui.core.qe.epw import CARRIERS, Mobility
from pwgui.core.qe.options import occupied_bands
from pwgui.core.qe.phonon import charge_sum, read_dielectric
from pwgui.core.qe.pw_input import DEFAULT_PREFIX
from pwgui.core.qe.wannier import read_wout
from pwgui.core.structure.model import Structure
from pwgui.core.structure.symmetry import crystal_rotations
from pwgui.core.workflow.model import Workflow
from pwgui.errors import PwguiError, WorkflowError


@dataclass(frozen=True)
class MobilityData:
    """``carriers`` is empty until a carrier's step has finished (``error`` says why)."""

    name: str
    state: str
    carriers: tuple[Mobility, ...] = ()
    fine_mesh: tuple[int, int, int] | None = None
    notes: tuple[str, ...] = ()
    impurities_cm3: float = 0.0  # ionized impurities besides the phonons
    error: str = ""


def input_value(path: Path, key: str) -> float | None:
    """A number PWGui wrote into an EPW input."""
    try:
        found = re.search(rf"^\s*{key}\s*=\s*(\S+)", path.read_text(), re.M)
        return float(found[1].lower().replace("d", "e")) if found else None
    except (OSError, ValueError):
        return None


#: interpolated bands may break the symmetry by this fraction of k_B T before a note says so
MAX_ASYMMETRY_KT = 0.25
#: the Born charges may add up to this much per atom (e): a coarser SCF k-mesh spoils the coupling
MAX_CHARGE_SUM = 0.05
#: a mobility tensor may break the symmetry by this fraction of its average
MAX_TENSOR_ASYMMETRY = 0.1
#: the carriers' conductivity mass on the fine mesh may differ by this fraction from a dense mesh's
MAX_MASS_ERROR = 0.1
#: Hall factors outside this range come from a mesh that does not sample the carriers
HALL_RANGE = (0.2, 5.0)
_DENSE_POINTS = 48
#: fine mesh points may lie this many screening wavevectors apart
MAX_SCREENING_SPACING = 2.0
#: carriers reach this many k_B T beyond the Fermi level
_TAIL_KT = 5.0
#: points per direction for the symmetry check (a denser fine mesh finds nothing more)
_CHECK_POINTS = 24


def _band_notes(
    workflow: Workflow, steps: Path, result: Mobility, mesh: tuple[int, int, int] | None
) -> list[str]:
    """What the interpolated bands say about the result: whether the fine mesh samples the band
    edge, and whether the edge has the crystal's symmetry."""
    root = workflow.calculation_of("epw")
    prefix = str(root.get("control", "prefix", DEFAULT_PREFIX))
    path = steps / "epw" / f"{prefix}_hr.dat"
    if mesh is None or not path.is_file():  # not fetched
        return []
    try:
        h = epw.read_hamiltonian(path)
    except epw.EpwError:
        return []
    notes = []
    occupied = occupied_bands(root)
    holes = result.carrier == "holes"
    coldest = float(np.min(result.temperatures))
    if max(mesh) < _DENSE_POINTS:
        n1, n2, n3 = (max(1, round(n * _DENSE_POINTS / max(mesh))) for n in mesh)
        n3 = 1 if result.slab else n3
        fine, dense = (
            epw.conductivity_mass(
                h,
                np.asarray(root.structure.cell),
                m,
                occupied,
                result.carrier,
                coldest,
                2 if result.slab else 3,
            )
            for m in (mesh, (n1, n2, n3))
        )
        if abs(dense / fine - 1) > MAX_MASS_ERROR:
            notes.append(
                f"The fine mesh is too coarse for the {result.carrier} at {coldest:g} K: their "
                f"conductivity mass is {fine:.2f} m_e on it and {dense:.2f} on {n1}×{n2}×{n3} "
                f"points. That alone changes the mobility by a factor of about {fine / dense:.2g}. "
                "Use a smaller fine mesh spacing."
            )
    error = epw.symmetry_error(
        h,
        crystal_rotations(root.structure),
        (min(mesh[0], _CHECK_POINTS), min(mesh[1], _CHECK_POINTS), min(mesh[2], _CHECK_POINTS)),
        occupied - 1 if holes else occupied,
        "top" if holes else "bottom",
    )
    kt = epw.KB_EV * coldest
    if error > MAX_ASYMMETRY_KT * kt:
        notes.append(
            f"The interpolated bands break the crystal's symmetry by {error * 1000:.0f} meV "
            f"near the {'valence' if holes else 'conduction'} band edge (k_B T is "
            f"{kt * 1000:.0f} meV): the mobility of the {result.carrier} is unreliable. Use "
            "denser coarse meshes (Wannier k-spacing, phonon q-spacing)."
        )
    return notes


def _impurity_notes(
    structure: Structure, steps: Path, found: list[Mobility], mesh: tuple[int, int, int]
) -> list[str]:
    """Whether the fine mesh resolves the small angles by which screened impurities scatter."""
    try:
        dielectric = next(
            (d for p in sorted((steps / "q2r").glob("*.fc")) if (d := read_dielectric(p))), None
        )
    except (OSError, PwguiError):
        return []
    if dielectric is None:
        return []
    epsilon = float(np.trace(dielectric.epsilon)) / 3
    reciprocal = 2 * np.pi * np.linalg.inv(np.asarray(structure.cell, float)).T
    spacing = float(np.max(np.linalg.norm(reciprocal, axis=1) / np.array(mesh)))
    n = max(m.concentration_cm3 for m in found)
    coldest = min(float(np.min(m.temperatures)) for m in found)
    screening = epw.screening_wavevector(n, coldest, epsilon)
    if spacing <= MAX_SCREENING_SPACING * screening:
        return []
    return [
        f"The fine mesh ({spacing:.2g} Å⁻¹ between points) does not resolve the small angles by "
        f"which screened impurities scatter (about {screening:.2g} Å⁻¹ at {coldest:g} K): their "
        "effect is probably underestimated. Compare with a finer mesh."
    ]


def wannier_unconverged(epw_dir: Path) -> bool:
    for path in epw_dir.glob("*.wout"):
        try:
            return not read_wout(path).converged
        except PwguiError:
            return True
    return False  # not fetched


def load_mobility(workdir: str | Path) -> MobilityData:
    from pwgui.core.run.workflow import STEPS_DIR, WORKFLOW_FILE, attach_workflow
    from pwgui.core.workflow.analysis import analyze_step, load_step_results

    workdir = Path(workdir)
    try:
        workflow = Workflow.load(workdir / WORKFLOW_FILE)
    except (OSError, ValueError, KeyError) as exc:
        raise WorkflowError(f"{workdir}: no workflow can be read ({exc}).") from None
    wanted = [s for s in workflow.steps if s.kind == "mob"]
    if not wanted:
        raise WorkflowError(f"{workflow.name}: no mobility (EPW) step.")
    job = attach_workflow(workdir)
    states = job.step_states() if job is not None else {}
    structure = workflow.root.structure
    rotations = crystal_rotations(structure)
    steps, kinds = workdir / STEPS_DIR, list(structure.kinds)
    found: list[Mobility] = []
    notes: list[str] = []
    mesh: tuple[int, int, int] | None = None
    impurities = 0.0
    for step in wanted:
        state = states.get(step.name, "pending")
        if state != "done":
            notes.append(f"Step {step.name}: {state}.")
            continue
        stepdir = steps / step.name
        try:
            try:
                data = load_step_results(stepdir)
            except PwguiError:
                analyze_step(steps, step, kinds)
                data = load_step_results(stepdir)
        except (OSError, PwguiError) as exc:
            notes.append(f"Step {step.name}: {exc}")
            continue
        result = Mobility(
            data["carrier"],
            np.asarray(data["temperatures"], float),
            np.asarray(data["fermi_ev"], float),
            float(data["concentration_cm3"]),
            np.asarray(data["bte"], float),
            np.asarray(data["serta"], float),
            int(data["iterations"]),
            bool(data["converged"]),
            bool(data.get("slab", False)),
            str(data.get("hall_axis", "")),
            np.asarray(data["hall_factor"], float) if "hall_factor" in data else None,
        )
        found.append(result)
        inp = stepdir / step.input_name
        sizes = [input_value(inp, f"nkf{i}") for i in (1, 2, 3)]
        if None not in sizes:
            mesh = tuple(int(n or 0) for n in sizes)  # type: ignore[assignment]
        if not result.converged:
            notes.append(
                f"The Boltzmann equation of the {result.carrier} did not converge in "
                f"{result.iterations} iterations."
            )
        asymmetry = result.asymmetry(np.asarray(structure.cell), rotations)
        if asymmetry > MAX_TENSOR_ASYMMETRY:
            notes.append(
                f"The mobility tensor of the {result.carrier} breaks the crystal's symmetry by "
                f"{asymmetry:.0%}: its error is at least that large. Use denser fine and coarse "
                "meshes."
            )
        notes += _band_notes(workflow, steps, result, mesh)
        if result.hall_factor is not None:
            low, high = HALL_RANGE
            bad = [
                f"{r:.2g} at {t:g} K"
                for r, t in zip(result.hall_factor, result.temperatures, strict=True)
                if not low < r < high
            ]
            if bad:
                notes.append(
                    f"The Hall factor of the {result.carrier} ({', '.join(bad)}) should be near 1: "
                    "the fine mesh does not sample the carriers. Use a smaller fine mesh spacing."
                )
        impurities = max(impurities, input_value(inp, "ii_n") or 0.0)
        edge, window = input_value(inp, "fermi_energy"), input_value(inp, "fsthick")
        if edge is not None and window is not None:
            sign = -1.0 if result.carrier == "holes" else 1.0
            inside = sign * (result.fermi_ev - edge)
            need = float(np.max(inside + _TAIL_KT * epw.KB_EV * result.temperatures))
            if np.max(inside) > 0 and need > window:
                notes.append(
                    f"The Fermi level lies {np.max(inside):.2f} eV inside the band of the "
                    f"{result.carrier}: the energy window ({window:g} eV) cuts off carriers, use "
                    f"at least {need:.2f} eV."
                )
        frozen = input_value(steps / "epw" / step.input_name, "dis_froz_max")
        if edge is None or window is None or frozen is None or result.carrier == "holes":
            continue
        if edge + window > frozen:
            notes.append(
                f"The Wannier functions follow the bands exactly up to {frozen:.2f} eV only, but "
                f"the electrons' window ends at {edge + window:.2f} eV: check the bands with the "
                "Wannier functions property."
            )
    if impurities and found and mesh is not None:
        notes += _impurity_notes(structure, steps, found, mesh)
    charge = charge_sum(steps / "ph") if found else None
    if charge is not None and abs(charge) > MAX_CHARGE_SUM:
        notes.insert(
            0,
            f"The Born charges add up to {charge:.2f} e per atom instead of 0: ph.x's potentials "
            "are wrong at small q, and so is the coupling. Use a denser k-mesh for the SCF.",
        )
    if found and wannier_unconverged(steps / "epw"):
        notes.insert(
            0,
            "The Wannier functions did not converge: do not use these mobilities. Set another "
            "number of Wannier functions, projections or meshes.",
        )
    found.sort(key=lambda m: CARRIERS.index(m.carrier))
    worst = next((s for s in ("failed", "running", "pending", "skipped", "cancelled", "timeout")
                  if any(states.get(w.name, "pending") == s for w in wanted)), "done")  # fmt: skip
    error = "" if found else " ".join(notes)
    return MobilityData(workflow.name, worst, tuple(found), mesh, tuple(notes), impurities, error)


def mobility_csv(data: MobilityData) -> str:
    """One line per carrier and temperature: averages and the full tensor (cm²/Vs)."""
    if not data.carriers:
        raise WorkflowError(f"{data.name}: no mobility to export.")
    axes = [a + b for a in "xyz" for b in "xyz"]
    head = "carrier,temperature_k,fermi_ev,mobility,mobility_serta," + ",".join(axes)
    hall = any(m.hall_factor is not None for m in data.carriers)
    lines = [head + (",hall_factor,hall_mobility" if hall else "")]
    for m in data.carriers:
        for i, t in enumerate(m.temperatures):
            values = [t, m.fermi_ev[i], m.average[i], m.average_serta[i], *m.bte[i].ravel()]
            if m.hall_factor is not None and m.hall_mobility is not None:
                values += [m.hall_factor[i], m.hall_mobility[i]]
            lines.append(m.carrier + "," + ",".join(f"{v:.6g}" for v in values))
    return "\n".join(lines) + "\n"


__all__ = [
    "MobilityData",
    "input_value",
    "load_mobility",
    "mobility_csv",
    "wannier_unconverged",
]
