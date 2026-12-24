# SPDX-License-Identifier: GPL-3.0-or-later
"""Superconductivity of a workflow's EPW steps (M6 WP13). File I/O: off the GUI thread."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe import epw, supercond
from pwgui.core.qe.pw_input import DEFAULT_PREFIX
from pwgui.core.qe.supercond import Eigenvalues, Gap, Spectrum, TcEstimate
from pwgui.core.structure.symmetry import crystal_rotations
from pwgui.core.workflow.mobility_data import input_value, wannier_unconverged
from pwgui.core.workflow.model import Step, Workflow
from pwgui.errors import PwguiError, WorkflowError

#: the density of states on the fine k-mesh may differ by this fraction from a dense mesh's
MAX_DOS_ERROR = 0.1
_DENSE_POINTS = 48
#: interpolated bands may break the symmetry by this fraction of the electron smearing
MAX_ASYMMETRY = 0.5
_CHECK_POINTS = 24
#: λ with and without a broadening of the phonons may differ by this fraction
MAX_BROADENING_ERROR = 0.05
#: more imaginary modes than this fraction and the coupling lacks them
MAX_IMAGINARY_WEIGHT = 0.001
#: a gap below this fraction of that at the lowest temperature has closed
CLOSED = 0.02
#: a lowest gap below this fraction of the highest means states without partners
UNPAIRED = 0.05


@dataclass(frozen=True, eq=False)
class SupercondData:
    """``spectrum`` is None until the ``a2f`` step has finished (``error`` says why)."""

    name: str
    state: str
    spectrum: Spectrum | None = None
    muc: float = 0.1  # the runs' μ*
    fermi_ev: float = 0.0
    dos: float = 0.0  # at the Fermi level: per spin, eV and cell
    eigenvalues: Eigenvalues | None = None
    mode: str = ""  # of the gap: "isotropic" or "anisotropic"
    gaps: tuple[Gap, ...] = ()
    #: (temperature, gaps in meV, weight on the Fermi surface) of the anisotropic gap
    distributions: tuple[tuple[float, NDArray[np.float64], NDArray[np.float64]], ...] = ()
    k_mesh: tuple[int, int, int] | None = None
    q_mesh: tuple[int, int, int] | None = None
    notes: tuple[str, ...] = ()
    error: str = ""

    def estimate(self, muc: float | None = None) -> TcEstimate | None:
        """Tc from α²F, for the runs' μ* or another one."""
        if self.spectrum is None:
            return None
        return supercond.tc_estimates(self.spectrum, self.muc if muc is None else muc)

    def is_open(self, gap: Gap) -> bool:
        return gap.converged and gap.highest > CLOSED * self.gaps[0].highest

    @property
    def closing(self) -> tuple[float, float | None] | None:
        """The gap closes between these temperatures (K); None as the second: it is still open at
        the last one."""
        ordered = sorted(self.gaps, key=lambda g: g.temperature)
        found = [g.temperature for g in ordered if self.is_open(g)]
        if not found:
            return None
        beyond = [g.temperature for g in ordered if g.temperature > found[-1]]
        return found[-1], beyond[0] if beyond else None

    @property
    def tc(self) -> float | None:
        """The isotropic equation's Tc (K)."""
        return self.eigenvalues.tc if self.eigenvalues is not None else None

    @property
    def gap_ratio(self) -> float | None:
        """2Δ/(k_B Tc) of the isotropic gap at the lowest temperature: 3.53 at weak coupling."""
        if self.mode != "isotropic" or not self.gaps or not self.tc:
            return None
        first = min(self.gaps, key=lambda g: g.temperature)
        low = first.converged and first.temperature < 0.5 * self.tc
        return 2 * first.gap / (supercond.KB_MEV * self.tc) if low else None


def _mesh(path: Path, letter: str) -> tuple[int, int, int] | None:
    found = [input_value(path, f"n{letter}f{i}") for i in (1, 2, 3)]
    if None in found:
        return None
    a, b, c = (int(n or 0) for n in found)
    return a, b, c


def _surface_notes(
    workflow: Workflow,
    steps: Path,
    spectrum: Spectrum,
    fermi: float,
    mesh: tuple[int, int, int] | None,
) -> list[str]:
    """Whether the interpolated bands and the fine mesh describe the Fermi surface."""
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
    smearing = spectrum.electron_smearing_ev
    if max(mesh) < _DENSE_POINTS:
        n1, n2, n3 = (max(1, round(n * _DENSE_POINTS / max(mesh))) for n in mesh)
        n3 = 1 if epw.is_slab(root.structure) else n3
        spinors = root.get("system", "noncolin", False) is True
        fine, dense = (
            supercond.dos_at(h, m, fermi, smearing, spinors) for m in (mesh, (n1, n2, n3))
        )
        if dense > 0 and abs(fine / dense - 1) > MAX_DOS_ERROR:
            notes.append(
                f"The fine k-mesh does not sample the Fermi surface well: it gives {fine:.3g} "
                f"states per spin and eV at the Fermi level, {n1}×{n2}×{n3} points {dense:.3g}. "
                "λ is proportional to it: use a smaller fine k-spacing."
            )
    error = epw.fermi_symmetry_error(
        h,
        crystal_rotations(root.structure),
        (min(mesh[0], _CHECK_POINTS), min(mesh[1], _CHECK_POINTS), min(mesh[2], _CHECK_POINTS)),
        fermi,
        2 * smearing,
    )
    if error > MAX_ASYMMETRY * smearing:
        notes.append(
            f"The interpolated bands break the crystal's symmetry by up to {error:.2g} eV at the "
            f"Fermi level (the smearing is {smearing:g} eV): λ is unreliable. Use a denser coarse "
            "k-mesh (Wannier k-spacing) or explicit projections."
        )
    frozen = input_value(steps / "epw" / "epw.in", "dis_froz_max")
    window = input_value(steps / "a2f" / "epw.in", "fsthick")
    if frozen is not None and window is not None and fermi + window > frozen:
        notes.append(
            f"The Wannier functions follow the bands exactly up to {frozen:.2f} eV only, but the "
            f"Fermi window ends at {fermi + window:.2f} eV: check the bands with the Wannier "
            "functions property."
        )
    return notes


def _imaginary_note(steps: Path) -> list[str]:
    from pwgui.core.workflow.phonon_data import load_phonons

    try:
        data = load_phonons(steps.parent)
    except (OSError, PwguiError):
        return []
    from pwgui.core.qe.phonon import imaginary_weight

    if data.dos is None or imaginary_weight(data.dos) <= MAX_IMAGINARY_WEIGHT:
        return []
    return [
        "Some phonons are imaginary and are left out of the coupling: the structure is not at a "
        "minimum, or the phonons' meshes are too coarse. Do not use λ before that is settled."
    ]


def load_supercond(workdir: str | Path) -> SupercondData:
    from pwgui.core.run.workflow import STEPS_DIR, WORKFLOW_FILE, attach_workflow
    from pwgui.core.workflow.analysis import analyze_step, load_step_results

    workdir = Path(workdir)
    try:
        workflow = Workflow.load(workdir / WORKFLOW_FILE)
    except (OSError, ValueError, KeyError) as exc:
        raise WorkflowError(f"{workdir}: no workflow can be read ({exc}).") from None
    wanted = [s for s in workflow.steps if s.kind in ("a2f", "eliashberg")]
    if not wanted:
        raise WorkflowError(f"{workflow.name}: no superconductivity (EPW) step.")
    job = attach_workflow(workdir)
    states = job.step_states() if job is not None else {}
    entries: dict[str, Any] = job.info().get("steps", {}) if job is not None else {}
    steps, kinds = workdir / STEPS_DIR, list(workflow.root.structure.kinds)
    notes: list[str] = []

    def results(step: Step) -> dict[str, Any] | None:
        state = states.get(step.name, "pending")
        if state != "done":
            reason = str(entries.get(step.name, {}).get("error") or "")
            notes.append(f"Step {step.name}: {reason or state + '.'}")
            return None
        try:
            try:
                return load_step_results(steps / step.name)
            except PwguiError:
                analyze_step(steps, step, kinds)
                return load_step_results(steps / step.name)
        except (OSError, PwguiError) as exc:
            notes.append(f"Step {step.name}: {exc}")
            return None

    found = {step.name: results(step) for step in wanted}
    state = next((s for s in ("failed", "running", "pending", "cancelled", "timeout")
                  if any(states.get(w.name, "pending") == s for w in wanted)), "done")  # fmt: skip
    muc = float(wanted[0].options.get("supercond_muc", 0.1))
    a2f = found.get("a2f")
    if a2f is None:
        return SupercondData(workflow.name, state, muc=muc, notes=tuple(notes),
                             error=" ".join(notes))  # fmt: skip
    spectrum = Spectrum(
        np.asarray(a2f["energies_mev"], float),
        np.asarray(a2f["a2f"], float),
        np.asarray(a2f["cumulative"], float),
        float(a2f["summed_lambda"]),
        float(a2f["electron_smearing_ev"]),
    )
    fermi = float(a2f["fermi_ev"])
    inp = steps / "a2f" / "epw.in"
    k_mesh = _mesh(inp, "k")
    checks = _imaginary_note(steps) + _surface_notes(workflow, steps, spectrum, fermi, k_mesh)
    if wannier_unconverged(steps / "epw"):
        checks.insert(
            0,
            "The Wannier functions did not converge: do not use this coupling. Set another "
            "number of Wannier functions, projections or meshes.",
        )
    if abs(spectrum.coupling - spectrum.summed_lambda) > MAX_BROADENING_ERROR * abs(
        spectrum.summed_lambda
    ):
        checks.append(
            f"λ is {spectrum.coupling:.3f} from α²F but {spectrum.summed_lambda:.3f} without "
            "broadening the phonons: soft modes carry much of it. Use a finer q-mesh."
        )
    eigenvalues, mode = None, ""
    gaps: tuple[Gap, ...] = ()
    distributions: tuple[tuple[float, NDArray[np.float64], NDArray[np.float64]], ...] = ()
    if (tc := found.get("tc")) is not None:
        eigenvalues = Eigenvalues(
            np.asarray(tc["temperatures"], float), np.asarray(tc["eigenvalues"], float)
        )
        if eigenvalues.tc is None:
            checks.append(
                "The isotropic Eliashberg equation has no Tc between "
                f"{eigenvalues.temperatures[0]:.3g} and {eigenvalues.temperatures[-1]:.3g} K."
            )
    if (gap := found.get("gap")) is not None:
        gaps = tuple(Gap(**g) for g in gap["gaps"])
        mode = str(gap["mode"])
        distributions = tuple(
            (float(t), np.asarray(x, float), np.asarray(y, float))
            for t, x, y in gap["distributions"]
        )
        first = min(gaps, key=lambda g: g.temperature)
        if mode == "anisotropic" and first.lowest < UNPAIRED * first.highest:
            checks.append(
                f"Parts of the Fermi surface have no gap ({first.lowest:.2g} of "
                f"{first.highest:.2g} meV at {first.temperature:g} K): on coarse fine meshes some "
                "states find none to pair with. Use a smaller fine q-spacing."
            )
        asked = input_value(steps / "gap" / "epw.in", "nstemp")
        if not gaps[-1].converged:
            checks.append(
                f"The gap equations did not converge at {gaps[-1].temperature:g} K, where EPW "
                "stopped: expected at and above Tc."
            )
        elif asked is not None and len(gaps) < asked:
            checks.append(f"EPW solved {len(gaps)} of {asked:.0f} temperatures.")
    return SupercondData(
        workflow.name,
        state,
        spectrum,
        muc,
        fermi,
        float(a2f["dos"]),
        eigenvalues,
        mode,
        gaps,
        distributions,
        k_mesh,
        _mesh(inp, "q"),
        (*notes, *checks),
    )


def supercond_csv(data: SupercondData) -> str:
    """The spectrum, then the gap by temperature."""
    if data.spectrum is None:
        raise WorkflowError(f"{data.name}: no Eliashberg function to export.")
    s = data.spectrum
    lines = ["energy_mev,a2f,lambda_cumulative"]
    for row in zip(s.energies_mev, s.a2f, s.cumulative, strict=True):
        lines.append(",".join(f"{v:.6g}" for v in row))
    if data.gaps:
        lines += ["", "temperature_k,gap_mev,lowest_mev,highest_mev,free_energy_mev,converged"]
        for g in data.gaps:
            values = (g.temperature, g.gap, g.lowest, g.highest, g.free_energy)
            lines.append(",".join(f"{v:.6g}" for v in values) + f",{int(g.converged)}")
    return "\n".join(lines) + "\n"


__all__ = ["SupercondData", "load_supercond", "supercond_csv"]
