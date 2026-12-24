# SPDX-License-Identifier: GPL-3.0-or-later
"""Quasiparticle energies of a workflow's ``gw`` step (M6 WP7): on the mesh, along the band path
(DFT bands plus interpolated corrections) and in the convergence check. File I/O: off the GUI
thread."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe import gw
from pwgui.core.qe.electronic import BandStructure, read_bands
from pwgui.core.qe.results import read_pw_xml
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.model import Step, Workflow
from pwgui.errors import PwguiError, WorkflowError

#: when the last increase of a parameter changes the gap by more than this (eV), the full value
#: is not converged either
CONVERGED_EV = 0.05
SPINS = ("up", "down")


@dataclass(frozen=True, eq=False)
class QpBands:
    """DFT and quasiparticle bands along the path (point, corrected band), relative to the DFT
    valence band maximum on the mesh; ``dft_all_ev`` has every DFT band."""

    distances: NDArray[np.float64]
    ticks: tuple[tuple[float, str], ...]
    dft_all_ev: NDArray[np.float64]
    dft_ev: NDArray[np.float64]
    qp_ev: NDArray[np.float64]
    dft_gap: gw.Gap
    qp_gap: gw.Gap
    labels: tuple[str | None, ...]  # of every point (None: not a vertex)
    kpoints: NDArray[np.float64] | None = None  # crystal coordinates
    down: QpBands | None = None  # spin down; the gaps are those of both spins

    def channels(self) -> tuple[QpBands, ...]:
        return (self,) if self.down is None else (self, self.down)


@dataclass(frozen=True)
class CheckResult:
    """The gap of a run with fewer bands or a smaller dielectric matrix."""

    parameter: str  # "bands" or "block"
    bands: int
    block_ry: float
    gap_ev: float
    direct_ev: float
    block_size: int = 0  # G-vectors of the matrix


@dataclass(frozen=True, eq=False)
class GwData:
    name: str
    state: str
    energies: gw.QpEnergies | None = None
    dft_gap: gw.Gap | None = None
    qp_gap: gw.Gap | None = None
    bands: QpBands | None = None
    nbnd: int = 0
    block_ry: float = 0.0
    checks: tuple[CheckResult, ...] = ()  # the full run last, for each parameter
    notes: tuple[str, ...] = ()
    error: str = ""

    def convergence(self) -> dict[str, float]:
        """How much the last increase of each parameter changed the gap (eV). Matrices grow by
        whole shells of G-vectors: runs with the full run's matrix say nothing about its size."""
        out: dict[str, float] = {}
        for parameter in ("bands", "block"):
            rows = [c for c in self.checks if c.parameter == parameter]
            if not rows:
                continue
            smaller = [
                c
                for c in rows[:-1]
                if (parameter == "bands" and c.bands < rows[-1].bands)
                or (parameter == "block" and c.block_size < rows[-1].block_size)
            ]
            if smaller:
                out[parameter] = rows[-1].gap_ev - smaller[-1].gap_ev
        return out


def energies(data: dict[str, Any]) -> gw.QpEnergies:
    mesh = [int(n) for n in data["mesh"]]

    def channel(suffix: str, down: gw.QpEnergies | None = None) -> gw.QpEnergies:
        z = np.asarray(data[f"z{suffix}"], float)
        return gw.QpEnergies(
            np.asarray(data["kpoints"], float),
            np.asarray(data["bands"], int),
            np.asarray(data[f"dft_ev{suffix}"], float),
            np.asarray(data[f"correction_ev{suffix}"], float),
            np.where(z < 0, np.nan, z),
            int(data[f"occupied{suffix}"]),
            (mesh[0], mesh[1], mesh[2]),
            down,
        )

    return channel("", channel("_down") if "dft_ev_down" in data else None)


def corrected_bands(
    qp: gw.QpEnergies, bands: BandStructure, vbm_ev: float, structure: Structure
) -> QpBands:
    """``bands`` (pw.x along the path) with the corrections of ``qp``. ``vbm_ev``: the DFT valence
    band maximum on the mesh, which ``qp`` refers to, on pw.x's scale."""
    points = bands.kpoints @ np.asarray(structure.cell, float).T / (2 * np.pi)
    if qp.bands[-1] > bands.nbands:
        raise gw.GwError(f"The path has {bands.nbands} bands, not the {qp.bands[-1]} corrected.")
    channels = qp.channels()
    if bands.nspin != len(channels):
        raise gw.GwError("The path and the GW run differ in their spin treatment.")
    rotations = gw.symmorphic_rotations(structure)
    every = [energies - vbm_ev for energies in bands.energies_ev]
    dft = [e[:, qp.bands - 1] for e in every]
    corrected = [
        d + gw.interpolate_corrections(c, rotations, points)
        for d, c in zip(dft, channels, strict=True)
    ]

    def edges(energies: list[NDArray[np.float64]]) -> gw.Gap:
        return gw.spin_gap(
            [(e, c.bands, c.occupied) for e, c in zip(energies, channels, strict=True)]
        )

    dft_gap, qp_gap = edges(dft), edges(corrected)
    labels = tuple(bands.label_at(k) for k in range(bands.nk))
    out: QpBands | None = None
    for e, d, q in reversed(list(zip(every, dft, corrected, strict=True))):
        out = QpBands(bands.distances, bands.ticks, e, d, q, dft_gap, qp_gap, labels, points, out)
    assert out is not None
    return out


def load_gw(workdir: str | Path) -> GwData:
    """The ``gw`` step of the workflow in ``workdir`` and what belongs to it."""
    from pwgui.core.run.workflow import STEPS_DIR, WORKFLOW_FILE, attach_workflow
    from pwgui.core.workflow.analysis import analyze_step, load_step_results, step_xml

    workdir = Path(workdir)
    try:
        workflow = Workflow.load(workdir / WORKFLOW_FILE)
    except (OSError, ValueError, KeyError) as exc:
        raise WorkflowError(f"{workdir}: no workflow can be read ({exc}).") from None
    runs = [s for s in workflow.steps if s.kind == "gw"]
    main = next((s for s in runs if not s.options.get("check")), None)
    if main is None:
        raise WorkflowError(f"{workflow.name}: no GW step.")
    job = attach_workflow(workdir)
    states = job.step_states() if job is not None else {}
    entries = job.info().get("steps", {}) if job is not None else {}
    steps, kinds = workdir / STEPS_DIR, list(workflow.root.structure.kinds)
    state = states.get(main.name, "pending")
    if state != "done":
        return GwData(workflow.name, state, error=f"The GW step has not finished ({state}).")

    def results(step: Step) -> dict[str, Any]:
        try:
            return load_step_results(steps / step.name)
        except PwguiError:
            analyze_step(steps, step, kinds, entries)
            return load_step_results(steps / step.name)

    try:
        main_data = results(main)
        qp = energies(main_data)
    except (OSError, PwguiError) as exc:
        return GwData(workflow.name, state, error=str(exc))
    qp_gap = qp.qp_gap()
    text = (steps / main.name / main.input_name).read_text()
    nbnd = int(text.split("% GbndRnge")[1].split("|")[1])
    block = float(text.split("NGsBlkXp=")[1].split()[0])
    notes: list[str] = []
    checks: list[CheckResult] = []
    for step in runs:
        if not step.options.get("check"):
            continue
        if states.get(step.name) != "done":
            notes.append(f"Step {step.name}: {states.get(step.name, 'pending')}.")
            continue
        try:
            raw = results(step)
            found = energies(raw)
        except (OSError, PwguiError) as exc:
            notes.append(f"Step {step.name}: {exc}")
            continue
        edges = found.qp_gap()
        checks.append(
            CheckResult(
                str(step.options["check"]),
                int(step.options["check_bands"]),
                float(step.options["check_block_ry"]),
                edges.gap_ev,
                edges.direct_ev,
                int(raw["block_size"]),
            )
        )
    # the same bands as the cheaper runs
    first, last = gw.edge_bands([c.occupied for c in qp.channels()])
    same = (qp.bands >= first) & (qp.bands <= last)
    full = gw.spin_gap([(c.qp_ev[:, same], c.bands[same], c.occupied) for c in qp.channels()])
    for parameter in ("bands", "block"):
        if any(c.parameter == parameter for c in checks):
            size = int(main_data["block_size"])
            checks.append(CheckResult(parameter, nbnd, block, full.gap_ev, full.direct_ev, size))
    path = None
    band_step = next((s for s in workflow.steps if s.kind == "bands" and s.options.get("gw")), None)
    if band_step is not None and states.get(band_step.name) == "done":
        from pwgui.core.workflow.electronic_data import bands_from_results

        try:
            nscf_xml = step_xml(steps / "gwnscf", entries.get("gwnscf"))
            nscf = read_pw_xml(nscf_xml)
            mesh_bands = read_bands(nscf_xml).energies_ev
            vbm = max(
                float(mesh_bands[s][:, c.occupied - 1].max())
                for s, c in enumerate(qp.channels())
                if c.occupied
            )
            # the XML knows no species labels; they lower the symmetry
            structure = workflow.root.structure.replace(
                op="final", cell=nscf.structure.cell, positions=nscf.structure.positions
            )
            path = corrected_bands(qp, bands_from_results(results(band_step)), vbm, structure)
        except (OSError, PwguiError) as exc:
            notes.append(f"Bands along the path: {exc}")
    elif band_step is not None:
        notes.append(f"Step {band_step.name}: {states.get(band_step.name, 'pending')}.")
    return GwData(
        workflow.name,
        state,
        qp,
        qp.dft_gap(),
        qp_gap,
        path,
        nbnd,
        block,
        tuple(sorted(checks, key=lambda c: (c.parameter, c.bands, c.block_ry))),
        tuple(notes),
    )


def k_text(k: NDArray[np.float64]) -> str:
    return "(" + ", ".join(f"{x:.3f}".rstrip("0").rstrip(".") for x in k + 0.0) + ")"


def gw_csv(data: GwData) -> str:
    """Every corrected state: k (crystal), band, DFT and quasiparticle energy, correction, Z;
    the spin first in spin-polarized runs."""
    if data.energies is None:
        raise gw.GwError(data.error or "No quasiparticle energies.")
    qp = data.energies
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    columns = ["k1", "k2", "k3", "band", "e_dft_ev", "e_qp_ev", "correction_ev", "z"]
    polarized = qp.down is not None
    writer.writerow(["spin", *columns] if polarized else columns)
    for spin, part in zip(SPINS, qp.channels(), strict=False):
        for i, k in enumerate(part.kpoints):
            for j, band in enumerate(part.bands):
                row = [*([spin] if polarized else []), *(f"{x:.6f}" for x in k), int(band)]
                values = (part.dft_ev[i, j], part.qp_ev[i, j], part.correction_ev[i, j])
                z = "" if np.isnan(part.z[i, j]) else f"{part.z[i, j]:.4f}"
                writer.writerow([*row, *(f"{v:.5f}" for v in values), z])
    return out.getvalue()


__all__ = [
    "CONVERGED_EV",
    "SPINS",
    "CheckResult",
    "GwData",
    "QpBands",
    "corrected_bands",
    "gw_csv",
    "k_text",
    "load_gw",
]
