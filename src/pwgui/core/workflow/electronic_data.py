# SPDX-License-Identifier: GPL-3.0-or-later
"""A workflow's electronic structure for the viewers (M2 WP8): bands, DOS and PDOS read back
from the steps' ``results.json.gz``, and the plain data each plot shows.

:func:`load_electronic` reads a workflow directory (file I/O: call it off the GUI thread). It
analyzes again a step whose results file is missing or was written before it held what the
viewers need, so runs made before this module existed still open.

The rest is pure: :func:`energy_reference` (E_F, or the valence band maximum of a gapped
system), :func:`band_lines` (one line per band and spin, broken at the path's breaks),
:func:`dos_curves` (total, by element, by site or by orbital) and the CSV text of both. One
reference serves the whole document, so bands and DOS share their energy axis. Both runs see
the same SCF potential, so their absolute energies agree.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.electronic import AnalysisError, BandEdges, BandStructure, band_edges
from pwgui.core.qe.post_out import DosData, PdosChannel, PdosData
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.analysis import (
    StepAnalysisError,
    analyze_step,
    load_step_results,
)
from pwgui.core.workflow.model import Step
from pwgui.errors import PwguiError

Reference = Literal["fermi", "vbm"]
Grouping = Literal["total", "element", "site", "orbital"]
GROUPINGS: tuple[Grouping, ...] = ("total", "element", "site", "orbital")
#: keys the viewers need in each kind of results file (older files lack some: analyze again)
_NEEDED = {"bands": ("energies_ev", "distances", "ticks", "nelec"), "dos": ("dos",), "pdos": ()}
_KINDS = {"bands": "bands", "dos": "dos", "projwfc": "pdos"}


@dataclass(frozen=True, eq=False)
class ElectronicData:
    """What a workflow's bands, dos.x and projwfc.x steps computed (each may be missing)."""

    name: str
    bands: BandStructure | None = None
    edges: BandEdges | None = None  # None: no bands, or edges not determinable
    dos: DosData | None = None
    pdos: PdosData | None = None
    pdos_fermi_ev: float | None = None  # the nscf run's, which projwfc.x projects
    #: why a step that should be here is not (not run, failed, unreadable)
    notes: tuple[str, ...] = ()
    calculation: str = ""  # which calculation of a custom flow it is

    @property
    def empty(self) -> bool:
        return self.bands is None and self.dos is None and self.pdos is None

    @property
    def fermi_ev(self) -> float | None:
        """The Fermi energy the document refers to: the band run's (the SCF's), else the
        nscf run's."""
        for value in (
            self.bands.fermi_ev if self.bands is not None else None,
            self.dos.fermi_ev if self.dos is not None else None,
            self.pdos_fermi_ev,
        ):
            if value is not None:
                return value
        return None

    @property
    def gapped(self) -> bool:
        return self.edges is not None and not self.edges.metal


def _array(data: Mapping[str, Any], key: str) -> NDArray[np.float64]:
    return np.asarray(data[key], dtype=float)


def bands_from_results(data: Mapping[str, Any]) -> BandStructure:
    return BandStructure(
        energies_ev=_array(data, "energies_ev"),
        kpoints=_array(data, "kpoints"),
        distances=_array(data, "distances"),
        ticks=tuple((float(x), str(label)) for x, label in data.get("ticks", [])),
        fermi_ev=data.get("fermi_ev"),
        nelec=float(data["nelec"]),
        noncollinear=bool(data.get("noncollinear", False)),
    )


def dos_from_results(data: Mapping[str, Any]) -> DosData:
    return DosData(
        energies_ev=_array(data, "energies_ev"),
        dos=_array(data, "dos"),
        integrated=_array(data, "integrated"),
        fermi_ev=data.get("fermi_ev"),
    )


def pdos_from_results(data: Mapping[str, Any]) -> PdosData:
    channels = tuple(
        PdosChannel(
            atom=int(c["atom"]),
            kind=str(c["kind"]),
            element=str(c["element"]),
            wfc=int(c["wfc"]),
            l=str(c["l"]),
            ldos=np.asarray(c["ldos"], dtype=float),
            j=c.get("j"),
        )
        for c in data.get("channels", [])
    )
    return PdosData(
        energies_ev=_array(data, "energies_ev"),
        dos=_array(data, "dos"),
        pdos=_array(data, "pdos"),
        channels=channels,
    )


def _calculations(steps: Sequence[Step]) -> dict[str, str]:
    """Each step's calculation: the root, or the closest one of a custom flow above it."""
    out: dict[str, str] = {}
    for step in steps:
        own = step.kind == "calc" or step.parent is None
        out[step.name] = step.name if own else out[str(step.parent)]
    return out


def load_electronic(workdir: str | Path, name: str = "", step: str | None = None) -> ElectronicData:
    """The bands, DOS and PDOS of the workflow in ``workdir`` (its finished steps). In a custom
    flow they are those of one calculation: the one ``step`` belongs to, else the first that has
    some. Raises PwguiError when the directory holds no workflow."""
    from pwgui.core.run.workflow import STEPS_DIR, WORKFLOW_FILE, attach_workflow

    workdir = Path(workdir)
    job = attach_workflow(workdir)
    if job is None:
        raise StepAnalysisError(f"{workdir}: no workflow job (moved or deleted?).")
    try:
        recipe = json.loads((workdir / WORKFLOW_FILE).read_text())
        steps = [Step.from_dict(s) for s in recipe["steps"]]
        kinds = list(Structure.from_dict(recipe["root"]["structure"]).kinds)
    except (OSError, ValueError, KeyError, PwguiError) as exc:
        raise StepAnalysisError(f"{workdir / WORKFLOW_FILE}: unreadable ({exc}).") from None
    info = job.info()
    entries = info.get("steps", {})
    states = job.step_states()
    found: dict[str, Any] = {}
    notes: list[str] = []
    owner = _calculations(steps)
    shown = [
        s
        for s in steps
        if s.kind in _KINDS
        and not (
            s.options.get("gw") or s.options.get("wannier_compare") or s.options.get("wannier")
        )
    ]  # the others are part of another property, and shown with it
    source = owner.get(step or "") or next((owner[s.name] for s in shown), "")
    # the step asked for before others of its kind
    shown = sorted((s for s in shown if owner[s.name] == source), key=lambda s: s.name != step)
    for s in shown:
        kind = _KINDS[s.kind]
        if kind in found:
            continue
        state = states.get(s.name, "pending")
        if state != "done":
            notes.append(f"Step {s.name} ({s.program}): {state.replace('_', ' ')}.")
            continue
        stepdir = workdir / STEPS_DIR / s.name
        try:
            try:
                data = load_step_results(stepdir)
            except StepAnalysisError:
                data = {}
            if data.get("kind") != kind or any(k not in data for k in _NEEDED[kind]):
                analyze_step(workdir / STEPS_DIR, s, kinds, entries)
                data = load_step_results(stepdir)
            found[kind] = data
        except (OSError, ValueError, KeyError, PwguiError) as exc:
            notes.append(f"Step {s.name} ({s.program}): {exc}")
    bands = bands_from_results(found["bands"]) if "bands" in found else None
    edges = None
    if bands is not None:
        try:
            edges = band_edges(bands)
        except AnalysisError as exc:
            notes.append(f"Band edges: {exc}")
    pdos_data = found.get("pdos")
    return ElectronicData(
        name=name or str(info.get("name", workdir.name)),
        bands=bands,
        edges=edges,
        dos=dos_from_results(found["dos"]) if "dos" in found else None,
        pdos=pdos_from_results(pdos_data) if pdos_data is not None else None,
        pdos_fermi_ev=pdos_data.get("fermi_ev") if pdos_data is not None else None,
        notes=tuple(notes),
        calculation=source if len(set(owner.values())) > 1 else "",
    )


# ---------------------------------------------------------------------- what the plots show
def energy_reference(data: ElectronicData, reference: Reference = "fermi") -> float:
    """The absolute energy (eV) shown as 0: E_F, or the valence band maximum of a system with a
    gap. Raises AnalysisError when it is unknown (VBM of a metal, no Fermi energy)."""
    if reference == "vbm":
        if data.edges is None or data.edges.metal or data.edges.vbm_ev is None:
            raise AnalysisError("No valence band maximum: the bands cross the Fermi energy.")
        return data.edges.vbm_ev
    fermi = data.fermi_ev
    if fermi is None:
        raise AnalysisError("No Fermi energy in the runs' outputs.")
    return fermi


def path_breaks(distances: Sequence[float] | NDArray[np.float64]) -> list[int]:
    """Indices i where the path breaks between points i and i + 1 (a break puts two points at
    one distance: ``K|U``)."""
    d = np.asarray(distances, dtype=float)
    return [int(i) for i in np.nonzero(np.abs(np.diff(d)) < 1e-9)[0]]


def with_breaks(
    distances: NDArray[np.float64], values: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``(x, y)`` with NaN between the two points of each path break, so a line plot leaves
    the break open instead of drawing a vertical jump."""
    breaks = path_breaks(distances)
    if not breaks:
        return np.asarray(distances, dtype=float), np.asarray(values, dtype=float)
    cut = [b + 1 for b in breaks]
    x = np.insert(np.asarray(distances, dtype=float), cut, np.nan)
    y = np.insert(np.asarray(values, dtype=float), cut, np.nan)
    return x, y


@dataclass(frozen=True)
class BandLine:
    spin: int  # 0 up (or no spin), 1 down
    band: int  # 0-based
    x: NDArray[np.float64]  # distance along the path (Å⁻¹), NaN at breaks
    y: NDArray[np.float64]  # E − reference (eV)


def band_lines(bands: BandStructure, reference_ev: float) -> list[BandLine]:
    lines = []
    for spin in range(bands.nspin):
        for band in range(bands.nbands):
            x, y = with_breaks(bands.distances, bands.energies_ev[spin, :, band] - reference_ev)
            lines.append(BandLine(spin, band, x, y))
    return lines


@dataclass(frozen=True)
class DosCurve:
    label: str
    energies_ev: NDArray[np.float64]  # E − reference
    values: NDArray[np.float64]  # (nspin, n) states/eV
    total: bool = False  # the total DOS (the others are projections)


def dos_curves(data: ElectronicData, grouping: Grouping, reference_ev: float) -> list[DosCurve]:
    """The total DOS (dos.x's, else projwfc.x's), then the projections of ``grouping``.
    ``total`` alone gives no projections."""
    curves: list[DosCurve] = []
    if data.dos is not None:
        curves.append(DosCurve("Total", data.dos.energies_ev - reference_ev, data.dos.dos, True))
    elif data.pdos is not None:
        curves.append(DosCurve("Total", data.pdos.energies_ev - reference_ev, data.pdos.dos, True))
    if data.pdos is None or grouping == "total":
        return curves
    groups = {
        "element": data.pdos.by_element,
        "site": data.pdos.by_site,
        "orbital": data.pdos.by_orbital,
    }[grouping]()
    e = data.pdos.energies_ev - reference_ev
    curves += [DosCurve(label, e, np.asarray(values)) for label, values in groups.items()]
    return curves


def _csv(header: Sequence[str], rows: Sequence[Sequence[float | str]]) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        writer.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in row])
    return out.getvalue()


def _nan_to_empty(value: float) -> float | str:
    return "" if not np.isfinite(value) else float(value)


def bands_table(
    bands: BandStructure, reference_ev: float
) -> tuple[list[str], list[list[float | str]]]:
    """One row per k-point: distance, label, then E − reference of every band (and spin)."""
    spin_names = ["up", "down"] if bands.nspin == 2 else [""]
    header = ["k (1/Å)", "label"] + [
        f"band {b + 1}{' ' + s if s else ''} (eV)" for s in spin_names for b in range(bands.nbands)
    ]
    rows: list[list[float | str]] = []
    for k in range(bands.nk):
        row: list[float | str] = [float(bands.distances[k]), bands.label_at(k) or ""]
        row += [
            float(bands.energies_ev[s, k, b] - reference_ev)
            for s in range(bands.nspin)
            for b in range(bands.nbands)
        ]
        rows.append(row)
    return header, rows


def dos_table(curves: Sequence[DosCurve]) -> tuple[list[str], list[list[float | str]]]:
    """One row per energy of the first curve's grid; other grids (projwfc.x's has one point
    more than dos.x's) are interpolated onto it."""
    if not curves:
        return ["E (eV)"], []
    grid = curves[0].energies_ev
    header = ["E (eV)"]
    columns: list[NDArray[np.float64]] = []
    for c in curves:
        names = ["up", "down"] if c.values.shape[0] == 2 else [""]
        for s, name in enumerate(names):
            header.append(f"{c.label}{' ' + name if name else ''} (states/eV)")
            columns.append(np.interp(grid, c.energies_ev, c.values[s], left=np.nan, right=np.nan))
    rows: list[list[float | str]] = []
    for i, e in enumerate(grid):
        row: list[float | str] = [float(e)]
        row += [_nan_to_empty(col[i]) for col in columns]
        rows.append(row)
    return header, rows


def bands_csv(bands: BandStructure, reference_ev: float) -> str:
    return _csv(*bands_table(bands, reference_ev))


def dos_csv(curves: Sequence[DosCurve]) -> str:
    return _csv(*dos_table(curves))


__all__ = [
    "GROUPINGS",
    "BandLine",
    "DosCurve",
    "ElectronicData",
    "Grouping",
    "Reference",
    "band_lines",
    "bands_csv",
    "bands_from_results",
    "bands_table",
    "dos_csv",
    "dos_curves",
    "dos_from_results",
    "dos_table",
    "energy_reference",
    "load_electronic",
    "path_breaks",
    "pdos_from_results",
    "with_breaks",
]
