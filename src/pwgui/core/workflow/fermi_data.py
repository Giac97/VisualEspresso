# SPDX-License-Identifier: GPL-3.0-or-later
"""The Fermi surface of a workflow's dense nscf run (M9 WP4), computed by IFermi when it is shown:
another energy or a finer interpolation needs no new run. Seconds of work: off the GUI thread.

IFermi (optional extra ``fermi``) interpolates the bands with BoltzTraP2 and finds the surfaces in
the first Brillouin zone. PWGui checks what it can: that pw.x and BoltzTraP2 agree on the symmetry,
and that the states below the Fermi level hold the cell's electrons.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import logging
import warnings
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.electronic import BandStructure, read_bands
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.model import Workflow
from pwgui.errors import WorkflowError

log = logging.getLogger(__name__)
#: of the stored surfaces
STORE_FORMAT = 1
#: ħ in eV s
HBAR_EV_S = 6.582119569e-16
#: electrons per cell by which the filled states may miss the right number
COUNT_TOLERANCE = 0.03
#: IFermi's names for how a sheet continues in the neighbouring zones
TOPOLOGY = {
    "3D": "closed",
    "2D": "open along one direction",  # a tube
    "1D": "open along two directions",  # a sheet
    "quasi-2D": "open along two directions",  # joined tubes
    "quasi-3D": "open along all directions",
}


@dataclass(frozen=True, eq=False)
class Sheet:
    """One connected piece of the surface in the first Brillouin zone."""

    band: int  # from 1, as pw.x counts
    spin: int  # 0, or 1 for spin down
    vertices: NDArray[np.float64]  # (n, 3) Å⁻¹ with 2π
    faces: NDArray[np.int64]  # (m, 3)
    speed: NDArray[np.float64]  # (m,) |v| in m/s
    velocity: NDArray[np.float64]  # (m, 3) m/s
    topology: str = ""

    @property
    def areas(self) -> NDArray[np.float64]:
        p = self.vertices[self.faces]
        return np.asarray(
            np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2
        )

    @property
    def area(self) -> float:
        return float(self.areas.sum())

    @property
    def mean_speed(self) -> float:
        return float(np.average(self.speed, weights=self.areas))


@dataclass(frozen=True, eq=False)
class FermiData:
    """``dos`` is in states per eV and cell (both spins), from the surface integral of 1/|v|."""

    name: str
    step: str
    state: str
    fermi_ev: float = 0.0
    offset_ev: float = 0.0
    sheets: tuple[Sheet, ...] = ()
    zone: NDArray[np.float64] = field(default_factory=lambda: np.zeros((0, 2, 3)))  # its edges
    reciprocal: NDArray[np.float64] = field(default_factory=lambda: np.eye(3))  # rows, Å⁻¹
    nspin: int = 1
    dos: float = 0.0
    electrons: float = 0.0  # below fermi_ev + offset_ev, interpolated
    nelec: float = 0.0
    interpolation: float = 0.0
    notes: tuple[str, ...] = ()
    error: str = ""

    points: Mapping[str, NDArray[np.float64]] = field(default_factory=dict)  # Γ, X, … in Å⁻¹

    @property
    def ready(self) -> bool:
        return not self.error

    def bands(self) -> list[BandSurface]:
        """The surface band by band: a band's pieces in the zone belong together."""
        rows = []
        for spin, band in sorted({(s.spin, s.band) for s in self.sheets}):
            pieces = [s for s in self.sheets if (s.spin, s.band) == (spin, band)]
            area = sum(s.area for s in pieces)
            states = sum(_states(s) for s in pieces)
            total = sum(_states(s) for s in self.sheets)
            rows.append(
                BandSurface(
                    band,
                    spin,
                    len(pieces),
                    area,
                    sum(s.mean_speed * s.area for s in pieces) / area,
                    self.dos * states / total,
                    ", ".join(sorted({s.topology for s in pieces if s.topology})),
                )
            )
        return rows


@dataclass(frozen=True)
class BandSurface:
    """The pieces of one band; ``dos`` is its share of the density of states."""

    band: int
    spin: int
    pieces: int
    area: float  # Å⁻²
    speed: float  # m/s, mean over the area
    dos: float  # 1/(eV cell)
    topology: str


def _states(sheet: Sheet) -> float:
    """∫ dS / ħ|v|."""
    return float(np.sum(sheet.areas / np.maximum(HBAR_EV_S * sheet.speed * 1e10, 1e-12)))


def _ifermi() -> None:
    try:
        import BoltzTraP2  # noqa: F401
        import ifermi  # noqa: F401
    except ImportError:
        raise WorkflowError(
            "Fermi surfaces need IFermi. Install it in PWGui's environment: "
            "conda install -c conda-forge ifermi (or pip install ifermi)."
        ) from None


def _labels(structure: Structure) -> NDArray[np.float64] | None:
    """Different numbers for the species of one element, which BoltzTraP2 takes as moments: pw.x
    lowers the symmetry for them. None when every element has one species."""
    kinds = sorted(set(structure.kinds))
    if len(kinds) == len(set(structure.symbols)):
        return None
    return np.array([1.0 + kinds.index(k) for k in structure.kinds])


def compute(
    structure: Structure,
    bands: BandStructure,
    offset_ev: float = 0.0,
    interpolation: float = 5.0,
    mesh_size: int | None = None,
) -> tuple[tuple[Sheet, ...], NDArray[np.float64], float, float]:
    """(sheets, the zone's edges, density of states, electrons below the level) of ``bands`` at
    ``offset_ev`` from its Fermi level. ``mesh_size`` is the number of points of the full mesh."""
    _ifermi()
    from BoltzTraP2.sphere.frontend import calc_reciprocal_degeneracies
    from ifermi.interpolate import FourierInterpolator
    from ifermi.kpoints import kpoints_from_bandstructure
    from ifermi.surface import FermiSurface
    from pymatgen.electronic_structure.bandstructure import BandStructure as PmgBands
    from pymatgen.electronic_structure.core import Spin
    from pymatgen.io.ase import AseAtomsAdaptor

    if bands.fermi_ev is None:
        raise WorkflowError("The nscf run has no Fermi energy.")
    if interpolation < 1:
        raise WorkflowError("The interpolation factor must be at least 1.")
    level = bands.fermi_ev + offset_ev
    atoms = structure.to_ase()
    atoms.set_constraint()
    atoms.set_initial_magnetic_moments(None)
    labels = _labels(structure)
    k = bands.kpoints @ structure.cell.T / (2 * np.pi)  # fractional
    if mesh_size is not None:
        found = int(np.sum(calc_reciprocal_degeneracies(atoms, labels, k)))
        if found != mesh_size:
            raise WorkflowError(
                f"pw.x and BoltzTraP2 do not find the same symmetry: the {len(k)} k-points stand "
                f"for {found} of the mesh's {mesh_size} points. Use the standardized primitive "
                "cell."
            )
    # only the bands near the level need interpolation; the ones far below are full
    per_state = 1.0 if bands.noncollinear or bands.nspin == 2 else 2.0
    low, high = bands.energies_ev.min(axis=1), bands.energies_ev.max(axis=1)  # (spin, band)
    electrons = float(per_state * np.sum(high < level - 1.0))
    near = np.flatnonzero(np.any((high >= level - 1.0) & (low <= level + 1.0), axis=0))
    electrons -= float(per_state * np.sum(high[:, near] < level - 1.0))
    crystal = AseAtomsAdaptor.get_structure(atoms)
    if "magmom" in crystal.site_properties:
        crystal.remove_site_property("magmom")
    if len(near) == 0:
        return (), _zone(crystal), 0.0, electrons
    spins = [Spin.up, Spin.down][: bands.nspin]
    source = PmgBands(
        k,
        {s: bands.energies_ev[i][:, near].T for i, s in enumerate(spins)},
        crystal.lattice.reciprocal_lattice,
        level,
        structure=crystal,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dense, velocities = FourierInterpolator(source, magmom=labels).interpolate_bands(
            interpolation, return_velocities=True, nworkers=1
        )
        electrons += sum(
            per_state * float((dense.bands[s] < level).mean(axis=1).sum()) for s in spins
        )
        surface = FermiSurface.from_band_structure(
            dense,
            wigner_seitz=True,
            property_data=velocities,
            property_kpoints=kpoints_from_bandstructure(dense),
            calculate_dimensionality=True,
        )
    sheets = []
    for i, spin in enumerate(spins):
        for piece in surface.isosurfaces.get(spin, []):
            velocity = np.asarray(piece.properties, float)
            sheets.append(
                Sheet(
                    int(near[piece.band_idx]) + 1,
                    i,
                    np.asarray(piece.vertices, float),
                    np.asarray(piece.faces, int),
                    np.linalg.norm(velocity, axis=1),
                    velocity,
                    TOPOLOGY.get(str(piece.dimensionality), ""),
                )
            )
    sheets.sort(key=lambda s: (s.spin, s.band, -s.area))
    dos = sum(_states(s) for s in sheets) * per_state * structure.volume / (8 * np.pi**3)
    return tuple(sheets), _zone(crystal), dos, electrons


def _zone(crystal: Any) -> NDArray[np.float64]:
    from ifermi.brillouin_zone import WignerSeitzCell

    return np.asarray(WignerSeitzCell.from_structure(crystal).lines, float)


def _notes(data: FermiData) -> tuple[str, ...]:
    notes = []
    if not data.sheets:
        notes.append(
            f"No band crosses the energy {data.offset_ev:+.2f} eV from the Fermi level: there is "
            "no surface."
        )
    missing = data.electrons - data.nelec
    if data.offset_ev == 0 and abs(missing) > COUNT_TOLERANCE:
        notes.append(
            f"The states inside the surface hold {data.electrons:.2f} electrons instead of "
            f"{data.nelec:g}: the mesh is too coarse, or the Fermi level was found on another one. "
            "Compare a smaller k-spacing."
        )
    return tuple(notes)


def load_fermi(
    workdir: str | Path,
    offset_ev: float = 0.0,
    interpolation: float | None = None,
    step: str | None = None,
) -> FermiData:
    """The surface of the ``fsnscf`` step (``step``, or the only one) of the workflow in
    ``workdir``, at ``offset_ev`` from the Fermi level."""
    from pwgui.core.qe.results import read_pw_xml
    from pwgui.core.run.workflow import STEPS_DIR, WORKFLOW_FILE, attach_workflow
    from pwgui.core.workflow.analysis import step_xml

    workdir = Path(workdir)
    try:
        workflow = Workflow.load(workdir / WORKFLOW_FILE)
    except (OSError, ValueError, KeyError) as exc:
        raise WorkflowError(f"{workdir}: no workflow can be read ({exc}).") from None
    found = [s for s in workflow.steps if s.options.get("fermi") and step in (None, s.name)]
    if not found:
        raise WorkflowError(f"{workflow.name}: no Fermi surface step.")
    run = found[0]
    if interpolation is None:
        interpolation = float(run.options.get("fermi_interpolation", 5.0))
    job = attach_workflow(workdir)
    state = (job.step_states() if job is not None else {}).get(run.name, "pending")
    if state != "done":
        error = f"The Fermi surface's nscf run has not finished ({state})."
        return FermiData(workflow.name, run.name, state, error=error)
    xml = step_xml(workdir / STEPS_DIR / run.name)
    structure = read_pw_xml(xml).structure
    bands = read_bands(xml)
    stored = xml.parents[2] / f"fermi_{offset_ev:+.4f}_{interpolation:g}.npz"
    mark = hashlib.md5(xml.read_bytes()).hexdigest()
    surface = _read_stored(stored, mark)
    if surface is None:
        surface = compute(
            structure, bands, offset_ev, interpolation, _mesh_points(workdir, run.name)
        )
        _store(stored, mark, surface)
    sheets, zone, dos, electrons = surface
    data = FermiData(
        workflow.name,
        run.name,
        state,
        fermi_ev=float(bands.fermi_ev or 0.0),
        offset_ev=offset_ev,
        sheets=sheets,
        zone=zone,
        reciprocal=2 * np.pi * np.linalg.inv(structure.cell).T,
        nspin=bands.nspin,
        dos=dos,
        electrons=electrons,
        nelec=bands.nelec,
        interpolation=interpolation,
        points=_special_points(structure),
    )
    return dataclasses.replace(data, notes=_notes(data))


_Surface = tuple[tuple[Sheet, ...], NDArray[np.float64], float, float]


def _store(path: Path, mark: str, surface: _Surface) -> None:
    """Keep a computed surface beside its run (``mark``: the run's XML); it takes seconds to minutes
    to make. A directory that cannot be written to only costs that time again."""
    sheets, zone, dos, electrons = surface
    arrays: dict[str, Any] = {
        "format": STORE_FORMAT,
        "mark": mark,
        "zone": zone,
        "numbers": [dos, electrons],
        "sheets": np.array([[s.band, s.spin] for s in sheets], int).reshape(-1, 2),
        "topology": np.array([s.topology for s in sheets], str),
    }
    for i, s in enumerate(sheets):
        arrays |= {f"v{i}": s.vertices, f"f{i}": s.faces, f"u{i}": s.velocity}
    tmp = path.with_suffix(".tmp")
    try:
        with open(tmp, "wb") as out:
            np.savez_compressed(out, **arrays)
        tmp.replace(path)
    except OSError as exc:
        log.warning("The Fermi surface cannot be stored: %s", exc)


def _read_stored(path: Path, mark: str) -> _Surface | None:
    try:
        with np.load(path, allow_pickle=False) as data:
            if int(data["format"]) != STORE_FORMAT or str(data["mark"]) != mark:
                return None
            sheets = tuple(
                Sheet(
                    int(band),
                    int(spin),
                    data[f"v{i}"],
                    data[f"f{i}"],
                    np.linalg.norm(data[f"u{i}"], axis=1),
                    data[f"u{i}"],
                    str(data["topology"][i]),
                )
                for i, (band, spin) in enumerate(data["sheets"])
            )
            dos, electrons = (float(x) for x in data["numbers"])
            return sheets, data["zone"], dos, electrons
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None  # none yet, or damaged: compute it


def _special_points(structure: Structure) -> dict[str, NDArray[np.float64]]:
    """The high-symmetry points (ASE's names) in Å⁻¹, each as close to Γ as an equivalent is."""
    try:
        found = structure.to_ase().cell.bandpath(npoints=0).special_points
    except (RuntimeError, ValueError, AssertionError):
        return {}
    reciprocal = 2 * np.pi * np.linalg.inv(structure.cell).T
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)))
    out = {}
    for name, point in found.items():
        images = (np.asarray(point) + shifts) @ reciprocal
        # the first of the closest ones, whatever the rounding
        length = np.linalg.norm(images, axis=1).round(8)
        out["Γ" if name == "G" else str(name)] = images[int(np.argmin(length))]
    return out


def surface_csv(data: FermiData) -> str:
    """Every triangle of the surface: band, spin, centre (Å⁻¹), area (Å⁻²), velocity (m/s)."""
    lines = ["band,spin,kx,ky,kz,area,vx,vy,vz"]
    for s in data.sheets:
        centres = s.vertices[s.faces].mean(axis=1)
        for k, area, v in zip(centres, s.areas, s.velocity, strict=True):
            numbers = ",".join(f"{x:.6g}" for x in (*k, area, *v))
            lines.append(f"{s.band},{s.spin + 1},{numbers}")
    return "\n".join(lines) + "\n"


def _mesh_points(workdir: Path, step: str) -> int | None:
    """The points of the run's mesh, from its input."""
    from pwgui.core.run.workflow import STEPS_DIR

    try:
        lines = (workdir / STEPS_DIR / step / "pw.in").read_text(encoding="utf-8").splitlines()
        at = next(i for i, x in enumerate(lines) if x.strip().startswith("K_POINTS automatic"))
        n = [int(x) for x in lines[at + 1].split()[:3]]
    except (OSError, StopIteration, ValueError, IndexError):
        return None
    return n[0] * n[1] * n[2] if len(n) == 3 else None


__all__ = ["BandSurface", "FermiData", "Sheet", "compute", "load_fermi", "surface_csv"]
