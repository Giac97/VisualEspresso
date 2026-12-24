# SPDX-License-Identifier: GPL-3.0-or-later
"""Electronic-structure analysis: band structures and gaps, planar averages and work functions.

- :func:`read_bands` reads the eigenvalues of a ``bands`` run from its XML (Hartree → eV) and
  places them on the run's :class:`~pwgui.core.qe.kpath.KPath` (distances, labels).
- :func:`band_edges` finds the valence band maximum, the conduction band minimum and the gap
  (direct or indirect), per spin channel and overall.
- :func:`work_function` takes pp.x's bare + Hartree potential (``plot_num = 11``): its planar
  average along the vacuum axis, the macroscopic average over one layer period, and the vacuum
  level as the mean over the middle of the vacuum, with its spread. WF = V_vac − E_F.
  With a dipole correction, pp.x's potential includes pw.x's sawtooth: the vacuum is split at
  its drop and each side gets its own vacuum level and work function (:class:`VacuumSide`).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.kpath import KPath
from pwgui.core.qe.post_out import VolumeData
from pwgui.errors import PwguiError
from pwgui.units import BOHR_ANG, HA_EV

#: an eigenvalue this close to the Fermi energy (eV) counts as at it, not across it
FERMI_TOL_EV = 1e-3
#: atoms closer than this along the axis (Å) form one layer
LAYER_TOL_ANG = 0.3


class AnalysisError(PwguiError):
    """A result cannot be computed from the files given."""


# ----------------------------------------------------------------------------------- bands
@dataclass(frozen=True, eq=False)
class BandStructure:
    """Eigenvalues along a path: ``energies_ev`` is (nspin, nk, nbands). ``distances`` (Å⁻¹,
    with 2π) do not grow across a break between segments; ``ticks`` are (distance, label)."""

    energies_ev: NDArray[np.float64]
    kpoints: NDArray[np.float64]  # Cartesian, Å⁻¹ with 2π
    distances: NDArray[np.float64]
    ticks: tuple[tuple[float, str], ...]
    fermi_ev: float | None
    nelec: float
    noncollinear: bool = False

    @property
    def nspin(self) -> int:
        return int(self.energies_ev.shape[0])

    @property
    def nk(self) -> int:
        return int(self.energies_ev.shape[1])

    @property
    def nbands(self) -> int:
        return int(self.energies_ev.shape[2])

    def label_at(self, k: int) -> str | None:
        """The label of the path's vertex at point ``k``, if it is one."""
        for x, label in self.ticks:
            if abs(x - float(self.distances[k])) < 1e-9:
                # a break puts two points at one distance: the label holds for both
                return label
        return None


def _floats(text: str | None) -> list[float]:
    return [float(x) for x in (text or "").split()]


def read_bands(xml: str | Path, path: KPath | None = None) -> BandStructure:
    """The eigenvalues of a pw.x run (``data-file-schema.xml``), placed on ``path`` (the
    ``kpath.json`` written with a bands step). Without a path, distances follow the k-points
    and there are no labels. Raises AnalysisError when the run's k-points are not the path's."""
    xml = Path(xml)
    try:
        root = ET.parse(xml).getroot()
    except (OSError, ET.ParseError) as exc:
        raise AnalysisError(f"{xml}: cannot read the pw.x XML ({exc}).") from None
    band = root.find("output/band_structure")
    structure = root.find("output/atomic_structure")
    if band is None or structure is None:
        raise AnalysisError(f"{xml}: no <band_structure>; did the run finish?")
    lsda = (band.findtext("lsda") or "").strip() == "true"
    noncolin = (band.findtext("noncolin") or "").strip() == "true"
    if lsda:
        nup = int(band.findtext("nbnd_up") or 0)
        ndw = int(band.findtext("nbnd_dw") or 0)
        if nup != ndw:
            raise AnalysisError(f"{xml}: {nup} spin-up and {ndw} spin-down bands differ.")
        nbnd = nup
    else:
        nbnd = int(band.findtext("nbnd") or 0)
    alat = float(structure.get("alat", "0") or 0) * BOHR_ANG
    kpoints, energies = [], []
    for ks in band.iter("ks_energies"):
        kpoints.append(_floats(ks.findtext("k_point")))
        energies.append(_floats(ks.findtext("eigenvalues")))
    if not energies or alat <= 0:
        raise AnalysisError(f"{xml}: no eigenvalues or no lattice parameter.")
    values = np.array(energies, float) * HA_EV  # (nk, nspin*nbnd), spin up first
    nspin = 2 if lsda else 1
    if values.shape[1] != nspin * nbnd:
        raise AnalysisError(f"{xml}: {values.shape[1]} eigenvalues per k-point, not {nbnd}.")
    values = values.reshape(len(energies), nspin, nbnd).transpose(1, 0, 2)
    cart = np.array(kpoints, float) * 2 * math.pi / alat  # 2π/alat → Å⁻¹
    fermi = band.findtext("fermi_energy") or band.findtext("highestOccupiedLevel")
    two = _floats(band.findtext("two_fermi_energies"))
    if not fermi and len(two) == 2 and abs(two[0] - two[1]) < 1e-6:
        # a smeared nscf run after an SCF with tot_magnetization writes its one level twice
        fermi = str(two[0])
    nelec = float(band.findtext("nelec") or 0)
    if path is not None:
        expected = path.cartesian(path.kpoints())
        if expected.shape != cart.shape or not np.allclose(expected, cart, atol=1e-4):
            raise AnalysisError(
                f"{xml}: its {len(cart)} k-points are not the {len(expected)} points of the "
                "band path; was the path changed after the run?"
            )
        distances = path.distances()
        ticks = tuple(path.ticks())
    else:
        distances = np.concatenate(
            [[0.0], np.cumsum(np.linalg.norm(np.diff(cart, axis=0), axis=1))]
        )
        ticks = ()
    return BandStructure(
        energies_ev=values,
        kpoints=cart,
        distances=distances,
        ticks=ticks,
        fermi_ev=float(fermi) * HA_EV if fermi else None,
        nelec=nelec,
        noncollinear=noncolin,
    )


@dataclass(frozen=True)
class BandEdges:
    """Band edges and the gap. A metal has ``gap_ev = 0`` and no edges. ``vbm_k``/``cbm_k`` are
    indices into the k-points, with the spin channel (0 up, 1 down) of each edge."""

    metal: bool
    gap_ev: float
    vbm_ev: float | None = None
    cbm_ev: float | None = None
    vbm_k: int | None = None
    cbm_k: int | None = None
    vbm_spin: int = 0
    cbm_spin: int = 0
    direct_gap_ev: float | None = None  # the smallest vertical gap along the path

    @property
    def direct(self) -> bool:
        return (
            not self.metal
            and self.vbm_k == self.cbm_k
            and self.vbm_spin == self.cbm_spin
            and self.vbm_k is not None
        )


def band_edges(bands: BandStructure, fermi_ev: float | None = None) -> BandEdges:
    """The band edges along the path.

    Without spin polarization, the number of electrons says which bands are filled: when it
    fills whole bands and the next band starts above the last filled one, the material has a
    gap. With spin polarization, each channel is split at the Fermi energy (``fermi_ev`` or the
    run's): a band that crosses it makes a metal."""
    e = bands.energies_ev
    per_band = 1.0 if bands.noncollinear else 2.0
    if bands.nspin == 1:
        filled = bands.nelec / per_band
        n = round(filled)
        if abs(filled - n) > 1e-6 or not 0 < n < bands.nbands:
            return BandEdges(metal=True, gap_ev=0.0)
        vb, cb = e[0, :, n - 1], e[0, :, n]
        if np.min(cb) <= np.max(vb):
            return BandEdges(metal=True, gap_ev=0.0)
        kv, kc = int(np.argmax(vb)), int(np.argmin(cb))
        return BandEdges(
            metal=False,
            gap_ev=float(cb[kc] - vb[kv]),
            vbm_ev=float(vb[kv]),
            cbm_ev=float(cb[kc]),
            vbm_k=kv,
            cbm_k=kc,
            direct_gap_ev=float(np.min(cb - vb)),
        )
    ef = bands.fermi_ev if fermi_ev is None else fermi_ev
    if ef is None:
        raise AnalysisError("No Fermi energy: the band edges of a spin-polarized run need one.")
    below = np.where(e <= ef + FERMI_TOL_EV, e, -np.inf)
    above = np.where(e > ef + FERMI_TOL_EV, e, np.inf)
    crossing = (e.min(axis=1) < ef - FERMI_TOL_EV) & (e.max(axis=1) > ef + FERMI_TOL_EV)
    if crossing.any() or not np.isfinite(below.max()) or not np.isfinite(above.min()):
        return BandEdges(metal=True, gap_ev=0.0)
    spin_v, k_v, _ = (int(i) for i in np.unravel_index(int(np.argmax(below)), e.shape))
    spin_c, k_c, _ = (int(i) for i in np.unravel_index(int(np.argmin(above)), e.shape))
    vbm, cbm = float(np.max(below)), float(np.min(above))
    direct = float(np.min(np.min(above, axis=2) - np.max(below, axis=2)))  # per spin and k
    return BandEdges(
        metal=False,
        gap_ev=cbm - vbm,
        vbm_ev=vbm,
        cbm_ev=cbm,
        vbm_k=k_v,
        cbm_k=k_c,
        vbm_spin=spin_v,
        cbm_spin=spin_c,
        direct_gap_ev=direct,
    )


# ------------------------------------------------------------------------- planar averages
def axis_length(cell: NDArray[np.float64], axis: int) -> float:
    """Height of the cell along the normal of the plane of the other two vectors (Å)."""
    a, b = (cell[i] for i in range(3) if i != axis)
    return float(abs(np.linalg.det(cell)) / np.linalg.norm(np.cross(a, b)))


def planar_average(
    volume: VolumeData, axis: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """(heights in Å, average over each grid plane) along lattice vector ``axis``. Heights are
    measured along the plane's normal from the grid's origin."""
    if axis not in (0, 1, 2):
        raise AnalysisError(f"Axis {axis} is not 0, 1 or 2.")
    others = tuple(i for i in range(3) if i != axis)
    average = volume.values.mean(axis=others)
    n = average.size
    z = np.arange(n) * axis_length(volume.cell, axis) / n
    return z, np.asarray(average, dtype=np.float64)


def macroscopic_average(
    values: NDArray[np.float64], dz: float, period: float
) -> NDArray[np.float64]:
    """The running average of a periodic profile over one ``period`` (Å)."""
    width = max(1, round(period / dz))
    if width >= values.size:
        return np.full_like(values, values.mean())
    kernel = np.ones(width) / width
    padded = np.concatenate([values[-width:], values, values[:width]])
    smooth = np.convolve(padded, kernel, mode="same")
    return np.asarray(smooth[width:-width], dtype=np.float64)


def layer_heights(volume: VolumeData, axis: int) -> NDArray[np.float64]:
    """Heights (Å, from the grid's origin, wrapped into the cell) of the atomic layers, sorted:
    atoms within :data:`LAYER_TOL_ANG` share a layer."""
    if volume.positions.size == 0:
        raise AnalysisError("The cube file lists no atoms: cannot find the vacuum.")
    frac = (volume.positions - volume.origin) @ np.linalg.inv(volume.cell)
    length = axis_length(volume.cell, axis)
    heights = np.sort(np.mod(frac[:, axis], 1.0) * length)
    layers: list[list[float]] = [[float(heights[0])]]
    for h in heights[1:]:
        if h - layers[-1][-1] < LAYER_TOL_ANG:
            layers[-1].append(float(h))
        else:
            layers.append([float(h)])
    if len(layers) > 1 and heights[0] + length - layers[-1][-1] < LAYER_TOL_ANG:
        # a layer split by the cell boundary: unwrap its top part below zero
        layers[0] = [h - length for h in layers.pop()] + layers[0]
    return np.array([np.mean(layer) % length for layer in layers])


def vacuum_gap(heights: NDArray[np.float64], length: float) -> tuple[float, float]:
    """(start, end) of the widest gap between layers, going up from ``start``; ``end`` may
    exceed ``length`` when the gap wraps through the cell boundary."""
    h = np.sort(heights)
    gaps = np.diff(np.concatenate([h, [h[0] + length]]))
    i = int(np.argmax(gaps))
    return float(h[i]), float(h[i] + gaps[i])


def layer_period(
    heights: NDArray[np.float64], gap: tuple[float, float], length: float
) -> float | None:
    """The repeat distance of the layers inside the slab (Si(111) bilayers alternate two
    spacings): the sum of the shortest run of spacings that repeats. None for one layer."""
    # the slab runs upwards from the gap's end (wrapping through the cell boundary)
    slab = np.sort(np.mod(np.asarray(heights) - gap[1], length))
    spacings = np.diff(slab)
    if spacings.size == 0:
        return None
    for p in range(1, spacings.size + 1):
        if all(abs(spacings[i] - spacings[i % p]) < 0.1 for i in range(spacings.size)):
            return float(spacings[:p].sum())
    return float(spacings.sum())


@dataclass(frozen=True)
class Drop:
    """Where pw.x's sawtooth falls (a dipole correction), in fractions of cell vector
    ``axis``: from ``start`` over ``width``, modulo 1 (``emaxpos``, ``eopreg``)."""

    axis: int
    start: float
    width: float


@dataclass(frozen=True)
class VacuumSide:
    """One side of a dipole-corrected slab: ``top`` faces up along the axis, ``bottom`` down."""

    name: str
    region: tuple[float, float]  # Å, where the vacuum level is averaged (may pass the boundary)
    vacuum_level_ev: float
    spread_ev: float
    fermi_ev: float

    @property
    def work_function_ev(self) -> float:
        return self.vacuum_level_ev - self.fermi_ev


@dataclass(frozen=True, eq=False)
class WorkFunction:
    """A slab's work function from its bare + Hartree potential. With a dipole correction,
    ``sides`` holds the top and bottom surfaces' values, and the vacuum level and region are
    the top side's."""

    axis: int
    z: NDArray[np.float64]  # Å
    planar: NDArray[np.float64]  # eV
    macroscopic: NDArray[np.float64] | None  # eV, over one layer period
    period_ang: float | None
    vacuum_region: tuple[float, float]  # Å, where the vacuum level is averaged (may wrap)
    vacuum_level_ev: float
    spread_ev: float  # max − min of the planar average there
    fermi_ev: float
    sides: tuple[VacuumSide, ...] = ()  # (top, bottom) with a dipole correction
    drop_region: tuple[float, float] | None = None  # Å, the sawtooth's drop (may pass the boundary)

    @property
    def work_function_ev(self) -> float:
        return self.vacuum_level_ev - self.fermi_ev


def vacuum_axis(volume: VolumeData) -> int:
    """The lattice vector along which the widest vacuum gap lies."""
    widths = []
    for axis in range(3):
        length = axis_length(volume.cell, axis)
        start, end = vacuum_gap(layer_heights(volume, axis), length)
        widths.append(end - start)
    return int(np.argmax(widths))


def _average(
    z: NDArray[np.float64],
    planar: NDArray[np.float64],
    a: float,
    b: float,
    length: float,
    axis: int,
) -> tuple[tuple[float, float], float, float]:
    """(region, mean, spread) of the planar average over [a, b] (Å; b may pass ``length``)."""
    inside = (((z - a) % length) <= (b - a)) & (b > a)
    if inside.sum() < 2:
        raise AnalysisError(
            f"The vacuum along axis {axis + 1} is narrower than the grid can sample; add vacuum."
        )
    values = planar[inside]
    region = (a % length, (a % length) + (b - a))
    return region, float(values.mean()), float(np.max(values) - np.min(values))


def work_function(
    potential: VolumeData,
    fermi_ev: float,
    axis: int | None = None,
    plateau: float = 0.5,
    drop: Drop | None = None,
) -> WorkFunction:
    """The work function from pp.x's ``plot_num = 11`` potential (eV) and the SCF's Fermi
    energy. The vacuum level is the mean of the planar average over the middle ``plateau``
    fraction of the widest gap between atomic layers along ``axis`` (default: the widest
    vacuum); its spread says how flat the potential is there.

    With a dipole correction (``drop``, from the SCF), the gap is split at the sawtooth's drop:
    the stretch above the top layer gives the top surface's vacuum level, the stretch past the
    drop the bottom surface's. Each is averaged over the ``plateau`` fraction of its stretch
    next to the drop, where the potential is flat, two grid planes clear of the drop."""
    if potential.quantity != "potential":
        raise AnalysisError(
            f"A work function needs the electrostatic potential (pp.x plot_num = 11), not "
            f"{potential.quantity!r}."
        )
    if axis is None:
        axis = drop.axis if drop is not None else vacuum_axis(potential)
    z, planar = planar_average(potential, axis)
    length = axis_length(potential.cell, axis)
    heights = layer_heights(potential, axis)
    start, end = vacuum_gap(heights, length)
    dz = length / z.size
    period = layer_period(heights, (start, end), length)
    macro = macroscopic_average(planar, dz, period) if period else None
    if drop is not None and drop.axis != axis:
        raise AnalysisError(
            f"The dipole correction acts along cell vector {drop.axis + 1}, but the potential is "
            f"averaged along {axis + 1}: average along the slab normal."
        )
    if drop is None:
        middle, half = (start + end) / 2, (end - start) * plateau / 2
        region, level, spread = _average(z, planar, middle - half, middle + half, length, axis)
        return WorkFunction(axis, z, planar, macro, period, region, level, spread, fermi_ev)
    origin = float((np.asarray(potential.origin) @ np.linalg.inv(potential.cell))[axis])
    d0 = ((drop.start - origin) % 1.0) * length
    if d0 < start:
        d0 += length
    d1 = d0 + drop.width * length
    if not (start < d0 and d1 < end):
        raise AnalysisError(
            "The dipole correction's sawtooth does not fall in the vacuum between the slab's "
            "surfaces, so the two sides cannot be told apart. Check emaxpos and eopreg."
        )
    # each side's potential flattens away from its surface: average over the part of its
    # stretch next to the drop (``plateau`` of it), clear of the drop's edge
    edge = 2 * dz
    windows = (
        ("top", d0 - (d0 - start) * plateau, d0 - edge),
        ("bottom", d1 + edge, d1 + (end - d1) * plateau),
    )
    sides = []
    for name, a, b in windows:
        region, level, spread = _average(z, planar, a, b, length, axis)
        sides.append(VacuumSide(name, region, level, spread, fermi_ev))
    top = sides[0]
    return WorkFunction(
        axis,
        z,
        planar,
        macro,
        period,
        top.region,
        top.vacuum_level_ev,
        top.spread_ev,
        fermi_ev,
        sides=tuple(sides),
        drop_region=(d0 % length, (d0 % length) + (d1 - d0)),
    )


__all__ = [
    "AnalysisError",
    "BandEdges",
    "BandStructure",
    "Drop",
    "VacuumSide",
    "WorkFunction",
    "axis_length",
    "band_edges",
    "layer_heights",
    "layer_period",
    "macroscopic_average",
    "planar_average",
    "read_bands",
    "vacuum_axis",
    "vacuum_gap",
    "work_function",
]
