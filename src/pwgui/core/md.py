# SPDX-License-Identifier: GPL-3.0-or-later
"""Analysis of molecular-dynamics runs (M7 WP3): traces, pair distribution functions, mean square
displacements and diffusion.

:func:`load_trajectory` reads a run's pw.out. Frame *n* is the geometry its SCF was done for, with
the kinetic energy at that moment. Everything here works on such a :class:`Trajectory`, so tests can
use synthetic ones.

Diffusion coefficients are given only when the displacements grow linearly with time: atoms that
vibrate about their sites, or a run that is too short, would otherwise give a number that looks
like one.
"""

from __future__ import annotations

import csv
import io
import itertools
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.pw_out import MdSettings, PwProgress, read_pw_out
from pwgui.core.structure.model import element_of_kind
from pwgui.errors import PwguiError

Array = NDArray[np.float64]

OUTPUT_NAME = "pw.out"
INPUT_NAME = "pw.in"
#: part of a run left out at its start by default (equilibration)
DEFAULT_SKIP = 0.2
#: g(r) is drawn at least this far (Å), even in smaller cells
MIN_RMAX = 5.0
#: frames used for g(r), evenly spaced: neighbouring steps are nearly the same
MAX_RDF_FRAMES = 1000
#: d ln MSD / d ln t between which the motion counts as diffusion (1 = diffusive, 0 = bound,
#: 2 = ballistic)
DIFFUSIVE = (0.75, 1.25)
#: fewest frames for a mean square displacement with a fit
MIN_MSD_FRAMES = 40
#: independent parts of the run that give the error of D
BLOCKS = 4
#: D in Å²/ps to cm²/s
ANG2_PS_TO_CM2_S = 1e-4


class TrajectoryError(PwguiError):
    """No usable trajectory."""


@dataclass(frozen=True)
class Trajectory:
    """Frames of a run (Å, ps, eV, K, GPa). ``positions`` are continuous: atoms that leave the
    cell are not folded back."""

    elements: tuple[str, ...]
    times: Array  # (frames,)
    positions: Array  # (frames, atoms, 3)
    cells: Array  # (frames, 3, 3)
    potential: Array
    kinetic: Array  # nan where unknown, as in the following
    temperature: Array
    conserved: Array
    pressure: Array
    pbc: tuple[bool, bool, bool] = (True, True, True)
    settings: MdSettings = field(default_factory=MdSettings)

    def __len__(self) -> int:
        return len(self.times)

    @property
    def duration(self) -> float:
        return float(self.times[-1] - self.times[0])

    @property
    def step_ps(self) -> float:
        return self.duration / (len(self) - 1)

    @property
    def fixed(self) -> NDArray[np.bool_]:
        """Atoms that never move."""
        spread: Array = np.ptp(self.positions, axis=0)
        return np.max(spread, axis=1) < 1e-6

    @property
    def cell_moves(self) -> bool:
        spread: Array = np.ptp(self.cells, axis=0)
        return float(np.max(spread)) > 1e-5

    def after(self, skip_ps: float) -> Trajectory:
        """The frames from ``skip_ps`` after the first on."""
        keep = self.times >= self.times[0] + skip_ps - 1e-9
        if int(keep.sum()) < 2:
            raise TrajectoryError(
                f"Skipping {skip_ps:g} ps leaves nothing of a run of {self.duration:g} ps."
            )
        arrays = [f.name for f in fields(self) if isinstance(getattr(self, f.name), np.ndarray)]
        return replace(self, **{name: getattr(self, name)[keep] for name in arrays})


# --------------------------------------------------------------------------- reading
def _unwrapped(fractional: Array, pbc: Sequence[bool]) -> Array:
    """Continuous fractional coordinates: no atom moves more than half a cell in a step."""
    jumps = np.diff(fractional, axis=0)
    shifts = -np.round(jumps) * np.asarray(pbc, dtype=float)
    out = fractional.copy()
    out[1:] += np.cumsum(shifts, axis=0)
    return out


def trajectory_from(
    progress: PwProgress, pbc: tuple[bool, bool, bool] = (True, True, True)
) -> Trajectory:
    """The trajectory of a parsed md or vc-md output (a running one too)."""
    if progress.md is None:
        raise TrajectoryError("This is no molecular-dynamics run (calculation md or vc-md).")
    frames = [
        s
        for s in progress.steps
        if s.time_ps is not None and s.positions_ang is not None and s.cell_ang is not None
    ]
    if len(frames) < 2:
        raise TrajectoryError("The run has fewer than two time steps so far.")
    elements = tuple(element_of_kind(label) or label for label in frames[0].species)
    cells = np.array([s.cell_ang for s in frames], dtype=float)
    raw = np.array([s.positions_ang for s in frames], dtype=float)
    fractional = _unwrapped(np.einsum("fai,fij->faj", raw, np.linalg.inv(cells)), pbc)

    def column(name: str) -> Array:
        return np.array(
            [math.nan if (v := getattr(s, name)) is None else v for s in frames], dtype=float
        )

    return Trajectory(
        elements=elements,
        times=column("time_ps"),
        positions=np.einsum("fai,fij->faj", fractional, cells),
        cells=cells,
        potential=column("energy_ev"),
        kinetic=column("kinetic_ev"),
        temperature=column("temperature_k"),
        conserved=column("conserved_ev"),
        pressure=column("pressure_gpa"),
        pbc=pbc,
        settings=progress.md,
    )


def _settings_of_input(path: Path) -> MdSettings:
    """The thermostat in a vc-md input. pw.x applies "rescaling" there and ignores the others
    that act on fixed cells."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return MdSettings()

    def value(name: str) -> str | None:
        m = re.search(rf"^\s*{name}\s*=\s*'?([^'\s,!]+)", text, re.MULTILINE | re.IGNORECASE)
        return m.group(1) if m else None

    if value("ion_temperature") != "rescaling":
        return MdSettings()
    target, steps = value("tempw") or "300", value("nraise") or "1"
    return MdSettings(
        thermostat="rescaling",
        target_k=float(target.lower().replace("d", "e")),
        coupling_steps=float(steps),
    )


def load_trajectory(
    workdir: str | Path, pbc: tuple[bool, bool, bool] = (True, True, True)
) -> Trajectory:
    """The trajectory of the md or vc-md run in ``workdir`` (or of a pw.out file)."""
    path = Path(workdir)
    path = path / OUTPUT_NAME if path.is_dir() else path
    try:
        progress = read_pw_out(path)
    except OSError as exc:
        raise TrajectoryError(f"Cannot read {path}: {exc.strerror or exc}.") from None
    if progress.md is not None and progress.md.dt_fs is None:  # vc-md prints no settings
        progress = replace(progress, md=_settings_of_input(path.with_name(INPUT_NAME)))
    try:
        return trajectory_from(progress, pbc)
    except TrajectoryError as exc:
        raise TrajectoryError(f"{path}: {exc}") from None


# --------------------------------------------------------------------------- traces
@dataclass(frozen=True)
class Averages:
    temperature: float
    temperature_std: float
    expected_std: float  # of the canonical ensemble with as many atoms
    pressure: float | None  # of the electrons and nuclei, without the ions' motion
    volume: float
    drift_mev_atom_ps: float | None  # of the conserved energy; None with a thermostat


def _coupled(settings: MdSettings) -> bool:
    return settings.thermostat not in (None, "initial")


def averages(trajectory: Trajectory) -> Averages:
    t = trajectory
    temperature = float(np.nanmean(t.temperature))
    moving = int((~t.fixed).sum())
    freedom = max(1, 3 * moving - (3 if moving == len(t.elements) else 0))
    drift = None
    if not _coupled(t.settings) and len(t) > 2 and np.isfinite(t.conserved).all():
        slope = float(np.polyfit(t.times, t.conserved, 1)[0])
        drift = slope * 1000 / len(t.elements)
    pressure = t.pressure[np.isfinite(t.pressure)]
    return Averages(
        temperature=temperature,
        temperature_std=float(np.nanstd(t.temperature)),
        expected_std=temperature * math.sqrt(2 / freedom),
        pressure=float(pressure.mean()) if len(pressure) else None,
        volume=float(np.abs(np.linalg.det(t.cells)).mean()),
        drift_mev_atom_ps=drift,
    )


# --------------------------------------------------------------------------- g(r)
@dataclass(frozen=True)
class PairDistribution:
    pair: tuple[str, str]
    r: Array  # bin centres, Å
    g: Array
    coordination: Array  # neighbours of the second element within r, per atom of the first
    frames: int

    @property
    def first_peak(self) -> tuple[float, float] | None:
        """Position and height of the highest maximum."""
        i = int(np.argmax(self.g))
        return (float(self.r[i]), float(self.g[i])) if self.g[i] > 0 else None


def half_width(cells: Array, pbc: Sequence[bool] = (True, True, True)) -> float:
    """Half the smallest distance between opposite faces: beyond it an atom sees periodic
    images of its own neighbours."""
    normals = np.linalg.norm(np.linalg.inv(cells), axis=-2)  # 1 / distance of the faces
    periodic: Array = normals[..., np.asarray(pbc, dtype=bool)]
    return 0.5 / float(np.max(periodic)) if periodic.size else math.inf


def pairs(trajectory: Trajectory) -> list[tuple[str, str]]:
    elements = list(dict.fromkeys(trajectory.elements))
    return list(itertools.combinations_with_replacement(elements, 2))


def pair_distribution(
    trajectory: Trajectory,
    pair: tuple[str, str] | None = None,
    rmax: float | None = None,
    width: float = 0.05,
) -> PairDistribution:
    """g(r) of a pair of elements (None: all atoms), averaged over the frames. Periodic images are
    counted, so ``rmax`` may exceed half the cell."""
    t = trajectory
    names = np.array(t.elements)
    first = np.ones(len(names), bool) if pair is None else names == pair[0]
    second = np.ones(len(names), bool) if pair is None else names == pair[1]
    if not first.any() or not second.any():
        raise TrajectoryError(f"No {'-'.join(pair or ())} pairs in this run.")
    if rmax is None:
        limit = half_width(t.cells, t.pbc)
        rmax = max(MIN_RMAX, limit if math.isfinite(limit) else MIN_RMAX)
    bins = max(10, round(rmax / width))
    edges = np.linspace(0.0, rmax, bins + 1)
    chosen = np.unique(np.linspace(0, len(t) - 1, min(len(t), MAX_RDF_FRAMES)).astype(int))
    ia, ib = np.nonzero(first)[0], np.nonzero(second)[0]
    counts = np.zeros(bins)
    density = 0.0
    periodic = np.asarray(t.pbc, dtype=float)
    for f in chosen:
        cell = t.cells[f]
        fractional = t.positions[f] @ np.linalg.inv(cell)
        delta = (fractional[ib][None, :] - fractional[ia][:, None]).reshape(-1, 3)
        delta -= np.round(delta) * periodic
        faces = 1 / np.linalg.norm(np.linalg.inv(cell), axis=0)
        reach = [math.floor(rmax / w + 0.5) if p else 0 for w, p in zip(faces, t.pbc, strict=True)]
        base = delta @ cell
        for image in itertools.product(*(range(-n, n + 1) for n in reach)):
            distance = np.linalg.norm(base + np.array(image, dtype=float) @ cell, axis=1)
            # an atom is no neighbour of itself; its own images are
            counts += np.histogram(distance[distance > 1e-6], edges)[0]
        density += len(ib) / abs(float(np.linalg.det(cell)))
    per_atom = counts / (len(chosen) * len(ia))
    shells = 4 / 3 * math.pi * np.diff(edges**3)
    return PairDistribution(
        pair or ("all", "all"),
        (edges[1:] + edges[:-1]) / 2,
        per_atom / (shells * density / len(chosen)),
        np.cumsum(per_atom),
        len(chosen),
    )


# --------------------------------------------------------------------------- diffusion
@dataclass(frozen=True)
class Displacement:
    element: str
    lags: Array  # ps
    msd: Array  # Å²
    window: tuple[float, float]  # the lags of the fit, ps
    exponent: float | None  # d ln MSD / d ln t in the window
    diffusion: float | None  # cm²/s; None: not diffusive
    error: float | None  # standard error from the run's parts, cm²/s

    @property
    def diffusive(self) -> bool:
        return self.diffusion is not None


def _msd(x: Array) -> Array:
    """Mean square displacement over all time origins of (frames, atoms, 3), averaged over the
    atoms (Fourier method: n log n)."""
    n = len(x)
    x = x - x.mean(axis=0)
    transform = np.fft.rfft(x, n=2 * n, axis=0)
    correlation = np.fft.irfft(np.abs(transform) ** 2, n=2 * n, axis=0)[:n].sum(axis=2)
    origins = np.arange(n, 0, -1)[:, None]
    square = (x**2).sum(axis=2)
    padded = np.vstack([square, np.zeros((1, square.shape[1]))])
    total = 2 * square.sum(axis=0)
    ends = np.empty_like(square)
    running = total
    for lag in range(n):
        if lag:
            running = running - padded[lag - 1] - padded[n - lag]
        ends[lag] = running
    result: Array = np.maximum(((ends - 2 * correlation) / origins).mean(axis=1), 0.0)
    return result


def _slope(lags: Array, msd: Array, window: tuple[float, float]) -> float | None:
    inside = (lags >= window[0] - 1e-9) & (lags <= window[1] + 1e-9)
    if int(inside.sum()) < 3:
        return None
    return float(np.polyfit(lags[inside], msd[inside], 1)[0])


def default_window(duration: float) -> tuple[float, float]:
    """Lags of the fit: past the first collisions, and short enough to have many origins."""
    return 0.05 * duration, 0.2 * duration


def displacements(
    trajectory: Trajectory, window: tuple[float, float] | None = None
) -> list[Displacement]:
    """The mean square displacement of each element, with its diffusion coefficient."""
    t = trajectory
    fixed = t.fixed
    # in a cell that moves, the atoms' motion is the one within it
    if t.cell_moves:
        fractional = np.einsum("fai,fij->faj", t.positions, np.linalg.inv(t.cells))
        positions = fractional @ t.cells.mean(axis=0)
    else:
        positions = t.positions
    if not fixed.any():  # the drift of the whole system is no diffusion
        from ase.data import atomic_masses, atomic_numbers

        masses = np.array([atomic_masses[atomic_numbers[e]] for e in t.elements])
        centre = np.einsum("fai,a->fi", positions, masses / masses.sum())
        positions = positions - centre[:, None]
    lags = t.times - t.times[0]
    window = window or default_window(t.duration)
    if not 0 <= window[0] < window[1] <= t.duration:
        raise TrajectoryError(
            f"The fit from {window[0]:g} to {window[1]:g} ps does not lie within the "
            f"{t.duration:g} ps analysed."
        )
    names = np.array(t.elements)
    out = []
    for element in dict.fromkeys(t.elements):
        chosen = (names == element) & ~fixed
        if not chosen.any():
            continue
        x = positions[:, chosen]
        msd = _msd(x)
        exponent = diffusion = error = None
        inside = (lags >= window[0] - 1e-9) & (lags <= window[1] + 1e-9) & (lags > 0) & (msd > 0)
        if len(t) >= MIN_MSD_FRAMES and int(inside.sum()) >= 3:
            exponent = float(np.polyfit(np.log(lags[inside]), np.log(msd[inside]), 1)[0])
            slope = _slope(lags, msd, window)
            if slope is not None and DIFFUSIVE[0] <= exponent <= DIFFUSIVE[1]:
                diffusion = slope / 6 * ANG2_PS_TO_CM2_S
                size = len(t) // BLOCKS
                if window[1] < lags[size - 1]:
                    parts = [
                        _slope(lags[:size], _msd(x[i * size : (i + 1) * size]), window)
                        for i in range(BLOCKS)
                    ]
                    values = [p for p in parts if p is not None]
                    if len(values) == BLOCKS:
                        spread = float(np.std(values, ddof=1)) / math.sqrt(BLOCKS)
                        error = spread / 6 * ANG2_PS_TO_CM2_S
        out.append(Displacement(element, lags, msd, window, exponent, diffusion, error))
    return out


# --------------------------------------------------------------------------- what to know
def notes(trajectory: Trajectory, skip_ps: float = 0.0) -> list[str]:
    """What limits the analysis of the frames after ``skip_ps``."""
    t = trajectory.after(skip_ps)
    s = t.settings
    out = []
    found = averages(t)
    if s.thermostat in ("svr", "berendsen", "andersen") and (s.coupling_steps or 1) < 10:
        out.append(
            f"The thermostat acts within {s.coupling_steps or 1:g} steps: it, not the forces, sets "
            "the velocities. Diffusion from this run means nothing; give it about 100 fs."
        )
    elif s.thermostat == "andersen":
        out.append("Andersen's collisions slow the atoms down: diffusion comes out too small.")
    elif s.thermostat == "berendsen":
        out.append("Berendsen's thermostat gives the temperature, but not its fluctuations.")
    drift = found.drift_mev_atom_ps
    if drift is not None and abs(drift) > 10:
        out.append(
            f"The conserved energy drifts by {drift:+.0f} meV/atom per ps: use a shorter time step "
            "or a tighter SCF threshold."
        )
    if s.target_k and _coupled(s):
        half = len(t) // 2
        change = float(np.nanmean(t.temperature[half:]) - np.nanmean(t.temperature[:half]))
        if abs(found.temperature - s.target_k) > max(0.1 * s.target_k, found.expected_std):
            out.append(
                f"The mean temperature, {found.temperature:.0f} K, is not the target of "
                f"{s.target_k:.0f} K: the run is not in equilibrium."
            )
        elif abs(change) > found.expected_std:
            out.append(
                f"The temperature still changes by {change:+.0f} K between the two halves: "
                "skip more."
            )
    if t.duration < 1.0:
        out.append(
            f"Only {t.duration:.2f} ps are analysed: averages need several ps, diffusion more."
        )
    limit = half_width(t.cells, t.pbc)
    if limit < MIN_RMAX:
        out.append(
            f"Beyond {limit:.2f} Å (half the cell) g(r) counts periodic images of the same atoms."
        )
    if not all(t.pbc):
        out.append("g(r) is relative to the density of the whole cell, with its vacuum.")
    return out


def displacement_text(d: Displacement) -> str:
    """D in words, or why there is none."""
    if d.diffusion is not None:
        error = f" ± {d.error:.1e}" if d.error is not None else ""
        return f"D = {d.diffusion:.2e}{error} cm²/s"
    if d.exponent is None:
        return "too few steps for a fit"
    if d.exponent < DIFFUSIVE[0]:
        return f"no diffusion: MSD ∝ t^{d.exponent:.2f}, the atoms stay near their sites"
    return f"no diffusion yet: MSD ∝ t^{d.exponent:.2f}, the atoms still fly freely"


# --------------------------------------------------------------------------- files
def _csv(header: Sequence[str], columns: Sequence[Array]) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    for row in zip(*columns, strict=True):
        writer.writerow(["" if math.isnan(v) else f"{v:.10g}" for v in row])
    return out.getvalue()


def traces_csv(t: Trajectory) -> str:
    volume = np.abs(np.linalg.det(t.cells))
    return _csv(
        ["time (ps)", "temperature (K)", "potential (eV)", "kinetic (eV)", "conserved (eV)",
         "pressure (GPa)", "volume (Å³)"],
        [t.times, t.temperature, t.potential, t.kinetic, t.conserved, t.pressure, volume],
    )  # fmt: skip


def distributions_csv(items: Sequence[PairDistribution]) -> str:
    header, columns = ["r (Å)"], [items[0].r]
    for p in items:
        name = "-".join(p.pair)
        header += [f"g {name}", f"neighbours {name}"]
        columns += [p.g, p.coordination]
    return _csv(header, columns)


def displacements_csv(items: Sequence[Displacement]) -> str:
    return _csv(
        ["lag (ps)", *(f"MSD {d.element} (Å²)" for d in items)],
        [items[0].lags, *(d.msd for d in items)],
    )


def write_xyz(t: Trajectory, path: str | Path) -> None:
    """The frames as extended XYZ (cell, time, energy, temperature)."""
    from ase import Atoms
    from ase.io import write

    frames = []
    for i in range(len(t)):
        atoms = Atoms(t.elements, positions=t.positions[i], cell=t.cells[i], pbc=t.pbc)
        atoms.info = {"time_ps": float(t.times[i]), "energy_ev": float(t.potential[i])}
        if math.isfinite(t.temperature[i]):
            atoms.info["temperature_k"] = float(t.temperature[i])
        frames.append(atoms)
    write(path, frames, format="extxyz")


__all__ = [
    "Averages",
    "Displacement",
    "PairDistribution",
    "Trajectory",
    "TrajectoryError",
    "averages",
    "default_window",
    "displacement_text",
    "displacements",
    "displacements_csv",
    "distributions_csv",
    "half_width",
    "load_trajectory",
    "notes",
    "pair_distribution",
    "pairs",
    "traces_csv",
    "trajectory_from",
    "write_xyz",
]
