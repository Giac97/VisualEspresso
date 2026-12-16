# SPDX-License-Identifier: GPL-3.0-or-later
"""A workflow's volumetric data for the viewers (M2 WP9): pp.x cubes (densities, ELF, the
electrostatic potential) and the work-function profile.

:func:`volume_steps` lists a workflow's finished pp.x steps and :func:`load_volume` reads one
cube (file I/O: call both off the GUI thread). The rest is pure numpy:

- :func:`downsample` thins a large grid for the 3D preview (slices keep the full grid);
- :func:`periodic_grid` gives the grid points over the whole cell, the first layer repeated
  after the last, so an isosurface closes at the cell's faces and is drawn once per cell;
- :func:`iso_settings` gives each quantity's level range and default (a spin density gets two
  surfaces, + and −);
- :func:`slice_plane` cuts the grid parallel to two cell axes, with the plane's shape in 2D;
- :func:`load_work_function` reads the planar and macroscopic averages that the step's analysis
  wrote (analyzing again when they are missing).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.post_out import Quantity, VolumeData, cube_quantity, read_cube
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.analysis import StepAnalysisError, analyze_step, load_step_results
from pwgui.core.workflow.model import Step
from pwgui.errors import PwguiError

QUANTITY_TEXT: dict[Quantity, str] = {
    "density": "Charge density",
    "spin_density": "Spin density",
    "elf": "Electron localization function",
    "potential": "Electrostatic potential",
    "unknown": "Volumetric data",
}
#: grid points the 3D preview draws at most (larger grids are thinned by an integer stride)
PREVIEW_POINTS = 96**3


@dataclass(frozen=True)
class VolumeStep:
    """A finished pp.x step and its cube."""

    name: str
    quantity: Quantity
    cube: Path
    work_function: bool = False  # the potential of a work-function step (has a profile)

    @property
    def title(self) -> str:
        return QUANTITY_TEXT[self.quantity]


def volume_steps(workdir: str | Path) -> list[VolumeStep]:
    """The workflow's finished pp.x steps with a cube, in run order."""
    from pwgui.core.run.workflow import STEPS_DIR, WORKFLOW_FILE, attach_workflow

    workdir = Path(workdir)
    job = attach_workflow(workdir)
    if job is None:
        raise StepAnalysisError(f"{workdir}: no workflow job (moved or deleted?).")
    try:
        recipe = json.loads((workdir / WORKFLOW_FILE).read_text())
        steps = [Step.from_dict(s) for s in recipe["steps"]]
    except (OSError, ValueError, KeyError, PwguiError) as exc:
        raise StepAnalysisError(f"{workdir / WORKFLOW_FILE}: unreadable ({exc}).") from None
    states = job.step_states()
    out = []
    for step in steps:
        if step.kind != "pp" or states.get(step.name) != "done":
            continue
        cubes = sorted((workdir / STEPS_DIR / step.name).glob("*.cube"))
        if len(cubes) != 1:
            continue
        plot_num = step.options.get("plot_num")
        out.append(
            VolumeStep(
                step.name,
                cube_quantity(int(plot_num) if plot_num is not None else None),
                cubes[0],
                bool(step.options.get("work_function")),
            )
        )
    return out


def load_volume(step: VolumeStep) -> VolumeData:
    return read_cube(step.cube, step.quantity)


def downsample(volume: VolumeData, max_points: int = PREVIEW_POINTS) -> VolumeData:
    """Every s-th point along each axis, with the smallest s that fits ``max_points`` (the
    same volume: the cell and the atoms do not change)."""
    n = volume.values.size
    if n <= max_points:
        return volume
    stride = int(np.ceil((n / max_points) ** (1 / 3)))
    return replace(volume, values=np.ascontiguousarray(volume.values[::stride, ::stride, ::stride]))


def periodic_grid(volume: VolumeData) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``(points, values)``: points of shape (n1+1, n2+1, n3+1, 3) in Å spanning the whole
    cell, and the values with the first layer repeated after the last along each axis."""
    values = np.pad(volume.values, ((0, 1), (0, 1), (0, 1)), mode="wrap")
    n1, n2, n3 = volume.shape
    f1, f2, f3 = (np.arange(n + 1) / n for n in (n1, n2, n3))
    frac = np.stack(np.meshgrid(f1, f2, f3, indexing="ij"), axis=-1)
    points = volume.origin + frac @ volume.cell
    return points, values


@dataclass(frozen=True)
class IsoSettings:
    """What an isosurface level can be: ``low``…``high`` with ``default``; ``signed`` draws
    two surfaces at +level and −level (spin density)."""

    low: float
    high: float
    default: float
    signed: bool = False


def iso_settings(volume: VolumeData) -> IsoSettings:
    v = volume.values
    if volume.quantity == "elf":
        return IsoSettings(0.0, 1.0, 0.75)
    if volume.quantity == "spin_density":
        top = float(np.max(np.abs(v))) or 1.0
        return IsoSettings(0.0, top, 0.2 * top, signed=True)
    lo, hi = float(np.min(v)), float(np.max(v))
    if hi <= lo:
        hi = lo + 1.0
    # the density's bonding regions: the level that 15 % of the cell exceeds
    default = float(np.quantile(v, 0.85)) if volume.quantity == "density" else float(np.median(v))
    return IsoSettings(lo, hi, min(max(default, lo), hi))


@dataclass(frozen=True)
class SliceData:
    """A plane of the grid at ``index`` along ``axis``: ``values[i, j]`` at ``origin2d + i/nu
    · u + j/nv · v`` in the plane's own 2D coordinates (Å)."""

    axis: int
    index: int
    fraction: float  # index / n along the axis
    values: NDArray[np.float64]  # (nu, nv)
    u: NDArray[np.float64]  # 2D vector of the first in-plane cell axis
    v: NDArray[np.float64]  # 2D vector of the second


def slice_plane(volume: VolumeData, axis: int, index: int) -> SliceData:
    n = volume.shape[axis]
    index %= n
    values = np.take(volume.values, index, axis=axis)
    a, b = (volume.cell[i] for i in range(3) if i != axis)
    e1 = a / np.linalg.norm(a)
    rest = b - np.dot(b, e1) * e1
    e2 = rest / np.linalg.norm(rest)
    u = np.array([np.linalg.norm(a), 0.0])
    v = np.array([float(np.dot(b, e1)), float(np.dot(b, e2))])
    return SliceData(axis, index, index / n, np.asarray(values, dtype=float), u, v)


def volume_structure(volume: VolumeData) -> Structure:
    """The cube's atoms in their cell (what the 3D view draws with the surfaces)."""
    from ase import Atoms

    atoms = Atoms(numbers=volume.numbers, positions=volume.positions, cell=volume.cell, pbc=True)
    return Structure.from_ase(atoms)


@dataclass(frozen=True)
class ProfileSide:
    """One surface's vacuum level of a dipole-corrected slab (``top`` or ``bottom``)."""

    name: str
    vacuum_level_ev: float
    work_function_ev: float
    region: tuple[float, float]  # Å, may pass the cell boundary


@dataclass(frozen=True, eq=False)
class WorkFunctionProfile:
    """The potential averaged over planes along ``axis``: planar and macroscopic (eV). With a
    dipole correction, ``sides`` has the top and bottom surfaces and ``drop_region`` the
    sawtooth's drop; the vacuum level and region are then the top side's."""

    z: NDArray[np.float64]  # Å along the axis
    planar: NDArray[np.float64]
    macroscopic: NDArray[np.float64]
    axis: int
    fermi_ev: float
    vacuum_level_ev: float
    vacuum_region: tuple[float, float]  # Å
    period_ang: float | None
    sides: tuple[ProfileSide, ...] = ()
    drop_region: tuple[float, float] | None = None

    @property
    def work_function_ev(self) -> float:
        return self.vacuum_level_ev - self.fermi_ev


def load_work_function(workdir: str | Path, step_name: str) -> WorkFunctionProfile:
    """The profile a work-function step's analysis wrote (analyzed again when missing)."""
    from pwgui.core.run.workflow import STEPS_DIR, WORKFLOW_FILE, attach_workflow

    workdir = Path(workdir)
    stepdir = workdir / STEPS_DIR / step_name
    try:
        data = load_step_results(stepdir)
    except StepAnalysisError:
        data = {}
    if data.get("kind") != "work_function":
        job = attach_workflow(workdir)
        if job is None:
            raise StepAnalysisError(f"{workdir}: no workflow job (moved or deleted?).")
        recipe = json.loads((workdir / WORKFLOW_FILE).read_text())
        step = next(Step.from_dict(s) for s in recipe["steps"] if s["name"] == step_name)
        kinds = list(Structure.from_dict(recipe["root"]["structure"]).kinds)
        analyze_step(workdir / STEPS_DIR, step, kinds, job.info().get("steps", {}))
        data = load_step_results(stepdir)
    try:
        region = data["vacuum_region"]
        return WorkFunctionProfile(
            z=np.asarray(data["z"], dtype=float),
            planar=np.asarray(data["planar"], dtype=float),
            macroscopic=np.asarray(data["macroscopic"], dtype=float),
            axis=int(data["axis"]),
            fermi_ev=float(data["fermi_ev"]),
            vacuum_level_ev=float(data["vacuum_level_ev"]),
            vacuum_region=(float(region[0]), float(region[1])),
            period_ang=data.get("period_ang"),
            sides=tuple(
                ProfileSide(
                    name,
                    float(side["vacuum_level_ev"]),
                    float(side["work_function_ev"]),
                    (float(side["region"][0]), float(side["region"][1])),
                )
                for name, side in (data.get("sides") or {}).items()
            ),
            drop_region=(
                None
                if data.get("drop_region") is None
                else (float(data["drop_region"][0]), float(data["drop_region"][1]))
            ),
        )
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise StepAnalysisError(f"{stepdir}: incomplete work-function results ({exc}).") from None


def profile_table(profile: WorkFunctionProfile) -> tuple[list[str], list[list[float]]]:
    header = ["z (Å)", "planar average (eV)", "macroscopic average (eV)"]
    rows = [
        [float(z), float(p), float(m)]
        for z, p, m in zip(profile.z, profile.planar, profile.macroscopic, strict=True)
    ]
    return header, rows


__all__ = [
    "PREVIEW_POINTS",
    "QUANTITY_TEXT",
    "IsoSettings",
    "ProfileSide",
    "SliceData",
    "VolumeStep",
    "WorkFunctionProfile",
    "downsample",
    "iso_settings",
    "load_volume",
    "load_work_function",
    "periodic_grid",
    "profile_table",
    "slice_plane",
    "volume_steps",
    "volume_structure",
]
