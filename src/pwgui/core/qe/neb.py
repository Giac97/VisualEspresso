# SPDX-License-Identifier: GPL-3.0-or-later
"""Nudged elastic band with neb.x (M6 WP5): the input, its checks and the outputs.

neb.x reads one file: the ``&PATH`` namelist, then a pw.x input whose positions are a list of
images. It splits that into ``neb.dat`` and ``pw_<i>.in``, and runs each image in
``outdir/<prefix>_<i>/``. PWGui writes every image itself (matched atoms, IDPP), so neb.x's own
interpolation has nothing left to do.

Facts of QE 7.5 (``NEB/src``, checked with runs):

- Out of steps, neb.x prints "reached the maximum number of steps" and "JOB DONE" but exits 1.
- It rewrites ``<prefix>.path`` in its working directory at each step; ``restart_mode = 'restart'``
  goes on from it. ``nstep_path`` counts the steps of all runs together.
- ``.path`` holds energies in Ha, positions in bohr; ``.dat`` the reaction coordinate, energies
  relative to the first image and errors in eV and eV/Å; ``.int`` the interpolated profile.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.fortran import format_value
from pwgui.core.qe.options import NebOptions
from pwgui.core.qe.pw_input import DEFAULT_PREFIX, PwCalculation
from pwgui.core.qe.validate import Issue
from pwgui.core.structure.model import Structure
from pwgui.core.structure.path import closest_contact
from pwgui.errors import PwguiError
from pwgui.units import BOHR_ANG, HA_EV

#: neb.x: num_of_images "must be larger than 3"
MIN_IMAGES = 4
#: ends closer than this (Å, the largest displacement) are one structure
MIN_DISPLACEMENT_ANG = 0.1
#: atoms closer than this share of their covalent bond length: the SCF will not converge
MIN_CONTACT = 0.6
#: an end with forces above this multiple of the threshold is not a minimum
END_FORCE_FACTOR = 4.0


class NebError(PwguiError):
    """A band that cannot be set up or read."""


# ====================================================================== setup
def neb_issues(
    calc: PwCalculation, path: NDArray[np.float64] | None, options: NebOptions
) -> list[Issue]:
    """Checks of the band over ``path`` (images, nat, 3); ``calc`` is the first end's run."""
    issues: list[Issue] = []

    def add(level: str, code: str, message: str, where: str = "neb") -> None:
        issues.append(Issue(level, code, message, where))  # type: ignore[arg-type]

    if options.images < MIN_IMAGES:
        add(
            "error",
            "neb.images",
            f"neb.x needs at least {MIN_IMAGES} images, the two ends included.",
        )
    if not options.fmax_ev_ang > 0:
        add("error", "neb.fmax", "The force threshold of the path must be positive (eV/Å).")
    if options.max_steps < 1:
        add("error", "neb.steps", "The path needs at least one step.")
    if path is None:
        return issues
    s = calc.structure
    assert s.fixed is not None
    moved = np.abs(path[-1] - path[0])
    if float(np.linalg.norm(moved, axis=1).max()) < MIN_DISPLACEMENT_ANG:
        add(
            "error",
            "neb.same_ends",
            f"The two ends are the same structure (no atom moves by {MIN_DISPLACEMENT_ANG} Å). If "
            "equal atoms swap places, keep the atoms' order instead of matching them.",
        )
    if np.any(moved[np.asarray(s.fixed)] > 0.01):
        add(
            "warning",
            "neb.fixed_differs",
            "Fixed coordinates differ between the two ends; neb.x cannot relax them on the way.",
        )
    image, ratio = closest_contact(s, path)
    if ratio < MIN_CONTACT:
        add(
            "warning",
            "neb.close_atoms",
            f"Atoms come very close in image {image + 1} of the first guess ({ratio:.0%} of a "
            "bond length): check the pairing of the atoms, or use the IDPP interpolation.",
        )
    return issues


def neb_text(
    calc: PwCalculation,
    path: NDArray[np.float64],
    options: NebOptions,
    done_steps: int | None = None,
) -> str:
    """``neb.in``. ``calc`` is an SCF on the first end; ``done_steps`` restarts a band that has
    done so many steps."""
    values: dict[str, Any] = {
        "string_method": "neb",
        "restart_mode": "from_scratch" if done_steps is None else "restart",
        "num_of_images": len(path),
        "nstep_path": options.max_steps + (done_steps or 0),
        "opt_scheme": "broyden",
        "CI_scheme": "auto" if options.climbing else "no-CI",
        "path_thr": float(options.fmax_ev_ang),
    }
    lines = ["BEGIN", "BEGIN_PATH_INPUT", "&PATH"]
    lines += [f"  {k} = {format_value(v)}" for k, v in values.items()]
    lines += ["/", "END_PATH_INPUT", "BEGIN_ENGINE_INPUT"]
    engine, _ = _split_positions(calc)
    lines += [*engine, "BEGIN_POSITIONS"]
    for i, positions in enumerate(path):
        last = i == len(path) - 1
        lines.append("FIRST_IMAGE" if i == 0 else "LAST_IMAGE" if last else "INTERMEDIATE_IMAGE")
        frame = calc.structure.replace(op="image", positions=positions)
        lines += _split_positions(calc, frame)[1]
    lines += ["END_POSITIONS", "END_ENGINE_INPUT", "END"]
    return "\n".join(lines) + "\n"


def _split_positions(
    calc: PwCalculation, structure: Structure | None = None
) -> tuple[list[str], list[str]]:
    """pw.x's input without its ATOMIC_POSITIONS card, and that card (of ``structure``)."""
    import dataclasses

    if structure is not None:
        calc = dataclasses.replace(calc, structure=structure)
    lines = calc.to_text(force=True).splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("ATOMIC_POSITIONS"))
    end = start + 1 + calc.structure.nat
    return lines[:start] + lines[end:], lines[start:end]


# ====================================================================== results
@dataclass(frozen=True, eq=False)
class PathFile:
    """neb.x's restart file: the images as they are now."""

    steps: int
    energies_ev: NDArray[np.float64]
    positions: NDArray[np.float64]  # Å (images, nat, 3)


def read_path(path: Path) -> PathFile:
    """Read ``<prefix>.path`` (``write_restart``)."""
    try:
        lines = path.read_text().splitlines()
        if not lines or lines[0].strip() != "RESTART INFORMATION":
            raise ValueError("no restart information")
        steps = int(lines[1])
        n = int(lines[next(i for i, x in enumerate(lines) if "NUMBER OF IMAGES" in x) + 1])
        at = [i for i, x in enumerate(lines) if x.startswith("Image:")][:n]
        if len(at) != n or n < 2:
            raise ValueError(f"{len(at)} of {n} images")
        nat = at[1] - at[0] - 2
        energies = np.array([float(lines[i + 1]) for i in at]) * HA_EV
        rows = [[lines[i + 2 + a].split()[:6] for a in range(nat)] for i in at]
        values = np.array(rows, float)
    except (OSError, ValueError, IndexError, StopIteration) as exc:
        raise NebError(f"{path}: cannot read the path ({exc}).") from None
    return PathFile(steps, energies, values[..., :3] * BOHR_ANG)


def resumable_steps(path: Path, images: int, nat: int) -> int | None:
    """The steps done in ``path`` if neb.x can go on from it (None: start anew)."""
    try:
        found = read_path(path)
    except NebError:
        return None
    ok = found.positions.shape == (images, nat, 3) and found.steps > 0
    return found.steps if ok else None


def read_columns(path: Path, columns: int) -> NDArray[np.float64]:
    """``.dat`` (coordinate, energy, error) or ``.int`` (coordinate, energy)."""
    try:
        data = np.loadtxt(path, ndmin=2)
    except (OSError, ValueError) as exc:
        raise NebError(f"{path}: cannot read the energy profile ({exc}).") from None
    if data.shape[0] < 2 or data.shape[1] != columns:
        raise NebError(f"{path}: expected {columns} columns, one row per image.")
    return np.asarray(data, float)


@dataclass(frozen=True)
class NebIteration:
    """One step of the path's optimization."""

    index: int
    forward_ev: float | None = None
    backward_ev: float | None = None
    energies_ev: tuple[float, ...] = ()
    errors_ev_ang: tuple[float, ...] = ()
    frozen: tuple[bool, ...] = ()

    @property
    def error_ev_ang(self) -> float | None:
        """The largest error of the images that move: what neb.x compares with ``path_thr``."""
        free = [e for e, f in zip(self.errors_ev_ang, self.frozen, strict=True) if not f]
        return max(free) if free else None


@dataclass
class NebOutParser:
    """Follow ``neb.out`` line by line; earlier attempts' outputs come first."""

    iterations: list[NebIteration] = field(default_factory=list)
    converged: bool = False
    out_of_steps: bool = False
    scf_failed_image: int | None = None
    _current: int | None = None
    _image: int | None = None
    _barriers: list[float] = field(default_factory=list)
    _rows: list[tuple[float, float, bool]] = field(default_factory=list)

    _ITERATION = re.compile(r"^\s*-+ iteration\s+(\d+)\s+-+")
    _IMAGE = re.compile(r"self-consistency for image\s+(\d+)")
    _BARRIER = re.compile(r"^\s*activation energy \((?:->|<-)\)\s*=\s*(-?\d+\.\d+) eV")
    _ROW = re.compile(r"^\s*(\d+)\s+(-?\d+\.\d{7})\s+(\d+\.\d{6})\s+([TF])\s*$")
    _FAILED = re.compile(r"scf convergence NOT achieved on image\s+(\d+)")

    def feed(self, line: str) -> None:
        if m := self._ITERATION.match(line):
            self._finish()
            self._current, self._image = int(m[1]), None
            self.converged = self.out_of_steps = False
        elif m := self._FAILED.search(line):
            self.scf_failed_image = int(m[1])
        elif m := self._IMAGE.search(line):
            self._image = int(m[1])
        elif m := self._BARRIER.match(line):
            self._barriers.append(float(m[1]))
        elif m := self._ROW.match(line):
            self._rows.append((float(m[2]), float(m[3]), m[4] == "T"))
        elif "inter-image distance" in line and self._rows:
            self._finish()
        elif "neb: convergence achieved" in line:
            self.converged = True
        elif "neb: reached the maximum number of" in line:
            self.out_of_steps = True

    def _finish(self) -> None:
        if self._current is not None and self._rows:
            both = len(self._barriers) == 2
            forward, backward = self._barriers if both else (None, None)
            energies, errors, frozen = zip(*self._rows, strict=True)
            step = NebIteration(self._current, forward, backward, energies, errors, frozen)
            # a resumed run repeats the step that was cut off
            self.iterations = [i for i in self.iterations if i.index < step.index] + [step]
        self._barriers, self._rows = [], []

    def text(self) -> str:
        """Where the band is, for the job monitor."""
        if self._current is None:
            return ""
        out = f"path step {self._current}"
        if self._image is not None:
            out += f", image {self._image}"
        if self.iterations:
            last = self.iterations[-1]
            if last.forward_ev is not None:
                out += f", barrier {last.forward_ev:.3f} eV"
            if last.error_ev_ang is not None:
                out += f", error {last.error_ev_ang:.3f} eV/Å"
        return out


def parse_output(lines: Iterable[str]) -> NebOutParser:
    parser = NebOutParser()
    for line in lines:
        parser.feed(line)
    parser._finish()
    return parser


@dataclass(frozen=True, eq=False)
class Band:
    """The path as neb.x last wrote it."""

    steps: int
    positions: NDArray[np.float64]  # Å (images, nat, 3)
    energies_ev: NDArray[np.float64]  # total energies
    coordinate: NDArray[np.float64]  # 0 … 1 along the path
    errors_ev_ang: NDArray[np.float64]
    profile: NDArray[np.float64] | None  # (n, 2): coordinate, energy relative to the first image

    @property
    def relative_ev(self) -> NDArray[np.float64]:
        return np.asarray(self.energies_ev - self.energies_ev[0], float)

    @property
    def saddle(self) -> int | None:
        """The highest image between the ends; None when an end is the highest (no barrier)."""
        i = int(np.argmax(self.energies_ev))
        return i if 0 < i < len(self.energies_ev) - 1 else None

    @property
    def forward_ev(self) -> float:
        return float(np.max(self.energies_ev) - self.energies_ev[0])

    @property
    def backward_ev(self) -> float:
        return float(np.max(self.energies_ev) - self.energies_ev[-1])

    @property
    def reaction_ev(self) -> float:
        return float(self.energies_ev[-1] - self.energies_ev[0])


def read_band(directory: Path, prefix: str = DEFAULT_PREFIX) -> Band:
    """The band in neb.x's working directory."""
    found = read_path(directory / f"{prefix}.path")
    data = read_columns(directory / f"{prefix}.dat", 3)
    if len(data) != len(found.energies_ev):
        raise NebError(f"{directory}: {prefix}.dat and {prefix}.path hold different paths.")
    try:
        profile = read_columns(directory / f"{prefix}.int", 2)
    except NebError:
        profile = None
    return Band(found.steps, found.positions, found.energies_ev, data[:, 0], data[:, 2], profile)


__all__ = [
    "END_FORCE_FACTOR",
    "Band",
    "NebError",
    "NebIteration",
    "NebOutParser",
    "neb_issues",
    "neb_text",
    "parse_output",
    "read_band",
    "read_path",
    "resumable_steps",
]
