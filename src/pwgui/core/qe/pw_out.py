# SPDX-License-Identifier: GPL-3.0-or-later
"""Incremental pw.out parser and failure diagnosis.

:class:`PwOutParser` takes pw.out text in chunks of any size (a growing file, a pipe) and turns it
into events and a :class:`PwProgress` snapshot: the current SCF's iterations, every converged SCF
(an :class:`IonicStep`) with forces, pressure and geometry, and the run's state. pw.out is in **Ry**
units (Ry, Ry/bohr, kbar); everything here is converted to eV, Å, eV/Å and GPa.

:func:`diagnose` classifies a failed or unconverged run into :class:`Diagnosis` codes, each with a
fix. Tests assert on the codes, never on the wording.

The parser anchors on pw.x's message texts (the ``WRITE`` formats in QE's sources), not on layouts,
and ignores lines it does not know, so other QE versions degrade gracefully.
"""

from __future__ import annotations

import dataclasses
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pwgui.units import BOHR_ANG, K_BOLTZMANN_EV, KBAR_TO_GPA, RY_BOHR_TO_EV_ANG, RY_EV

if TYPE_CHECKING:
    from pwgui.core.run.local import RunResult

Phase = Literal["setup", "scf", "ionic", "final", "done", "failed"]
RelaxState = Literal["running", "converged", "failed", "max_steps"]
Vector = tuple[float, float, float]
Cell = tuple[Vector, Vector, Vector]

MAX_WARNINGS = 50


# ====================================================================== data
@dataclass(frozen=True)
class ScfIteration:
    """One SCF iteration: total energy and pw.x's estimated accuracy (eV)."""

    iteration: int
    energy_ev: float | None
    accuracy_ev: float | None


@dataclass(frozen=True)
class IonicStep:
    """A converged SCF: one point of a relaxation (or the single point of an SCF).

    The geometry is the one the energy was computed for (Å; positions Cartesian)."""

    index: int  # 0-based, in pw.out order
    energy_ev: float
    scf_iterations: int | None
    max_force_ev_ang: float | None
    total_force_ev_ang: float | None  # pw.x's "Total force": sqrt of the sum of all f²
    pressure_gpa: float | None  # QE's P (positive under compression)
    total_magnetization: float | None  # μB/cell
    cell_ang: tuple[Vector, Vector, Vector] | None
    species: tuple[str, ...]
    positions_ang: tuple[Vector, ...] | None
    final_scf: bool = False  # vc-relax: the closing SCF with the G-vectors of the final cell
    # molecular dynamics: the velocities at this geometry
    time_ps: float | None = None
    kinetic_ev: float | None = None
    temperature_k: float | None = None  # of this step (vc-md prints a running average instead)
    conserved_ev: float | None = None  # kinetic + potential (vc-md: with the cell's terms)


@dataclass(frozen=True)
class MdSettings:
    """What pw.x prints about a molecular-dynamics run (md only; vc-md prints none of it)."""

    dt_fs: float | None = None
    thermostat: str | None = None  # pw.x's ion_temperature; None: not controlled
    target_k: float | None = None
    coupling_steps: float | None = None  # the thermostat's time in steps


@dataclass(frozen=True)
class ScfConverged:
    energy_ev: float
    iterations: int


@dataclass(frozen=True)
class ScfNotConverged:
    iterations: int


@dataclass(frozen=True)
class IonicStepDone:
    step: IonicStep


@dataclass(frozen=True)
class RelaxConverged:
    scf_cycles: int
    steps: int


@dataclass(frozen=True)
class RelaxFailed:
    message: str


@dataclass(frozen=True)
class MaxStepsReached:
    pass


@dataclass(frozen=True)
class TimeLimitReached:
    pass


@dataclass(frozen=True)
class PwWarning:
    text: str


@dataclass(frozen=True)
class PwError:
    routine: str
    message: str


@dataclass(frozen=True)
class JobDone:
    pass


PwEvent = (
    ScfIteration
    | ScfConverged
    | ScfNotConverged
    | IonicStepDone
    | RelaxConverged
    | RelaxFailed
    | MaxStepsReached
    | TimeLimitReached
    | PwWarning
    | PwError
    | JobDone
)


@dataclass(frozen=True)
class PwProgress:
    """Everything a monitor shows about a run so far (eV, Å, GPa)."""

    phase: Phase = "setup"
    started: bool = False  # pw.x printed its banner
    qe_version: str | None = None
    nat: int | None = None
    nks: int | None = None  # k-points pw.x uses (irreducible; ×2 for collinear spin)
    nbnd: int | None = None
    estimated_ram_mb: float | None = None  # "Estimated total dynamical RAM"
    scf: tuple[ScfIteration, ...] = ()  # the current (or last) SCF
    steps: tuple[IonicStep, ...] = ()
    scf_converged: bool | None = None  # the last SCF
    relax: RelaxState | None = None  # None: no geometry optimization
    error: str | None = None  # "routine: message" from pw.x's error banner
    time_limit: bool = False  # stopped at max_seconds
    warnings: tuple[str, ...] = ()  # distinct warnings, first occurrence of each
    cpu_time_s: float | None = None  # "total cpu time spent up to now"
    wall_time_s: float | None = None  # PWSCF's total, at the end
    job_done: bool = False
    md: MdSettings | None = None  # None: no molecular dynamics

    @property
    def last_step(self) -> IonicStep | None:
        return self.steps[-1] if self.steps else None


# ====================================================================== parser
_F = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?)"
#: how pw.x names its thermostats (dynamics_module.f90, md_init)
_THERMOSTATS = {
    "Andersen thermostat": "andersen",
    "soft (Berendsen)": "berendsen",
    "stochastic velocity rescaling": "svr",
    "Nose Hoover": "nose",
}
_RE = {
    "banner": re.compile(r"Program PWSCF v\.(\S+) starts"),
    "nat": re.compile(r"number of atoms/cell\s*=\s*(\d+)"),
    "nbnd": re.compile(r"number of Kohn-Sham states=\s*(\d+)"),
    "nks": re.compile(r"number of k points=\s*(\d+)"),
    "ram": re.compile(r"Estimated total dynamical RAM >\s*" + _F + r"\s*([KMGT]?B)"),
    "alat": re.compile(r"lattice parameter \(alat\)\s*=\s*" + _F + r"\s*a\.u\."),
    "axis": re.compile(r"^\s*a\(([123])\) = \(\s*" + _F + r"\s+" + _F + r"\s+" + _F + r"\s*\)"),
    "tau": re.compile(
        r"^\s*\d+\s+(\S+)\s+tau\(\s*\d+\)\s*=\s*\(\s*" + _F + r"\s+" + _F + r"\s+" + _F
    ),
    "iteration": re.compile(r"^\s*iteration #\s*(\d+)"),
    "energy": re.compile(r"^\s*(!*)\s*total energy\s+=\s*" + _F + r"\s*Ry"),
    "accuracy": re.compile(r"estimated scf accuracy\s*<\s*" + _F + r"\s*Ry"),
    "converged": re.compile(r"convergence has been achieved in\s+(\d+)\s+iterations"),
    "not_converged": re.compile(r"convergence NOT achieved after\s+(\d+)\s+iterations"),
    "force": re.compile(
        r"^\s*atom\s+\d+\s+type\s+\d+\s+force =\s+" + _F + r"\s+" + _F + r"\s+" + _F
    ),
    "total_force": re.compile(r"Total force =\s*" + _F),
    "pressure": re.compile(r"total\s+stress\s.*P=\s*" + _F),
    "magnetization": re.compile(r"total magnetization\s*=\s*" + _F + r"\s*Bohr mag/cell"),
    "bfgs_converged": re.compile(r"bfgs converged in\s+(\d+) scf cycles and\s+(\d+) bfgs steps"),
    "cpu": re.compile(r"total cpu time spent up to now is\s+" + _F + r"\s*secs"),
    "pwscf_wall": re.compile(r"^\s*PWSCF\s*:.*CPU\s+(.+?)\s*WALL"),
    "error": re.compile(r"Error in routine\s+(.+?)\s*\(\s*-?\d+\s*\):"),
    "card": re.compile(r"^(ATOMIC_POSITIONS|CELL_PARAMETERS)\s*[({]?\s*([^)}]*)[)}]?"),
    "md_iteration": re.compile(r"Entering Dynamics:\s+iteration\s*=\s*(\d+)"),
    "vcmd_iteration": re.compile(r"Entering Dynamics;\s+it =\s*\d+\s+time =\s*" + _F),
    "md_dt": re.compile(r"Time step\s+=\s*" + _F + r" a\.u\.,\s*" + _F + r" femto-seconds"),
    "md_target": re.compile(r"Starting temperature\s+=\s*" + _F + r"\s*K"),
    "md_coupling": re.compile(r"Characteristic time\s*=\s*(\d+)\*timestep"),
    "md_collisions": re.compile(r"Collision frequency\s*=\s*" + _F + r"/timestep"),
    "md_kinetic": re.compile(r"kinetic energy \(Ekin\) =\s*" + _F + r"\s*Ry"),
    "md_temperature": re.compile(r"^\s*temperature\s+=\s*" + _F + r"\s*K"),
    "md_conserved": re.compile(r"Ekin \+ Etot \(const\)\s*=\s*" + _F + r"\s*Ry"),
    "vcmd_energies": re.compile(r"^\s*Ekin =\s*" + _F + r"\s*Ry\s+T =\s*\S+\s*K\s+Etot =\s*" + _F),
    "message": re.compile(r"Message from routine\s+(\S+?):?\s*$"),
}


def _num(text: str) -> float:
    return float(text.replace("D", "E").replace("d", "e"))


def _scaled(v: Vector, scale: float) -> Vector:
    return (v[0] * scale, v[1] * scale, v[2] * scale)


def _seconds(text: str) -> float | None:
    """pw.x clock strings: ``19.15s``, ``1m23.45s``, ``2h 3m``."""
    total, found = 0.0, False
    for value, unit in re.findall(r"([\d.]+)\s*([hms])", text):
        total += float(value) * {"h": 3600.0, "m": 60.0, "s": 1.0}[unit]
        found = True
    return total if found else None


@dataclass
class _State:
    started: bool = False
    qe_version: str | None = None
    nat: int | None = None
    nks: int | None = None
    nbnd: int | None = None
    ram: float | None = None
    scf_converged: bool | None = None
    relax: RelaxState | None = None
    error: str | None = None
    time_limit: bool = False
    cpu: float | None = None
    wall: float | None = None
    job_done: bool = False


@dataclass
class _Pending:
    """What is known about the SCF in progress (eV, eV/Å, GPa)."""

    energy: float | None = None
    iterations: int | None = None
    max_force: float | None = None
    total_force: float | None = None
    pressure: float | None = None
    magnetization: float | None = None
    md: dict[str, Any] = field(default_factory=dict)


class PwOutParser:
    """Feed pw.out text in chunks of any size; read :attr:`progress` at any time.

    Memory stays bounded: only the current SCF's iterations are kept, plus every ionic step.
    """

    def __init__(self) -> None:
        self._buffer = ""
        self._p = _State()
        self._phase: Phase = "setup"
        self._scf: list[ScfIteration] = []
        self._steps: list[IonicStep] = []
        self._warnings: list[str] = []
        self._warning_keys: set[str] = set()
        # geometry
        self._alat_bohr: float | None = None
        self._axes: dict[int, Vector] = {}
        self._cell: Cell | None = None
        self._species: list[str] = []
        self._positions: list[Vector] | None = None
        self._scf_geometry: tuple[Cell | None, tuple[str, ...], tuple[Vector, ...] | None] = (
            None,
            (),
            None,
        )
        self._card_geometry = False  # cards (9 decimals) win over the header's 6-decimal echo
        # current SCF
        self._iteration = 0
        self._iter_energy: float | None = None
        self._done_iterations: set[int] = set()
        self._reset_pending()
        # multi-line blocks
        self._block: str | None = None
        self._block_unit = ""
        self._block_rows: list[tuple[str, Vector]] = []
        self._error_routine: str | None = None
        self._message_routine: str | None = None
        self._next_is_final = False
        self._md: MdSettings | None = None

    # ------------------------------------------------------------------ public
    def feed(self, text: str) -> list[PwEvent]:
        """Parse ``text`` (any chunk); returns the events of the complete lines in it."""
        self._buffer += text
        *lines, self._buffer = self._buffer.split("\n")
        events: list[PwEvent] = []
        for line in lines:
            self._line(line.rstrip("\r"), events)
        return events

    def finish(self) -> list[PwEvent]:
        """End of the file: parse a last line without newline and close an open step."""
        events: list[PwEvent] = []
        if self._buffer:
            self._line(self._buffer.rstrip("\r"), events)
            self._buffer = ""
        self._end_block(events)
        self._finalize_step(events)
        return events

    @property
    def progress(self) -> PwProgress:
        p = self._p
        failed = p.error is not None or p.time_limit or p.scf_converged is False
        failed = failed or p.relax == "failed"
        phase: Phase = "failed" if failed else "done" if p.job_done else self._phase
        return PwProgress(
            phase=phase,
            started=p.started,
            qe_version=p.qe_version,
            nat=p.nat,
            nks=p.nks,
            nbnd=p.nbnd,
            estimated_ram_mb=p.ram,
            scf=tuple(self._scf),
            steps=tuple(self._steps),
            scf_converged=p.scf_converged,
            relax=p.relax,
            error=p.error,
            time_limit=p.time_limit,
            warnings=tuple(self._warnings),
            cpu_time_s=p.cpu,
            wall_time_s=p.wall,
            job_done=p.job_done,
            md=self._md,
        )

    # ------------------------------------------------------------------ lines
    def _line(self, line: str, events: list[PwEvent]) -> None:
        if self._block is not None and self._in_block(line, events):
            return
        if self._error_routine is not None:
            self._error_line(line, events)
            return
        if self._message_routine is not None:
            if line.strip():
                self._warn(f"{self._message_routine}: {line.strip()}", events)
                self._message_routine = None
            return
        stripped = line.strip()
        if not stripped:
            return
        p = self._p
        R = _RE
        if m := R["iteration"].match(line):
            self._iteration = int(m.group(1))
            self._iter_energy = None
        elif m := R["energy"].match(line):
            energy = _num(m.group(2)) * RY_EV
            self._iter_energy = energy
            if m.group(1):
                self._pending.energy = energy
        elif m := R["accuracy"].search(line):
            if self._iteration and self._iteration not in self._done_iterations:
                item = ScfIteration(self._iteration, self._iter_energy, _num(m.group(1)) * RY_EV)
                self._done_iterations.add(self._iteration)
                self._scf.append(item)
                events.append(item)
        elif m := R["cpu"].search(line):
            p.cpu = _num(m.group(1))
        elif "Self-consistent Calculation" in line:
            self._start_scf(events)
        elif m := R["converged"].search(line):
            iterations = int(m.group(1))
            p.scf_converged = True
            self._pending.iterations = iterations
            if self._pending.energy is not None:
                events.append(ScfConverged(self._pending.energy, iterations))
        elif m := R["not_converged"].search(line):
            p.scf_converged = False
            events.append(ScfNotConverged(int(m.group(1))))
        elif "Forces acting on atoms" in line:
            self._begin_block("forces", "")
        elif m := R["total_force"].search(line):
            self._pending.total_force = _num(m.group(1)) * RY_BOHR_TO_EV_ANG
        elif m := R["pressure"].search(line):
            self._pending.pressure = _num(m.group(1)) * KBAR_TO_GPA
        elif m := R["magnetization"].search(line):
            self._pending.magnetization = _num(m.group(1))
        elif "BFGS Geometry Optimization" in line or "Damped Dynamics Calculation" in line:
            self._finalize_step(events)
            if p.relax is None:
                p.relax = "running"
            self._phase = "ionic"
        elif m := R["bfgs_converged"].search(line):
            self._finalize_step(events)
            p.relax = "converged"
            events.append(RelaxConverged(int(m.group(1)), int(m.group(2))))
        elif "bfgs failed after" in line or "history already reset at previous step" in line:
            self._finalize_step(events)
            p.relax = "failed"
            events.append(RelaxFailed(stripped))
        elif "The maximum number of steps has been reached" in line:
            self._finalize_step(events)
            if p.relax is not None:  # MD ends this way when it is done
                p.relax = "max_steps"
            events.append(MaxStepsReached())
        elif "Maximum CPU time exceeded" in line:
            self._finalize_step(events)
            p.time_limit = True
            events.append(TimeLimitReached())
        elif "Final scf calculation at the relaxed structure" in line:
            self._finalize_step(events)
            self._next_is_final = True
            self._phase = "final"
        elif m := R["card"].match(line):
            if self._md is None:  # md prints the step's kinetic energy after the new positions
                self._finalize_step(events)
            self._begin_block(m.group(1), m.group(2).strip())
        elif "positions (alat units)" in line:
            self._begin_block("tau", "")
        elif m := R["axis"].match(line):
            self._axes[int(m.group(1))] = (_num(m.group(2)), _num(m.group(3)), _num(m.group(4)))
            if len(self._axes) == 3 and self._alat_bohr is not None:
                if not self._card_geometry:
                    scale = self._alat_bohr * BOHR_ANG
                    a1, a2, a3 = (_scaled(self._axes[i], scale) for i in (1, 2, 3))
                    self._cell = (a1, a2, a3)
                self._axes = {}
        elif m := R["alat"].search(line):
            self._alat_bohr = _num(m.group(1))
        elif m := R["banner"].search(line):
            p.started = True
            p.qe_version = m.group(1).rstrip(".")
        elif m := R["nat"].search(line):
            p.nat = int(m.group(1))
        elif m := R["nbnd"].search(line):
            p.nbnd = int(m.group(1))
        elif m := R["nks"].search(line):
            p.nks = int(m.group(1))
        elif m := R["ram"].search(line):
            factor = {"B": 1e-6, "KB": 1e-3, "MB": 1.0, "GB": 1e3, "TB": 1e6}[m.group(2)]
            p.ram = _num(m.group(1)) * factor
        elif m := R["error"].search(line):
            self._error_routine = m.group(1).strip()
            self._error_message: list[str] = []
        elif m := R["message"].search(line):
            self._message_routine = m.group(1)
        elif "WARNING" in line or "eigenvalues not converged" in line:
            self._warn(stripped, events)
        elif "JOB DONE" in line:
            self._finalize_step(events)
            p.job_done = True
            events.append(JobDone())
        elif m := R["pwscf_wall"].match(line):
            p.wall = _seconds(m.group(1))
        else:
            self._md_line(line, events)

    def _md_line(self, line: str, events: list[PwEvent]) -> None:
        """Molecular dynamics. pw.x prints the time of the *next* geometry with "Entering
        Dynamics:", and the kinetic energy of the one the SCF was done for."""
        R = _RE
        if m := R["md_iteration"].search(line):
            self._md = self._md or MdSettings()
            if self._md.dt_fs is not None:  # the printed time has 0.1 fs digits only
                self._pending.md["time_ps"] = (int(m.group(1)) - 1) * self._md.dt_fs / 1000.0
        elif m := R["vcmd_iteration"].search(line):
            self._md = self._md or MdSettings()
            self._pending.md["time_ps"] = _num(m.group(1))
        elif m := R["md_kinetic"].search(line):
            self._pending.md["kinetic_ev"] = _num(m.group(1)) * RY_EV
        elif m := R["md_temperature"].match(line):
            self._pending.md["temperature_k"] = _num(m.group(1))
        elif m := R["md_conserved"].search(line):
            self._pending.md["conserved_ev"] = _num(m.group(1)) * RY_EV
            self._finalize_step(events)
        elif m := R["vcmd_energies"].match(line):
            kinetic = _num(m.group(1)) * RY_EV
            freedom = 3 * (self._p.nat or 0) - 3
            self._pending.md |= {
                "kinetic_ev": kinetic,
                "conserved_ev": _num(m.group(2)) * RY_EV,
                "temperature_k": 2 * kinetic / (freedom * K_BOLTZMANN_EV) if freedom > 0 else None,
            }
            self._finalize_step(events)
        elif "Molecular Dynamics Calculation" in line:
            self._md = MdSettings()
        elif self._md is not None:
            if m := R["md_dt"].search(line):
                self._md = dataclasses.replace(self._md, dt_fs=_num(m.group(2)))
            elif m := R["md_target"].search(line):
                self._md = dataclasses.replace(self._md, target_k=_num(m.group(1)))
            elif m := R["md_coupling"].search(line):
                self._md = dataclasses.replace(self._md, coupling_steps=float(m.group(1)))
            elif m := R["md_collisions"].search(line):
                if (rate := _num(m.group(1))) > 0:
                    self._md = dataclasses.replace(self._md, coupling_steps=1 / rate)
            elif "temperature is controlled by" in line:
                rest = line.split("controlled by", 1)[1]
                name = next((n for k, n in _THERMOSTATS.items() if k in rest), None)
                if name is None:  # "velocity rescaling (<ion_temperature>)"
                    inside = re.search(r"\((.+?)\)", rest)
                    name = inside.group(1) if inside else rest.strip()
                self._md = dataclasses.replace(self._md, thermostat=name)
            elif "temperature is set once at start" in line:
                self._md = dataclasses.replace(self._md, thermostat="initial")

    def _warn(self, text: str, events: list[PwEvent]) -> None:
        key = re.sub(_F, "#", text)
        if key in self._warning_keys or len(self._warnings) >= MAX_WARNINGS:
            return
        self._warning_keys.add(key)
        self._warnings.append(text)
        events.append(PwWarning(text))

    def _error_line(self, line: str, events: list[PwEvent]) -> None:
        stripped = line.strip()
        if stripped and set(stripped) <= {"%"}:
            message = " ".join(self._error_message) or "(no message)"
            routine = self._error_routine or "?"
            self._error_routine = None
            if self._p.error is None:  # the first error is the cause
                self._p.error = f"{routine}: {message}"
            if "history already reset" in message:
                self._p.relax = "failed"
            events.append(PwError(routine, message))
        elif stripped:
            self._error_message.append(stripped)

    # ------------------------------------------------------------------ blocks
    def _begin_block(self, kind: str, unit: str) -> None:
        self._block, self._block_unit, self._block_rows = kind, unit, []

    def _in_block(self, line: str, events: list[PwEvent]) -> bool:
        """Consume a block line; False when the block ended (the line is then parsed normally)."""
        kind = self._block
        if kind == "forces":
            m = _RE["force"].match(line)
            if m:
                self._block_rows.append(("", (_num(m[1]), _num(m[2]), _num(m[3]))))
                return True
            if not line.strip() and not self._block_rows:
                return True
        elif kind == "tau":
            m = _RE["tau"].match(line)
            if m:
                self._block_rows.append((m[1], (_num(m[2]), _num(m[3]), _num(m[4]))))
                return True
        else:  # ATOMIC_POSITIONS / CELL_PARAMETERS
            parts = line.split()
            want = 3 if kind == "CELL_PARAMETERS" else self._p.nat
            if len(parts) >= 3 and (want is None or len(self._block_rows) < want):
                try:
                    if kind == "CELL_PARAMETERS":
                        row = ("", (_num(parts[0]), _num(parts[1]), _num(parts[2])))
                    else:
                        row = (parts[0], (_num(parts[1]), _num(parts[2]), _num(parts[3])))
                except (ValueError, IndexError):
                    pass
                else:
                    self._block_rows.append(row)
                    if want is not None and len(self._block_rows) == want:
                        self._end_block(events)
                    return True
        self._end_block(events)
        return False

    def _end_block(self, events: list[PwEvent]) -> None:
        kind, rows, unit = self._block, self._block_rows, self._block_unit.lower()
        self._block, self._block_rows = None, []
        if not rows or kind is None:
            return
        if kind == "forces":
            vectors = [v for _, v in rows]
            norms = [math.sqrt(sum(x * x for x in v)) for v in vectors]
            self._pending.max_force = max(norms) * RY_BOHR_TO_EV_ANG
        elif kind == "tau" and self._alat_bohr is not None:
            self._species = [s for s, _ in rows]
            if not self._card_geometry:
                alat = self._alat_bohr * BOHR_ANG
                self._positions = [_scaled(v, alat) for _, v in rows]
        elif kind == "CELL_PARAMETERS" and len(rows) == 3:
            factor = self._unit_scale(unit)
            if factor is not None:
                a1, a2, a3 = (_scaled(v, factor) for _, v in rows)
                self._cell = (a1, a2, a3)
                self._card_geometry = True
        elif kind == "ATOMIC_POSITIONS":
            self._species = [s for s, _ in rows]
            vectors = [v for _, v in rows]
            if unit.startswith("crystal") and self._cell is not None:
                a, b, c = self._cell
                self._positions = [
                    (
                        f[0] * a[0] + f[1] * b[0] + f[2] * c[0],
                        f[0] * a[1] + f[1] * b[1] + f[2] * c[1],
                        f[0] * a[2] + f[1] * b[2] + f[2] * c[2],
                    )
                    for f in vectors
                ]
            else:
                unit_ang = self._unit_scale(unit)
                self._positions = (
                    None if unit_ang is None else [_scaled(v, unit_ang) for v in vectors]
                )
            self._card_geometry = self._positions is not None

    def _unit_scale(self, unit: str) -> float | None:
        """Å per unit of a card: angstrom, bohr or alat (``alat= 7.40``)."""
        if unit.startswith("angstrom"):
            return 1.0
        if unit.startswith("bohr"):
            return BOHR_ANG
        if unit.startswith("alat"):
            m = re.search(_F, unit)
            alat = _num(m.group(1)) if m else self._alat_bohr
            return None if alat is None else alat * BOHR_ANG
        return None

    # ------------------------------------------------------------------ steps
    def _reset_pending(self) -> None:
        self._pending = _Pending()

    def _start_scf(self, events: list[PwEvent]) -> None:
        self._finalize_step(events)
        self._scf = []
        self._done_iterations = set()
        self._iteration = 0
        self._p.scf_converged = None
        if self._phase != "final":
            self._phase = "scf"
        self._scf_geometry = (
            self._cell,
            tuple(self._species),
            None if self._positions is None else tuple(self._positions),
        )

    def _finalize_step(self, events: list[PwEvent]) -> None:
        pending = self._pending
        if pending.energy is None:
            return
        cell, species, positions = self._scf_geometry
        step = IonicStep(
            index=len(self._steps),
            energy_ev=pending.energy,
            scf_iterations=pending.iterations,
            max_force_ev_ang=pending.max_force,
            total_force_ev_ang=pending.total_force,
            pressure_gpa=pending.pressure,
            total_magnetization=pending.magnetization,
            cell_ang=cell,
            species=species,
            positions_ang=positions,
            final_scf=self._next_is_final,
            **pending.md,
        )
        self._steps.append(step)
        self._reset_pending()
        events.append(IonicStepDone(step))


def parse_pw_out(text: str) -> PwProgress:
    parser = PwOutParser()
    parser.feed(text)
    parser.finish()
    return parser.progress


def read_pw_out(path: str | Path) -> PwProgress:
    """Parse a whole pw.out (a missing file gives an empty progress in phase 'setup')."""
    try:
        text = Path(path).read_text(errors="replace")
    except FileNotFoundError:
        return PwProgress()
    return parse_pw_out(text)


# ====================================================================== diagnosis
@dataclass(frozen=True)
class Diagnosis:
    """Why a run failed or did not converge, and what to do about it."""

    code: str
    message: str
    suggestion: str
    continue_from_last: bool = False  # relax codes: restart from the last geometry helps


_LAUNCHER = re.compile(
    r"prterun|\bprte\b|PRRTE|orted|PMIx|mpirun was unable|mpiexec|not enough slots|"
    r"hydra|MPI_Init|ORTE|launch the specified application|error while loading shared",
    re.IGNORECASE,
)
_KILLED = re.compile(r"signal 9|\bKilled\b|out of memory|oom-kill", re.IGNORECASE)


def diagnose(
    progress: PwProgress, run: RunResult | None = None, stderr: str | None = None
) -> list[Diagnosis]:
    """Classify what went wrong (an empty list: nothing to report).

    ``stderr`` defaults to the run's ``pw.err``. Cancelled runs are not diagnosed.
    """
    if run is not None and run.status == "cancelled":
        return []
    if stderr is None and run is not None:
        try:
            stderr = run.stderr_path.read_text(errors="replace")
        except OSError:
            stderr = ""
    stderr = stderr or ""
    error = progress.error or (run.crash_message if run is not None else None)
    failed_run = run is not None and run.status == "failed"
    found: list[Diagnosis] = []

    if not progress.started and (failed_run or stderr.strip()) and _LAUNCHER.search(stderr):
        first = next((ln.strip() for ln in stderr.splitlines() if ln.strip("-= \t")), "")
        found.append(
            Diagnosis(
                "run.launcher",
                f"pw.x did not start under the MPI launcher: {first}",
                "Set qe.mpirun to the launcher of the MPI library pw.x was built with "
                "(Preferences → Quantum ESPRESSO, or `pwgui config set qe.mpirun …`), e.g. "
                "/usr/lib64/openmpi/bin/mpirun for a distribution's Open MPI. To check pw.x "
                "itself, run it on 1 process.",
            )
        )
        return found

    killed = run is not None and run.returncode in (-9, 137) and failed_run
    if killed or (error and "cannot allocate" in error) or (failed_run and _KILLED.search(stderr)):
        ram = progress.estimated_ram_mb
        estimate = f" pw.x estimated {ram:.0f} MB in total." if ram else ""
        found.append(
            Diagnosis(
                "run.out_of_memory",
                f"pw.x ran out of memory (killed, or an allocation failed).{estimate}",
                "Use fewer k-point pools (each pool holds its own copy of the wavefunctions) or "
                "fewer MPI processes, lower system.ecutrho if it is above the pseudopotentials' "
                "suggestion, or run on a machine with more memory.",
            )
        )
        return found

    if error:
        lowered = error.lower()
        if "readpp" in lowered or ("pseudo" in lowered and "not found" in lowered):
            found.append(
                Diagnosis(
                    "pseudo.not_found",
                    f"pw.x could not read a pseudopotential: {error}",
                    "Check that the file exists in control.pseudo_dir. In PWGui, add its "
                    "directory in Preferences → Pseudopotentials (or `pwgui config set "
                    "pseudos.dirs …`) and select it again.",
                )
            )
        elif "positive definite" in lowered or "cholesky" in lowered:
            found.append(
                Diagnosis(
                    "scf.cholesky",
                    f"The overlap matrix is not positive definite: {error}",
                    "Check the structure for atoms that are too close, check that ecutwfc and "
                    "ecutrho are not below the pseudopotentials' suggestion, or set "
                    "electrons.diagonalization='cg'.",
                )
            )
        elif "too few bands" in lowered:
            found.append(
                Diagnosis(
                    "bands.too_few",
                    f"Not enough bands for the electrons: {error}",
                    "Remove system.nbnd (pw.x then chooses enough bands) or raise it to at least "
                    "half the number of electrons (more for metals), or use smearing "
                    "occupations.",
                )
            )
        elif not progress.time_limit:
            found.append(
                Diagnosis(
                    "run.pw_error",
                    f"pw.x stopped with an error: {error}",
                    "Read the message in pw.out; it names the routine and usually the input "
                    "variable involved.",
                )
            )

    if progress.time_limit or (run is not None and run.status == "timeout"):
        found.append(
            Diagnosis(
                "run.time_limit",
                "The run stopped at its time limit.",
                "Raise control.max_seconds (or the run's time limit), or continue with "
                "control.restart_mode='restart' from the same directory.",
                continue_from_last=progress.relax is not None,
            )
        )

    if progress.scf_converged is False:
        last = progress.scf[-1] if progress.scf else None
        accuracy = (
            f" (estimated accuracy {last.accuracy_ev:.2e} eV)"
            if last is not None and last.accuracy_ev is not None
            else ""
        )
        n = last.iteration if last is not None else "the allowed"
        found.append(
            Diagnosis(
                "scf.not_converged",
                f"The SCF did not converge in {n} iterations{accuracy}.",
                "Lower electrons.mixing_beta (e.g. 0.3), raise electrons.electron_maxstep, use "
                "smearing for metals (system.occupations='smearing'), or "
                "electrons.mixing_mode='local-TF' for surfaces and slabs.",
            )
        )

    step = progress.last_step
    force = (
        f" The last max force was {step.max_force_ev_ang:.4f} eV/Å."
        if step is not None and step.max_force_ev_ang is not None
        else ""
    )
    if progress.relax == "failed":
        found.append(
            Diagnosis(
                "relax.bfgs_failed",
                f"The BFGS optimization stopped without converging.{force}",
                "The geometry is often close to converged already: continue from the last "
                "geometry, tighten electrons.conv_thr, or switch ions.ion_dynamics to 'fire'.",
                continue_from_last=True,
            )
        )
    elif progress.relax == "max_steps":
        found.append(
            Diagnosis(
                "relax.max_steps",
                f"The relaxation reached its maximum number of ionic steps "
                f"({len(progress.steps)} SCF cycles).{force}",
                "Continue from the last geometry, or raise control.nstep.",
                continue_from_last=True,
            )
        )

    if not found and run is not None and run.status == "interrupted":
        found.append(
            Diagnosis(
                "run.interrupted",
                "PWGui lost the run: its supervisor stopped before pw.x finished (the computer "
                "restarted, or the processes were killed).",
                "Run the calculation again"
                + (
                    ", or continue the relaxation from its last geometry."
                    if progress.relax is not None and progress.steps
                    else "."
                ),
                continue_from_last=progress.relax is not None and bool(progress.steps),
            )
        )

    if not found and failed_run:
        detail = (run.stderr_message if run is not None else None) or "no error message"
        found.append(
            Diagnosis(
                "run.incomplete",
                f"pw.x stopped before finishing ({detail}).",
                "Look at the end of pw.out and at pw.err in the run directory.",
            )
        )
    return found


def diagnose_run(run: RunResult) -> list[Diagnosis]:
    """:func:`diagnose` for a finished run, from its pw.out and pw.err."""
    found = diagnose(read_pw_out(run.stdout_path), run)
    if run.stdout_path.name == "pw-environ.out":  # mixing settings do not help this one
        found = [_in_solvent(d) if d.code == "scf.not_converged" else d for d in found]
    return found


def _in_solvent(d: Diagnosis) -> Diagnosis:
    return Diagnosis(
        "environ.not_converged",
        f"{d.message} It ran in the solvent.",
        "With a cavity from the electron density (SCCS) the SCF can oscillate without end: use "
        "soft spheres instead (solvent_model = sscs).",
    )


__all__ = [
    "Diagnosis",
    "IonicStep",
    "IonicStepDone",
    "JobDone",
    "MaxStepsReached",
    "PwError",
    "PwEvent",
    "PwOutParser",
    "PwProgress",
    "PwWarning",
    "RelaxConverged",
    "RelaxFailed",
    "ScfConverged",
    "ScfIteration",
    "ScfNotConverged",
    "TimeLimitReached",
    "diagnose",
    "diagnose_run",
    "parse_pw_out",
    "read_pw_out",
]
