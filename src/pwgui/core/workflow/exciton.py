# SPDX-License-Identifier: GPL-3.0-or-later
"""Single excitons of a finished ``bse`` step (M6 WP14), computed on request with ypp in the
workflow's directory: ``excitons/<name>/`` beside ``steps/``. Runs ypp: off the GUI thread."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import os
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pwgui.config import Config
from pwgui.core.qe import bse, exciton, gw
from pwgui.core.qe.exciton import ExcitonError, PairWeights, Wavefunction
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.bse_data import BseData, load_bse
from pwgui.core.workflow.gw_data import SPINS, QpBands, load_gw
from pwgui.core.workflow.model import Workflow

DIRECTORY = "excitons"
OUTPUT = "ypp.out"
#: files of the runs that ypp needs and that a cluster's mirror lacks
_NEEDED = ("p2y/SAVE/ns.wf", f"bse/{bse.JOB}/ndb.BS_diago_Q1")
#: a k-point of the path is one of the mesh within this distance (crystal coordinates)
_SAME_K = 1e-3
#: above this, the electron is almost evenly spread over the k-mesh's supercell
SPREAD = 0.7


@dataclass(frozen=True, eq=False)
class ExcitonRun:
    """A finished BSE run whose excitons can be looked at."""

    workdir: Path
    name: str
    structure: Structure
    ecutwfc_ry: float
    data: BseData
    qp: gw.QpEnergies
    bands: QpBands | None

    @property
    def count(self) -> int:
        assert self.data.excitons is not None
        return len(self.data.excitons.energies_ev)

    def energy(self, state: int) -> float:
        assert self.data.excitons is not None
        return float(self.data.excitons.energies_ev[state - 1])


@dataclass(frozen=True, eq=False)
class ExcitonWeights:
    state: int
    energy_ev: float
    states: tuple[int, ...]  # averaged: degenerate with it
    pairs: PairWeights


def load_exciton_run(workdir: str | Path) -> ExcitonRun:
    from pwgui.core.run.workflow import STEPS_DIR, WORKFLOW_FILE

    workdir = Path(workdir).absolute()
    data = load_bse(workdir)
    if data.spectrum is None:
        raise ExcitonError(f"{data.name}: {data.error}")
    if data.excitons is None:
        raise ExcitonError(
            f"{data.name}: no list of excitons. The Haydock solver gives none: use diagonalization."
        )
    for name in _NEEDED:
        if not (workdir / STEPS_DIR / name).exists():
            raise ExcitonError(
                f"{data.name}: {STEPS_DIR}/{name} is not here. Runs on a cluster leave Yambo's "
                "wavefunctions and exciton states there; copy them to look at single excitons."
            )
    quasi = load_gw(workdir)
    if quasi.energies is None:
        raise ExcitonError(f"{data.name}: no quasiparticle energies ({quasi.error}).")
    root = Workflow.load(workdir / WORKFLOW_FILE).calculation_of("bse")
    cutoff = float(root.get("system", "ecutwfc", exciton.CUTOFF_RY))
    return ExcitonRun(workdir, data.name, root.structure, cutoff, data, quasi.energies, quasi.bands)


def exciton_weights(
    run: ExcitonRun, state: int, cfg: Config, stop: threading.Event | None = None
) -> ExcitonWeights:
    """The electron-hole pairs of ``state`` (1-based, by energy)."""
    _check_state(run, state)
    job = "weights"
    where = _ypp(run, f"{job}-{state}", job, exciton.weights_text(state), cfg, stop)
    stem = f"o-{job}.exc_qpt1_weights_at_"
    path = where / f"{stem}{state}"
    if not path.is_file():
        raise ExcitonError(f"{where}: ypp wrote no weights. See {OUTPUT} and the log (l-…).")
    states = sorted(int(p.name.removeprefix(stem)) for p in where.glob(f"{stem}*"))
    pairs = exciton.read_weights(path)
    if int(np.max(pairs.kpoint)) >= len(run.qp.kpoints):
        raise ExcitonError(f"{path}: more k-points than the GW run has.")
    return ExcitonWeights(state, run.energy(state), tuple(states), pairs)


def exciton_wavefunction(
    run: ExcitonRun,
    state: int,
    hole: tuple[float, float, float],
    cfg: Config,
    stop: threading.Event | None = None,
) -> Wavefunction:
    """The electron around a hole held at ``hole`` (Å, Cartesian)."""
    _check_state(run, state)
    job = "wave"
    text = exciton.wavefunction_text(run.structure, state, hole, run.qp.mesh, run.ecutwfc_ry)
    where = _ypp(run, f"{job}-{state}", job, text, cfg, stop)
    path = where / f"o-{job}.exc_qpt1_3d_{state}.cube"
    if not path.is_file():
        raise ExcitonError(f"{where}: ypp wrote no wavefunction. See {OUTPUT} and the log (l-…).")
    return exciton.read_wavefunction(path, run.qp.mesh)


def wavefunction_notes(run: ExcitonRun, wave: Wavefunction) -> list[str]:
    notes = []
    if wave.node:
        notes.append(
            "The hole sits where the valence states almost vanish, so this picture says little: "
            "move it towards the atom whose states the hole occupies."
        )
    if wave.spread is not None and wave.spread > SPREAD:
        mesh = "×".join(str(n) for n in run.qp.mesh)
        notes.append(
            f"The electron fills the whole supercell of the {mesh} k-mesh: the exciton is larger "
            "than that. Its size, and its binding energy, need a denser mesh."
        )
    return notes


def weights_csv(run: ExcitonRun, weights: ExcitonWeights) -> str:
    """Every electron-hole pair, the largest share first."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    columns = ["valence_band", "conduction_band", "k1", "k2", "k3", "share"]
    p = weights.pairs
    writer.writerow(columns if p.spin is None else ["spin", *columns])
    for i, (k, v, c, share) in enumerate(
        zip(p.kpoint, p.valence, p.conduction, p.share, strict=True)
    ):
        k_text = [f"{round(x, 6) + 0.0:.6f}" for x in run.qp.kpoints[k]]
        spin = [] if p.spin is None else [SPINS[p.spin[i]]]
        writer.writerow([*spin, int(v), int(c), *k_text, f"{share:.6f}"])
    return out.getvalue()


def path_points(run: ExcitonRun) -> list[list[int]]:
    """For every irreducible k-point of the mesh, the points of the band path equivalent to it."""
    if run.bands is None or run.bands.kpoints is None:
        return [[] for _ in run.qp.kpoints]
    rotations = gw.symmorphic_rotations(run.structure)
    path: NDArray[np.float64] = run.bands.kpoints
    out = []
    for k in run.qp.kpoints:
        images = np.concatenate([k @ rotations, -(k @ rotations)])
        gaps = path[:, None] - images[None]
        gaps -= np.round(gaps)
        near = np.abs(gaps).max(axis=2).min(axis=1) < _SAME_K
        out.append([int(i) for i in np.flatnonzero(near)])
    return out


# ====================================================================== running ypp
def _check_state(run: ExcitonRun, state: int) -> None:
    if not 1 <= state <= run.count:
        raise ExcitonError(f"{run.name}: excitons are numbered 1 to {run.count}, not {state}.")


def _ypp(
    run: ExcitonRun,
    label: str,
    job: str,
    text: str,
    cfg: Config,
    stop: threading.Event | None,
) -> Path:
    """The directory of a finished ypp run with the input ``text``. One of the same input and the
    same BSE run is used again."""
    from pwgui.core.run.local import build_command, run_environment
    from pwgui.core.run.workflow import STEPS_DIR

    states = run.workdir / STEPS_DIR / _NEEDED[1]
    stamp = f"{text}{states.stat().st_mtime_ns}{states.stat().st_size}"
    key = hashlib.sha256(stamp.encode()).hexdigest()[:10]
    target = run.workdir / DIRECTORY / f"{label}-{key}"
    if target.is_dir():
        return target
    steps = f"../../{STEPS_DIR}"
    jobs = f"{job},{steps}/bse/{bse.JOB},{steps}/gw/{gw.JOB}"
    command = build_command(
        cfg, "ypp", arguments=["-F", "ypp.in", "-I", f"{steps}/p2y", "-J", jobs]
    )
    # at the target's depth, so that the relative paths hold; renamed when it is complete
    work = target.with_name(f"{target.name}.{os.getpid()}-{threading.get_ident()}")
    work.mkdir(parents=True)
    try:
        (work / "ypp.in").write_text(text, encoding="utf-8")
        with (work / OUTPUT).open("wb") as out:
            process = subprocess.Popen(
                command, cwd=work, env=run_environment(cfg), stdin=subprocess.DEVNULL,
                stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
            )  # fmt: skip
            while process.poll() is None:
                if stop is not None and stop.is_set():
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    raise ExcitonError("Stopped.")
                time.sleep(0.05)
        reason = gw.error_message(work)
        if process.returncode != 0 or reason or not any(work.glob("o-*")):
            tail = (work / OUTPUT).read_text(errors="replace").strip().splitlines()
            reason = reason or (tail[-1] if tail else f"exit code {process.returncode}")
            raise ExcitonError(f"ypp failed: {reason}")
        with contextlib.suppress(OSError):  # another request finished first
            work.rename(target)
        return target
    finally:
        shutil.rmtree(work, ignore_errors=True)


__all__ = [
    "ExcitonRun",
    "ExcitonWeights",
    "exciton_wavefunction",
    "exciton_weights",
    "load_exciton_run",
    "path_points",
    "wavefunction_notes",
    "weights_csv",
]
