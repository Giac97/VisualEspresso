# SPDX-License-Identifier: GPL-3.0-or-later
"""Local pw.x runs: build the command line, run it in a work directory, report the outcome.

Blocking (call it from a worker thread in the GUI). Output streams to ``pw.out`` and, line by
line, to an optional callback. A run can be cancelled through a :class:`threading.Event` or a
timeout; the whole process group (launcher and ranks) is terminated.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pwgui.config import Config
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.errors import RunError

INPUT_NAME = "pw.in"
OUTPUT_NAME = "pw.out"
ERROR_NAME = "pw.err"
#: seconds between SIGTERM and SIGKILL when stopping a run
KILL_GRACE_S = 5.0

Status = Literal["done", "failed", "cancelled", "timeout"]


@dataclass(frozen=True)
class RunSpec:
    """How to run pw.x: MPI processes, k-point pools, OpenMP threads, extra args, timeout."""

    nprocs: int = 1
    npool: int | None = None
    omp_threads: int = 1
    extra_args: Sequence[str] = ()
    timeout_s: float | None = None

    def __post_init__(self) -> None:
        if self.nprocs < 1 or self.omp_threads < 1:
            raise RunError("The number of MPI processes and OpenMP threads must be at least 1.")
        if self.npool is not None and not 1 <= self.npool <= self.nprocs:
            raise RunError(
                f"k-point pools (-nk {self.npool}) must be between 1 and the number of MPI "
                f"processes ({self.nprocs})."
            )


@dataclass(frozen=True)
class RunResult:
    """Outcome of :func:`run_pw`: status, command, paths of the outputs and a crash message.

    A crash is a result, not an exception."""

    status: Status
    returncode: int | None
    workdir: Path
    command: tuple[str, ...]
    elapsed_s: float
    stdout_path: Path
    stderr_path: Path
    xml_path: Path | None  # data-file-schema.xml, if pw.x wrote it
    crash_message: str | None = None  # contents of the CRASH file
    stderr_message: str | None = None  # first meaningful line of pw.err (launcher errors land here)
    serial_fallback: bool = False  # nprocs > 1 asked but no MPI launcher configured
    notes: tuple[str, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return self.status == "done"

    def summary(self) -> str:
        """One line for people: 'finished in 4.1 s', 'failed: Error in routine …', …."""
        if self.status == "done":
            return f"finished in {self.elapsed_s:.1f} s"
        if self.status == "cancelled":
            return "stopped by the user"
        if self.status == "timeout":
            return f"stopped after the {self.elapsed_s:.0f} s time limit"
        reason = self.crash_message or self.stderr_message
        if reason is None:
            reason = f"exit code {self.returncode}, no 'JOB DONE' in {OUTPUT_NAME}"
        return f"failed: {reason}"


def build_command(
    cfg: Config, exe: str = "pw.x", spec: RunSpec | None = None, input_name: str = INPUT_NAME
) -> list[str]:
    """``[mpirun, *args, -np N] <bin>/pw.x [-nk K] [extra] -in pw.in``. Serial without launcher
    when ``nprocs == 1`` or no launcher is configured. Raises RunError if pw.x is not found."""
    spec = spec or RunSpec()
    program = cfg.find_executable(exe)
    if program is None:
        where = f"in {cfg.qe_bin_dir}" if cfg.qe_bin_dir else "on PATH"
        raise RunError(
            f"{exe} not found {where}. Set the QE directory with 'pwgui config set qe.bin_dir DIR' "
            "or in Preferences → Quantum ESPRESSO."
        )
    command: list[str] = []
    if spec.nprocs > 1 and cfg.mpirun:
        command += [cfg.mpirun, *cfg.mpirun_args, "-np", str(spec.nprocs)]
    command.append(str(program))
    if spec.npool and spec.npool > 1 and spec.nprocs > 1 and cfg.mpirun:
        command += ["-nk", str(spec.npool)]
    command += [*spec.extra_args, "-in", input_name]
    return command


def run_environment(
    cfg: Config, spec: RunSpec | None = None, base: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Environment for pw.x: ``OMP_NUM_THREADS`` from the spec and, when a launcher is used, the
    launcher's directory first on ``PATH``.

    Launchers find their helpers through ``PATH``: Open MPI 5 built with an external PRRTE (e.g.
    Fedora's ``/usr/lib64/openmpi/bin/mpirun``) runs the first ``prterun`` on ``PATH`` and fails
    ("unable to find an underlying prterun") or picks a mismatched one from another MPI
    otherwise; MPICH's Hydra does the same with ``hydra_pmi_proxy``.
    """
    spec = spec or RunSpec()
    env = dict(os.environ if base is None else base)
    env["OMP_NUM_THREADS"] = str(spec.omp_threads)
    if spec.nprocs > 1 and cfg.mpirun:
        found = shutil.which(cfg.mpirun, path=env.get("PATH")) or cfg.mpirun
        launcher = Path(found)
        dirs = [str(launcher.parent)] if launcher.parent != Path() else []
        real = launcher.resolve().parent
        if str(real) not in dirs and launcher.is_absolute():
            dirs.append(str(real))
        rest = [p for p in env.get("PATH", "").split(os.pathsep) if p and p not in dirs]
        env["PATH"] = os.pathsep.join([*dirs, *rest])
    return env


def xml_path_for(calc: PwCalculation, workdir: Path) -> Path:
    """``<outdir>/<prefix>.save/data-file-schema.xml`` (outdir relative to the work directory)."""
    outdir = Path(str(calc.get("control", "outdir", "./")))
    prefix = str(calc.get("control", "prefix", "pwscf"))
    base = outdir if outdir.is_absolute() else workdir / outdir
    return base / f"{prefix}.save" / "data-file-schema.xml"


def run_pw(
    calc: PwCalculation,
    workdir: Path,
    cfg: Config,
    spec: RunSpec | None = None,
    on_line: Callable[[str], None] | None = None,
    cancel: threading.Event | None = None,
    force: bool = False,
) -> RunResult:
    """Write ``pw.in`` into ``workdir`` and run pw.x there (blocking).

    Raises ValidationError if the input has errors (unless ``force``) and RunError if pw.x
    cannot be started. A failed calculation is not an exception: see ``RunResult.status``.
    """
    spec = spec or RunSpec()
    text = calc.to_text(force=force)  # validates first
    command = build_command(cfg, spec=spec)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    for stale in ("CRASH", OUTPUT_NAME, ERROR_NAME):
        (workdir / stale).unlink(missing_ok=True)
    (workdir / INPUT_NAME).write_text(text)
    env = run_environment(cfg, spec)
    stdout_path, stderr_path = workdir / OUTPUT_NAME, workdir / ERROR_NAME
    serial_fallback = spec.nprocs > 1 and not cfg.mpirun

    start = time.monotonic()
    stopped: list[Status] = []
    with stdout_path.open("w") as out, stderr_path.open("w") as err:
        try:
            proc = subprocess.Popen(
                command,
                cwd=workdir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=err,
                text=True,
                bufsize=1,
                start_new_session=True,  # own process group: stop launcher and ranks together
            )
        except OSError as exc:
            raise RunError(f"Cannot start {command[0]}: {exc.strerror or exc}.") from exc
        finished = threading.Event()
        watcher = threading.Thread(
            target=_watch, args=(proc, spec.timeout_s, cancel, finished, stopped), daemon=True
        )
        watcher.start()
        assert proc.stdout is not None
        for line in proc.stdout:
            out.write(line)
            if on_line is not None:
                on_line(line.rstrip("\n"))
        returncode = proc.wait()
        finished.set()
        watcher.join()
    elapsed = time.monotonic() - start

    crash = workdir / "CRASH"
    crash_message = _crash_message(crash.read_text(errors="replace")) if crash.exists() else None
    job_done = "JOB DONE" in stdout_path.read_text(errors="replace")
    stderr_message = _first_error_line(stderr_path.read_text(errors="replace"))
    status: Status
    if stopped:
        status = stopped[0]
    elif returncode == 0 and job_done and crash_message is None:
        status = "done"
    else:
        status = "failed"
    xml = xml_path_for(calc, workdir)
    notes = (
        (f"No MPI launcher is configured: ran serially instead of on {spec.nprocs} processes.",)
        if serial_fallback
        else ()
    )
    return RunResult(
        status=status,
        returncode=returncode,
        workdir=workdir,
        command=tuple(command),
        elapsed_s=elapsed,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        xml_path=xml if xml.is_file() else None,
        crash_message=crash_message,
        stderr_message=stderr_message if status == "failed" else None,
        serial_fallback=serial_fallback,
        notes=notes,
    )


def _watch(
    proc: subprocess.Popen[str],
    timeout_s: float | None,
    cancel: threading.Event | None,
    finished: threading.Event,
    stopped: list[Status],
) -> None:
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    while not finished.wait(0.1):
        if cancel is not None and cancel.is_set():
            stopped.append("cancelled")
        elif deadline is not None and time.monotonic() > deadline:
            stopped.append("timeout")
        else:
            continue
        _terminate(proc)
        return


def _terminate(proc: subprocess.Popen[str]) -> None:
    def send(sig: int) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, sig)

    send(signal.SIGTERM)
    try:
        proc.wait(KILL_GRACE_S)
    except subprocess.TimeoutExpired:
        send(signal.SIGKILL)


def _first_error_line(text: str) -> str | None:
    """First line of stderr that is not a separator (e.g. Open MPI's ``-----`` banners)."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and not set(stripped) <= set("-=*%#"):
            return stripped
    return None


def _crash_message(text: str) -> str:
    """The 'Error in routine …' block of a pw.x CRASH file, condensed to one line."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not set(ln.strip()) <= {"%"}]
    for i, line in enumerate(lines):
        if line.lower().startswith("error in routine"):
            return " ".join(lines[i : i + 2])
    return " ".join(lines[:2]) or "pw.x stopped with an error (empty CRASH file)"


__all__ = ["RunResult", "RunSpec", "build_command", "run_environment", "run_pw", "xml_path_for"]
