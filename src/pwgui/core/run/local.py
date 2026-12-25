# SPDX-License-Identifier: GPL-3.0-or-later
"""Local pw.x runs: build the command line, run it detached in a work directory, report the
outcome.

:func:`submit` starts pw.x under a supervisor (:mod:`pwgui.core.run.supervisor`) that outlives the
caller; :class:`LocalJob` polls, tails and cancels it through ``job.json``, and :func:`attach`
finds it again later (e.g. after the GUI restarted). :func:`run_pw` is submit plus wait.
Stopping a run terminates its whole process group (launcher and ranks).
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
from typing import TYPE_CHECKING, Any, Literal

from pwgui.config import Config
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.pw_rules import RunTargets, run_targets
from pwgui.core.run.jobfile import (
    CANCEL_FILE,
    ERROR_NAME,
    FINAL_STATES,
    FORMAT,
    INPUT_NAME,
    JOB_FILE,
    KILL_GRACE_S,
    OUTPUT_NAME,
    REMOTE_FILE,
    SUPERVISOR_LOG,
    JobState,
    host_name,
    now,
    process_alive,
    read_job,
    signal_group,
    supervisor_command,
    write_job,
)
from pwgui.errors import PwguiError, RemoteError, RunError

if TYPE_CHECKING:
    from pwgui.core.qe.pw_out import Diagnosis
    from pwgui.core.qe.results import PwResults

Status = Literal["done", "failed", "cancelled", "timeout", "interrupted"]
#: a submitted job whose supervisor never recorded itself after this long is interrupted
STARTUP_GRACE_S = 60.0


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
        if self.status == "interrupted":
            return "interrupted: its supervisor stopped before pw.x finished"
        reason = self.crash_message or self.stderr_message
        if reason is None:
            reason = f"exit code {self.returncode}, no 'JOB DONE' in {OUTPUT_NAME}"
        return f"failed: {reason}"


def build_command(
    cfg: Config,
    exe: str = "pw.x",
    spec: RunSpec | None = None,
    input_name: str = INPUT_NAME,
    arguments: Sequence[str] = (),
) -> list[str]:
    """``[mpirun, *args, -np N] <bin>/pw.x [-nk K] [extra] [arguments] -in pw.in``, as the
    program's convention says (core.codes.registry): serial programs get no launcher, pools
    only where they are taken, the input flag only where the input is a file. Serial without
    launcher when ``nprocs == 1`` or no launcher is configured. Raises RunError if the program
    is not found or has no convention."""
    from pwgui.core.codes.detect import missing_message
    from pwgui.core.codes.registry import CodeError, program

    spec = spec or RunSpec()
    try:
        rules = program(exe)
    except CodeError as exc:
        raise RunError(str(exc)) from None
    path = cfg.find_executable(exe)
    if path is None:
        raise RunError(missing_message(cfg, exe))
    nprocs = spec.nprocs if rules.mpi else 1
    command: list[str] = []
    launcher = cfg.launcher_for(exe) if nprocs > 1 else None
    if launcher is not None:
        command += [*launcher, cfg.mpirun_flag, str(nprocs)]
    command.append(str(path))
    if rules.pool_per_rank and launcher is not None:
        command += ["-nk", str(nprocs)]
    elif rules.pools and spec.npool and spec.npool > 1 and launcher is not None:
        command += ["-nk", str(spec.npool)]
    if rules.code == "qe":  # extra arguments are QE command-line options (-ndiag, …)
        command += spec.extra_args
    command += arguments
    if rules.input_flag is not None:
        command += [rules.input_flag, input_name]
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


def submit(
    calc: PwCalculation,
    workdir: Path,
    cfg: Config,
    spec: RunSpec | None = None,
    force: bool = False,
    name: str = "",
) -> LocalJob:
    """Write ``pw.in`` into ``workdir`` and start pw.x there under a detached supervisor.

    Returns at once; the run survives the calling process. Raises ValidationError if the input has
    errors (unless ``force``) and RunError if pw.x is not found or the supervisor cannot start.
    """
    spec = spec or RunSpec()
    text = calc.to_text(force=force)  # validates first
    command = build_command(cfg, spec=spec)
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    for stale in ("CRASH", OUTPUT_NAME, ERROR_NAME, CANCEL_FILE, JOB_FILE, SUPERVISOR_LOG):
        (workdir / stale).unlink(missing_ok=True)
    (workdir / INPUT_NAME).write_text(text)
    serial_fallback = spec.nprocs > 1 and not cfg.mpirun
    xml = xml_path_for(calc, workdir)
    write_job(
        workdir,
        {
            "format": FORMAT,
            "state": "submitted",
            "name": name or calc.structure.label or calc.structure.formula,
            "command": [str(c) for c in command],
            "nprocs": spec.nprocs,
            "npool": spec.npool,
            "omp_threads": spec.omp_threads,
            "timeout_s": spec.timeout_s,
            "xml": os.path.relpath(xml, workdir),
            "serial_fallback": serial_fallback,
            "submitted": now(),
            "host": host_name(),
            "targets": run_targets(calc.params()).to_dict(),
        },
    )
    return LocalJob(workdir, start_supervisor(workdir, run_environment(cfg, spec)))


def start_supervisor(workdir: Path, env: Mapping[str, str]) -> subprocess.Popen[bytes]:
    """Start the detached supervisor of the job in ``workdir`` (its job file is written)."""
    try:
        with (workdir / SUPERVISOR_LOG).open("wb") as log:
            return subprocess.Popen(
                supervisor_command(workdir),
                cwd=workdir,
                env=dict(env),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,  # outlives us; not stopped by the terminal's Ctrl+C
                close_fds=True,
            )
    except OSError as exc:
        raise RunError(f"Cannot start the job supervisor: {exc.strerror or exc}.") from exc


class OutputTail:
    """Incremental reader of a growing text file (a program's output): each :meth:`read`
    returns the complete lines written since the last one."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._pos = 0
        self._partial = b""

    def read(self) -> list[str]:
        try:
            with self.path.open("rb") as f:
                if f.seek(0, os.SEEK_END) < self._pos:  # written anew
                    self._pos, self._partial = 0, b""
                f.seek(self._pos)
                data = f.read()
        except OSError:
            return []
        self._pos += len(data)
        data = self._partial + data
        *lines, self._partial = data.split(b"\n")
        return [ln.decode(errors="replace").rstrip("\r") for ln in lines]

    def flush(self) -> list[str]:
        """The last line if the file does not end with a newline (once the writer is done)."""
        rest, self._partial = self._partial, b""
        return [rest.decode(errors="replace")] if rest else []


class LocalJob:
    """A detached pw.x run, known by its work directory (``job.json``).

    Cheap to create and to poll: every query reads the job file. Get one from :func:`submit` or
    :func:`attach`."""

    def __init__(self, workdir: Path, proc: subprocess.Popen[bytes] | None = None) -> None:
        self.workdir = Path(workdir)
        self._proc = proc  # the supervisor, when we started it (reaped by status())
        self._tail = OutputTail(self.workdir / OUTPUT_NAME)

    def __repr__(self) -> str:
        return f"LocalJob({str(self.workdir)!r})"

    def info(self) -> dict[str, Any]:
        """The job file (an empty dict if it disappeared)."""
        return read_job(self.workdir) or {}

    def targets(self) -> RunTargets | None:
        """The run's thresholds (None for a job file written before they were recorded)."""
        data = self.info().get("targets")
        return RunTargets.from_dict(data) if isinstance(data, dict) else None

    @property
    def stdout_path(self) -> Path:
        return self.workdir / OUTPUT_NAME

    def status(self) -> JobState:
        """``submitted``, ``running`` or a final state. A supervisor that is gone without
        recording a final state makes the job ``interrupted``."""
        info = self.info()
        state: JobState = info.get("state", "interrupted")
        if state in FINAL_STATES:
            return state
        if self._proc is not None:
            if self._proc.poll() is None:
                return state
            again = self.info().get("state", "interrupted")  # it may have just finished
            return again if again in FINAL_STATES else "interrupted"
        if info.get("host") not in (None, host_name()):
            return state  # another machine: only its own supervisor knows
        sup = info.get("supervisor_pid")
        if sup is None:
            started_late = now() - float(info.get("submitted", 0)) > STARTUP_GRACE_S
            return "interrupted" if started_late else state
        if process_alive(sup, info.get("supervisor_start")):
            return state
        again = self.info().get("state", "interrupted")
        return again if again in FINAL_STATES else "interrupted"

    @property
    def finished(self) -> bool:
        return self.status() in FINAL_STATES

    def cancel(self) -> None:
        """Ask the supervisor to stop the run (it terminates the whole process group). If the
        supervisor is gone but pw.x is still running, its process group gets SIGTERM directly."""
        info = self.info()
        if info.get("state") in FINAL_STATES:
            return
        (self.workdir / CANCEL_FILE).touch()
        sup = info.get("supervisor_pid")
        if sup is not None and process_alive(sup, info.get("supervisor_start")):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(int(sup), signal.SIGTERM)
        elif process_alive(info.get("pid"), info.get("pw_start")):
            signal_group(int(info["pgid"]), signal.SIGTERM)  # orphaned pw.x

    def read_output(self) -> list[str]:
        """Complete lines of pw.out written since the last call (incremental tail)."""
        return self._tail.read()

    def flush_output(self) -> list[str]:
        """The last line if pw.out does not end with a newline (call once the job finished)."""
        return self._tail.flush()

    def wait(
        self,
        on_line: Callable[[str], None] | None = None,
        cancel: threading.Event | None = None,
        timeout_s: float | None = None,
        poll_s: float = 0.1,
    ) -> JobState:
        """Block until the job reaches a final state (or ``timeout_s``), streaming new pw.out
        lines to ``on_line``. Setting ``cancel`` stops the run."""
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        cancelled = False
        while True:
            state = self.status()
            lines = self.read_output()
            if state in FINAL_STATES:
                lines += self.read_output() + self.flush_output()
            if on_line is not None:
                for line in lines:
                    on_line(line)
            if state in FINAL_STATES:
                return state
            if cancel is not None and cancel.is_set() and not cancelled:
                self.cancel()
                cancelled = True
            if deadline is not None and time.monotonic() > deadline:
                return state
            time.sleep(poll_s)

    def result(self) -> RunResult:
        """The outcome, once the job is final (RunError otherwise)."""
        state = self.status()
        if state not in FINAL_STATES:
            raise RunError(f"The job in {self.workdir} is still {state}.")
        return run_result(self.workdir, self.info(), state)


def run_result(
    workdir: Path,
    info: Mapping[str, Any],
    state: JobState,
    output: str = OUTPUT_NAME,
    error: str = ERROR_NAME,
) -> RunResult:
    """The outcome of a finished run in ``workdir``, from its job record ``info`` (the job file,
    or a workflow step's entry in it)."""
    started, finished = info.get("started"), info.get("finished")
    elapsed = float(finished) - float(started) if started and finished else 0.0
    crash = workdir / "CRASH"
    crash_message = _crash_message(crash.read_text(errors="replace")) if crash.exists() else None
    stderr_path = workdir / error
    stderr_text = stderr_path.read_text(errors="replace") if stderr_path.exists() else ""
    stderr_message = _first_error_line(stderr_text) or info.get("error")
    xml = workdir / str(info.get("xml", ""))
    notes: list[str] = []
    if info.get("serial_fallback"):
        notes.append(
            f"No MPI launcher is configured: ran serially instead of on {info.get('nprocs')} "
            "processes."
        )
    if state == "interrupted":
        notes.append(
            "The job's supervisor stopped before the run ended (computer restarted or process "
            f"killed); {output} has the output up to that point."
        )
    status: Status = state  # type: ignore[assignment]
    return RunResult(
        status=status,
        returncode=info.get("returncode"),
        workdir=workdir,
        command=tuple(info.get("command", ())),
        elapsed_s=elapsed,
        stdout_path=workdir / output,
        stderr_path=stderr_path,
        xml_path=xml if info.get("xml") and xml.is_file() else None,
        crash_message=crash_message,
        stderr_message=stderr_message if state in ("failed", "interrupted") else None,
        serial_fallback=bool(info.get("serial_fallback")),
        notes=tuple(notes),
    )


def spec_to_dict(spec: RunSpec) -> dict[str, Any]:
    """JSON form of a run spec (stored with queued project calculations)."""
    return {
        "nprocs": spec.nprocs,
        "npool": spec.npool,
        "omp_threads": spec.omp_threads,
        "extra_args": list(spec.extra_args),
        "timeout_s": spec.timeout_s,
    }


def spec_from_dict(data: Mapping[str, Any]) -> RunSpec:
    return RunSpec(
        nprocs=int(data.get("nprocs", 1)),
        npool=data.get("npool"),
        omp_threads=int(data.get("omp_threads", 1)),
        extra_args=tuple(data.get("extra_args", ())),
        timeout_s=data.get("timeout_s"),
    )


def check_job(
    workdir: Path, pbc: Sequence[bool] | None = None
) -> tuple[LocalJob | None, RunOutcome | None]:
    """The job in ``workdir`` and, if it is final, its outcome (file I/O: off the GUI thread).
    ``(None, None)`` if the directory has no job."""
    job = attach(workdir)
    if job is None:
        return None, None
    from pwgui.core.remote.jobs import ensure_remote_fetched

    try:
        ensure_remote_fetched(job)
    except RemoteError:
        return job, None
    if job.finished:
        return job, collect(job.result(), pbc)
    return job, None


def attach(workdir: Path) -> LocalJob | None:
    """The job in ``workdir``, if it has a job file (running or finished): a
    :class:`~pwgui.core.run.workflow.WorkflowJob` for a workflow."""
    workdir = Path(workdir)
    if (workdir / REMOTE_FILE).exists():
        # A remote mirror: RemoteJob/RemoteWorkflowJob poll its Slurm state (M4 WP4).
        from pwgui.core.remote.jobs import attach_remote

        return attach_remote(workdir)
    info = read_job(workdir)
    if info is None:
        return None
    if info.get("kind") == "workflow":
        from pwgui.core.run.workflow import WorkflowJob

        return WorkflowJob(workdir)
    return LocalJob(workdir)


def run_pw(
    calc: PwCalculation,
    workdir: Path,
    cfg: Config,
    spec: RunSpec | None = None,
    on_line: Callable[[str], None] | None = None,
    cancel: threading.Event | None = None,
    force: bool = False,
) -> RunResult:
    """:func:`submit` and wait (blocking): pw.out lines stream to ``on_line``; ``cancel`` stops
    the run. Ctrl+C (KeyboardInterrupt) stops it too, then propagates.

    Raises ValidationError if the input has errors (unless ``force``) and RunError if pw.x
    cannot be started. A failed calculation is not an exception: see ``RunResult.status``.
    """
    job = submit(calc, workdir, cfg, spec, force=force)
    try:
        job.wait(on_line=on_line, cancel=cancel)
    except KeyboardInterrupt:
        job.cancel()
        job.wait()
        raise
    error = job.info().get("error")
    if error:  # the supervisor could not start pw.x (or the launcher)
        raise RunError(str(error))
    return job.result()


@dataclass(frozen=True)
class RunOutcome:
    """A finished run with what PWGui reads from it: results (XML + pw.out steps) and
    diagnoses."""

    run: RunResult
    results: PwResults | None
    results_error: str | None  # the XML exists but cannot be read
    diagnoses: tuple[Diagnosis, ...]
    #: a workflow step's analysis (core.workflow.analysis.analyze_step), or why it failed
    analysis: Mapping[str, Any] | None = None
    analysis_error: str | None = None


def collect(run: RunResult, pbc: Sequence[bool] | None = None) -> RunOutcome:
    """Read the results and diagnose a finished run (file I/O: call it off the GUI thread)."""
    from pwgui.core.qe.pw_out import diagnose_run
    from pwgui.core.qe.results import read_pw_xml

    results = error = None
    if run.xml_path is not None and run.status == "done":
        try:
            results = read_pw_xml(run.xml_path, pbc=pbc, pw_out=run.stdout_path)
        except PwguiError as exc:
            error = str(exc)
    return RunOutcome(run, results, error, tuple(diagnose_run(run)))


def _first_error_line(text: str) -> str | None:
    """First line of stderr that is not a separator (e.g. Open MPI's ``-----`` banners) or
    gfortran's list of floating-point flags, which every ``STOP`` prints. A Python program's
    error is the first line after its traceback, whatever it printed before."""
    _, traceback, after = text.rpartition("Traceback (most recent call last):\n")
    if traceback:
        error = next((ln for ln in after.splitlines() if ln.strip() and not ln[0].isspace()), None)
        if error is not None:
            return error.strip()
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("Note: The following floating-point exceptions"):
            continue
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


__all__ = [
    "KILL_GRACE_S",
    "LocalJob",
    "OutputTail",
    "RunOutcome",
    "RunResult",
    "RunSpec",
    "attach",
    "build_command",
    "check_job",
    "collect",
    "run_environment",
    "run_pw",
    "run_result",
    "spec_from_dict",
    "spec_to_dict",
    "start_supervisor",
    "submit",
    "xml_path_for",
]
