# SPDX-License-Identifier: GPL-3.0-or-later
"""Supervisor of one detached run or workflow: ``python -m pwgui.core.run.supervisor WORKDIR``.

Started by :func:`pwgui.core.run.local.submit` in its own session, so it outlives the GUI or the
CLI that started it, or on a cluster by the job's batch script (M4 WP3). It reads the spec in
``WORKDIR/job.json``, runs the command there in a new process group (stdout to ``pw.out``,
stderr to ``pw.err``), and records the state in ``job.json``. It is the only writer of that file
once it runs.

A local job's command is already in ``job.json``. A remote job has no ``command``: the
supervisor builds it here, on the compute node, from the job's launcher settings and the code
registry (decision D7), where the modules' PATH is available.

Stop it with a ``cancel`` file in the work directory or SIGTERM: the whole process group gets
SIGTERM, then SIGKILL after 5 s. SIGUSR1 (Slurm's walltime warning, ``--signal=B:USR1@120``) and
``timeout_s`` stop the run the same way and record ``timeout`` (decision D9). The environment is
inherited from the submitter or batch script; it is not stored in ``job.json``.

A workflow's job file has ``"kind": "workflow"``: the same supervisor then runs its steps one at
a time (:func:`pwgui.core.run.workflow.supervise_workflow`), each through :func:`execute`.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import FrameType
from typing import Any

from pwgui.core.run.jobfile import (
    CANCEL_FILE,
    ERROR_NAME,
    INPUT_NAME,
    OUTPUT_NAME,
    final_state,
    host_name,
    now,
    process_start,
    read_job,
    stop_group,
    write_job,
)
from pwgui.errors import RunError

POLL_S = 0.2

Stopping = list[str]


def execute(
    workdir: Path,
    job: dict[str, Any],
    command: list[str],
    cwd: Path,
    output: Path,
    error: Path,
    stopping: Stopping,
    deadline: float | None,
) -> tuple[str | None, int | None, str | None]:
    """Run ``command`` in its own process group, recording its PID in ``job`` (the top level,
    so :meth:`LocalJob.cancel` can stop it even without us). Returns ``(stopped, returncode,
    start_error)``: ``stopped`` is ``cancelled`` or ``timeout`` when we stopped it."""
    try:
        with output.open("wb") as out, error.open("wb") as err:
            proc = subprocess.Popen(
                command,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                start_new_session=True,  # own process group: stop launcher and ranks together
            )
    except OSError as exc:
        return None, None, f"Cannot start {command[0]}: {exc.strerror or exc}."
    job.update(pid=proc.pid, pgid=proc.pid, pw_start=process_start(proc.pid))
    write_job(workdir, job)
    stopped: str | None = None
    while proc.poll() is None:
        reason: str | None = stopping[0] if stopping else None
        if reason is None and (workdir / CANCEL_FILE).exists():
            reason = "cancelled"
        elif reason is None and deadline is not None and time.monotonic() > deadline:
            reason = "timeout"
        if reason is not None:
            stopped = reason
            stop_group(proc)
            break
        time.sleep(POLL_S)
    return stopped, proc.wait(), None


def _resolve_command(job: dict[str, Any]) -> list[str]:
    """Build a remote job's command on the compute node (decision D7)."""
    from pwgui.core.remote.launcher import resolve_command
    from pwgui.core.run.local import spec_from_dict

    program = str(job.get("program") or "pw.x")
    input_name = str(job.get("input_name") or INPUT_NAME)
    return resolve_command(job, program, spec_from_dict(job), input_name)


def supervise(workdir: Path) -> int:
    workdir = Path(workdir).resolve()
    job = read_job(workdir)
    if job is None:
        print(f"{workdir}: no readable job.json", file=sys.stderr)
        return 2
    # Workflow PseudoInfo paths are relative to the job directory ("pseudo/<file>"); steps run
    # in their own directories, and the batch script already cd's here.
    os.chdir(workdir)
    stopping: Stopping = []

    def on_term(_sig: int, _frame: FrameType | None) -> None:
        stopping.append("cancelled")

    def on_usr1(_sig: int, _frame: FrameType | None) -> None:
        stopping.append("timeout")

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # not ours: we left the terminal's session
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, on_usr1)
    me = os.getpid()
    job.update(supervisor_pid=me, supervisor_start=process_start(me), host=host_name())
    timeout = job.get("timeout_s")
    deadline = None if timeout is None else time.monotonic() + float(timeout)
    if job.get("kind") == "workflow":
        from pwgui.core.run.workflow import supervise_workflow

        return supervise_workflow(workdir, job, stopping, deadline)

    def finish(state: str, returncode: int | None, **extra: Any) -> int:
        job.update(state=state, returncode=returncode, finished=now(), **extra)
        write_job(workdir, job)
        return 0

    if (workdir / CANCEL_FILE).exists():
        return finish("cancelled", None, started=now())
    if stopping:
        return finish(stopping[0], None, started=now())
    command = job.get("command")
    if command is None:
        try:
            command = _resolve_command(job)
        except RunError as exc:
            return finish("failed", None, started=now(), error=str(exc))
        job["command"] = [str(c) for c in command]
        write_job(workdir, job)
    job.update(state="running", started=now())
    stopped, returncode, start_error = execute(
        workdir,
        job,
        [str(c) for c in command],
        workdir,
        workdir / OUTPUT_NAME,
        workdir / ERROR_NAME,
        stopping,
        deadline,
    )
    if start_error is not None:
        return finish("failed", None, error=start_error)
    return finish(stopped or final_state(workdir, returncode), returncode)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m pwgui.core.run.supervisor WORKDIR", file=sys.stderr)
        return 2
    return supervise(Path(args[0]).resolve())


if __name__ == "__main__":
    raise SystemExit(main())
