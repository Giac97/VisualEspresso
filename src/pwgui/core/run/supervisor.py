# SPDX-License-Identifier: GPL-3.0-or-later
"""Supervisor of one detached run or workflow: ``python -m pwgui.core.run.supervisor WORKDIR``.

Started by :func:`pwgui.core.run.local.submit` in its own session, so it outlives the GUI or the
CLI that started it. It reads the spec in ``WORKDIR/job.json``, runs the command there in a new
process group (stdout to ``pw.out``, stderr to ``pw.err``), and records the state in ``job.json``.
It is the only writer of that file once it runs.

Stop it with a ``cancel`` file in the work directory or SIGTERM: the whole process group gets
SIGTERM, then SIGKILL after 5 s. ``timeout_s`` in the spec stops the run the same way.
The environment is inherited from the submitter; it is not stored in ``job.json``.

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
    OUTPUT_NAME,
    final_state,
    host_name,
    now,
    process_start,
    read_job,
    stop_group,
    write_job,
)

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
        if stopping or (workdir / CANCEL_FILE).exists():
            stopped = "cancelled"
        elif deadline is not None and time.monotonic() > deadline:
            stopped = "timeout"
        if stopped is not None:
            stop_group(proc)
            break
        time.sleep(POLL_S)
    return stopped, proc.wait(), None


def supervise(workdir: Path) -> int:
    job = read_job(workdir)
    if job is None:
        print(f"{workdir}: no readable job.json", file=sys.stderr)
        return 2
    stopping: Stopping = []

    def on_term(_sig: int, _frame: FrameType | None) -> None:
        stopping.append("cancelled")

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # not ours: we left the terminal's session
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

    if (workdir / CANCEL_FILE).exists() or stopping:
        return finish("cancelled", None, started=now())
    job.update(state="running", started=now())
    stopped, returncode, start_error = execute(
        workdir,
        job,
        job["command"],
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
