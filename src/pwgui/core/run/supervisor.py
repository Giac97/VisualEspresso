# SPDX-License-Identifier: GPL-3.0-or-later
"""Supervisor of one detached pw.x run: ``python -m pwgui.core.run.supervisor WORKDIR``.

Started by :func:`pwgui.core.run.local.submit` in its own session, so it outlives the GUI or the
CLI that started it. It reads the spec in ``WORKDIR/job.json``, runs the command there in a new
process group (stdout to ``pw.out``, stderr to ``pw.err``), and records the state in ``job.json``.
It is the only writer of that file once it runs.

Stop it with a ``cancel`` file in the work directory or SIGTERM: the whole process group gets
SIGTERM, then SIGKILL after 5 s. ``timeout_s`` in the spec stops the run the same way.
The environment is inherited from the submitter; it is not stored in ``job.json``.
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


def supervise(workdir: Path) -> int:
    job = read_job(workdir)
    if job is None:
        print(f"{workdir}: no readable job.json", file=sys.stderr)
        return 2
    stopping: list[str] = []

    def on_term(_sig: int, _frame: FrameType | None) -> None:
        stopping.append("cancelled")

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # not ours: we left the terminal's session
    me = os.getpid()
    job.update(supervisor_pid=me, supervisor_start=process_start(me), host=host_name())

    def finish(state: str, returncode: int | None, **extra: Any) -> int:
        job.update(state=state, returncode=returncode, finished=now(), **extra)
        write_job(workdir, job)
        return 0

    if (workdir / CANCEL_FILE).exists() or stopping:
        return finish("cancelled", None, started=now())
    try:
        with (workdir / OUTPUT_NAME).open("wb") as out, (workdir / ERROR_NAME).open("wb") as err:
            proc = subprocess.Popen(
                job["command"],
                cwd=workdir,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                start_new_session=True,  # own process group: stop launcher and ranks together
            )
    except OSError as exc:
        error = f"Cannot start {job['command'][0]}: {exc.strerror or exc}."
        return finish("failed", None, started=now(), error=error)
    job.update(
        state="running",
        pid=proc.pid,
        pgid=proc.pid,
        pw_start=process_start(proc.pid),
        started=now(),
    )
    write_job(workdir, job)

    timeout = job.get("timeout_s")
    deadline = None if timeout is None else time.monotonic() + float(timeout)
    stopped: str | None = None
    while proc.poll() is None:
        if stopped is None:
            if stopping or (workdir / CANCEL_FILE).exists():
                stopped = "cancelled"
            elif deadline is not None and time.monotonic() > deadline:
                stopped = "timeout"
            if stopped is not None:
                stop_group(proc)
                break
        time.sleep(POLL_S)
    returncode = proc.wait()
    return finish(stopped or final_state(workdir, returncode), returncode)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m pwgui.core.run.supervisor WORKDIR", file=sys.stderr)
        return 2
    return supervise(Path(args[0]).resolve())


if __name__ == "__main__":
    raise SystemExit(main())
