# SPDX-License-Identifier: GPL-3.0-or-later
"""``job.json``: the state of a detached pw.x run, shared by the submitter and its supervisor.

The submitting process writes the spec (state ``submitted``) and starts the supervisor; from then
on the supervisor is the only writer. Writes are atomic (write, fsync, rename), so a reader never
sees a partial file. Processes are identified by PID *and* start time, so a reused PID is never
mistaken for ours.

Deliberately light (standard library only): the supervisor imports it at start-up.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Literal

JOB_FILE = "job.json"
#: written locally by the desktop for a remote run (never synced): profile, host, remote
#: directory and Slurm job ID (M4 WP3; read by RemoteJob in WP4)
REMOTE_FILE = "remote.json"
CANCEL_FILE = "cancel"
SUPERVISOR_LOG = "supervisor.log"
INPUT_NAME = "pw.in"
OUTPUT_NAME = "pw.out"
ERROR_NAME = "pw.err"
FORMAT = 1
#: seconds between SIGTERM and SIGKILL when stopping a run
KILL_GRACE_S = 5.0

JobState = Literal["submitted", "running", "done", "failed", "cancelled", "timeout", "interrupted"]
FINAL_STATES: frozenset[str] = frozenset({"done", "failed", "cancelled", "timeout", "interrupted"})


def read_job(workdir: Path) -> dict[str, Any] | None:
    """The job file of ``workdir`` (None if there is none or it is not readable)."""
    try:
        data = json.loads((Path(workdir) / JOB_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_job(workdir: Path, data: dict[str, Any]) -> None:
    """Atomically replace the job file."""
    path = Path(workdir) / JOB_FILE
    tmp = path.with_name(f".{JOB_FILE}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def host_name() -> str:
    return socket.gethostname()


def _boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return ""


def process_start(pid: int) -> str | None:
    """An identifier of the process's start (boot id + start tick on Linux, ``ps`` lstart
    elsewhere); None if no such process is alive (zombies count as dead)."""
    if pid <= 0:
        return None
    stat = Path(f"/proc/{pid}/stat")
    if Path("/proc/self/stat").exists():
        try:
            text = stat.read_text()
        except OSError:
            return None
        fields = text[text.rfind(")") + 2 :].split()
        if not fields or fields[0] in ("Z", "X"):
            return None
        return f"{_boot_id()}:{fields[19]}"
    try:  # macOS, BSD
        out = subprocess.run(
            ["ps", "-o", "stat=", "-o", "lstart=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if not out or out.startswith("Z"):
        return None
    return out.split(None, 1)[1] if " " in out else out


def process_alive(pid: int | None, start: str | None) -> bool:
    """Is ``pid`` alive and the same process that was recorded (same start)?"""
    if not pid or not start:
        return False
    return process_start(int(pid)) == start


def signal_group(pgid: int, sig: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, sig)


def stop_group(proc: subprocess.Popen[bytes], grace_s: float = KILL_GRACE_S) -> None:
    """SIGTERM the process group of ``proc`` (launcher and ranks), SIGKILL after ``grace_s``."""
    signal_group(proc.pid, signal.SIGTERM)
    try:
        proc.wait(grace_s)
    except subprocess.TimeoutExpired:
        signal_group(proc.pid, signal.SIGKILL)
        proc.wait()


def tail_text(path: Path, size: int = 65536) -> str:
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - size))
            return f.read().decode(errors="replace")
    except OSError:
        return ""


def has_nan(workdir: Path, program: str) -> bool:
    """Whether a result file of ``program`` holds numbers that are none (some programs write them
    and report success)."""
    from pwgui.core.codes.registry import program as convention

    return any(
        re.search(r"\bnan\b", path.read_text(errors="replace"), re.IGNORECASE)
        for pattern in convention(program).nan_files
        for path in Path(workdir).glob(pattern)
        if path.is_file()
    )


def final_state(
    workdir: Path,
    returncode: int | None,
    output: str = OUTPUT_NAME,
    program: str = "pw.x",
    marker: str | None = None,
) -> JobState:
    """``done`` when ``program`` exited 0, wrote none of its failure files and printed its
    success marker (QE programs: ``JOB DONE`` on stdout, no ``CRASH``; core.codes.registry;
    ``marker`` replaces the program's, for a mode of it such as ``wannier90.x -pp``); else
    ``failed``."""
    from pwgui.core.codes.registry import program as convention

    workdir = Path(workdir)
    rules = convention(program)
    if returncode != 0 or any(any(workdir.glob(g)) for g in rules.fail_files):
        return "failed"
    if has_nan(workdir, program):
        return "failed"
    done_marker = marker or rules.done_marker
    if done_marker is None:
        return "done"
    if rules.log is None:
        logs = [workdir / output]
    else:
        logs = sorted(workdir.glob(rules.log), key=lambda p: p.stat().st_mtime)[-1:]
    return "done" if logs and done_marker in tail_text(logs[0]) else "failed"


def now() -> float:
    return time.time()


def supervisor_command(workdir: Path) -> list[str]:
    return [sys.executable, "-m", "pwgui.core.run.supervisor", str(workdir)]


__all__ = [
    "CANCEL_FILE",
    "ERROR_NAME",
    "FINAL_STATES",
    "FORMAT",
    "INPUT_NAME",
    "JOB_FILE",
    "KILL_GRACE_S",
    "OUTPUT_NAME",
    "REMOTE_FILE",
    "SUPERVISOR_LOG",
    "JobState",
    "final_state",
    "host_name",
    "process_alive",
    "process_start",
    "read_job",
    "signal_group",
    "stop_group",
    "supervisor_command",
    "tail_text",
    "write_job",
]
