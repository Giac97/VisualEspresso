# SPDX-License-Identifier: GPL-3.0-or-later
"""Run one of the small programs behind a builder, in a directory of its own, until it ends, runs
out of time or is no longer wanted."""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from pwgui.errors import StructureError


class Cancelled(StructureError):
    """Stopped by the user."""


class OutOfTime(StructureError):
    """The program did not end in the time it had."""


def never() -> bool:
    return False


def run(
    argv: Sequence[str],
    workdir: Path,
    *,
    stdin: Path | None = None,
    threads: int = 1,
    timeout_s: float | None = None,
    cancelled: Callable[[], bool] = never,
) -> tuple[int, str]:
    """(exit code, output). The program never outlives this call."""
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    log = workdir / "program.log"
    end = None if timeout_s is None else time.monotonic() + timeout_s
    try:
        with open(stdin or os.devnull, "rb") as source, open(log, "wb") as sink:
            proc = subprocess.Popen(
                list(argv), cwd=workdir, stdin=source, stdout=sink, stderr=sink, env=env
            )
            try:
                while proc.poll() is None:
                    if cancelled():
                        raise Cancelled("Stopped.")
                    if end is not None and time.monotonic() > end:
                        raise OutOfTime(f"{Path(argv[0]).name} did not end in {timeout_s:g} s.")
                    time.sleep(0.01)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
    except OSError as exc:
        raise StructureError(f"{Path(argv[0]).name} cannot be started: {exc}") from None
    return proc.returncode, log.read_text(encoding="utf-8", errors="replace")
