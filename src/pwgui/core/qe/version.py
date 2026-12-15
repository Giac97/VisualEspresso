# SPDX-License-Identifier: GPL-3.0-or-later
"""Detect the version of a Quantum ESPRESSO executable.

QE programs have no ``--version`` flag. Every program prints a banner before reading its input::

         Program PWSCF v.7.5 starts on 14Dec2026 at 22:36:18
         ...
         Parallel version (MPI), running on     1 processors

So we start the executable with an empty stdin, read the banner, and let it fail on the empty input.
That run happens in a temporary directory, because pw.x writes ``CRASH`` and ``input_tmp.in`` into
its working directory.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

log = logging.getLogger(__name__)

_PROGRAM_RE = re.compile(r"Program\s+(?P<program>\S+)\s+v\.(?P<version>\S+)\s+starts")
_PARALLEL_RE = re.compile(r"(?P<kind>Serial|Parallel) version(?:\s*\((?P<detail>[^)]*)\))?")
_COMMIT_RE = re.compile(r"Last git commit:\s*(?P<commit>[0-9a-f]{7,40})")


@dataclass(frozen=True)
class QEVersion:
    """A QE executable's version and parallelization, as printed in its banner."""

    executable: Path
    program: str  # e.g. "PWSCF"
    version: str  # as printed, e.g. "7.5", "7.3.1", "7.4MaX"
    parallel: str | None  # "serial", "MPI", "MPI & OpenMP", ... (None if not printed)
    git_commit: str | None = None  # printed by builds from a git checkout (provenance)

    @property
    def version_tuple(self) -> tuple[int, ...]:
        return parse_version(self.version)

    def at_least(self, *minimum: int) -> bool:
        return self.version_tuple >= minimum

    def describe(self) -> str:
        parallel = f", {self.parallel}" if self.parallel else ""
        return f"{self.program} {self.version}{parallel}"


def parse_version(text: str) -> tuple[int, ...]:
    """Leading dotted integers: ``"7.3.1"`` → (7, 3, 1), ``"7.4MaX"`` → (7, 4), ``"x"`` → ()."""
    parts: list[int] = []
    for piece in text.split("."):
        digits = re.match(r"\d+", piece)
        if digits is None:
            break
        parts.append(int(digits.group()))
        if digits.end() != len(piece):  # suffix such as "MaX" or "-rc1" ends the number
            break
    return tuple(parts)


def parse_banner(text: str, executable: Path) -> QEVersion | None:
    """Parse the program banner from QE output. Returns None if no banner is found."""
    program = _PROGRAM_RE.search(text)
    if program is None:
        return None
    parallel = _PARALLEL_RE.search(text)
    if parallel is None:
        mode = None
    elif parallel["kind"] == "Serial":
        mode = "serial"
    else:
        mode = parallel["detail"] or "parallel"
    commit = _COMMIT_RE.search(text)
    return QEVersion(
        executable,
        program["program"],
        program["version"],
        mode,
        commit["commit"] if commit else None,
    )


def detect_qe_version(executable: Path, timeout: float = 15.0) -> QEVersion | None:
    """Run ``executable`` once to read its banner. None if it is missing or prints no banner.

    Results are cached per (path, modification time, size), so repeated calls are cheap and a
    rebuilt executable is detected again.
    """
    try:
        resolved = executable.expanduser().resolve(strict=True)
        stat = resolved.stat()
    except OSError:
        return None
    if not resolved.is_file():
        return None
    return _detect_cached(str(resolved), stat.st_mtime_ns, stat.st_size, timeout)


@lru_cache(maxsize=32)
def _detect_cached(path: str, _mtime_ns: int, _size: int, timeout: float) -> QEVersion | None:
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    with tempfile.TemporaryDirectory(prefix="pwgui-probe-") as tmp:
        try:
            proc = subprocess.run(
                [path],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                cwd=tmp,
                env=env,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            output = exc.output or b""
            log.warning("%s did not exit within %.0f s while probing its version.", path, timeout)
        except OSError as exc:
            log.warning("Cannot execute %s: %s", path, exc)
            return None
        else:
            output = proc.stdout
    text = output.decode("utf-8", errors="replace") if isinstance(output, bytes) else str(output)
    return parse_banner(text, Path(path))
