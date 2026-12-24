# SPDX-License-Identifier: GPL-3.0-or-later
"""Find the codes' programs and read their versions.

Finding is cheap (file checks, :meth:`~pwgui.config.Config.find_executable`). Reading a
version runs the program, in a temporary directory: QE programs write ``CRASH`` and
``input_tmp.in`` where they run. Call :func:`probe_version` off the GUI thread.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from pwgui.core.codes.registry import CODES, PROGRAMS, Code, code, code_of

if TYPE_CHECKING:
    from pwgui.config import Config


@dataclass(frozen=True)
class CodeStatus:
    """Where a code's programs are (None: not found)."""

    code: Code
    programs: Mapping[str, Path | None]
    bin_dir: Path | None  # the configured directory (None: QE's, then PATH)

    @property
    def found(self) -> bool:
        return all(p is not None for p in self.programs.values())

    @property
    def missing(self) -> tuple[str, ...]:
        return tuple(e for e, p in self.programs.items() if p is None)

    @property
    def probe_executable(self) -> Path | None:
        return self.programs.get(self.code.executables[0])


@dataclass(frozen=True)
class CodeVersion:
    """What a code's probe printed: the version (None if not recognised) and a description."""

    code: str
    executable: Path
    version: str | None
    detail: str  # e.g. "PWSCF 7.5, MPI" or "Wannier90 3.1.0"


def code_status(cfg: Config, name: str) -> CodeStatus:
    c = code(name)
    return CodeStatus(c, {e: cfg.find_executable(e) for e in c.executables}, cfg.bin_dir(name))


def codes_status(cfg: Config) -> list[CodeStatus]:
    return [code_status(cfg, name) for name in CODES]


def where_searched(cfg: Config, executable: str) -> str:
    """Where ``executable`` was looked for, for messages."""
    c = code_of(executable)
    own = cfg.bin_dir(c.name)
    if own is not None:
        return f"in {own} ({c.config_key})"
    if c.name != "qe" and cfg.qe_bin_dir is not None:
        return f"in {cfg.qe_bin_dir} or on PATH"
    return "on PATH"


def missing_message(cfg: Config, executable: str) -> str:
    """Why ``executable`` cannot run and what to do about it."""
    c = code_of(executable)
    page = "Quantum ESPRESSO" if c.name == "qe" else "Codes"  # its page has QE's directory
    rules = PROGRAMS.get(executable)
    name = executable
    if rules is not None and rules.build_mark:
        name = f"A {rules.file_name} built with {c.title}"
    return (
        f"{name} not found {where_searched(cfg, executable)}. Install {c.install}, or "
        f"set its directory in Preferences → {page} ('pwgui config set {c.config_key} DIR')."
    )


def missing_programs(cfg: Config, executables: Collection[str]) -> dict[str, str]:
    """The executables that are not found, each with :func:`missing_message`."""
    return {
        e: missing_message(cfg, e) for e in dict.fromkeys(executables) if not cfg.find_executable(e)
    }


def probe_version(name: str, executable: Path, timeout: float = 15.0) -> CodeVersion | None:
    """Run ``executable`` (a program of code ``name``) to read its version. None if it cannot
    run. A code that is not probed, or whose output is not recognised, has version None."""
    c = code(name)
    if c.probe_args is None:
        from pwgui.core.qe.version import detect_qe_version

        qe = detect_qe_version(executable, timeout)
        if qe is None:
            return None
        # a code built into pw.x prints QE's version, not its own
        version = qe.version if name == "qe" or qe.version is None else f"in QE {qe.version}"
        return CodeVersion(name, qe.executable, version, qe.describe())
    try:
        resolved = executable.expanduser().resolve(strict=True)
        stat = resolved.stat()
    except OSError:
        return None
    if not c.probe_args:
        return CodeVersion(name, resolved, None, f"{c.title} (version not read)")
    output = _run(str(resolved), stat.st_mtime_ns, stat.st_size, c.probe_args, timeout)
    if output is None:
        return None
    match = re.search(c.version_pattern, output)
    if match is None:
        return CodeVersion(name, resolved, None, f"{c.title} (version not recognised)")
    return CodeVersion(name, resolved, match.group(1), f"{c.title} {match.group(1)}")


@lru_cache(maxsize=32)
def _run(path: str, _mtime: int, _size: int, args: tuple[str, ...], timeout: float) -> str | None:
    """The output of ``path args`` in a temporary directory (cached per file version)."""
    with tempfile.TemporaryDirectory(prefix="pwgui-probe-") as tmp:
        try:
            proc = subprocess.run(
                [path, *args],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                cwd=tmp,
                env={**os.environ, "OMP_NUM_THREADS": "1"},
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            out = exc.output or b""
            return out.decode(errors="replace") if isinstance(out, bytes) else str(out)
        except OSError:
            return None
    return proc.stdout.decode(errors="replace")


__all__ = [
    "CodeStatus",
    "CodeVersion",
    "code_status",
    "codes_status",
    "missing_message",
    "missing_programs",
    "probe_version",
    "where_searched",
]
