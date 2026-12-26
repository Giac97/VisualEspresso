# SPDX-License-Identifier: GPL-3.0-or-later
"""Crash reports, the log file and the system information in them (M8 WP5).

Everything stays on this computer: nothing here opens a connection. A report is a text the user
reads, copies or saves. In it the home directory, the user's name and the computer's name are
replaced (:class:`Privacy`); the log file itself is written as it is.

``default_log_dir()`` holds ``pwgui.log`` (rotated), ``crashes/`` (the newest reports) and one
``session-<pid>.trace`` per running GUI (:class:`SessionTrace`), where ``faulthandler`` writes when
the process dies in compiled code. A trace whose process is gone and that holds a fault is a crash
nobody has seen yet: :func:`take_hard_crash` makes a report of it at the next start.
"""

from __future__ import annotations

import contextlib
import datetime
import faulthandler
import getpass
import json
import logging
import logging.handlers
import os
import platform
import re
import socket
import sys
import traceback
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from types import TracebackType
from typing import IO

from pwgui import __version__
from pwgui.config import Config, default_cache_dir
from pwgui.core.run.jobfile import process_alive, process_start, tail_text
from pwgui.errors import PwguiError

log = logging.getLogger(__name__)

LOG_NAME = "pwgui.log"
LOG_FORMAT = "%(asctime)s %(levelname)s [%(process)d] %(name)s: %(message)s"
MAX_LOG_BYTES = 1_000_000
LOG_BACKUPS = 3
#: lines of the log in a report
LOG_LINES = 100
#: reports kept in ``crashes/``
MAX_REPORTS = 10
#: separates what SessionTrace writes at the start from what faulthandler writes at the end
_TRACE_MARK = "--- fault ---\n"
#: packages named in a report, by the name of their distribution
_PACKAGES = (
    "PySide6",
    "vtk",
    "pyvista",
    "pyvistaqt",
    "pyqtgraph",
    "numpy",
    "scipy",
    "ase",
    "spglib",
    "pymatgen",
    "phonopy",
    "phono3py",
)

Info = tuple[tuple[str, str], ...]


# --------------------------------------------------------------------------------- privacy
@dataclass(frozen=True)
class Privacy:
    """What :meth:`clean` replaces in a text."""

    homes: tuple[str, ...] = ()
    users: tuple[str, ...] = ()
    hosts: tuple[str, ...] = ()

    @classmethod
    def of_this_computer(cls, config: Config | None = None) -> Privacy:
        """The names of this user and computer, and those in the cluster profiles of ``config``."""
        homes, users, hosts = [str(Path.home())], [], []
        with contextlib.suppress(OSError):
            homes.append(str(Path.home().resolve()))
        with contextlib.suppress(OSError, KeyError, ImportError):  # no name: a bare container user
            users.append(getpass.getuser())
        with contextlib.suppress(ImportError, KeyError, AttributeError):  # not on Windows
            import pwd

            entry = pwd.getpwuid(os.getuid())
            homes.append(entry.pw_dir)
            users += [entry.pw_name, entry.pw_gecos.split(",")[0]]
        users.append(Path.home().name)
        with contextlib.suppress(OSError):
            hosts.append(socket.gethostname())
        hosts.append(platform.node())
        for profile in config.clusters.values() if config else ():
            user, _, host = profile.host.rpartition("@")
            users.append(user)
            hosts.append(host)
        hosts += [h.split(".")[0] for h in hosts if not h.replace(".", "").isdigit()]
        return cls(
            _longest_first(h for h in homes if len(h.strip("/\\")) > 0),
            _longest_first(users),
            _longest_first(h for h in hosts if h.lower() != "localhost"),
        )

    def clean(self, text: str) -> str:
        """``text`` without the home directory (``~``), user names and computer names."""
        for home in self.homes:
            for form in {home, home.replace("\\", "\\\\")}:  # as text and as repr shows it
                text = re.sub(re.escape(form) + r"(?![\w-])", "~", text)
        # other home directories, such as the one on a cluster
        text = re.sub(r"(?<![\w.~])(/home/|/Users/)[^/\s'\":,;)]+", r"\1<user>", text)
        for names, label in ((self.users, "<user>"), (self.hosts, "<computer>")):
            for name in names:
                # part of a longer word is another word: "ana" in "analysis"
                pattern = rf"(?<![^\W_]){re.escape(name)}(?![^\W_])"
                text = re.sub(pattern, label, text, flags=re.IGNORECASE)
        return text


def _longest_first(names: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted({n.strip() for n in names if n.strip()}, key=lambda n: (-len(n), n)))


# --------------------------------------------------------------------------------- system
def system_info(qe: str | None = None, extra: Iterable[tuple[str, str]] = ()) -> Info:
    """Versions of PWGui and what it runs on, as (name, value). Imports nothing and starts no
    program: ``qe`` is Quantum ESPRESSO's version if the caller knows it."""
    rows = [
        ("PWGui", __version__),
        ("Python", platform.python_version()),
        ("System", _system()),
        ("Quantum ESPRESSO", qe or "not known"),
    ]
    for name in _PACKAGES:
        try:
            rows.append((name, metadata.version(name)))
        except metadata.PackageNotFoundError:
            rows.append((name, "not installed"))
    return (*rows, *extra)


def _system() -> str:
    text = f"{platform.system()} {platform.release()} ({platform.machine()})"
    if sys.platform == "darwin":
        return f"macOS {platform.mac_ver()[0]}, {text}"
    with contextlib.suppress(OSError):
        return f"{platform.freedesktop_os_release().get('PRETTY_NAME', 'Linux')}, {text}"
    return text


def info_text(info: Info) -> str:
    width = max((len(name) for name, _ in info), default=0)
    return "\n".join(f"{name:<{width}}  {value}" for name, value in info)


# --------------------------------------------------------------------------------- log file
def default_log_dir(env: Mapping[str, str] | None = None) -> Path:
    """Where the log and the crash reports are: ``logs`` in PWGui's cache directory."""
    return default_cache_dir(env) / "logs"


def open_log_file(log_dir: Path) -> logging.Handler | None:
    """A rotating handler for ``pwgui.log``; None (and a warning) if it cannot be written."""
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        handler = logging.handlers.RotatingFileHandler(
            log_dir / LOG_NAME,
            maxBytes=MAX_LOG_BYTES,
            backupCount=LOG_BACKUPS,
            encoding="utf-8",
            errors="backslashreplace",
        )
    except OSError as exc:
        log.warning("No log file: cannot write in %s (%s).", log_dir, exc)
        return None
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    return handler


def log_tail(log_dir: Path, lines: int = LOG_LINES) -> tuple[str, ...]:
    """The last lines of the log, reaching into the previous file just after a rotation."""
    out: list[str] = []
    for name in (LOG_NAME, f"{LOG_NAME}.1"):
        if len(out) < lines:
            out = tail_text(log_dir / name).splitlines() + out
    return tuple(out[-lines:])


# --------------------------------------------------------------------------------- reports
@dataclass(frozen=True)
class CrashReport:
    """A crash as shown to the user: ``text`` is clean (see :class:`Privacy`)."""

    #: the error in one line, e.g. ``ValueError: …``
    summary: str
    text: str
    #: its file in ``crashes/``; None if it could not be written
    path: Path | None = None


def build_report(
    summary: str,
    details: str,
    info: Info,
    log_lines: Sequence[str],
    privacy: Privacy,
    when: datetime.datetime | None = None,
) -> CrashReport:
    """The report of a crash; ``details`` is the traceback."""
    when = when or datetime.datetime.now()
    # library versions stay readable on a computer named "fedora": only the rest is cleaned
    text = "\n".join(
        [
            f"PWGui crash report, {when:%Y-%m-%d %H:%M:%S}",
            privacy.clean(summary),
            "",
            "== System ==",
            info_text(info),
            "",
            "== Error ==",
            privacy.clean(details.rstrip()),
            "",
            "== Last log lines ==",
            privacy.clean("\n".join(log_lines)) or "(none)",
            "",
        ]
    )
    return CrashReport(privacy.clean(summary), text)


def exception_summary(exc: BaseException) -> str:
    message = str(exc).strip()
    name = type(exc).__name__
    return f"{name}: {message.splitlines()[0]}" if message else name


def exception_details(
    kind: type[BaseException], exc: BaseException | None, tb: TracebackType | None
) -> str:
    return "".join(traceback.format_exception(kind, exc, tb))


def save_report(report: CrashReport, log_dir: Path) -> CrashReport:
    """Keep the report in ``crashes/`` (the newest :data:`MAX_REPORTS` stay)."""
    directory = log_dir / "crashes"
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = directory / f"crash-{stamp}-{os.getpid()}.txt"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        path.write_text(report.text, encoding="utf-8", errors="backslashreplace")
        for old in _reports(log_dir)[MAX_REPORTS:]:
            old.unlink(missing_ok=True)
    except OSError as exc:
        log.warning("Cannot keep the crash report in %s (%s).", directory, exc)
        return report
    return CrashReport(report.summary, report.text, path)


def _reports(log_dir: Path) -> list[Path]:
    """Newest first."""
    return sorted((log_dir / "crashes").glob("crash-*.txt"), reverse=True)


# --------------------------------------------------------------------------------- hard crashes
class SessionTrace:
    """The file a dying process writes its Python stacks to (segmentation fault, abort, …)."""

    def __init__(self, path: Path, file: IO[str]) -> None:
        self.path = path
        self._file: IO[str] | None = file

    @classmethod
    def start(cls, log_dir: Path, info: Info) -> SessionTrace | None:
        """Turn on ``faulthandler`` for this process; None (and a warning) without a file."""
        path = log_dir / f"session-{os.getpid()}.trace"
        head = {"pid": os.getpid(), "start": process_start(os.getpid()), "info": info}
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            file = path.open("w", encoding="utf-8")
            file.write(json.dumps(head) + "\n" + _TRACE_MARK)
            file.flush()
            faulthandler.enable(file)
        except OSError as exc:
            log.warning("Hard crashes are not recorded: cannot write %s (%s).", path, exc)
            return None
        return cls(path, file)

    def close(self) -> None:
        """The process ends as it should: nothing to report."""
        if self._file is None:
            return
        faulthandler.disable()
        self._file.close()
        self._file = None
        self.path.unlink(missing_ok=True)


@dataclass(frozen=True)
class _Fault:
    path: Path
    details: str
    info: Info
    when: datetime.datetime


def _read_trace(path: Path) -> _Fault | None:
    """The fault in a dead process's trace, None if it has none. Raises ProcessLookupError if the
    process still runs."""
    text = path.read_text(encoding="utf-8", errors="backslashreplace")
    head, _, details = text.partition(_TRACE_MARK)
    try:
        data = json.loads(head)
        pid, start = data["pid"], data["start"]
        info = tuple((str(name), str(value)) for name, value in data["info"])
    except (ValueError, KeyError, TypeError):
        return None  # cut short: the process died while it wrote the first line
    if process_alive(pid, start):
        raise ProcessLookupError(pid)
    if not details.strip():
        return None  # killed, or the computer went down
    when = datetime.datetime.fromtimestamp(path.stat().st_mtime)
    return _Fault(path, details, info, when)


def _hard_crashes(log_dir: Path, clear: bool) -> list[_Fault]:
    """Faults of processes that are gone, oldest first; ``clear`` removes their files."""
    faults = []
    for path in log_dir.glob("session-*.trace"):
        try:
            fault = _read_trace(path)
            if clear:
                path.unlink(missing_ok=True)
        except OSError:  # it still runs, or another start took the file
            continue
        if fault is not None:
            faults.append(fault)
    return sorted(faults, key=lambda f: f.when)


def _fault_report(fault: _Fault, log_dir: Path, privacy: Privacy) -> CrashReport:
    first = fault.details.strip().splitlines()[0]
    return build_report(
        first, fault.details, fault.info, log_tail(log_dir), privacy, when=fault.when
    )


def take_hard_crash(log_dir: Path, privacy: Privacy) -> CrashReport | None:
    """The newest hard crash since the last start, kept in ``crashes/`` like the others. Call it
    before this session writes to the log: the last lines are the crashed one's."""
    reports = [
        save_report(_fault_report(fault, log_dir, privacy), log_dir)
        for fault in _hard_crashes(log_dir, clear=True)
    ]
    return reports[-1] if reports else None


def last_crash(log_dir: Path, privacy: Privacy) -> str | None:
    """The text of the last crash. Changes nothing: a hard crash that the next start will show
    stays where it is."""
    faults = _hard_crashes(log_dir, clear=False)
    if faults:
        return _fault_report(faults[-1], log_dir, privacy).text
    for path in _reports(log_dir):
        with contextlib.suppress(OSError):
            return path.read_text(encoding="utf-8")
    return None


def problem_report(
    log_dir: Path,
    config: Config | None = None,
    qe: str | None = None,
    extra: Iterable[tuple[str, str]] = (),
) -> str:
    """What to send with a question: the system, and the last crash if there is one."""
    privacy = Privacy.of_this_computer(config)
    crash = last_crash(log_dir, privacy)
    return (
        f"== System now ==\n{info_text(system_info(qe, extra))}\n\n"
        f"== Last crash ==\n{crash.rstrip() if crash else 'None on record.'}\n"
    )


def config_or_none() -> Config | None:
    """The configuration, for reports: a file that cannot be read must not stop one."""
    try:
        return Config.load()
    except PwguiError as exc:
        log.warning("%s", exc)
        return None


__all__ = [
    "CrashReport",
    "Info",
    "Privacy",
    "SessionTrace",
    "build_report",
    "config_or_none",
    "default_log_dir",
    "exception_details",
    "exception_summary",
    "info_text",
    "last_crash",
    "log_tail",
    "open_log_file",
    "problem_report",
    "save_report",
    "system_info",
    "take_hard_crash",
]
