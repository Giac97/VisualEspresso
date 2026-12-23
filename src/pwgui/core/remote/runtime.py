# SPDX-License-Identifier: GPL-3.0-or-later
"""The PWGui runtime on a cluster (M4 WP2).

A remote run must use the same PWGui core as the desktop, so the desktop uploads its own
``pwgui`` package (without ``pwgui.gui``) into a per-content-hash runtime directory::

    ~/.local/share/pwgui-remote/<hash>/
        venv/             # Python ≥ 3.11, numpy, ase, spglib, platformdirs from PyPI
            lib/pythonX.Y/site-packages/pwgui/...
        .installed        # written last; only a complete runtime counts

The directory is keyed by the package content hash: changing or updating PWGui installs a
new runtime next to the old one, and running jobs keep theirs. Nothing secret is stored here.

When the login node has no PyPI access (as the survey reports), ``offline=True`` downloads
platform wheels on the desktop with the local pip and uploads them for a ``--no-index``
install.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pwgui.core.remote.profiles import ClusterProfile
from pwgui.core.remote.ssh import Connection
from pwgui.errors import RemoteError

#: dependencies the core needs on a compute node (from PyPI)
RUNTIME_DEPENDENCIES: tuple[str, ...] = ("numpy", "ase", "spglib", "platformdirs")
#: written last in a runtime directory; its presence means the installation completed
MARKER = ".installed"
MIN_PYTHON = (3, 11)
DEFAULT_INSTALL_TIMEOUT_S = 900.0
DEFAULT_DOWNLOAD_TIMEOUT_S = 600.0

_ENV_PATH_RE = re.compile(
    r"^\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))(?:/(.*))?$"
)

#: Ask the remote runtime Python for its wheel tags (pip vendors packaging; fall back to it)
_REMOTE_TARGET_CODE = r"""
import json, sys
try:
    from pip._vendor.packaging import tags
except Exception:
    from packaging import tags

abis = []
platforms = []
implementation = ""
for tag in tags.sys_tags():
    if not implementation:
        implementation = tag.interpreter[:2]
    if tag.abi not in abis:
        abis.append(tag.abi)
    for platform in tag.platform.split("."):
        if platform not in platforms:
            platforms.append(platform)
print(json.dumps({
    "python_version": list(sys.version_info[:2]),
    "implementation": implementation,
    "abis": abis,
    "platforms": platforms,
}))
"""


@dataclass(frozen=True)
class RuntimeInstall:
    """The result of checking or installing a runtime on one cluster."""

    profile: str
    digest: str
    runtime_dir: str
    python: str
    installed: bool  # True when this call installed it; False when it was already there
    log: tuple[str, ...] = ()


@dataclass(frozen=True)
class RemoteTarget:
    """The Python and wheel tags of a cluster's runtime interpreter."""

    python_version: tuple[int, int]
    implementation: str
    abis: tuple[str, ...]
    platforms: tuple[str, ...]


def package_root() -> Path:
    """The local ``pwgui`` package directory."""
    return Path(__file__).resolve().parents[2]


def package_files(root: Path | None = None) -> tuple[Path, ...]:
    """Sorted package files relative to ``root``, excluding ``gui/`` and Python caches."""
    root = package_root() if root is None else Path(root)
    rels: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if rel.parts[0] == "gui" or "__pycache__" in rel.parts:
            continue
        if path.suffix in {".pyc", ".pyo"}:
            continue
        rels.append(rel)
    return tuple(sorted(rels, key=lambda p: p.as_posix()))


def package_hash(root: Path | None = None) -> str:
    """Content hash of the uploadable package (independent of mtimes and filesystem order)."""
    root = package_root() if root is None else Path(root)
    digest = hashlib.sha256()
    for rel in package_files(root):
        data = (root / rel).read_bytes()
        digest.update(rel.as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(len(data)).encode("ascii"))
        digest.update(b"\0")
        digest.update(data)
        digest.update(b"\0")
    return digest.hexdigest()


def build_package_archive(dest: str | Path, root: Path | None = None) -> Path:
    """Write a deterministic ``.tar.gz`` of the uploadable package; return ``dest``.

    Archive members are ``pwgui/<relative path>``. Fixed metadata and gzip mtime make the
    archive reproducible for tests and transfers.
    """
    root = package_root() if root is None else Path(root)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with (
        dest.open("wb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as archive,
    ):
        for rel in package_files(root):
            data = (root / rel).read_bytes()
            info = tarfile.TarInfo(f"pwgui/{rel.as_posix()}")
            info.size = len(data)
            info.mtime = 0
            info.mode = 0o644
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            archive.addfile(info, io.BytesIO(data))
    return dest


def runtime_dir(profile: ClusterProfile, digest: str) -> str:
    """The logical remote runtime directory for a package content hash."""
    base = profile.runtime_root.strip().rstrip("/")
    return f"{base}/{digest}" if base else f"/{digest}"


def runtime_python(profile: ClusterProfile, digest: str) -> str:
    """The logical path of the runtime venv's Python command."""
    return f"{runtime_dir(profile, digest)}/venv/bin/python"


def runtime_python_expr(profile: ClusterProfile, digest: str) -> str:
    """A shell expression for the runtime venv's Python (expands ``~/`` and ``$VAR``)."""
    return _path_expr(runtime_python(profile, digest))


def _path_expr(path: str) -> str:
    """A shell expression for a remote path expanding a leading ``~/`` or ``$VAR`` safely."""
    if path == "~":
        return '"$HOME"'
    if path.startswith("~/"):
        rest = path[2:]
        return '"$HOME"/' + shlex.quote(rest) if rest else '"$HOME"'
    match = _ENV_PATH_RE.match(path)
    if match:
        name = match.group(1) or match.group(2)
        rest = match.group(3) or ""
        expr = f'"${{{name}}}"'
        return expr + (f"/{shlex.quote(rest)}" if rest else "")
    return shlex.quote(path)


def _checked(
    connection: Connection,
    command: str,
    what: str,
    *,
    timeout_s: float,
) -> str:
    result = connection.run(command, timeout_s=timeout_s)
    if not result.ok:
        detail = (result.stderr or result.stdout).strip()
        raise RemoteError(
            f"{what} failed (exit {result.returncode})" + (f": {detail}" if detail else ".")
        )
    return result.stdout


def check_remote_python(
    connection: Connection, profile: ClusterProfile, *, timeout_s: float = 30.0
) -> str:
    """Run the profile's Python on the cluster and require ≥ 3.11; return its version."""
    code = (
        "import sys; print('%d.%d.%d' % sys.version_info[:3]); "
        "sys.exit(0 if sys.version_info >= (3, 11) else 1)"
    )
    result = connection.run(
        f"{_path_expr(profile.python)} -c {shlex.quote(code)}", timeout_s=timeout_s
    )
    match = re.search(r"\b(\d+)\.(\d+)\.(\d+)\b", result.stdout)
    version = ".".join(match.groups()) if match else None
    if not result.ok:
        if version is not None:
            raise RemoteError(
                f"Cluster {profile.name!r}: Python {version} is too old; PWGui needs "
                f"≥ {MIN_PYTHON[0]}.{MIN_PYTHON[1]}."
            )
        detail = (result.stderr or result.stdout).strip()
        raise RemoteError(
            f"Cluster {profile.name!r}: could not run Python {profile.python!r}"
            + (f": {detail}" if detail else ".")
        )
    if version is None:
        raise RemoteError(
            f"Cluster {profile.name!r}: Python {profile.python!r} did not print a version."
        )
    return version


def resolve_remote_dir(
    connection: Connection,
    logical: str,
    *,
    create: bool = False,
    timeout_s: float = 30.0,
) -> str:
    """Resolve a logical remote directory to an absolute path (creating it if asked)."""
    expression = _path_expr(logical)
    command = (
        f"mkdir -p {expression} && cd {expression} && pwd" if create else f"cd {expression} && pwd"
    )
    result = connection.run(command, timeout_s=timeout_s)
    if not result.ok:
        detail = (result.stderr or result.stdout).strip()
        raise RemoteError(
            f"Could not resolve remote directory {logical!r}" + (f": {detail}" if detail else ".")
        )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        raise RemoteError(f"Could not resolve remote directory {logical!r}: no output.")
    return lines[-1]


def is_installed(
    connection: Connection, profile: ClusterProfile, digest: str | None = None
) -> bool:
    """True when the runtime for ``digest`` (default: this package) is complete on the cluster.
    Raises :class:`RemoteError` when the cluster did not answer."""
    digest = digest or package_hash()
    marker = _path_expr(f"{runtime_dir(profile, digest)}/{MARKER}")
    python = _path_expr(runtime_python(profile, digest))
    result = connection.run(f"test -f {marker} && test -x {python}", timeout_s=30.0)
    if result.returncode not in (0, 1):  # ssh itself failed (255): not an answer
        detail = (result.stderr or result.stdout).strip()
        raise RemoteError(
            f"Cannot check the PWGui runtime on {profile.host} (exit {result.returncode})"
            + (f": {detail}" if detail else ".")
        )
    return result.ok


def remote_target(
    connection: Connection,
    python: str,
    *,
    timeout_s: float = 30.0,
) -> RemoteTarget:
    """Read the Python version and wheel tags of a remote interpreter."""
    result = connection.run(
        f"{shlex.quote(python)} -c {shlex.quote(_REMOTE_TARGET_CODE)}", timeout_s=timeout_s
    )
    if not result.ok:
        detail = (result.stderr or result.stdout).strip()
        raise RemoteError(
            f"Could not read the target tags of remote Python {python!r}"
            + (f": {detail}" if detail else ".")
        )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        raise RemoteError(f"Remote Python {python!r} printed no wheel tags.")
    try:
        data: dict[str, Any] = json.loads(lines[-1])
        major, minor = data["python_version"]
        target = RemoteTarget(
            python_version=(int(major), int(minor)),
            implementation=str(data["implementation"]),
            abis=tuple(str(v) for v in data["abis"]),
            platforms=tuple(str(v) for v in data["platforms"]),
        )
    except (ValueError, KeyError, TypeError) as exc:
        raise RemoteError(
            f"Remote Python {python!r} printed unusable wheel tags ({exc})."
        ) from None
    if not target.implementation or not target.abis or not target.platforms:
        raise RemoteError(f"Remote Python {python!r} printed incomplete wheel tags.")
    return target


def wheel_download_argv(
    dependencies: Sequence[str],
    dest: str | Path,
    target: RemoteTarget,
    *,
    python: str | None = None,
) -> list[str]:
    """The local ``pip download`` command that fetches wheels for ``target``."""
    major, minor = target.python_version
    argv = [
        sys.executable if python is None else python,
        "-m",
        "pip",
        "download",
        "--only-binary=:all:",
        "--disable-pip-version-check",
        "--dest",
        str(dest),
        "--python-version",
        f"{major}.{minor}",
        "--implementation",
        target.implementation,
    ]
    for abi in target.abis:
        argv += ["--abi", abi]
    for platform in target.platforms:
        argv += ["--platform", platform]
    argv += list(dependencies)
    return argv


def download_wheels(
    dependencies: Sequence[str],
    dest: str | Path,
    target: RemoteTarget,
    *,
    timeout_s: float = DEFAULT_DOWNLOAD_TIMEOUT_S,
) -> Path:
    """Download platform wheels for the cluster with the desktop's pip into ``dest``."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    argv = wheel_download_argv(dependencies, dest, target)
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError:
        raise RemoteError(f"Local pip not found ({argv[0]!r}); cannot download wheels.") from None
    except subprocess.TimeoutExpired:
        raise RemoteError(f"Downloading cluster wheels timed out after {timeout_s:g} s.") from None
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise RemoteError(
            f"Could not download wheels for the cluster (exit {completed.returncode})"
            + (f": {detail}" if detail else ".")
        )
    return dest


def _install_online(
    connection: Connection,
    python: str,
    deps: tuple[str, ...],
    *,
    timeout_s: float,
) -> None:
    _checked(
        connection,
        f"{shlex.quote(python)} -m pip install --disable-pip-version-check "
        f"--no-cache-dir --no-input {shlex.join(deps)}",
        "installing the runtime dependencies",
        timeout_s=timeout_s,
    )


def _install_offline(
    connection: Connection,
    python: str,
    deps: tuple[str, ...],
    runtime_absolute: str,
    *,
    emit: Callable[[str], None],
    timeout_s: float,
) -> None:
    target = remote_target(connection, python)
    known = ".".join(str(v) for v in target.python_version)
    emit(
        f"offline install: downloading wheels for Python {known} "
        f"({', '.join(target.platforms[:3])}{', …' if len(target.platforms) > 3 else ''})"
    )
    remote_wheels = f"{runtime_absolute}/wheels"
    with tempfile.TemporaryDirectory(prefix="pwgui-wheels-") as tmp:
        wheels = Path(tmp) / "wheels"
        download_wheels(deps, wheels, target, timeout_s=timeout_s)
        count = len(list(wheels.glob("*.whl")))
        emit(f"uploading {count} wheel(s) to {remote_wheels}")
        _checked(
            connection,
            f"mkdir -p {shlex.quote(remote_wheels)}",
            "creating the remote wheel directory",
            timeout_s=30.0,
        )
        try:
            connection.put(f"{wheels}/", f"{remote_wheels}/", timeout_s=timeout_s)
            _checked(
                connection,
                f"{shlex.quote(python)} -m pip install --disable-pip-version-check "
                f"--no-cache-dir --no-input --no-index "
                f"--find-links {shlex.quote(remote_wheels)} {shlex.join(deps)}",
                "installing the runtime dependencies from uploaded wheels",
                timeout_s=timeout_s,
            )
        finally:
            connection.run(f"rm -rf {shlex.quote(remote_wheels)}", timeout_s=30.0)


def install_runtime(
    profile: ClusterProfile,
    connection: Connection,
    *,
    dependencies: Iterable[str] = RUNTIME_DEPENDENCIES,
    offline: bool = False,
    on_log: Callable[[str], None] | None = None,
    timeout_s: float = DEFAULT_INSTALL_TIMEOUT_S,
) -> RuntimeInstall:
    """Ensure this PWGui version's runtime is installed on the cluster.

    If it is already complete, nothing is changed. Otherwise this checks the remote Python
    (≥ 3.11), creates a venv, installs the dependencies from PyPI (or from locally downloaded
    wheels with ``offline=True``), uploads and extracts the package without ``gui/``, verifies
    the import and writes the completion marker last.
    """
    logs: list[str] = []

    def emit(line: str) -> None:
        logs.append(line)
        if on_log is not None:
            on_log(line)

    digest = package_hash()
    logical = runtime_dir(profile, digest)
    if is_installed(connection, profile, digest):
        absolute = resolve_remote_dir(connection, logical)
        emit(f"PWGui runtime {digest[:12]} already installed at {absolute}")
        return RuntimeInstall(
            profile=profile.name,
            digest=digest,
            runtime_dir=absolute,
            python=f"{absolute}/venv/bin/python",
            installed=False,
            log=tuple(logs),
        )

    emit(f"installing PWGui runtime {digest[:12]} on {profile.host} in {logical}")
    version = check_remote_python(connection, profile)
    emit(f"python {profile.python}: {version} (>= {MIN_PYTHON[0]}.{MIN_PYTHON[1]})")
    absolute = resolve_remote_dir(connection, logical, create=True)
    venv = f"{absolute}/venv"
    emit(f"creating virtual environment at {venv}")
    _checked(
        connection,
        f"{_path_expr(profile.python)} -m venv --clear {shlex.quote(venv)}",
        "creating the virtual environment",
        timeout_s=180.0,
    )
    python = f"{venv}/bin/python"

    deps = tuple(dependencies)
    site_code = "import sysconfig; print(sysconfig.get_paths()['purelib'])"
    site_output = _checked(
        connection,
        f"{shlex.quote(python)} -c {shlex.quote(site_code)}",
        "finding the venv site-packages",
        timeout_s=30.0,
    )
    site_lines = [line.strip() for line in site_output.splitlines() if line.strip()]
    site = site_lines[-1] if site_lines else ""
    if not site:
        raise RemoteError("The virtual environment has no site-packages directory.")

    if deps:
        if offline:
            _install_offline(
                connection,
                python,
                deps,
                absolute,
                emit=emit,
                timeout_s=timeout_s,
            )
        else:
            emit(f"installing dependencies: {', '.join(deps)}")
            _install_online(connection, python, deps, timeout_s=timeout_s)
    else:
        emit("dependencies: none")

    with tempfile.TemporaryDirectory(prefix="pwgui-runtime-") as tmp:
        archive = build_package_archive(Path(tmp) / "pwgui.tar.gz")
        remote_archive = f"{absolute}/pwgui.tar.gz"
        emit(f"uploading PWGui package ({digest[:12]}) to {profile.host}")
        connection.put(archive, remote_archive, timeout_s=timeout_s)
        _checked(
            connection,
            f"tar -xzf {shlex.quote(remote_archive)} -C {shlex.quote(site)}",
            "extracting the PWGui package",
            timeout_s=120.0,
        )
        connection.run(f"rm -f {shlex.quote(remote_archive)}", timeout_s=30.0)

    version_output = _checked(
        connection,
        f"{shlex.quote(python)} -c {shlex.quote('import pwgui; print(pwgui.__version__)')}",
        "verifying the PWGui package",
        timeout_s=30.0,
    )
    version_lines = [line.strip() for line in version_output.splitlines() if line.strip()]
    installed_version = version_lines[-1] if version_lines else ""
    from pwgui import __version__ as local_version

    if installed_version != local_version:
        raise RemoteError(
            f"The installed PWGui reports version {installed_version!r}, expected "
            f"{local_version!r}."
        )
    _checked(
        connection,
        f"touch {shlex.quote(f'{absolute}/{MARKER}')}",
        "marking the runtime installed",
        timeout_s=30.0,
    )
    emit(f"installed PWGui runtime {digest[:12]} at {absolute}")
    return RuntimeInstall(
        profile=profile.name,
        digest=digest,
        runtime_dir=absolute,
        python=python,
        installed=True,
        log=tuple(logs),
    )


__all__ = [
    "DEFAULT_DOWNLOAD_TIMEOUT_S",
    "DEFAULT_INSTALL_TIMEOUT_S",
    "MARKER",
    "MIN_PYTHON",
    "RUNTIME_DEPENDENCIES",
    "RemoteTarget",
    "RuntimeInstall",
    "build_package_archive",
    "check_remote_python",
    "download_wheels",
    "install_runtime",
    "is_installed",
    "package_files",
    "package_hash",
    "package_root",
    "remote_target",
    "resolve_remote_dir",
    "runtime_dir",
    "runtime_python",
    "runtime_python_expr",
    "wheel_download_argv",
]
