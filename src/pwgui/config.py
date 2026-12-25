# SPDX-License-Identifier: GPL-3.0-or-later
"""User configuration, shared by the CLI and the GUI.

Stored as TOML at ``platformdirs.user_config_dir("pwgui")/config.toml``. The ``PWGUI_CONFIG``
environment variable points to another file. Example::

    [qe]
    bin_dir = "/usr/local/bin"              # where pw.x & co. live; empty: search PATH
    mpirun = "/usr/lib64/openmpi/bin/mpirun"  # empty: run serially
    mpirun_args = []
    default_nprocs = 4

    [pseudos]
    dirs = ["~/espresso/pseudo"]            # empty: $ESPRESSO_PSEUDO or ~/espresso/pseudo

    [codes.wannier90]
    bin_dir = "/opt/wannier90"              # other codes (core.codes); empty: QE's, then PATH

    [codes.yambo]
    bin_dir = "/opt/yambo/bin"
    mpirun = ""                             # empty: the mpirun in bin_dir, else qe.mpirun

Environment variables override file values for one session (never written back):
``PWGUI_QE_BIN_DIR``, ``PWGUI_MPIRUN`` and ``PWGUI_PSEUDO_DIRS`` (``os.pathsep``-separated).

The file's ``format`` number and :data:`MIGRATIONS` let a new version read an older file
(:mod:`pwgui.core.settings_format`). Loading never writes; ``save`` keeps the keys this version does
not know, and copies a file of another format (or an unreadable one) before it replaces it.

An installation made by PWGui's installer (M8 WP2) brings the programs along and names them in
``<prefix>/share/pwgui/bundle.toml``. They fill in what neither the file nor the environment sets
(:meth:`Config.with_bundle`), and are never written to the file.

:class:`Config` is immutable: ``with_value`` returns a modified copy. Call ``save`` to persist it.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import re
import shlex
import shutil
import sys
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import platformdirs

from pwgui.core.codes.registry import CODES, PROGRAMS, Code, CodeError, code_of, file_name
from pwgui.core.remote.profiles import FIELDS as CLUSTER_FIELDS
from pwgui.core.remote.profiles import ClusterProfile
from pwgui.core.settings_format import (
    FORMAT_KEY,
    Step,
    add_number,
    backup,
    migrate,
    newer_note,
)
from pwgui.errors import ConfigError

log = logging.getLogger(__name__)

#: ``MIGRATIONS[i]`` turns the TOML data of format ``i`` into format ``i + 1``. Never edit a
#: released step: append a new one.
MIGRATIONS: list[Step] = [add_number]

ENV_CONFIG = "PWGUI_CONFIG"
ENV_CACHE_DIR = "PWGUI_CACHE_DIR"
ENV_RUNS_DIR = "PWGUI_RUNS_DIR"
ENV_BIN_DIR = "PWGUI_QE_BIN_DIR"
ENV_MPIRUN = "PWGUI_MPIRUN"
ENV_PSEUDO_DIRS = "PWGUI_PSEUDO_DIRS"
#: the bundle's description, relative to the installation (``sys.prefix``)
BUNDLE_FILE = Path("share") / "pwgui" / "bundle.toml"


def default_config_path(env: Mapping[str, str] | None = None) -> Path:
    env = os.environ if env is None else env
    if env.get(ENV_CONFIG):
        return Path(env[ENV_CONFIG]).expanduser()
    return Path(platformdirs.user_config_dir("pwgui")) / "config.toml"


def default_cache_dir(env: Mapping[str, str] | None = None) -> Path:
    """Cache directory (pseudopotential index, …): ``$PWGUI_CACHE_DIR`` or the platform default."""
    env = os.environ if env is None else env
    if env.get(ENV_CACHE_DIR):
        return Path(env[ENV_CACHE_DIR]).expanduser()
    return Path(platformdirs.user_cache_dir("pwgui"))


def default_runs_dir(env: Mapping[str, str] | None = None) -> Path:
    """Where the GUI puts work directories of local runs until projects exist (M0 WP9):
    ``$PWGUI_RUNS_DIR`` or ``<user data dir>/runs``."""
    env = os.environ if env is None else env
    if env.get(ENV_RUNS_DIR):
        return Path(env[ENV_RUNS_DIR]).expanduser()
    return Path(platformdirs.user_data_dir("pwgui")) / "runs"


ENV_PSEUDO_HOME = "PWGUI_PSEUDO_HOME"


def default_pseudo_home(env: Mapping[str, str] | None = None) -> Path:
    """Where downloaded pseudopotential families go, one directory each:
    ``$PWGUI_PSEUDO_HOME`` or ``<user data dir>/pseudos``."""
    env = os.environ if env is None else env
    if env.get(ENV_PSEUDO_HOME):
        return Path(env[ENV_PSEUDO_HOME]).expanduser()
    return Path(platformdirs.user_data_dir("pwgui")) / "pseudos"


def qe_default_pseudo_dir(env: Mapping[str, str] | None = None) -> Path:
    """QE's own default ``pseudo_dir``: ``$ESPRESSO_PSEUDO``, else ``~/espresso/pseudo``."""
    env = os.environ if env is None else env
    if env.get("ESPRESSO_PSEUDO"):
        return Path(env["ESPRESSO_PSEUDO"]).expanduser()
    return Path.home() / "espresso" / "pseudo"


@dataclass(frozen=True)
class _Key:
    section: str
    name: str
    attr: str
    help: str
    parse: Callable[[str], Any]  # CLI string -> value
    show: Callable[[Any], str]  # value -> CLI string
    from_toml: Callable[[Any, str], Any]  # TOML value -> value (raises ConfigError)
    to_toml: Callable[[Any], Any]  # value -> TOML-serializable value


def _opt_path(text: str) -> Path | None:
    return Path(text).expanduser() if text.strip() else None


def _opt_str(text: str) -> str | None:
    return text.strip() or None


def _int_min1(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise ConfigError(f"Expected an integer, got {text!r}.") from None
    if value < 1:
        raise ConfigError(f"Expected an integer ≥ 1, got {value}.")
    return value


def _paths(text: str) -> tuple[Path, ...]:
    return tuple(Path(p).expanduser() for p in text.split(os.pathsep) if p.strip())


def _urls(text: str) -> tuple[str, ...]:
    urls = tuple(text.replace(",", " ").split())
    for url in urls:
        if not url.startswith(("https://", "http://")):
            raise ConfigError(
                f"'{url}' is not a web address: give an OPTIMADE base URL such as "
                "https://optimade.materialsproject.org."
            )
    return tuple(url.rstrip("/") for url in urls)


def _toml_type_error(key: str, expected: str, value: Any) -> ConfigError:
    return ConfigError(f"'{key}' must be {expected}, got {type(value).__name__} {value!r}.")


def _t_opt_path(v: Any, key: str) -> Path | None:
    if not isinstance(v, str):
        raise _toml_type_error(key, "a string (path)", v)
    return _opt_path(v)


def _t_opt_str(v: Any, key: str) -> str | None:
    if not isinstance(v, str):
        raise _toml_type_error(key, "a string", v)
    return _opt_str(v)


def _t_int(v: Any, key: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise _toml_type_error(key, "an integer", v)
    try:
        return _int_min1(str(v))
    except ConfigError as exc:
        raise ConfigError(f"'{key}': {exc}") from None


def _t_strs(v: Any, key: str) -> tuple[str, ...]:
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise _toml_type_error(key, "a list of strings", v)
    return tuple(v)


def _t_paths(v: Any, key: str) -> tuple[Path, ...]:
    return tuple(Path(p).expanduser() for p in _t_strs(v, key) if p.strip())


def _code_keys(c: Code) -> list[_Key]:
    """``[codes.<name>]``: together, since a TOML table can appear only once."""
    keys = [
        _Key(f"codes.{c.name}", "bin_dir", c.config_attr,
             f"Directory with {c.title} ({', '.join(map(file_name, c.executables))}). Empty: QE's "
             "directory, then PATH.",
             _opt_path, lambda v: str(v or ""), _t_opt_path, lambda v: str(v or "")),
    ]  # fmt: skip
    if c.own_mpi:
        keys.append(
            _Key(f"codes.{c.name}", "mpirun", f"{c.name}_mpirun",
                 f"MPI launcher of the MPI library {c.title} was built with. Empty: the mpirun "
                 "next to its programs, else qe.mpirun.",
                 _opt_str, lambda v: v or "", _t_opt_str, lambda v: v or "")
        )  # fmt: skip
    return keys


KEYS: dict[str, _Key] = {
    k.section + "." + k.name: k
    for k in (
        _Key("qe", "bin_dir", "qe_bin_dir",
             "Directory with the QE executables (pw.x, ...). Empty: search PATH.",
             _opt_path, lambda v: str(v or ""), _t_opt_path, lambda v: str(v or "")),
        _Key("qe", "mpirun", "mpirun",
             "MPI launcher matching the MPI library QE was built with. Empty: run serially.",
             _opt_str, lambda v: v or "", _t_opt_str, lambda v: v or ""),
        _Key("qe", "mpirun_args", "mpirun_args",
             "Extra launcher arguments (shell syntax on the command line).",
             lambda t: tuple(shlex.split(t)), lambda v: shlex.join(v), _t_strs, list),
        _Key("qe", "default_nprocs", "default_nprocs",
             "Default number of MPI processes for new calculations.",
             _int_min1, str, _t_int, int),
        _Key("run", "max_parallel", "max_parallel",
             "Local jobs the GUI runs at the same time (each with its own MPI processes).",
             _int_min1, str, _t_int, int),
        _Key("pseudos", "dirs", "pseudo_dirs",
             f"Pseudopotential directories ('{os.pathsep}'-separated on the command line). "
             "Empty: $ESPRESSO_PSEUDO or ~/espresso/pseudo.",
             _paths, lambda v: os.pathsep.join(str(p) for p in v), _t_paths,
             lambda v: [str(p) for p in v]),
        _Key("optimade", "providers", "optimade_providers",
             "Extra OPTIMADE databases for structure search: base URLs (space-separated on the "
             "command line), searched besides the built-in ones.",
             _urls, lambda v: " ".join(v), lambda v, k: _urls(" ".join(_t_strs(v, k))), list),
        *(key for c in CODES.values() if c.name != "qe" for key in _code_keys(c)),
    )
}  # fmt: skip


@dataclass(frozen=True)
class Config:
    qe_bin_dir: Path | None = None
    mpirun: str | None = None
    mpirun_args: tuple[str, ...] = ()
    #: process-count flag of the MPI launcher (local Open MPI/mpirun: ``-np``; remote: the
    #: cluster profile's flag, e.g. ``srun``'s ``-n``). Runtime-only: local config uses the default.
    mpirun_flag: str = "-np"
    default_nprocs: int = 1
    max_parallel: int = 1
    pseudo_dirs: tuple[Path, ...] = ()
    optimade_providers: tuple[str, ...] = ()
    #: directories of the other codes (core.codes.registry; one field per code)
    wannier90_bin_dir: Path | None = None
    bader_bin_dir: Path | None = None
    boltztrap2_bin_dir: Path | None = None
    yambo_bin_dir: Path | None = None
    environ_bin_dir: Path | None = None  # its pw.x is built with Environ
    packmol_bin_dir: Path | None = None
    tblite_bin_dir: Path | None = None
    #: launchers of codes with an MPI library of their own (Code.own_mpi)
    yambo_mpirun: str | None = None
    #: remote clusters, by name (M4); stored as ``[clusters.<name>]`` tables
    clusters: Mapping[str, ClusterProfile] = field(default_factory=dict)
    #: File the configuration was read from (None for defaults). Not part of equality.
    source: Path | None = field(default=None, compare=False)
    #: what this version does not know in the file, laid out as in the file: ``save`` keeps it
    unknown: Mapping[str, Any] = field(default_factory=dict, compare=False, repr=False)

    # ------------------------------------------------------------------ loading / saving
    @classmethod
    def load(cls, path: Path | None = None, env: Mapping[str, str] | None = None) -> Config:
        """File values with environment overrides applied, and the bundled programs where nothing
        is set: the effective configuration."""
        return cls.load_file(path, env).effective(env)

    @classmethod
    def load_file(cls, path: Path | None = None, env: Mapping[str, str] | None = None) -> Config:
        """File values only; a missing file gives the defaults. Edit and ``save`` this one."""
        path = path or default_config_path(env)
        if not path.exists():
            return cls(source=path)
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
            raise ConfigError(f"{path}: invalid TOML ({exc}). Fix or delete the file.") from None
        except OSError as exc:
            raise ConfigError(f"{path}: cannot read ({exc}).") from None
        version = _format_of(data, path)
        newer = version > len(MIGRATIONS)
        if newer:
            log.warning("%s", newer_note(path, version, len(MIGRATIONS)))
        data = migrate(data, version, MIGRATIONS)
        values: dict[str, Any] = {"unknown": _unknown(data)}

        def unreadable(exc: ConfigError) -> None:
            """A known key with a value this version cannot use: an error, except in a newer file,
            where its meaning may have changed."""
            if not newer:
                raise exc
            log.warning("%s Using the default.", exc)

        raw_clusters = data.get("clusters")
        if raw_clusters is not None:
            if not isinstance(raw_clusters, dict):
                unreadable(ConfigError(f"{path}: 'clusters' must be a table of cluster profiles."))
                raw_clusters = {}
            clusters: dict[str, ClusterProfile] = {}
            for name, table in raw_clusters.items():
                if not isinstance(table, dict):
                    unreadable(
                        ConfigError(f"{path}: clusters.{name} must be a table of profile settings.")
                    )
                    continue
                try:
                    clusters[name] = ClusterProfile.from_table(
                        name, table, where=f"{path}: clusters.{name}"
                    )
                except ConfigError as exc:
                    unreadable(exc)
            values["clusters"] = clusters
        for section, table in _sections(data):
            if not isinstance(table, dict):
                log.warning("%s: ignoring unknown top-level key '%s'.", path, section)
                continue
            for name, raw in table.items():
                key = KEYS.get(f"{section}.{name}")
                if key is None:
                    log.warning("%s: ignoring unknown key '%s.%s'.", path, section, name)
                    continue
                try:
                    values[key.attr] = key.from_toml(raw, f"{section}.{name}")
                except ConfigError as exc:
                    unreadable(ConfigError(f"{path}: {exc}"))
        return cls(**values, source=path)

    def effective(self, env: Mapping[str, str] | None = None) -> Config:
        """What programs run with: :meth:`with_env`, then :meth:`with_bundle`."""
        return self.with_env(env).with_bundle()

    def with_bundle(self, prefix: Path | None = None) -> Config:
        """The programs of PWGui's own installation (``prefix``, default ``sys.prefix``) where
        none are set. Its launcher belongs to its MPI library, so it comes only with its QE, and
        a code found next to the user's own QE stays that one."""
        found = _bundle(Path(prefix or sys.prefix))
        if not found:
            return self
        changes: dict[str, Any] = {}
        if self.qe_bin_dir is None and "qe" in found:
            changes["qe_bin_dir"] = found["qe"]["bin_dir"]
            if self.mpirun is None and "mpirun" in found["qe"]:
                changes["mpirun"] = str(found["qe"]["mpirun"])
        for name, paths in found.items():
            if name == "qe" or self.bin_dir(name) is not None:
                continue
            if self.qe_bin_dir is not None and all(
                (exe := self.find_executable(e)) is not None and exe.parent == self.qe_bin_dir
                for e in CODES[name].executables
            ):
                continue
            changes[CODES[name].config_attr] = paths["bin_dir"]
        return replace(self, **changes) if changes else self

    def with_env(self, env: Mapping[str, str] | None = None) -> Config:
        env = os.environ if env is None else env
        changes: dict[str, Any] = {}
        if ENV_BIN_DIR in env:
            changes["qe_bin_dir"] = _opt_path(env[ENV_BIN_DIR])
        if ENV_MPIRUN in env:
            changes["mpirun"] = _opt_str(env[ENV_MPIRUN])
        if ENV_PSEUDO_DIRS in env:
            changes["pseudo_dirs"] = _paths(env[ENV_PSEUDO_DIRS])
        return replace(self, **changes) if changes else self

    def save(self, path: Path | None = None) -> Path:
        """Write atomically (temporary file + rename). Returns the path written. A file there that
        is of another format, or unreadable, is copied to ``<name>.<why>.bak`` first."""
        path = path or self.source or default_config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        label = _backup_label(path)
        if label is not None:
            log.info("%s: the previous file is kept as %s.", path, backup(path, label))
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(self.to_toml(), encoding="utf-8")
        tmp.replace(path)
        return path

    def to_toml(self) -> str:
        unknown = {k: v for k, v in self.unknown.items() if k not in ("codes", "clusters")}
        codes = dict(self.unknown.get("codes", {}))
        extra_clusters = self.unknown.get("clusters", {})
        lines = [
            "# PWGui configuration. Edit here or with `pwgui config set KEY VALUE`.",
            f"{FORMAT_KEY} = {len(MIGRATIONS)}",
        ]
        # keys outside tables come before the first table
        lines += _toml_lines({k: v for k, v in unknown.items() if not isinstance(v, dict)})
        sections: dict[str, list[str]] = {}
        for key in KEYS.values():
            value = key.to_toml(getattr(self, key.attr))
            sections.setdefault(key.section, []).append(f"{key.name} = {_toml_value(value)}")
        for section, known in sections.items():
            code = section.removeprefix("codes.")
            rest = unknown.pop(section, {}) if code == section else codes.pop(code, {})
            lines += ["", f"[{section}]", *known, *_toml_lines(rest)]
        for name, table in codes.items():
            if isinstance(table, dict):
                lines += ["", f"[codes.{_toml_key(name)}]", *_toml_lines(table)]
        loose = {k: v for k, v in codes.items() if not isinstance(v, dict)}
        if loose:
            lines += ["", "[codes]", *_toml_lines(loose)]
        for name in sorted(self.clusters):
            table = {**self.clusters[name].to_table(), **extra_clusters.get(name, {})}
            lines += ["", f"[clusters.{_toml_key(name)}]", *_toml_lines(table)]
        for name, table in unknown.items():
            if isinstance(table, dict):
                lines += ["", f"[{_toml_key(name)}]", *_toml_lines(table)]
        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------------ key access (CLI)
    def get(self, dotted: str) -> str:
        return _key(dotted).show(getattr(self, _key(dotted).attr))

    def with_value(self, dotted: str, text: str) -> Config:
        key = _key(dotted)
        try:
            value = key.parse(text)
        except ConfigError as exc:
            raise ConfigError(f"'{dotted}': {exc}") from None
        return replace(self, **{key.attr: value})

    # ------------------------------------------------------------------ clusters (M4)
    def cluster(self, name: str) -> ClusterProfile:
        try:
            return self.clusters[name]
        except KeyError:
            known = ", ".join(sorted(self.clusters)) or "(none configured)"
            raise ConfigError(f"Unknown cluster {name!r}. Clusters: {known}.") from None

    def with_cluster(self, profile: ClusterProfile) -> Config:
        """This configuration with ``profile`` added or replaced (same name)."""
        clusters = dict(self.clusters)
        clusters[profile.name] = profile
        return replace(self, clusters=clusters)

    def without_cluster(self, name: str) -> Config:
        """This configuration without the cluster ``name``."""
        if name not in self.clusters:
            known = ", ".join(sorted(self.clusters)) or "(none configured)"
            raise ConfigError(f"Unknown cluster {name!r}. Clusters: {known}.")
        clusters = dict(self.clusters)
        del clusters[name]
        return replace(self, clusters=clusters)

    # ------------------------------------------------------------------ resolution
    def effective_pseudo_dirs(self, env: Mapping[str, str] | None = None) -> tuple[Path, ...]:
        return self.pseudo_dirs or (qe_default_pseudo_dir(env),)

    def with_pseudo_dir(self, directory: Path, env: Mapping[str, str] | None = None) -> Config:
        """This configuration with ``directory`` added to ``pseudos.dirs`` (unchanged if it is
        there). An empty list means QE's default directory: it is kept when it exists."""
        directory = Path(directory).expanduser()
        current = list(self.pseudo_dirs)
        if not current:
            default = qe_default_pseudo_dir(env)
            if default.is_dir():
                current.append(default)
        if any(d.expanduser().resolve() == directory.resolve() for d in current):
            return self if self.pseudo_dirs else replace(self, pseudo_dirs=tuple(current))
        return replace(self, pseudo_dirs=(*current, directory))

    def bin_dir(self, code: str) -> Path | None:
        """The directory configured for a code (``qe`` or a name in core.codes.registry)."""
        if code == "qe":
            return self.qe_bin_dir
        if code not in CODES:
            raise ConfigError(f"Unknown code {code!r}; known: {', '.join(CODES)}.")
        value: Path | None = getattr(self, CODES[code].config_attr)
        return value

    def find_executable(self, name: str = "pw.x") -> Path | None:
        """Where ``name`` is. A QE program: ``qe.bin_dir/name`` when it is set (authoritative,
        no PATH fallback), else PATH. Another code's program: ``codes.<code>.bin_dir`` when it
        is set (authoritative), else QE's directory, then PATH. A program that is another build
        of a file found there (``Program.build_mark``) counts only if it is that build."""
        file, mark = file_name(name), PROGRAMS[name].build_mark if name in PROGRAMS else b""
        try:
            code = code_of(name).name
        except CodeError:
            code = "qe"
        own = self.bin_dir(code)
        if own is not None:
            return _executable(own / file)
        if code != "qe" and self.qe_bin_dir is not None:
            found_in_qe = _executable(self.qe_bin_dir / file)
            if found_in_qe is not None and _is_build(found_in_qe, mark):
                return found_in_qe
        found = shutil.which(file)
        return Path(found) if found and _is_build(Path(found), mark) else None

    def launcher_for(self, executable: str) -> tuple[str, ...] | None:
        """``(mpirun, *args)`` for a step's program; None: run it serially. A code with an MPI
        library of its own (``Code.own_mpi``) uses ``codes.<name>.mpirun``, or the launcher in its
        programs' directory: another library's launcher starts independent copies of it."""
        code = code_of(executable)
        if code.own_mpi:
            own: str | None = getattr(self, f"{code.name}_mpirun")
            found = self.find_executable(executable)
            if own is None and found is not None and found.parent != self.qe_bin_dir:
                sibling = _executable(found.parent / "mpirun")
                own = str(sibling) if sibling is not None else None
            if own is not None:
                return (own, *self.mpirun_args) if own == self.mpirun else (own,)
        return (self.mpirun, *self.mpirun_args) if self.mpirun else None

    def launcher(self) -> list[str] | None:
        """``[mpirun, *args]`` or None for serial runs. Raises if the launcher cannot be found."""
        if self.mpirun is None:
            return None
        resolved = shutil.which(self.mpirun)
        if resolved is None:
            raise ConfigError(
                f"MPI launcher '{self.mpirun}' not found. Set 'qe.mpirun' to the full path of the "
                "mpirun matching your QE build, or leave it empty to run serially."
            )
        return [resolved, *self.mpirun_args]


def _bundle(prefix: Path) -> dict[str, dict[str, Path]]:
    """The programs an installation brings (code -> ``bin_dir`` and maybe ``mpirun``); empty for
    any other installation. Directories that are gone are left out."""
    path = prefix / BUNDLE_FILE
    if not path.is_file():
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        tables = {"qe": data.get("qe", {}), **data.get("codes", {})}
        found = {
            name: {key: prefix / str(value) for key, value in table.items()}
            for name, table in tables.items()
            if name in CODES
        }
    except (OSError, ValueError, AttributeError) as exc:
        log.warning("%s: cannot be read (%s); the bundled programs are not used.", path, exc)
        return {}
    return {name: t for name, t in found.items() if "bin_dir" in t and t["bin_dir"].is_dir()}


@lru_cache(maxsize=32)
def _contains(path: Path, mark: bytes, _mtime: int, _size: int) -> bool:
    return mark in path.read_bytes()


def _is_build(path: Path, mark: bytes) -> bool:
    if not mark:
        return True
    try:
        stat = path.stat()
        return _contains(path, mark, stat.st_mtime_ns, stat.st_size)
    except OSError:
        return False


def _executable(path: Path) -> Path | None:
    return path if path.is_file() and os.access(path, os.X_OK) else None


def _sections(data: Mapping[str, Any]) -> list[tuple[str, Any]]:
    """Top-level tables, with ``[codes.<name>]`` tables as sections of their own."""
    out: list[tuple[str, Any]] = []
    for section, table in data.items():
        if section == "clusters":
            continue  # parsed by Config.load_file, one profile per subtable
        if section == "codes" and isinstance(table, dict):
            out += [(f"codes.{name}", sub) for name, sub in table.items()]
        else:
            out.append((section, table))
    return out


def _format_of(data: Mapping[str, Any], path: Path) -> int:
    """The file's format number (0: none, as before M8)."""
    value = data.get(FORMAT_KEY, 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(
            f"{path}: '{FORMAT_KEY}' must be the number PWGui wrote, got {value!r}. "
            "Delete the line."
        )
    return value


def _backup_label(path: Path) -> str | None:
    """Why the file at ``path`` must be copied before it is replaced; None: no need to."""
    try:
        version = _format_of(tomllib.loads(path.read_text(encoding="utf-8")), path)
    except FileNotFoundError:
        return None
    except (tomllib.TOMLDecodeError, UnicodeDecodeError, ConfigError):
        return "unreadable"
    return None if version == len(MIGRATIONS) else f"format-{version}"


def _unknown(data: Mapping[str, Any]) -> dict[str, Any]:
    """The part of a file that no key of this version reads, in the file's layout. A value in
    the place of a table this version writes is an error of the file, not kept."""
    out: dict[str, Any] = {}
    for section, table in data.items():
        nested = section in ("clusters", "codes")
        if not isinstance(table, dict):
            if not nested and not _names(section):
                out[section] = table
        elif nested:
            rest: dict[str, Any] = {}
            for name, sub in table.items():
                known = CLUSTER_FIELDS if section == "clusters" else _names(f"codes.{name}")
                if isinstance(sub, dict):
                    rest[name] = {k: v for k, v in sub.items() if k not in known}
                elif not known:
                    rest[name] = sub
            out[section] = rest
        else:
            out[section] = {k: v for k, v in table.items() if k not in _names(section)}
    return out


def _names(section: str) -> frozenset[str]:
    return frozenset(key.name for key in KEYS.values() if key.section == section)


def _toml_lines(table: Mapping[str, Any]) -> list[str]:
    return [f"{_toml_key(k)} = {_toml_value(v)}" for k, v in table.items()]


def _toml_key(name: str) -> str:
    """A TOML table key: bare when simple, quoted otherwise (dots would nest tables)."""
    return name if re.fullmatch(r"[A-Za-z0-9_-]+", name) else json.dumps(name, ensure_ascii=False)


def _key(dotted: str) -> _Key:
    try:
        return KEYS[dotted]
    except KeyError:
        raise ConfigError(f"Unknown key '{dotted}'. Known keys: {', '.join(KEYS)}.") from None


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        # JSON escapes are valid TOML basic strings, but TOML also wants DEL escaped
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    # only in keys of another version (Config.unknown)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, datetime.datetime | datetime.date | datetime.time):
        return value.isoformat()
    if isinstance(value, dict):
        return "{" + ", ".join(_toml_lines(value)) + "}"
    raise TypeError(f"cannot serialize {value!r}")
