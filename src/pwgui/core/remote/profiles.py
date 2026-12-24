# SPDX-License-Identifier: GPL-3.0-or-later
"""Cluster profiles: where remote runs go and how PWGui reaches the cluster (M4 WP1).

A :class:`ClusterProfile` is a frozen value object stored in :class:`pwgui.config.Config` under
``[clusters.<name>]``. It holds no secrets: passwords, passphrases and one-time codes are asked
for by ssh (or by the GUI's askpass helper) and never written anywhere.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pwgui.errors import ConfigError

log = logging.getLogger(__name__)

#: used when the cluster does not set a scratch file system (see :func:`default_workroot`)
DEFAULT_WORKROOT = "~/pwgui-runs"
#: the work root under the site's scratch file system, when it has one
SCRATCH_WORKROOT = "$SCRATCH/pwgui"
#: where the desktop's per-package-hash PWGui runtimes live on the cluster (M4 WP2)
DEFAULT_RUNTIME_ROOT = "~/.local/share/pwgui-remote"

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
#: Slurm's time formats: minutes, minutes:seconds, hours:minutes:seconds, days-hours, ...
_TIME_RE = re.compile(r"^(?:\d+-)?\d+(?::\d{1,2}){0,2}$")
#: the keys of a profile's table
FIELDS = frozenset(
    {
        "host",
        "port",
        "workroot",
        "runtime_root",
        "setup",
        "python",
        "launcher",
        "launcher_flag",
        "partition",
        "account",
        "qos",
        "time_limit",
        "ranks_per_node",
        "poll_interval_s",
        "control_persist",
    }
)


def default_workroot(scratch: str | None = None) -> str:
    """The remote work root: ``$SCRATCH/pwgui`` when the site sets a scratch file system,
    else ``~/pwgui-runs``. ``scratch`` is what the survey found (``$SCRATCH``, ``$WORK``, …)."""
    return f"{scratch.rstrip('/')}/pwgui" if scratch else DEFAULT_WORKROOT


@dataclass(frozen=True)
class ClusterProfile:
    """One cluster: how to log in, where runs live, and the Slurm defaults of the site."""

    name: str
    host: str
    port: int | None = None
    workroot: str = DEFAULT_WORKROOT
    runtime_root: str = DEFAULT_RUNTIME_ROOT
    setup: tuple[str, ...] = ()
    python: str = "python3"
    launcher: str = "srun"
    launcher_flag: str = "-n"
    partition: str | None = None
    account: str | None = None
    qos: str | None = None
    time_limit: str = "24:00:00"
    ranks_per_node: int = 1
    poll_interval_s: int = 60
    control_persist: str = "8h"

    def __post_init__(self) -> None:
        if not _NAME_RE.match(self.name):
            raise ConfigError(
                f"Invalid cluster name {self.name!r}: use letters, digits, '.', '_' or '-', "
                "starting with a letter or digit."
            )
        if not self.host.strip() or any(c.isspace() for c in self.host):
            raise ConfigError(
                f"Cluster {self.name!r}: host must be an ssh alias or user@host without spaces."
            )
        if self.port is not None and not 1 <= self.port <= 65535:
            raise ConfigError(f"Cluster {self.name!r}: port must be between 1 and 65535.")
        if not self.workroot.strip():
            raise ConfigError(f"Cluster {self.name!r}: workroot must not be empty.")
        if not self.runtime_root.strip():
            raise ConfigError(f"Cluster {self.name!r}: runtime_root must not be empty.")
        for field_name in ("python", "launcher", "launcher_flag", "control_persist"):
            if not getattr(self, field_name).strip():
                raise ConfigError(f"Cluster {self.name!r}: {field_name} must not be empty.")
        if any(not isinstance(line, str) for line in self.setup):
            raise ConfigError(f"Cluster {self.name!r}: setup must be a list of shell lines.")
        if not _TIME_RE.match(self.time_limit):
            raise ConfigError(
                f"Cluster {self.name!r}: time_limit {self.time_limit!r} is not a Slurm time "
                "(e.g. 24:00:00 or 1-00:00:00)."
            )
        if self.ranks_per_node < 1:
            raise ConfigError(f"Cluster {self.name!r}: ranks_per_node must be at least 1.")
        if self.poll_interval_s < 1:
            raise ConfigError(f"Cluster {self.name!r}: poll_interval_s must be at least 1.")

    # ------------------------------------------------------------------ serialization
    def to_table(self) -> dict[str, Any]:
        """The ``[clusters.<name>]`` table (TOML-serializable values)."""
        table: dict[str, Any] = {
            "host": self.host,
            "workroot": self.workroot,
            "runtime_root": self.runtime_root,
            "setup": list(self.setup),
            "python": self.python,
            "launcher": self.launcher,
            "launcher_flag": self.launcher_flag,
            "time_limit": self.time_limit,
            "ranks_per_node": self.ranks_per_node,
            "poll_interval_s": self.poll_interval_s,
            "control_persist": self.control_persist,
        }
        if self.port is not None:
            table["port"] = self.port
        for key in ("partition", "account", "qos"):
            value = getattr(self, key)
            if value is not None:
                table[key] = value
        return table

    @classmethod
    def from_table(
        cls, name: str, table: Mapping[str, Any], *, where: str | None = None
    ) -> ClusterProfile:
        """Read a profile from its TOML table. Unknown keys are ignored with a warning."""
        prefix = f"{where}: " if where else ""
        values: dict[str, Any] = {}
        for key, raw in table.items():
            if key not in FIELDS:
                log.warning("%signoring unknown cluster key '%s'.", prefix, key)
                continue
            values[key] = _parse(key, raw, prefix)
        if not values.get("host"):
            raise ConfigError(f"{prefix}'host' is required.")
        try:
            return cls(name=name, **values)
        except ConfigError as exc:
            raise ConfigError(f"{prefix}{exc}") from None

    # ------------------------------------------------------------------ display
    def describe(self) -> str:
        """One-line summary for ``pwgui cluster list``."""
        target = self.host if self.port is None else f"{self.host}:{self.port}"
        queue = self.partition or "(site default partition)"
        return f"{self.name:<16} {target:<32} {self.workroot:<24} {queue}"


def _parse(key: str, raw: Any, prefix: str) -> Any:
    if key in ("port", "ranks_per_node", "poll_interval_s"):
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ConfigError(f"{prefix}'{key}' must be an integer, got {raw!r}.")
        return raw
    if key == "setup":
        if not isinstance(raw, list) or not all(isinstance(line, str) for line in raw):
            raise ConfigError(f"{prefix}'setup' must be a list of shell lines.")
        return tuple(raw)
    if not isinstance(raw, str):
        raise ConfigError(f"{prefix}'{key}' must be a string, got {raw!r}.")
    if key in ("partition", "account", "qos"):
        return raw.strip() or None
    return raw


__all__ = [
    "DEFAULT_RUNTIME_ROOT",
    "DEFAULT_WORKROOT",
    "FIELDS",
    "SCRATCH_WORKROOT",
    "ClusterProfile",
    "default_workroot",
]
