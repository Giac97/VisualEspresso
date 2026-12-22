# SPDX-License-Identifier: GPL-3.0-or-later
"""Remote execution over SSH and Slurm (M4). Core only: no Qt.

Job submission and command resolution depend on :mod:`pwgui.config`, which imports cluster
profiles from this package while it is initializing; those names are therefore loaded lazily
through ``__getattr__`` so importing a profile never creates a cycle.
"""

from __future__ import annotations

import importlib
from typing import Any

from pwgui.core.remote.profiles import ClusterProfile, default_workroot
from pwgui.core.remote.runtime import (
    RuntimeInstall,
    install_runtime,
    is_installed,
    package_hash,
)
from pwgui.core.remote.slurm import (
    MappedState,
    SlurmStatus,
    SlurmSubmission,
    batch_script,
    map_slurm_state,
    parse_sacct,
    parse_sbatch,
    parse_squeue,
)
from pwgui.core.remote.ssh import CommandResult, Connection, default_runtime_dir
from pwgui.core.remote.survey import SurveyResult, run_survey

_LAZY = {
    "RemoteSubmission": ".jobs",
    "is_remote": ".jobs",
    "read_remote": ".jobs",
    "submit_remote": ".jobs",
    "write_remote": ".jobs",
    "launcher_settings": ".launcher",
    "resolve_command": ".launcher",
    "runtime_config": ".launcher",
}


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    loaded = importlib.import_module(module, __name__)
    return getattr(loaded, name)


__all__ = [
    "ClusterProfile",
    "CommandResult",
    "Connection",
    "MappedState",
    "RemoteSubmission",
    "RuntimeInstall",
    "SlurmStatus",
    "SlurmSubmission",
    "SurveyResult",
    "batch_script",
    "default_runtime_dir",
    "default_workroot",
    "install_runtime",
    "is_installed",
    "is_remote",
    "launcher_settings",
    "map_slurm_state",
    "package_hash",
    "parse_sacct",
    "parse_sbatch",
    "parse_squeue",
    "read_remote",
    "resolve_command",
    "run_survey",
    "runtime_config",
    "submit_remote",
    "write_remote",
]
