# SPDX-License-Identifier: GPL-3.0-or-later
"""Resolve a remote job's commands on the compute node (M4 WP3, decision D7).

The desktop cannot see the modules' ``PATH`` on the cluster, so it stores only the launcher
settings in ``job.json`` (``launcher``: program, process-count flag and extra arguments;
``bin_dir``: normally empty, meaning the node's ``PATH``). The supervisor then builds each
command with :func:`pwgui.core.run.local.build_command` and a :class:`~pwgui.config.Config`
made from them: the code registry decides MPI, pools and how each program takes its input.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pwgui.config import Config
from pwgui.core.remote.profiles import ClusterProfile
from pwgui.core.run.local import RunSpec, build_command

__all__ = ["launcher_settings", "resolve_command", "runtime_config"]


def launcher_settings(profile: ClusterProfile) -> dict[str, Any]:
    """The ``launcher`` record stored in a remote job's ``job.json``."""
    return {"program": profile.launcher, "flag": profile.launcher_flag, "args": []}


def runtime_config(job: Mapping[str, Any]) -> Config:
    """The compute node's :class:`Config`: launcher from the job, programs from the node's PATH."""
    launcher = job.get("launcher")
    if not isinstance(launcher, Mapping):
        launcher = {}
    program = str(launcher.get("program") or "").strip() or None
    flag = str(launcher.get("flag") or "-n")
    raw_args = launcher.get("args")
    if isinstance(raw_args, Sequence) and not isinstance(raw_args, (str, bytes)):
        args = tuple(str(a) for a in raw_args)
    else:
        args = ()
    raw_bin = job.get("bin_dir")
    bin_dir = Path(str(raw_bin)) if raw_bin else None
    return Config(
        qe_bin_dir=bin_dir,
        mpirun=program,
        mpirun_args=args,
        mpirun_flag=flag,
        wannier90_bin_dir=None,
        bader_bin_dir=None,
        boltztrap2_bin_dir=None,
        yambo_mpirun=program,  # the cluster's launcher, whatever lies next to yambo there
    )


def resolve_command(
    job: Mapping[str, Any],
    program: str = "pw.x",
    spec: RunSpec | None = None,
    input_name: str = "pw.in",
    arguments: Sequence[str] = (),
) -> list[str]:
    """Build one command on the compute node from the job's launcher and ``program`` rules."""
    return build_command(runtime_config(job), program, spec, input_name, arguments)
