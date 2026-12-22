# SPDX-License-Identifier: GPL-3.0-or-later
"""Find ``pw.x`` on a cluster's login node and read its version (M4 WP5).

The profile's setup lines (``module load ...``) run first, as they do in a batch script, then
``pw.x`` is started once with an empty stdin in a temporary directory (it writes ``CRASH`` and
``input_tmp.in`` into its working directory) and its banner is parsed like a local one. The
login node is only a probe: the job itself runs on the compute node.
"""

from __future__ import annotations

import shlex
from pathlib import Path

from pwgui.core.qe.version import QEVersion, parse_banner
from pwgui.core.remote.profiles import ClusterProfile
from pwgui.core.remote.ssh import Connection
from pwgui.errors import RemoteError

__all__ = ["probe_remote_pw"]

_EXE_MARKER = "PWGUI_EXE="


def _probe_script(profile: ClusterProfile, program: str) -> str:
    setup = "\n".join(profile.setup)
    return (
        f"{setup}\n"
        f"exe=$(command -v {shlex.quote(program)}) || {{ echo 'not found' >&2; exit 4; }}\n"
        f'echo "{_EXE_MARKER}$exe"\n'
        'dir=$(mktemp -d) && cd "$dir" || exit 5\n'
        f'OMP_NUM_THREADS=1 timeout 20 "$exe" </dev/null 2>&1 | head -80\n'
        'cd / && rm -rf "$dir"\n'
    )


def probe_remote_pw(
    connection: Connection,
    profile: ClusterProfile,
    program: str = "pw.x",
    *,
    timeout_s: float = 90.0,
) -> QEVersion:
    """The version banner of ``program`` as the login node finds it after the setup lines.

    Raises :class:`RemoteError` naming the cluster when the program is not on the node's
    ``PATH`` (suggesting the setup lines) or prints no QE banner.
    """
    command = f"bash -lc {shlex.quote(_probe_script(profile, program))}"
    result = connection.run(command, timeout_s=timeout_s)
    if result.returncode == 4:
        raise RemoteError(
            f"Cluster {profile.name!r}: {program} is not on the login node's PATH after the "
            "setup lines. Add the `module load ...` line that provides it to the cluster's "
            "setup lines."
        )
    if not result.ok:
        detail = (result.stderr or result.stdout).strip().splitlines()
        raise RemoteError(
            f"Cluster {profile.name!r}: could not probe {program} (exit {result.returncode})"
            + (f": {detail[-1]}" if detail else ".")
        )
    exe = ""
    for line in result.stdout.splitlines():
        if line.startswith(_EXE_MARKER):
            exe = line[len(_EXE_MARKER) :].strip()
    version = parse_banner(result.stdout, Path(exe or program))
    if version is None:
        raise RemoteError(
            f"Cluster {profile.name!r}: {exe or program} printed no QE banner on the login "
            "node (it may need to run under the cluster's launcher; jobs are not affected)."
        )
    return version
