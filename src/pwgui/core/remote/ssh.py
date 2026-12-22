# SPDX-License-Identifier: GPL-3.0-or-later
"""One SSH connection to a cluster, shared by every command and transfer (M4 WP1).

PWGui uses the system OpenSSH (not a Python SSH library), so ``~/.ssh/config``, jump hosts,
certificates and the site's two-factor login work unchanged. A master connection is kept open
with ``ControlMaster``/``ControlPath``/``ControlPersist``; every later ssh and rsync command
uses it. Interactive commands (Connect, Test) may ask for a password or one-time code through
ssh's askpass helper; background commands set ``BatchMode=yes`` and never prompt.

Host-key questions stay ssh's own: PWGui never turns off ``StrictHostKeyChecking``.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pwgui.core.remote.profiles import ClusterProfile
from pwgui.errors import RemoteError

#: how long a background ssh may take to establish its own connection (seconds)
DEFAULT_CONNECT_TIMEOUT_S = 15.0


def default_runtime_dir(env: Mapping[str, str] | None = None) -> Path:
    """Where the control socket directory lives: ``$XDG_RUNTIME_DIR/pwgui`` when set, else
    ``$XDG_CACHE_HOME/pwgui/run`` (or ``~/.cache/pwgui/run``)."""
    env = os.environ if env is None else env
    if env.get("XDG_RUNTIME_DIR"):
        return Path(env["XDG_RUNTIME_DIR"]) / "pwgui"
    return Path(env.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "pwgui" / "run"


@dataclass(frozen=True)
class CommandResult:
    """The outcome of one ssh or rsync command."""

    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def check(self, what: str) -> CommandResult:
        if not self.ok:
            detail = (self.stderr or self.stdout).strip()
            raise RemoteError(
                f"{what} failed (exit {self.returncode})" + (f": {detail}" if detail else ".")
            )
        return self


class Connection:
    """The ssh and rsync commands of one cluster profile, over a shared master connection."""

    def __init__(
        self,
        profile: ClusterProfile,
        *,
        ssh_program: str = "ssh",
        rsync_program: str = "rsync",
        runtime_dir: Path | None = None,
        env: Mapping[str, str] | None = None,
        askpass: str | None = None,
        connect_timeout_s: float = DEFAULT_CONNECT_TIMEOUT_S,
    ) -> None:
        self.profile = profile
        self.ssh_program = ssh_program
        self.rsync_program = rsync_program
        # None: read the process environment at call time (tests and callers may update it)
        self._env: dict[str, str] | None = None if env is None else dict(env)
        self.askpass = askpass
        self.connect_timeout_s = connect_timeout_s
        self.runtime_dir = (
            Path(runtime_dir) if runtime_dir is not None else default_runtime_dir(self._env)
        )
        self.control_dir = self.runtime_dir / "ssh"
        self.control_path = self.control_dir / "%C"

    # ------------------------------------------------------------------ command lines
    def ssh_options(self, *, interactive: bool = False) -> list[str]:
        options = [
            "-o",
            "ControlMaster=auto",
            "-o",
            f"ControlPath={self.control_path}",
            "-o",
            f"ControlPersist={self.profile.control_persist}",
        ]
        if not interactive:
            options += [
                "-o",
                "BatchMode=yes",
                "-o",
                f"ConnectTimeout={int(self.connect_timeout_s)}",
            ]
        if self.profile.port is not None:
            options += ["-p", str(self.profile.port)]
        return options

    def ssh_argv(self, *, interactive: bool = False) -> list[str]:
        """``ssh`` with its options and the host, without a remote command."""
        return [self.ssh_program, *self.ssh_options(interactive=interactive), self.profile.host]

    def control_argv(self, operation: str) -> list[str]:
        """``ssh -O check|exit …`` for the shared master connection."""
        return [
            self.ssh_program,
            "-O",
            operation,
            *self.ssh_options(interactive=False),
            self.profile.host,
        ]

    def rsync_ssh(self) -> str:
        """The ``-e`` value rsync uses, so transfers share the master connection."""
        return shlex.join(self.ssh_argv(interactive=False))

    def rsync_argv(
        self,
        source: str | Path,
        destination: str | Path,
        *,
        extra: Sequence[str] = (),
    ) -> list[str]:
        """A plain ``rsync -a -s`` command line; ``destination`` may be ``host:path``."""
        return [
            self.rsync_program,
            "-a",
            "-s",
            "-e",
            self.rsync_ssh(),
            *extra,
            str(source),
            str(destination),
        ]

    # ------------------------------------------------------------------ lifecycle
    def ensure_control_dir(self) -> Path:
        """Create the socket directory with mode 0700 (ssh refuses a group/world-writable one)."""
        self.control_dir.mkdir(parents=True, exist_ok=True)
        self.control_dir.chmod(0o700)
        return self.control_dir

    def connect(self, *, timeout_s: float = 120.0) -> CommandResult:
        """Authenticate and open the master connection. This is the only call that may prompt."""
        self.ensure_control_dir()
        result = self._execute(
            [*self.ssh_argv(interactive=True), "true"],
            interactive=True,
            timeout_s=timeout_s,
        )
        return result.check(f"ssh to {self.profile.host}")

    def alive(self) -> bool:
        """Is the shared master connection still up? Never prompts."""
        try:
            result = self._execute(
                self.control_argv("check"),
                interactive=False,
                timeout_s=self.connect_timeout_s,
            )
        except RemoteError:
            return False
        return result.ok

    def close(self) -> bool:
        """Close the shared master connection; False when there was none."""
        try:
            result = self._execute(
                self.control_argv("exit"),
                interactive=False,
                timeout_s=self.connect_timeout_s,
            )
        except RemoteError:
            return False
        return result.ok

    # ------------------------------------------------------------------ commands
    def run(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float = 30.0,
        check: bool = False,
    ) -> CommandResult:
        """Run one command on the cluster over the master connection, without prompting.

        A sequence is quoted with :func:`shlex.join`, so paths with spaces and ``$`` reach the
        remote shell unchanged.
        """
        self.ensure_control_dir()
        remote = command if isinstance(command, str) else shlex.join(command)
        result = self._execute(
            [*self.ssh_argv(interactive=False), remote],
            interactive=False,
            timeout_s=timeout_s,
        )
        return result.check(f"remote command on {self.profile.host}") if check else result

    # ------------------------------------------------------------------ transfers
    def put(
        self,
        local: str | Path,
        remote: str,
        *,
        extra: Sequence[str] = (),
        timeout_s: float = 300.0,
    ) -> CommandResult:
        """Copy ``local`` to ``remote`` on the cluster (rsync over the shared connection)."""
        self.ensure_control_dir()
        destination = f"{self.profile.host}:{remote}"
        result = self._execute(
            self.rsync_argv(local, destination, extra=extra),
            interactive=False,
            timeout_s=timeout_s,
        )
        return result.check(f"rsync to {self.profile.host}:{remote}")

    def get(
        self,
        remote: str,
        local: str | Path,
        *,
        extra: Sequence[str] = (),
        timeout_s: float = 300.0,
    ) -> CommandResult:
        """Copy ``remote`` from the cluster to ``local``."""
        self.ensure_control_dir()
        source = f"{self.profile.host}:{remote}"
        result = self._execute(
            self.rsync_argv(source, local, extra=extra),
            interactive=False,
            timeout_s=timeout_s,
        )
        return result.check(f"rsync from {self.profile.host}:{remote}")

    # ------------------------------------------------------------------ process
    def _execute(
        self,
        argv: Sequence[str],
        *,
        interactive: bool,
        timeout_s: float,
        input_text: str | None = None,
    ) -> CommandResult:
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": timeout_s,
            "env": self._environment(interactive=interactive),
            "check": False,
        }
        if input_text is not None:
            kwargs["input"] = input_text
        elif not interactive:
            kwargs["stdin"] = subprocess.DEVNULL
        try:
            completed = subprocess.run(list(argv), **kwargs)
        except FileNotFoundError:
            raise RemoteError(
                f"{argv[0]!r} not found. Install OpenSSH and rsync, or set the program path."
            ) from None
        except subprocess.TimeoutExpired:
            raise RemoteError(
                f"{argv[0]} to {self.profile.host} timed out after {timeout_s:g} s."
            ) from None
        except OSError as exc:
            raise RemoteError(f"{argv[0]} failed: {exc}.") from None
        return CommandResult(completed.returncode, completed.stdout, completed.stderr)

    def _environment(self, *, interactive: bool) -> dict[str, str]:
        env = dict(os.environ if self._env is None else self._env)
        if interactive and self.askpass:
            env["SSH_ASKPASS"] = self.askpass
            env["SSH_ASKPASS_REQUIRE"] = "force"
        else:
            # Background calls must never ask: BatchMode=yes is on the command line too.
            env.pop("SSH_ASKPASS", None)
            env.pop("SSH_ASKPASS_REQUIRE", None)
        return env


__all__ = ["CommandResult", "Connection", "default_runtime_dir"]
