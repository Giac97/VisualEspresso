# SPDX-License-Identifier: GPL-3.0-or-later
"""Reading pw.x's version on the login node (M4 WP5), through the offline fake ssh."""

import os
import stat
from pathlib import Path

import pytest

from pwgui.core.remote.probe import probe_remote_pw
from pwgui.core.remote.profiles import ClusterProfile
from pwgui.core.remote.ssh import Connection
from pwgui.errors import RemoteError


def pw_in(directory: Path, body: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    exe = directory / "pw.x"
    exe.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return exe


def connect(tmp_path: Path, setup: tuple[str, ...] = ()) -> tuple[Connection, ClusterProfile]:
    profile = ClusterProfile(name="lab", host="cluster.example", setup=setup)
    return Connection(profile, runtime_dir=tmp_path / "ssh"), profile


BANNER = (
    'echo "     Program PWSCF v.7.3.1 starts on 22Dec2026"\n'
    'echo "     Parallel version (MPI), running on     1 processors"\n'
    'echo "     Error in routine read_input (1): empty input" > CRASH; exit 1'
)


def test_setup_lines_put_pw_on_the_path_and_the_banner_is_parsed(tmp_path, fake_remote) -> None:
    exe = pw_in(tmp_path / "modules", BANNER)
    conn, profile = connect(tmp_path, (f"export PATH={exe.parent}:$PATH",))
    version = probe_remote_pw(conn, profile)
    assert version.program == "PWSCF"
    assert version.version == "7.3.1"
    assert version.parallel == "MPI"
    assert version.executable == exe
    # it ran in a temporary directory: nothing was left in the working directory
    assert not Path("CRASH").exists()


def test_missing_pw_names_the_setup_lines(tmp_path, fake_remote, monkeypatch) -> None:
    monkeypatch.setenv("PATH", f"{os.environ['PATH']}")
    conn, profile = connect(tmp_path, ("export PATH=/usr/bin:/bin",))
    with pytest.raises(RemoteError, match="setup lines"):
        probe_remote_pw(conn, profile, program="pw-does-not-exist.x")


def test_no_banner_is_reported(tmp_path, fake_remote) -> None:
    exe = pw_in(tmp_path / "bin", 'echo "hello"')
    conn, profile = connect(tmp_path, (f"export PATH={exe.parent}:$PATH",))
    with pytest.raises(RemoteError, match="no QE banner"):
        probe_remote_pw(conn, profile)
