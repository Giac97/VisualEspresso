# SPDX-License-Identifier: GPL-3.0-or-later
"""Connection command lines, quoting, environment and failure modes (M4 WP1)."""

import os
from pathlib import Path

import pytest

from pwgui.core.remote.profiles import ClusterProfile
from pwgui.core.remote.ssh import Connection, default_runtime_dir
from pwgui.errors import RemoteError


def _write_script(path: Path, body: str) -> Path:
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return path


def _sections(path: Path) -> list[list[str]]:
    sections: list[list[str]] = []
    current: list[str] | None = None
    for line in path.read_text().splitlines():
        if line == "---":
            current = []
            sections.append(current)
        elif current is not None and line.startswith("ARG:"):
            current.append(line[4:])
    return [s for s in sections if s]


def _calls(path: Path) -> list[list[str]]:
    return _sections(path)


def _askpass(path: Path) -> list[str]:
    return [
        line[len("ASKPASS=") :]
        for line in path.read_text().splitlines()
        if line.startswith("ASKPASS=")
    ]


@pytest.fixture
def fake_tools(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ssh_log = tmp_path / "ssh.log"
    rsync_log = tmp_path / "rsync.log"
    _write_script(
        bin_dir / "ssh",
        """echo "---" >> "$FAKE_SSH_LOG"
for a in "$@"; do printf 'ARG:%s\\n' "$a" >> "$FAKE_SSH_LOG"; done
printf 'ASKPASS=%s|%s\\n' "${SSH_ASKPASS-}" "${SSH_ASKPASS_REQUIRE-}" >> "$FAKE_SSH_LOG"
if [ -n "${FAKE_SSH_SLEEP-}" ]; then sleep "$FAKE_SSH_SLEEP"; fi
echo "ssh-output"
exit "${FAKE_SSH_RC:-0}"
""",
    )
    _write_script(
        bin_dir / "rsync",
        """echo "---" >> "$FAKE_RSYNC_LOG"
for a in "$@"; do printf 'ARG:%s\\n' "$a" >> "$FAKE_RSYNC_LOG"; done
echo "rsync-output"
exit "${FAKE_RSYNC_RC:-0}"
""",
    )
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_SSH_LOG", str(ssh_log))
    monkeypatch.setenv("FAKE_RSYNC_LOG", str(rsync_log))
    monkeypatch.delenv("FAKE_SSH_RC", raising=False)
    monkeypatch.delenv("FAKE_SSH_SLEEP", raising=False)
    monkeypatch.delenv("FAKE_RSYNC_RC", raising=False)
    return ssh_log, rsync_log


def _connection(tmp_path: Path, **kwargs) -> Connection:
    profile = kwargs.pop("profile", ClusterProfile(name="lab", host="cluster.example"))
    return Connection(profile, runtime_dir=tmp_path / "runtime", **kwargs)


def test_connect_command_line_and_socket_dir(tmp_path, fake_tools) -> None:
    ssh_log, _ = fake_tools
    conn = _connection(tmp_path, profile=ClusterProfile(name="lab", host="h", port=2222))
    result = conn.connect()
    assert result.ok
    args = _calls(ssh_log)[-1]
    assert args[:2] == ["-o", "ControlMaster=auto"]
    assert "ControlPath=" + str(tmp_path / "runtime" / "ssh" / "%C") in args
    assert "ControlPersist=8h" in args
    assert "BatchMode=yes" not in args
    assert args[args.index("-p") + 1] == "2222"
    assert args[-2:] == ["h", "true"]
    assert _askpass(ssh_log)[-1] == "|"
    assert (tmp_path / "runtime" / "ssh").stat().st_mode & 0o777 == 0o700


def test_askpass_only_on_interactive_calls(tmp_path, fake_tools) -> None:
    ssh_log, _ = fake_tools
    conn = _connection(tmp_path, askpass="/opt/askpass")
    conn.connect()
    assert _askpass(ssh_log)[-1] == "/opt/askpass|force"
    conn.run("true")
    assert _askpass(ssh_log)[-1] == "|"


def test_background_run_is_batch_and_quotes(tmp_path, fake_tools) -> None:
    ssh_log, _ = fake_tools
    conn = _connection(tmp_path)
    result = conn.run(["ls", "-l", "/tmp/a b/$HOME"], timeout_s=5)
    assert result.stdout == "ssh-output\n"
    args = _calls(ssh_log)[-1]
    assert "BatchMode=yes" in args
    assert args[-1] == "ls -l '/tmp/a b/$HOME'"
    assert "ControlMaster=auto" in args


def test_run_check_raises(tmp_path, fake_tools, monkeypatch) -> None:
    monkeypatch.setenv("FAKE_SSH_RC", "7")
    conn = _connection(tmp_path)
    result = conn.run("false")
    assert result.returncode == 7
    with pytest.raises(RemoteError, match="failed"):
        conn.run("false", check=True)


def test_timeout_is_reported(tmp_path, fake_tools, monkeypatch) -> None:
    monkeypatch.setenv("FAKE_SSH_SLEEP", "2")
    conn = _connection(tmp_path)
    with pytest.raises(RemoteError, match="timed out"):
        conn.run("sleep", timeout_s=0.1)


def test_alive_and_close(tmp_path, fake_tools, monkeypatch) -> None:
    ssh_log, _ = fake_tools
    conn = _connection(tmp_path)
    assert conn.alive()
    args = _calls(ssh_log)[-1]
    assert args[:2] == ["-O", "check"]
    assert "BatchMode=yes" in args
    assert conn.close()
    args = _calls(ssh_log)[-1]
    assert args[:2] == ["-O", "exit"]
    monkeypatch.setenv("FAKE_SSH_RC", "255")
    failing = _connection(tmp_path)
    assert not failing.alive()
    assert not failing.close()


def test_put_and_get_use_rsync_over_same_ssh(tmp_path, fake_tools) -> None:
    _, rsync_log = fake_tools
    conn = _connection(tmp_path)
    local = tmp_path / "local file"
    local.write_text("x")
    conn.put(local, "/remote/$WORK/a b")
    put = _calls(rsync_log)[-1]
    assert "-a" in put
    assert "-s" in put
    ssh_cmd = put[put.index("-e") + 1]
    assert "ControlMaster=auto" in ssh_cmd
    assert "BatchMode=yes" in ssh_cmd
    assert f"ControlPath={tmp_path / 'runtime' / 'ssh' / '%C'}" in ssh_cmd
    assert put[-2:] == [str(local), "cluster.example:/remote/$WORK/a b"]

    conn.get("/remote/out", tmp_path / "downloaded")
    get = _calls(rsync_log)[-1]
    assert get[-2:] == ["cluster.example:/remote/out", str(tmp_path / "downloaded")]


def test_rsync_failure_raises(tmp_path, fake_tools, monkeypatch) -> None:
    monkeypatch.setenv("FAKE_RSYNC_RC", "23")
    conn = _connection(tmp_path)
    with pytest.raises(RemoteError, match="rsync to"):
        conn.put("/local", "/remote")


def test_default_runtime_dir(tmp_path) -> None:
    assert default_runtime_dir({"XDG_RUNTIME_DIR": "/run/user/1000"}) == Path(
        "/run/user/1000/pwgui"
    )
    assert default_runtime_dir({"XDG_CACHE_HOME": str(tmp_path)}) == tmp_path / "pwgui" / "run"
