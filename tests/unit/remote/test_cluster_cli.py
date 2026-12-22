# SPDX-License-Identifier: GPL-3.0-or-later
"""``pwgui cluster``: add/list/show/remove and connect/survey (M4 WP1)."""

import os
from pathlib import Path

from pwgui.cli.main import main
from pwgui.config import Config


def run(capsys, *args: str) -> tuple[int, str, str]:
    code = main(list(args))
    out, err = capsys.readouterr()
    return code, out, err


def test_cluster_add_list_show_remove(capsys, isolated_config) -> None:
    code, out, _ = run(
        capsys,
        "cluster",
        "add",
        "lab",
        "--host",
        "user@cluster.example",
        "--port",
        "2222",
        "--workroot",
        "$SCRATCH/pwgui",
        "--runtime-root",
        "/scratch/pwgui-remote",
        "--setup",
        "module load qe",
        "--setup",
        "module load python",
        "--partition",
        "work",
        "--account",
        "project",
        "--qos",
        "normal",
        "--time",
        "1-00:00:00",
        "--ranks-per-node",
        "2",
        "--poll-interval",
        "30",
        "--control-persist",
        "4h",
    )
    assert code == 0
    assert "saved to" in out
    profile = Config.load_file().cluster("lab")
    assert profile.host == "user@cluster.example"
    assert profile.port == 2222
    assert profile.setup == ("module load qe", "module load python")
    assert profile.workroot == "$SCRATCH/pwgui"
    assert profile.runtime_root == "/scratch/pwgui-remote"
    assert profile.partition == "work"
    assert profile.account == "project"
    assert profile.qos == "normal"
    assert profile.time_limit == "1-00:00:00"
    assert profile.ranks_per_node == 2
    assert profile.poll_interval_s == 30
    assert profile.control_persist == "4h"

    code, out, _ = run(capsys, "cluster", "list")
    assert code == 0
    assert "lab" in out
    assert "user@cluster.example:2222" in out

    code, out, _ = run(capsys, "cluster", "show", "lab")
    assert code == 0
    assert "module load qe" in out
    assert "account" in out
    assert "project" in out

    code, out, _ = run(capsys, "config", "show")
    assert "cluster lab" in out

    code, out, err = run(capsys, "cluster", "add", "lab", "--host", "other")
    assert code == 1
    assert "already exists" in err
    code, _, _ = run(capsys, "cluster", "add", "lab", "--host", "other", "--force")
    assert code == 0
    assert Config.load_file().cluster("lab").host == "other"

    code, out, _ = run(capsys, "cluster", "remove", "lab")
    assert code == 0
    assert Config.load_file().clusters == {}
    code, out, _ = run(capsys, "cluster", "list")
    assert "no clusters configured" in out


def test_cluster_errors(capsys, isolated_config) -> None:
    code, _, err = run(capsys, "cluster", "show", "missing")
    assert code == 1
    assert "Unknown cluster" in err
    code, _, err = run(capsys, "cluster", "add", "bad", "--host", "")
    assert code == 1
    assert "host" in err
    code, _, err = run(capsys, "cluster", "add", "bad", "--host", "h", "--time", "never")
    assert code == 1
    assert "time_limit" in err
    code, _, err = run(capsys, "cluster", "add", "bad", "--host", "h", "--runtime-root", " ")
    assert code == 1
    assert "runtime_root" in err
    code, _, err = run(capsys, "cluster", "remove", "missing")
    assert code == 1
    assert "Unknown cluster" in err


def _fake_ssh(tmp_path: Path) -> tuple[Path, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "ssh.log"
    script = bin_dir / "ssh"
    script.write_text(
        "#!/bin/sh\n"
        'echo "---" >> "$FAKE_SSH_LOG"\n'
        'printf "%s\\n" "$*" >> "$FAKE_SSH_LOG"\n'
        'echo "fake-survey"\n'
        'exit "${FAKE_SSH_RC:-0}"\n'
    )
    script.chmod(0o755)
    return bin_dir, log


def test_connect_and_survey_use_fake_ssh(capsys, isolated_config, tmp_path, monkeypatch) -> None:
    bin_dir, log = _fake_ssh(tmp_path)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_SSH_LOG", str(log))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.delenv("FAKE_SSH_RC", raising=False)
    assert run(capsys, "cluster", "add", "lab", "--host", "cluster.example")[0] == 0

    def calls() -> list[str]:
        return [line for line in log.read_text().splitlines() if line == "---"]

    code, out, err = run(capsys, "cluster", "connect", "lab")
    assert code == 0
    assert "connected to lab (cluster.example)" in out
    assert len(calls()) == 2  # connect + the pw.x probe
    assert "cluster.example true" in log.read_text()

    code, out, err = run(capsys, "cluster", "survey", "lab")
    assert code == 0
    assert "fake-survey" in out
    assert len(calls()) == 4  # connect + pw.x probe + survey's connect + survey run

    monkeypatch.setenv("FAKE_SSH_RC", "255")
    code, _, err = run(capsys, "cluster", "connect", "lab")
    assert code == 1
    assert "ssh to cluster.example failed" in err


def test_cluster_install_logs_and_passes_offline(
    capsys, isolated_config, tmp_path, monkeypatch
) -> None:
    from pwgui.errors import RemoteError

    bin_dir, log = _fake_ssh(tmp_path)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_SSH_LOG", str(log))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.delenv("FAKE_SSH_RC", raising=False)
    assert run(capsys, "cluster", "add", "lab", "--host", "cluster.example")[0] == 0

    calls: list[tuple[str, bool, str]] = []

    def fake_install(profile, connection, *, offline=False, on_log=None, **kwargs):
        calls.append((profile.name, offline, type(connection).__name__))
        assert on_log is not None
        on_log("installing PWGui runtime 123456789abc")
        on_log("installed PWGui runtime 123456789abc")
        return None

    monkeypatch.setattr("pwgui.core.remote.runtime.install_runtime", fake_install)
    code, out, _ = run(capsys, "cluster", "install", "lab", "--offline")
    assert code == 0
    assert "installing PWGui runtime 123456789abc" in out
    assert "installed PWGui runtime 123456789abc" in out
    assert calls == [("lab", True, "Connection")]

    code, _, _ = run(capsys, "cluster", "install", "lab")
    assert code == 0
    assert calls[-1] == ("lab", False, "Connection")

    def failing_install(profile, connection, **kwargs):
        raise RemoteError("pip failed")

    monkeypatch.setattr("pwgui.core.remote.runtime.install_runtime", failing_install)
    code, _, err = run(capsys, "cluster", "install", "lab")
    assert code == 1
    assert "pip failed" in err
