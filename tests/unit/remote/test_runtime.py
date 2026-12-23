# SPDX-License-Identifier: GPL-3.0-or-later
"""The cluster runtime: package archive, hash, install commands and offline wheels (M4 WP2)."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shlex
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

from pwgui.core.remote import runtime
from pwgui.core.remote.profiles import ClusterProfile
from pwgui.core.remote.runtime import (
    RemoteTarget,
    build_package_archive,
    check_remote_python,
    download_wheels,
    install_runtime,
    is_installed,
    package_files,
    package_hash,
    remote_target,
    runtime_dir,
    runtime_python,
    wheel_download_argv,
)
from pwgui.core.remote.ssh import Connection
from pwgui.errors import RemoteError


def _write_tool(directory: Path, name: str, helper: Path, *, python: str) -> Path:
    script = directory / name
    script.write_text(
        f'#!/bin/sh\nexec {shlex.quote(python)} {shlex.quote(str(helper))} "$@"\n',
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def _write_script(path: Path, body: str) -> Path:
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(0o755)
    return path


def _calls(log: Path) -> list[list[str]]:
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line]


@pytest.fixture
def local_ssh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Fake ssh and rsync that execute and copy locally while recording their argv."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ssh_log = tmp_path / "ssh.log"
    rsync_log = tmp_path / "rsync.log"

    ssh_helper = tmp_path / "fake_ssh.py"
    ssh_helper.write_text(
        "import json, os, subprocess, sys\n"
        "args = sys.argv[1:]\n"
        "with open(os.environ['FAKE_SSH_LOG'], 'a', encoding='utf-8') as log:\n"
        "    log.write(json.dumps(args) + '\\n')\n"
        "if '-O' in args:\n"
        "    sys.exit(0)\n"
        "sys.exit(subprocess.call(['/bin/sh', '-c', args[-1]]))\n",
        encoding="utf-8",
    )
    rsync_helper = tmp_path / "fake_rsync.py"
    rsync_helper.write_text(
        "import json, os, shutil, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "with open(os.environ['FAKE_RSYNC_LOG'], 'a', encoding='utf-8') as log:\n"
        "    log.write(json.dumps(args) + '\\n')\n"
        "positional = []\n"
        "i = 0\n"
        "while i < len(args):\n"
        "    arg = args[i]\n"
        "    if arg == '-e':\n"
        "        i += 2\n"
        "        continue\n"
        "    if arg.startswith('-'):\n"
        "        i += 1\n"
        "        continue\n"
        "    positional.append(arg)\n"
        "    i += 1\n"
        "source, destination = positional[-2], positional[-1]\n"
        "def local(path):\n"
        "    if ':' in path:\n"
        "        return path.partition(':')[2]\n"
        "    return path\n"
        "src = local(source).rstrip('/') or '/'\n"
        "dst = local(destination).rstrip('/') or '/'\n"
        "if not os.path.exists(src):\n"
        "    raise SystemExit(1)\n"
        "if os.path.isdir(src):\n"
        "    shutil.copytree(src, dst, dirs_exist_ok=True)\n"
        "else:\n"
        "    Path(dst).parent.mkdir(parents=True, exist_ok=True)\n"
        "    shutil.copy2(src, dst)\n",
        encoding="utf-8",
    )
    _write_tool(bin_dir, "ssh", ssh_helper, python=sys.executable)
    _write_tool(bin_dir, "rsync", rsync_helper, python=sys.executable)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_SSH_LOG", str(ssh_log))
    monkeypatch.setenv("FAKE_RSYNC_LOG", str(rsync_log))
    return ssh_log, rsync_log


def test_package_files_exclude_gui_and_caches(tmp_path: Path) -> None:
    root = tmp_path / "pkg"
    for rel in [
        "__init__.py",
        "core/mod.py",
        "core/data.json",
        "core/__pycache__/mod.cpython-312.pyc",
        "core/old.pyc",
        "gui/__init__.py",
        "gui/window.py",
        "gui/resources/icon.png",
    ]:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rel, encoding="utf-8")
    assert package_files(root) == (
        Path("__init__.py"),
        Path("core/data.json"),
        Path("core/mod.py"),
    )


def test_package_hash_is_stable_and_content_addressed(tmp_path: Path) -> None:
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "a.py").write_text("a = 1\n", encoding="utf-8")
    (root / "b.py").write_text("b = 2\n", encoding="utf-8")
    first = package_hash(root)
    assert len(first) == 64
    os.utime(root / "a.py", (1_000_000, 1_000_000))
    assert package_hash(root) == first
    (root / "b.py").write_text("b = 3\n", encoding="utf-8")
    assert package_hash(root) != first


def test_package_archive_is_deterministic_and_lacks_gui(tmp_path: Path) -> None:
    root = tmp_path / "pkg"
    (root / "core").mkdir(parents=True)
    (root / "__init__.py").write_text("__version__ = '1.0'\n", encoding="utf-8")
    (root / "core" / "x.py").write_text("x = 1\n", encoding="utf-8")
    (root / "core" / "data.json").write_text("{}\n", encoding="utf-8")
    (root / "gui").mkdir()
    (root / "gui" / "window.py").write_text("qt = True\n", encoding="utf-8")
    one = build_package_archive(tmp_path / "one.tar.gz", root)
    two = build_package_archive(tmp_path / "two.tar.gz", root)
    assert one.read_bytes() == two.read_bytes()
    with tarfile.open(one, mode="r:gz") as archive:
        names = archive.getnames()
        assert names == ["pwgui/__init__.py", "pwgui/core/data.json", "pwgui/core/x.py"]
        extracted = archive.extractfile("pwgui/core/x.py")
        assert extracted is not None
        assert extracted.read() == b"x = 1\n"


def test_runtime_paths_and_shell_expressions(tmp_path: Path, local_ssh) -> None:
    profile = ClusterProfile(name="lab", host="cluster.example")
    assert runtime_dir(profile, "abc") == "~/.local/share/pwgui-remote/abc"
    assert runtime_python(profile, "abc") == "~/.local/share/pwgui-remote/abc/venv/bin/python"
    custom = ClusterProfile(name="lab", host="h", runtime_root="/scratch/pwgui-remote/")
    assert runtime_dir(custom, "abc") == "/scratch/pwgui-remote/abc"
    root = ClusterProfile(name="lab", host="h", runtime_root="/")
    assert runtime_dir(root, "abc") == "/abc"
    home = ClusterProfile(name="lab", host="h", runtime_root="~/pwgui-remote")
    assert runtime_dir(home, "abc") == "~/pwgui-remote/abc"

    ssh_log, _ = local_ssh
    env_profile = ClusterProfile(name="lab", host="h", runtime_root="$SCRATCH/pwgui-remote/")
    conn = Connection(env_profile, runtime_dir=tmp_path / "runtime")
    assert not is_installed(conn, env_profile, "abc")
    command = _calls(ssh_log)[-1][-1]
    assert '"${SCRATCH}"/pwgui-remote/abc/.installed' in command
    home_conn = Connection(home, runtime_dir=tmp_path / "runtime")
    assert not is_installed(home_conn, home, "abc")
    home_command = _calls(ssh_log)[-1][-1]
    assert '"$HOME"/pwgui-remote/abc/.installed' in home_command


def test_check_remote_python_version_and_errors(tmp_path: Path, local_ssh) -> None:
    profile = ClusterProfile(name="lab", host="cluster.example", python=sys.executable)
    conn = Connection(profile, runtime_dir=tmp_path / "runtime")
    expected = ".".join(str(v) for v in sys.version_info[:3])
    assert check_remote_python(conn, profile) == expected

    spaced = tmp_path / "py dir" / "my python"
    spaced.parent.mkdir()
    _write_script(spaced, f'exec {shlex.quote(sys.executable)} "$@"\n')
    spaced_profile = ClusterProfile(name="lab", host="h", python=str(spaced))
    spaced_conn = Connection(spaced_profile, runtime_dir=tmp_path / "runtime")
    assert check_remote_python(spaced_conn, spaced_profile) == expected

    old = _write_script(tmp_path / "old-python", 'echo "3.10.12"\nexit 1\n')
    old_profile = ClusterProfile(name="old", host="h", python=str(old))
    old_conn = Connection(old_profile, runtime_dir=tmp_path / "runtime")
    with pytest.raises(RemoteError, match="too old"):
        check_remote_python(old_conn, old_profile)

    broken = _write_script(tmp_path / "broken-python", 'echo "not found" >&2\nexit 127\n')
    broken_profile = ClusterProfile(name="broken", host="h", python=str(broken))
    broken_conn = Connection(broken_profile, runtime_dir=tmp_path / "runtime")
    with pytest.raises(RemoteError, match="could not run Python"):
        check_remote_python(broken_conn, broken_profile)

    silent = _write_script(tmp_path / "silent-python", 'echo "hello"\nexit 0\n')
    silent_profile = ClusterProfile(name="silent", host="h", python=str(silent))
    silent_conn = Connection(silent_profile, runtime_dir=tmp_path / "runtime")
    with pytest.raises(RemoteError, match="did not print a version"):
        check_remote_python(silent_conn, silent_profile)


def test_remote_target_parses_tags_and_rejects_junk(tmp_path: Path, local_ssh) -> None:
    good = _write_script(
        tmp_path / "target-py",
        "cat <<'EOF'\n"
        '{"python_version": [3, 11], "implementation": "cp", '
        '"abis": ["cp311", "none"], "platforms": ["manylinux_2_17_x86_64", "any"]}\n'
        "EOF\n",
    )
    conn = Connection(ClusterProfile(name="lab", host="h"), runtime_dir=tmp_path / "runtime")
    target = remote_target(conn, str(good))
    assert target == RemoteTarget(
        python_version=(3, 11),
        implementation="cp",
        abis=("cp311", "none"),
        platforms=("manylinux_2_17_x86_64", "any"),
    )

    junk = _write_script(tmp_path / "junk-py", 'echo "not json"\n')
    with pytest.raises(RemoteError, match="unusable wheel tags"):
        remote_target(conn, str(junk))
    empty = _write_script(
        tmp_path / "empty-py",
        'echo \'{"python_version": [3, 11], "implementation": "cp", '
        '"abis": [], "platforms": []}\'\n',
    )
    with pytest.raises(RemoteError, match="incomplete wheel tags"):
        remote_target(conn, str(empty))


def test_wheel_download_argv_and_failures(tmp_path: Path, monkeypatch) -> None:
    target = RemoteTarget(
        python_version=(3, 11),
        implementation="cp",
        abis=("cp311", "abi3"),
        platforms=("manylinux_2_17_x86_64", "any"),
    )
    argv = wheel_download_argv(
        ["numpy>=1.26", "ase"], tmp_path / "wheels", target, python="/usr/bin/python3"
    )
    assert argv == [
        "/usr/bin/python3",
        "-m",
        "pip",
        "download",
        "--only-binary=:all:",
        "--disable-pip-version-check",
        "--dest",
        str(tmp_path / "wheels"),
        "--python-version",
        "3.11",
        "--implementation",
        "cp",
        "--abi",
        "cp311",
        "--abi",
        "abi3",
        "--platform",
        "manylinux_2_17_x86_64",
        "--platform",
        "any",
        "numpy>=1.26",
        "ase",
    ]

    class Result:
        returncode = 1
        stdout = ""
        stderr = "no network"

    monkeypatch.setattr(runtime.subprocess, "run", lambda *a, **k: Result())
    with pytest.raises(RemoteError, match="Could not download wheels"):
        download_wheels(["numpy"], tmp_path / "failed", target)

    class Ok:
        returncode = 0
        stdout = ""
        stderr = ""

    monkeypatch.setattr(runtime.subprocess, "run", lambda *a, **k: Ok())
    dest = download_wheels(["numpy"], tmp_path / "ok", target)
    assert dest.is_dir()


def _make_wheel(dest: Path, name: str = "dummy_pkg", version: str = "0.1.0") -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    dist = f"{name}-{version}.dist-info"
    files = {
        f"{name}/__init__.py": "VALUE = 42\n",
        f"{dist}/METADATA": (
            f"Metadata-Version: 2.1\nName: {name.replace('_', '-')}\nVersion: {version}\n"
        ),
        f"{dist}/WHEEL": (
            "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        ),
    }
    record = []
    for rel, text in files.items():
        data = text.encode("utf-8")
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
        record.append(f"{rel},sha256={digest.decode('ascii')},{len(data)}")
    record.append(f"{dist}/RECORD,,")
    files[f"{dist}/RECORD"] = "\n".join(record) + "\n"
    path = dest / f"{name}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as wheel:
        for rel, text in files.items():
            wheel.writestr(rel, text)
    return path


def test_install_runtime_with_local_venv(tmp_path: Path, local_ssh) -> None:
    ssh_log, rsync_log = local_ssh
    remote_root = tmp_path / "cluster-home" / "pwgui-remote"
    profile = ClusterProfile(
        name="lab",
        host="cluster.example",
        python=sys.executable,
        runtime_root=str(remote_root),
    )
    conn = Connection(profile, runtime_dir=tmp_path / "runtime")
    events: list[str] = []
    result = install_runtime(profile, conn, dependencies=(), on_log=events.append)
    digest = package_hash()
    runtime_path = remote_root / digest
    assert result.installed
    assert result.digest == digest
    assert result.runtime_dir == str(runtime_path)
    assert result.python == f"{runtime_path}/venv/bin/python"
    assert result.log == tuple(events)
    assert any("installing PWGui runtime" in line for line in events)
    assert any("installed PWGui runtime" in line for line in events)
    assert (runtime_path / ".installed").is_file()
    assert Path(result.python).is_file()
    assert not (runtime_path / "pwgui.tar.gz").exists()
    installed_package = list(runtime_path.glob("venv/lib/python*/site-packages/pwgui"))
    assert len(installed_package) == 1
    assert (installed_package[0] / "__init__.py").is_file()
    assert (installed_package[0] / "core" / "remote" / "runtime.py").is_file()
    assert not (installed_package[0] / "gui").exists()

    ssh_calls = _calls(ssh_log)
    commands = [call[-1] for call in ssh_calls]
    assert commands[0].startswith("test -f ")
    assert any("-m venv --clear" in command for command in commands)
    assert any("sysconfig.get_paths" in command for command in commands)
    assert any("import pwgui; print(pwgui.__version__)" in command for command in commands)
    assert any(command.startswith("touch ") for command in commands)

    rsync_calls = _calls(rsync_log)
    assert len(rsync_calls) == 1
    upload = rsync_calls[0]
    assert upload[-1] == f"cluster.example:{runtime_path}/pwgui.tar.gz"
    ssh_command = upload[upload.index("-e") + 1]
    assert "ControlMaster=auto" in ssh_command
    assert "BatchMode=yes" in ssh_command

    assert is_installed(conn, profile)
    assert not is_installed(conn, profile, "another-hash")

    again_events: list[str] = []
    again = install_runtime(profile, conn, dependencies=(), on_log=again_events.append)
    assert not again.installed
    assert again.runtime_dir == str(runtime_path)
    assert any("already installed" in line for line in again_events)
    new_commands = [call[-1] for call in _calls(ssh_log)[len(ssh_calls) :]]
    assert not any("-m venv" in command for command in new_commands)


def test_offline_install_uploads_and_installs_wheels(
    tmp_path: Path, local_ssh, monkeypatch
) -> None:
    rsync_log = local_ssh[1]
    remote_root = tmp_path / "cluster-home" / "pwgui-remote"
    profile = ClusterProfile(
        name="lab",
        host="cluster.example",
        python=sys.executable,
        runtime_root=str(remote_root),
    )
    conn = Connection(profile, runtime_dir=tmp_path / "runtime")
    downloaded: dict[str, object] = {}

    def fake_download(deps, dest, target, *, timeout_s=0.0):
        downloaded["deps"] = tuple(deps)
        downloaded["target"] = target
        downloaded["timeout"] = timeout_s
        _make_wheel(Path(dest))
        return Path(dest)

    monkeypatch.setattr(runtime, "download_wheels", fake_download)
    events: list[str] = []
    result = install_runtime(
        profile,
        conn,
        dependencies=("dummy-pkg",),
        offline=True,
        on_log=events.append,
    )
    assert result.installed
    assert any(
        line.startswith("offline install: downloading wheels for Python ") for line in events
    )
    assert downloaded["deps"] == ("dummy-pkg",)
    target = downloaded["target"]
    assert isinstance(target, RemoteTarget)
    assert target.python_version == sys.version_info[:2]
    assert target.abis
    assert target.platforms
    runtime_path = Path(result.runtime_dir)
    assert not (runtime_path / "wheels").exists()
    wheel_uploads = [
        call for call in _calls(rsync_log) if any(arg.endswith("/wheels/") for arg in call)
    ]
    assert len(wheel_uploads) == 1
    check = runtime.subprocess.run(
        [result.python, "-c", "import dummy_pkg; print(dummy_pkg.VALUE)"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert check.returncode == 0
    assert check.stdout.strip() == "42"


def test_is_installed_is_not_answered_by_a_dead_connection() -> None:
    from pwgui.core.remote.ssh import CommandResult

    class Dead:
        def run(self, *_args, **_kw):
            return CommandResult(255, "", "Connection closed by remote host")

    profile = ClusterProfile(name="lab", host="cluster.example")
    with pytest.raises(RemoteError, match="Connection closed"):
        is_installed(Dead(), profile, "abc")  # type: ignore[arg-type]
