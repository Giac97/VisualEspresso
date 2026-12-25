# SPDX-License-Identifier: GPL-3.0-or-later
"""The installer's own files (M8 WP2): the bundle's description, the uninstaller and the licences.
The installer itself is built and tried by ``packaging/test_installer.sh``."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from pwgui.core.codes.registry import CODES

PACKAGING = Path(__file__).parents[2] / "packaging"
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="the Linux installer")


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, PACKAGING / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_bundle_names_every_code() -> None:
    data = tomllib.loads((PACKAGING / "bundle.toml").read_text())
    assert data["format"] == 1
    assert {"qe", *data["codes"]} == set(CODES)
    for table in (data["qe"], *data["codes"].values()):
        assert not Path(table["bin_dir"]).is_absolute()


def test_construct_file() -> None:
    build = load("build_installer")
    content = build.construct({"/x/pwgui.whl": "share/pwgui/pwgui.whl"})
    assert content["version"] == build.version()
    assert any(s.startswith("qe=7.6=mpi_openmpi") for s in content["specs"])
    assert not any("yambo" in s for s in content["specs"])  # another Open MPI
    assert content["initialize_conda"] is False  # leaves the user's shell alone
    assert content["extra_files"] == [{"/x/pwgui.whl": "share/pwgui/pwgui.whl"}]


@pytest.fixture
def installed(tmp_path, monkeypatch) -> Path:
    prefix = tmp_path / "my PWGui"  # with a space
    (prefix / "share" / "pwgui").mkdir(parents=True)
    (prefix / "share" / "pwgui" / "bundle.toml").write_text("format = 1\n")
    (prefix / "conda-meta").mkdir()
    (prefix / "bin").mkdir()
    shutil.copy(PACKAGING / "linux" / "uninstall.sh", prefix)
    apps = tmp_path / "data" / "applications"
    apps.mkdir(parents=True)
    (apps / "pwgui.desktop").write_text(f'[Desktop Entry]\nExec="{prefix}/bin/pwgui-gui"\n')
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    return prefix


def uninstall(prefix: Path, *args: str, answer: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["sh", str(prefix / "uninstall.sh"), *args],
        input=answer,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_uninstall_removes_the_installation_and_its_entry(installed, tmp_path) -> None:
    assert uninstall(installed, answer="y\n").returncode == 0
    assert not installed.exists()
    assert not (tmp_path / "data/applications/pwgui.desktop").exists()


def test_uninstall_asks_first(installed) -> None:
    for answer in ("n\n", "\n", ""):
        done = uninstall(installed, answer=answer)
        assert "Nothing was removed" in done.stdout
        assert installed.is_dir()


@pytest.mark.parametrize("missing", ["share/pwgui/bundle.toml", "conda-meta"])
def test_uninstall_refuses_any_other_folder(installed, missing) -> None:
    path = installed / missing
    path.rmdir() if path.is_dir() else path.unlink()
    done = uninstall(installed, "--yes")
    assert done.returncode == 1
    assert "nothing was removed" in done.stderr
    assert installed.is_dir()


def test_uninstall_waits_for_running_calculations(installed) -> None:
    program = installed / "bin" / "pw.x"
    shutil.copy(shutil.which("sleep"), program)
    with subprocess.Popen([program, "30"]) as process:
        try:
            done = uninstall(installed, "--yes")
        finally:
            process.terminate()
    assert done.returncode == 1
    assert str(process.pid) in done.stderr
    assert installed.is_dir()


def test_uninstall_keeps_the_entry_of_another_installation(installed, tmp_path) -> None:
    entry = tmp_path / "data/applications/pwgui.desktop"
    entry.write_text('[Desktop Entry]\nExec="/opt/PWGui/bin/pwgui-gui"\n')
    assert uninstall(installed, "--yes").returncode == 0
    assert entry.is_file()


def test_licences_are_kept(tmp_path) -> None:
    info = tmp_path / "pkgs" / "qe-7.6-h1" / "info"
    (info / "licenses").mkdir(parents=True)
    (info / "licenses" / "License").write_text("GPL")
    (info / "recipe").mkdir()
    (info / "recipe" / "meta.yaml").write_text("source:\n  url: https://example.org/qe.tar.gz\n")
    (info / "index.json").write_text(json.dumps({"name": "qe", "version": "7.6", "license": "GPL"}))
    share = tmp_path / "share" / "pwgui"
    share.mkdir(parents=True)
    (share / "THIRD-PARTY-extra.txt").write_text("Environ 3.1.1: GPL\n")
    assert load("collect_licenses").main(tmp_path) == 0
    assert (share / "licenses" / "qe-7.6" / "License").read_text() == "GPL"
    text = (share / "THIRD-PARTY.txt").read_text()
    assert "qe 7.6: GPL\n    https://example.org/qe.tar.gz" in text
    assert "Environ 3.1.1: GPL" in text
    assert os.listdir(share) != []
