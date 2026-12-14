# SPDX-License-Identifier: GPL-3.0-or-later
import os
import shutil
from pathlib import Path

import pytest

from pwgui.core.qe.version import detect_qe_version, parse_banner, parse_version


@pytest.mark.parametrize(
    ("text", "expected"),
    [("7.5", (7, 5)), ("7.3.1", (7, 3, 1)), ("7.4MaX", (7, 4)), ("6.8-rc1", (6, 8)), ("x", ())],
)
def test_parse_version(text, expected) -> None:
    assert parse_version(text) == expected


@pytest.mark.parametrize(
    ("fixture", "program", "version", "parallel", "commit"),
    [
        ("pw-7.5-mpi-git.txt", "PWSCF", "7.5", "MPI", "9b013571fb6469977e762c8cbefb690ff7638daf"),
        ("pw-7.3.1-serial.txt", "PWSCF", "7.3.1", "serial", None),
        ("ph-7.4MaX-hybrid.txt", "PHONON", "7.4MaX", "MPI & OpenMP", None),
    ],
)
def test_parse_banner(data_dir, fixture, program, version, parallel, commit) -> None:
    text = (data_dir / "qe" / "banners" / fixture).read_text()
    info = parse_banner(text, Path("/x/pw.x"))
    assert info is not None
    assert (info.program, info.version, info.parallel, info.git_commit) == (
        program,
        version,
        parallel,
        commit,
    )


def test_no_banner() -> None:
    assert parse_banner("bash: pw.x: command not found", Path("pw.x")) is None


def test_at_least() -> None:
    info = parse_banner(" Program PWSCF v.7.2 starts on", Path("pw.x"))
    assert info is not None
    assert info.at_least(7, 1)
    assert not info.at_least(7, 3)


def _fake_exe(tmp_path: Path, script: str) -> Path:
    exe = tmp_path / "fake-pw.x"
    exe.write_text("#!/bin/sh\n" + script)
    exe.chmod(0o755)
    return exe


def test_detect_runs_in_temp_dir_and_leaves_no_files(tmp_path, monkeypatch) -> None:
    exe = _fake_exe(
        tmp_path,
        'echo "     Program PWSCF v.7.5 starts on"; echo "     Serial version";'
        " touch CRASH input_tmp.in; exit 1\n",
    )
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    info = detect_qe_version(exe)
    assert info is not None
    assert info.describe() == "PWSCF 7.5, serial"
    assert list(work.iterdir()) == []


def test_detect_missing_or_silent(tmp_path) -> None:
    assert detect_qe_version(tmp_path / "missing") is None
    assert detect_qe_version(_fake_exe(tmp_path, "exit 0\n")) is None


def test_detect_timeout(tmp_path) -> None:
    exe = _fake_exe(tmp_path, 'echo "Program PWSCF v.7.5 starts on"; sleep 5\n')
    info = detect_qe_version(exe, timeout=0.5)
    assert info is None or info.version == "7.5"  # partial output may or may not be captured


@pytest.mark.qe
def test_detect_real_pw_x() -> None:
    found = os.environ.get("PWGUI_TEST_PW_X") or shutil.which("pw.x")
    if not found:
        pytest.skip("pw.x not available")
    info = detect_qe_version(Path(found))
    assert info is not None
    assert info.program == "PWSCF"
    assert info.at_least(6)
