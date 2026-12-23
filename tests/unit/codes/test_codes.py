# SPDX-License-Identifier: GPL-3.0-or-later
"""The code registry (M5 WP6): Config keys, finding programs, versions, run conventions."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from pwgui.config import Config
from pwgui.core.codes.detect import (
    code_status,
    codes_status,
    missing_message,
    missing_programs,
    probe_version,
)
from pwgui.core.codes.registry import CODES, PROGRAMS, CodeError, code, code_of, program
from pwgui.core.run.jobfile import final_state
from pwgui.core.run.local import RunSpec, build_command
from pwgui.errors import ConfigError, RunError


def executable(path: Path, text: str = "exit 0\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + text)
    path.chmod(0o755)
    return path


def test_every_code_has_a_config_key(isolated_config) -> None:
    for c in CODES.values():
        assert hasattr(Config(), c.config_attr), c.name
        assert Config().get(c.config_key) == ""
    cfg = Config.load_file().with_value("codes.wannier90.bin_dir", "/opt/w90")
    cfg.save()
    text = cfg.source.read_text()
    assert '[codes.wannier90]\nbin_dir = "/opt/w90"' in text
    assert Config.load_file().bin_dir("wannier90") == Path("/opt/w90")
    with pytest.raises(ConfigError, match="Unknown code"):
        Config().bin_dir("vasp")


def test_programs_belong_to_declared_codes() -> None:
    for exe, rules in PROGRAMS.items():
        assert exe in CODES[rules.code].executables or rules.code == "qe", exe
        assert code_of(exe).name == rules.code
    assert code_of("ph.x").name == "qe"  # other QE programs
    with pytest.raises(CodeError):
        code_of("vasp_std")
    with pytest.raises(CodeError, match="does not know how to run"):
        program("postw90.x")  # found, but no step runs it
    with pytest.raises(CodeError, match="Unknown code"):
        code("vasp")


def test_every_program_pwgui_writes_inputs_for_can_run() -> None:
    from pwgui.core.qe.post import POST_PROGRAMS
    from pwgui.core.workflow.model import PROGRAMS as STEP_PROGRAMS

    for name in POST_PROGRAMS:
        assert program(f"{name}.x").code == "qe"
    for exe in STEP_PROGRAMS.values():
        assert program(exe).executable == exe


def test_finding_programs(tmp_path, monkeypatch) -> None:
    qe, w90, path_dir = tmp_path / "qe", tmp_path / "w90", tmp_path / "path"
    executable(qe / "pw.x")
    monkeypatch.setenv("PATH", str(path_dir))
    executable(path_dir / "wannier90.x")
    executable(path_dir / "postw90.x")
    # no directory for Wannier90: QE's directory first, then PATH
    cfg = Config(qe_bin_dir=qe)
    assert cfg.find_executable("wannier90.x") == path_dir / "wannier90.x"
    executable(qe / "wannier90.x")
    assert cfg.find_executable("wannier90.x") == qe / "wannier90.x"
    # its own directory is authoritative
    cfg = Config(qe_bin_dir=qe, wannier90_bin_dir=w90)
    assert cfg.find_executable("wannier90.x") is None
    executable(w90 / "wannier90.x")
    assert cfg.find_executable("wannier90.x") == w90 / "wannier90.x"
    status = code_status(cfg, "wannier90")
    assert not status.found
    assert status.missing == ("postw90.x",)
    assert status.bin_dir == w90
    # QE's directory stays authoritative for QE programs
    assert cfg.find_executable("dos.x") is None
    message = missing_message(cfg, "postw90.x")
    assert f"in {w90} (codes.wannier90.bin_dir)" in message
    assert "conda install -c conda-forge wannier90" in message
    assert "pwgui config set codes.wannier90.bin_dir DIR" in message
    assert set(missing_programs(cfg, ["pw.x", "dos.x", "dos.x", "postw90.x"])) == {
        "dos.x",
        "postw90.x",
    }
    assert [s.code.name for s in codes_status(cfg)] == list(CODES)


def test_versions(fake_qe, tmp_path) -> None:
    w90 = probe_version("wannier90", fake_qe / "wannier90.x")
    assert w90 is not None
    assert (w90.version, w90.detail) == ("3.1.0", "Wannier90 3.1.0")
    qe = probe_version("qe", fake_qe / "pw.x")  # the fake pw.x prints no banner
    assert qe is None or qe.code == "qe"
    bader = probe_version("bader", fake_qe / "bader")  # not probed yet (WP9)
    assert bader is not None
    assert bader.version is None
    odd = executable(tmp_path / "w90" / "wannier90.x", "echo 'something else'\n")
    result = probe_version("wannier90", odd)
    assert result is not None
    assert result.version is None
    assert "not recognised" in result.detail
    assert probe_version("wannier90", tmp_path / "missing") is None


@pytest.mark.skipif(shutil.which("wannier90.x") is None, reason="needs wannier90.x")
def test_real_wannier90_version_probe() -> None:
    found = shutil.which("wannier90.x")
    assert found is not None
    result = probe_version("wannier90", Path(found))
    assert result is not None
    assert result.version is not None
    assert result.version[0].isdigit()


def test_commands_follow_each_programs_convention(fake_qe) -> None:
    cfg = Config(qe_bin_dir=fake_qe, mpirun="mpirun")
    spec = RunSpec(nprocs=4, npool=2, extra_args=("-ndiag", "1"))
    assert build_command(cfg, "dos.x", spec, "dos.in") == [
        "mpirun", "-np", "4", str(fake_qe / "dos.x"), "-nk", "2", "-ndiag", "1", "-in", "dos.in"
    ]  # fmt: skip
    # Wannier90: serial, no pools, no QE options, input by its arguments
    assert build_command(cfg, "wannier90.x", spec, "pwgui.win", ["-pp", "pwgui"]) == [
        str(fake_qe / "wannier90.x"),
        "-pp",
        "pwgui",
    ]
    with pytest.raises(RunError, match=r"does not know how to run postw90\.x"):
        build_command(cfg, "postw90.x", spec)
    with pytest.raises(RunError, match=r"hp\.x not found in .*qe\.bin_dir"):
        build_command(Config(qe_bin_dir=fake_qe.parent), "hp.x", spec)


def test_success_follows_each_programs_convention(fake_qe, tmp_path) -> None:
    def run(name: str, *args: str, fail: str = "") -> str:
        d = tmp_path / name
        d.mkdir()
        (d / "pwgui.win").write_text("num_wann = 4\n")
        for ext in ("mmn", "amn", "eig"):
            (d / f"pwgui.{ext}").write_text("")
        env = {**os.environ, "PWGUI_FAKE_FAIL": fail}
        with (d / "w.out").open("wb") as out:
            rc = subprocess.run(
                [str(fake_qe / "wannier90.x"), *args], cwd=d, stdout=out, env=env, check=False
            ).returncode
        return final_state(d, rc, "w.out", "wannier90.x")

    assert run("ok", "pwgui") == "done"
    assert run("error", "pwgui", fail="wannier90.x") == "failed"  # exit 0, no "All done"
    assert run("no-input", "other") == "failed"
    # `wannier90.x -pp` has its own marker: the .nnkp file is written
    assert run("pp", "-pp", "pwgui") == "failed"  # no "All done" in its log
    pp = tmp_path / "pp"
    assert final_state(pp, 0, "w.out", "wannier90.x", "pwgui.nnkp written") == "done"
    werr = tmp_path / "werr"
    werr.mkdir()
    (werr / "pwgui.wout").write_text(" All done: wannier90 exiting\n")
    (werr / "pwgui.node_00001.werr").write_text(" error on rank 1\n")
    assert final_state(werr, 0, "w.out", "wannier90.x") == "failed"
    # QE: JOB DONE on stdout and no CRASH
    qe = tmp_path / "qe"
    qe.mkdir()
    (qe / "dos.out").write_text("     JOB DONE.\n")
    assert final_state(qe, 0, "dos.out", "dos.x") == "done"
    assert final_state(qe, 1, "dos.out", "dos.x") == "failed"
    (qe / "CRASH").write_text("error\n")
    assert final_state(qe, 0, "dos.out", "dos.x") == "failed"
