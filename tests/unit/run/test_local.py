# SPDX-License-Identifier: GPL-3.0-or-later
"""Local runner with fake pw.x / mpirun scripts (no QE needed)."""

import shutil
import sys
import threading
import time
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.results import read_pw_xml
from pwgui.core.run.local import (
    RunSpec,
    _first_error_line,
    build_command,
    run_pw,
    xml_path_for,
)
from pwgui.core.structure.model import Structure
from pwgui.errors import RunError, ValidationError

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")

DATA = Path(__file__).parents[2] / "data"


@pytest.fixture
def calc() -> PwCalculation:
    lib = PseudoLibrary([DATA / "pseudos"])
    lib.refresh()
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    return PwCalculation.default_scf(s, {"Si": lib.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")})


@pytest.fixture
def bindir(fake_qe) -> Path:
    return fake_qe


def test_build_command(bindir) -> None:
    cfg = Config(
        qe_bin_dir=bindir, mpirun=str(bindir / "mpirun"), mpirun_args=("--bind-to", "core")
    )
    assert build_command(cfg) == [str(bindir / "pw.x"), "-in", "pw.in"]
    assert build_command(cfg, spec=RunSpec(nprocs=4, npool=2)) == [
        str(bindir / "mpirun"), "--bind-to", "core", "-np", "4",
        str(bindir / "pw.x"), "-nk", "2", "-in", "pw.in",
    ]  # fmt: skip
    serial = Config(qe_bin_dir=bindir)
    assert build_command(serial, spec=RunSpec(nprocs=4, npool=2)) == [
        str(bindir / "pw.x"),
        "-in",
        "pw.in",
    ]
    with pytest.raises(RunError, match=r"pw\.x not found in"):
        build_command(Config(qe_bin_dir=bindir / "nowhere"))


def test_run_environment_puts_launcher_dir_first(tmp_path) -> None:
    from pwgui.core.run.local import run_environment

    mpi = tmp_path / "openmpi" / "bin"
    mpi.mkdir(parents=True)
    (mpi / "mpirun").write_text("#!/bin/sh\n")
    (mpi / "mpirun").chmod(0o755)
    link = tmp_path / "mpirun-link"
    link.symlink_to(mpi / "mpirun")
    base = {"PATH": f"/usr/bin:{mpi}:/bin", "OMP_NUM_THREADS": "8", "KEEP": "1"}
    env = run_environment(Config(mpirun=str(mpi / "mpirun")), RunSpec(nprocs=2), base)
    assert env["PATH"] == f"{mpi}:/usr/bin:/bin"  # moved to the front, not duplicated
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["KEEP"] == "1"
    linked = run_environment(Config(mpirun=str(link)), RunSpec(nprocs=2), {"PATH": "/usr/bin"})
    assert linked["PATH"] == f"{tmp_path}:{mpi}:/usr/bin"  # the link's and the real directory
    serial = run_environment(Config(mpirun=str(mpi / "mpirun")), RunSpec(nprocs=1), base)
    assert serial["PATH"] == base["PATH"]  # no launcher, PATH untouched
    by_name = run_environment(
        Config(mpirun="mpirun"), RunSpec(nprocs=2), {"PATH": f"/usr/bin:{mpi}"}
    )
    assert by_name["PATH"] == f"{mpi}:/usr/bin"


def test_run_spec_validation() -> None:
    with pytest.raises(RunError, match="at least 1"):
        RunSpec(nprocs=0)
    with pytest.raises(RunError, match="between 1 and the number of MPI processes"):
        RunSpec(nprocs=2, npool=4)


def test_successful_run(bindir, calc, tmp_path, monkeypatch) -> None:
    other = tmp_path / "other-mpi"
    other.mkdir()
    (other / "prterun").write_text("#!/bin/sh\nexit 0\n")  # a mismatched prterun on PATH
    (other / "prterun").chmod(0o755)
    monkeypatch.setenv("PATH", f"{other}:/usr/bin:/bin")
    cfg = Config(qe_bin_dir=bindir, mpirun=str(bindir / "mpirun"))
    lines: list[str] = []
    work = tmp_path / "work"
    result = run_pw(calc, work, cfg, RunSpec(nprocs=2, omp_threads=3), on_line=lines.append)
    assert result.ok, result.summary()
    assert result.status == "done"
    assert (work / "pw.in").read_text() == calc.to_text()
    assert "JOB DONE." in result.stdout_path.read_text()
    assert lines[-1] == "     JOB DONE."
    assert (work / "args.txt").read_text() == "args: -in pw.in\nomp: 3\n"
    assert (work / "mpirun.txt").read_text().startswith("mpirun: -np 2 ")
    # the launcher finds the prterun next to it, not another one on PATH (regression: Fedora's
    # Open MPI 5 mpirun searches PATH for prterun, which fails when its directory isn't there)
    assert (work / "prterun.txt").read_text().strip() == str(bindir / "prterun")
    assert result.xml_path == xml_path_for(calc, work)
    assert read_pw_xml(result.xml_path).converged
    assert result.summary().startswith("finished in")
    assert not result.serial_fallback


def test_serial_fallback_is_reported(bindir, calc, tmp_path) -> None:
    result = run_pw(calc, tmp_path / "w", Config(qe_bin_dir=bindir), RunSpec(nprocs=4))
    assert result.ok
    assert result.serial_fallback
    assert "ran serially" in result.notes[0]


def test_crash_is_a_failed_result(bindir, calc, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE", "crash")
    result = run_pw(calc, tmp_path / "w", Config(qe_bin_dir=bindir))
    assert result.status == "failed"
    assert result.returncode == 1
    assert result.crash_message == "Error in routine cdiaghg (12): problems computing cholesky"
    assert result.summary() == "failed: Error in routine cdiaghg (12): problems computing cholesky"
    assert result.xml_path is None


def test_launcher_error_is_reported(fake_qe, calc, tmp_path, monkeypatch) -> None:
    """Regression: the launcher's own error (in pw.err) must reach the user, not just
    "exit code 1"."""
    lonely = tmp_path / "mpi" / "bin"
    lonely.mkdir(parents=True)
    shutil.copy(fake_qe / "mpirun", lonely / "mpirun")  # no prterun next to it
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(lonely / "mpirun"))
    result = run_pw(calc, tmp_path / "w", cfg, RunSpec(nprocs=2))
    assert result.status == "failed"
    assert result.summary() == (
        "failed: Open MPI's mpirun command was unable to find an underlying prterun"
    )


def test_missing_job_done_is_failed(bindir, calc, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE", "nodone")
    result = run_pw(calc, tmp_path / "w", Config(qe_bin_dir=bindir))
    assert result.status == "failed"
    assert "no 'JOB DONE'" in result.summary()


def test_stale_crash_file_is_removed(bindir, calc, tmp_path) -> None:
    work = tmp_path / "w"
    work.mkdir()
    (work / "CRASH").write_text("old")
    assert run_pw(calc, work, Config(qe_bin_dir=bindir)).ok


def test_cancel_and_timeout(bindir, calc, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE", "sleep")
    cfg = Config(qe_bin_dir=bindir)
    cancel = threading.Event()
    threading.Timer(0.3, cancel.set).start()
    start = time.monotonic()
    result = run_pw(calc, tmp_path / "a", cfg, cancel=cancel)
    assert result.status == "cancelled"
    assert time.monotonic() - start < 10
    result = run_pw(calc, tmp_path / "b", cfg, RunSpec(timeout_s=0.3))
    assert result.status == "timeout"
    assert "time limit" in result.summary()


def test_refuses_invalid_input(bindir, calc, tmp_path) -> None:
    broken = calc.__class__(calc.structure, {}, calc.kpoints, calc.parameters)
    with pytest.raises(ValidationError):
        run_pw(broken, tmp_path / "w", Config(qe_bin_dir=bindir))
    assert not (tmp_path / "w").exists()


def test_unstartable_executable(tmp_path, calc) -> None:
    d = tmp_path / "bin"
    d.mkdir()
    exe = d / "pw.x"
    exe.write_text("not a program")
    exe.chmod(0o755)
    with pytest.raises(RunError, match="Cannot start"):
        run_pw(calc, tmp_path / "w", Config(qe_bin_dir=d))


def test_no_leftovers_outside_workdir(bindir, calc, tmp_path) -> None:
    before = set(Path.cwd().iterdir())
    run_pw(calc, tmp_path / "w", Config(qe_bin_dir=bindir))
    assert set(Path.cwd().iterdir()) == before


def test_a_python_traceback_is_summed_up_by_its_last_line() -> None:
    """btp2 prints a harmless notice before it, which said nothing about the failure."""
    text = (
        "you can install pyfftw to get better FFT performance\n"
        "Traceback (most recent call last):\n"
        '  File "/x/bin/btp2", line 11, in <module>\n'
        "    sys.exit(btp2_main())\n"
        "ValueError: inconsistent sets of k points\n"
    )
    assert _first_error_line(text) == "ValueError: inconsistent sets of k points"
    assert _first_error_line("a notice\nmore\n") == "a notice"
