# SPDX-License-Identifier: GPL-3.0-or-later
"""Detached runs: supervisor, job.json, attach, cancel, interruption (fake pw.x, no QE)."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.run.jobfile import (
    JOB_FILE,
    process_alive,
    process_start,
    read_job,
    write_job,
)
from pwgui.core.run.local import LocalJob, RunSpec, attach, collect, run_pw, submit
from pwgui.core.structure.model import Structure

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX only")

DATA = Path(__file__).parents[2] / "data"


@pytest.fixture
def calc() -> PwCalculation:
    lib = PseudoLibrary([DATA / "pseudos"])
    lib.refresh()
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    return PwCalculation.default_scf(s, {"Si": lib.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")})


@pytest.fixture
def cfg(fake_qe) -> Config:
    return Config(qe_bin_dir=fake_qe)


def wait_for(predicate, timeout=10.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached in time")
        time.sleep(0.05)


def running(job: LocalJob) -> bool:
    return job.status() == "running"


def test_submit_returns_at_once_and_finishes(calc, cfg, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE", "sleep")
    monkeypatch.setenv("PWGUI_FAKE_SLEEP", "1")
    start = time.monotonic()
    job = submit(calc, tmp_path / "w", cfg, name="Si test")
    assert time.monotonic() - start < 1.0
    assert job.status() in ("submitted", "running")
    wait_for(lambda: running(job))
    info = job.info()
    assert info["format"] == 1
    assert info["name"] == "Si test"
    assert info["host"]
    assert process_alive(info["supervisor_pid"], info["supervisor_start"])
    assert "env" not in info  # the environment is not written into the work directory
    assert job.targets() is not None
    assert job.targets().calculation == "scf"
    assert job.wait(timeout_s=10) == "done"
    result = job.result()
    assert result.ok
    assert result.xml_path is not None
    assert result.elapsed_s >= 1.0
    outcome = collect(result)
    assert outcome.results is not None
    assert outcome.diagnoses == ()


def test_survives_the_submitting_process(calc, cfg, tmp_path) -> None:
    """A process submits and exits at once; the run goes on and is found again with attach()."""
    workdir = tmp_path / "w"
    script = f"""
import sys
from pathlib import Path
from ase.build import bulk
from pwgui.config import Config
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.run.local import submit
from pwgui.core.structure.model import Structure
lib = PseudoLibrary([Path({str(DATA / "pseudos")!r})]); lib.refresh()
s = Structure.from_ase(bulk("Si", "diamond", a=5.431))
calc = PwCalculation.default_scf(s, {{"Si": lib.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")}})
submit(calc, Path({str(workdir)!r}), Config(qe_bin_dir=Path({str(cfg.qe_bin_dir)!r})))
"""
    env = dict(os.environ, PWGUI_FAKE="sleep", PWGUI_FAKE_SLEEP="1")
    subprocess.run([sys.executable, "-c", script], env=env, check=True, timeout=60)
    job = attach(workdir)
    assert job is not None
    assert job.status() in ("submitted", "running")
    assert job.wait(timeout_s=15) == "done"
    assert job.result().ok


def test_cancel_stops_the_process_group(calc, cfg, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE", "sleep")
    job = submit(calc, tmp_path / "w", cfg)
    wait_for(lambda: running(job))
    info = job.info()
    job.cancel()
    assert job.wait(timeout_s=10) == "cancelled"
    assert not process_alive(info["pid"], info["pw_start"])
    assert job.result().status == "cancelled"
    job.cancel()  # a final job: nothing to do


def test_cancel_before_the_run_starts(calc, cfg, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE", "sleep")
    job = submit(calc, tmp_path / "w", cfg)
    job.cancel()
    assert job.wait(timeout_s=10) == "cancelled"


def test_timeout(calc, cfg, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE", "sleep")
    job = submit(calc, tmp_path / "w", cfg, RunSpec(timeout_s=0.5))
    assert job.wait(timeout_s=10) == "timeout"
    assert job.result().summary().startswith("stopped after")


def test_killed_supervisor_is_interrupted(calc, cfg, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE", "sleep")
    job = submit(calc, tmp_path / "w", cfg)
    wait_for(lambda: running(job))
    info = job.info()
    os.kill(info["supervisor_pid"], signal.SIGKILL)
    wait_for(lambda: job.status() == "interrupted")  # our own child: reaped by status()
    again = attach(tmp_path / "w")
    assert again.status() == "interrupted"  # a fresh process sees it too
    result = again.result()
    assert result.status == "interrupted"
    assert any("supervisor stopped" in n for n in result.notes)
    # pw.x was orphaned and still runs: cancel() stops its process group directly
    assert process_alive(info["pid"], info["pw_start"])
    again.cancel()
    wait_for(lambda: not process_alive(info["pid"], info["pw_start"]))


def test_reused_pid_is_not_ours(tmp_path) -> None:
    """A live process with the recorded PID but another start time is not our supervisor."""
    me = os.getpid()
    data = {"format": 1, "state": "running", "host": os.uname().nodename, "submitted": 0}
    write_job(tmp_path, {**data, "supervisor_pid": me, "supervisor_start": "someone else"})
    assert attach(tmp_path).status() == "interrupted"
    write_job(tmp_path, {**data, "supervisor_pid": me, "supervisor_start": process_start(me)})
    assert attach(tmp_path).status() == "running"
    # on another machine only its own supervisor knows: trust the file
    write_job(tmp_path, {**data, "host": "elsewhere", "supervisor_pid": 1, "supervisor_start": "x"})
    assert attach(tmp_path).status() == "running"


def test_supervisor_that_never_started(tmp_path) -> None:
    write_job(tmp_path, {"format": 1, "state": "submitted", "submitted": time.time()})
    assert attach(tmp_path).status() == "submitted"  # still within the start-up grace
    write_job(tmp_path, {"format": 1, "state": "submitted", "submitted": time.time() - 3600})
    assert attach(tmp_path).status() == "interrupted"
    assert attach(tmp_path / "nothing") is None


def test_job_file_is_replaced_atomically(tmp_path) -> None:
    write_job(tmp_path, {"state": "running"})
    write_job(tmp_path, {"state": "done"})
    assert read_job(tmp_path) == {"state": "done"}
    assert [p.name for p in tmp_path.iterdir()] == [JOB_FILE]  # no temporary files left
    (tmp_path / JOB_FILE).write_text("{not json")
    assert read_job(tmp_path) is None


def test_incremental_output(tmp_path) -> None:
    write_job(tmp_path, {"state": "running"})
    job = LocalJob(tmp_path)
    out = tmp_path / "pw.out"
    out.write_text("first\nsec")
    assert job.read_output() == ["first"]
    with out.open("a") as f:
        f.write("ond\nthird")
    assert job.read_output() == ["second"]
    assert job.read_output() == []
    assert job.flush_output() == ["third"]


def test_run_pw_streams_lines_and_ctrl_c_cancels(calc, cfg, tmp_path, monkeypatch) -> None:
    lines: list[str] = []
    result = run_pw(calc, tmp_path / "a", cfg, on_line=lines.append)
    assert result.ok
    assert lines[0].strip().startswith("Program PWSCF")
    assert lines[-1].strip() == "JOB DONE."

    monkeypatch.setenv("PWGUI_FAKE", "sleep")

    def interrupt(_line: str) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_pw(calc, tmp_path / "b", cfg, on_line=interrupt)
    assert attach(tmp_path / "b").status() == "cancelled"


def test_resubmit_clears_the_old_job(calc, cfg, tmp_path, monkeypatch) -> None:
    workdir = tmp_path / "w"
    assert run_pw(calc, workdir, cfg).ok
    (workdir / "cancel").touch()
    monkeypatch.setenv("PWGUI_FAKE", "crash")
    result = run_pw(calc, workdir, cfg)
    assert result.status == "failed"
    assert json.loads((workdir / JOB_FILE).read_text())["state"] == "failed"


def test_fake_replay_mode(tmp_path, calc, cfg, monkeypatch) -> None:
    """The fake pw.x replays a recorded pw.out (for monitor tests), optionally pausing."""
    recorded = DATA / "qe" / "out" / "si-relax.out"
    monkeypatch.setenv("PWGUI_FAKE", f"replay:{recorded}")
    monkeypatch.setenv("PWGUI_FAKE_DELAY", "0")
    job = submit(calc, tmp_path / "w", cfg)
    assert job.wait(timeout_s=20) == "done"
    assert (tmp_path / "w" / "pw.out").read_bytes() == recorded.read_bytes()
    monkeypatch.setenv("PWGUI_FAKE_PAUSE_AT", "100")
    job = submit(calc, tmp_path / "p", cfg)
    out = tmp_path / "p" / "pw.out"
    wait_for(lambda: out.exists() and len(out.read_text().splitlines()) >= 100)
    time.sleep(0.3)
    assert len(out.read_text().splitlines()) == 100
    job.cancel()
    assert job.wait(timeout_s=15) == "cancelled"
