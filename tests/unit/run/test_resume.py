# SPDX-License-Identifier: GPL-3.0-or-later
"""Resuming stopped workflows (M6 WP2): finished steps are kept, ph.x recovers."""

import json
import sys
import time
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe import phonon
from pwgui.core.qe.options import CalcOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.jobfile import read_job
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import (
    check_workflow,
    earlier_outputs,
    plan_resume,
    resume_workflow,
    submit_workflow,
)
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.recipes import plan_workflow
from pwgui.errors import RunError

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")

DATA = Path(__file__).parents[2] / "data"


@pytest.fixture
def cfg(fake_qe) -> Config:
    return Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))


def workflow(properties, **options):
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    options.setdefault("occupations", "fixed")
    pseudos = {"Si": library.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")}
    return plan_workflow(build_pw(s, pseudos, CalcOptions(**options)), properties)


def wait_for(predicate, timeout=20.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


def test_ph_continues_after_a_stop(cfg, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_HOLD", "ph.x")
    wd = tmp_path / "wf"
    job = submit_workflow(workflow(["phonons"]), wd, cfg, RunSpec(nprocs=2))
    ph_out = wd / "steps" / "ph" / "ph.out"
    wait_for(lambda: ph_out.exists() and "Representation #" in ph_out.read_text())
    assert job.long_step_progress() == "q-point 1 of 3, representation 2 of 2"
    with pytest.raises(RunError, match="still running"):
        resume_workflow(wd, cfg)
    job.cancel()
    assert job.wait(timeout_s=20) == "cancelled"
    scf_started = read_job(wd)["steps"]["scf"]["started"]

    monkeypatch.delenv("PWGUI_FAKE_HOLD")
    again = resume_workflow(wd, cfg)
    assert again.wait(timeout_s=30) == "done"
    record = read_job(wd)
    assert record["steps"]["scf"]["started"] == scf_started  # not run again
    assert record["resumes"] == 1
    assert "recover = .true." in (wd / "steps" / "ph" / "ph.in").read_text()
    assert [p.name for p in earlier_outputs(ph_out)] == ["ph.1.out"]
    assert "Representation #" in (wd / "steps" / "ph" / "ph.1.out").read_text()
    saved = wd / "steps" / "scf" / "out" / "_ph0" / "pwgui.phsave"
    assert (saved / "dynmat.1.1.xml").exists()
    assert not (saved / "dynmat.1.2.xml").exists()  # cut off: computed again
    _, check = check_workflow(wd)
    assert check is not None
    assert set(check.steps.values()) == {"done"}
    with pytest.raises(RunError, match="has finished"):
        resume_workflow(wd, cfg)


def test_a_failed_step_and_those_skipped_run_again(cfg, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "nscf")
    wd = tmp_path / "wf"
    job = submit_workflow(workflow(["bands", "dos"]), wd, cfg, RunSpec())
    assert job.wait(timeout_s=30) == "failed"
    assert job.step_states()["dos"] == "skipped"
    assert (wd / "steps" / "nscf" / "CRASH").exists()
    monkeypatch.delenv("PWGUI_FAKE_FAIL")
    again = resume_workflow(wd, cfg, timeout_s=500)
    assert again.wait(timeout_s=30) == "done"  # the old CRASH file does not count
    record = read_job(wd)
    assert record["timeout_s"] == 500
    assert "error" not in record["steps"]["dos"]


def test_steps_after_a_finished_relaxation_use_its_structure(cfg, tmp_path, monkeypatch) -> None:
    wf = workflow(["bands"], calculation="relax")
    submit_workflow(wf, tmp_path / "whole", cfg, RunSpec()).wait(timeout_s=30)
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "scf")
    wd = tmp_path / "wf"
    job = submit_workflow(wf, wd, cfg, RunSpec())
    assert job.wait(timeout_s=30) == "failed"
    assert job.step_states()["relax"] == "done"
    monkeypatch.delenv("PWGUI_FAKE_FAIL")
    (wd / "steps" / "scf" / "pw.in").unlink()
    assert resume_workflow(wd, cfg).wait(timeout_s=30) == "done"
    for step in ("scf", "bands"):
        whole = (tmp_path / "whole" / "steps" / step / "pw.in").read_text()
        assert (wd / "steps" / step / "pw.in").read_text() == whole


def test_plan_resume_changes_nothing_itself(cfg, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "ph.x")
    wd = tmp_path / "wf"
    job = submit_workflow(workflow(["phonons"]), wd, cfg, RunSpec())
    assert job.wait(timeout_s=30) == "failed"
    before = read_job(wd)
    record, renames = plan_resume(job)
    assert read_job(wd) == before
    assert ("steps/ph/ph.out", "steps/ph/ph.1.out") in renames
    assert "supervisor_pid" not in record
    assert record["steps"]["ph"]["resumed"] is True
    assert "resumed" not in record["steps"]["q2r"]  # it never started


def test_recovery_needs_readable_files(tmp_path) -> None:
    saved = tmp_path / "_ph0" / "pwgui.phsave"
    saved.mkdir(parents=True)
    assert not phonon.can_recover(tmp_path, "pwgui")
    for name in ("control_ph.xml", "status_run.xml", "patterns.1.xml"):
        (saved / name).write_text("<a/>")
    (saved / "dynmat.1.1.xml").write_text("<a")
    assert phonon.can_recover(tmp_path, "pwgui")
    (saved / "patterns.1.xml").write_text("<a")
    assert not phonon.can_recover(tmp_path, "pwgui")


def test_progress_after_a_resume_counts_from_the_first_list() -> None:
    parser = phonon.PhOutParser()
    text = """
     Dynamical matrices for ( 2, 2, 2)  uniform grid of q-points
     (   3 q-points):
       N         xq(1)         xq(2)         xq(3)
       1   0.000000000   0.000000000   0.000000000
       2  -0.353553391  -0.353553391   0.353553391
       3  -0.707106781   0.000000000   0.000000000

     Calculation of q =    0.0000000   0.0000000   0.0000000
"""
    for line in text.splitlines():
        parser.feed(line)
    assert parser.progress is not None
    assert parser.progress.text() == "q-point 1 of 3"
    # the resumed run starts at the last q-point
    parser.feed("     Calculation of q =   -0.7071068   0.0000000   0.0000000")
    parser.feed("     There are    3 irreducible representations")
    parser.feed("     Representation #   1 modes #   1   2")
    assert parser.progress.text() == "q-point 3 of 3, representation 1 of 3"


def test_unknown_job(cfg, tmp_path) -> None:
    with pytest.raises(RunError, match="No workflow"):
        resume_workflow(tmp_path, cfg)
    (tmp_path / "job.json").write_text(json.dumps({"format": 1, "state": "done"}))
    with pytest.raises(RunError, match="No workflow"):
        resume_workflow(tmp_path, cfg)
