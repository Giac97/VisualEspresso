# SPDX-License-Identifier: GPL-3.0-or-later
"""Running a stopped workflow again with other settings (M6 WP11)."""

import dataclasses
import json
import sys
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, ScfOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.jobfile import read_job
from pwgui.core.run.local import RunSpec
from pwgui.core.run.retry import (
    archive_step,
    failures,
    prepare_retry,
    retry_lines,
    retry_workflow,
)
from pwgui.core.run.workflow import check_workflow, resume_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.recipes import plan_from_options
from pwgui.core.workflow.revise import rebuild, suggested_fix, with_setting, workflow_options
from pwgui.errors import RunError, ValidationError

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")

DATA = Path(__file__).parents[2] / "data"


@pytest.fixture
def cfg(fake_qe) -> Config:
    return Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))


def workflow(*properties):
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    options = CalcOptions(occupations="fixed", properties=properties)
    calc = build_pw(s, {"Si": library.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")}, options)
    return plan_from_options(calc, options)


def changed(job, *settings, **fields):
    old = job.workflow()
    options, notes = workflow_options(old)
    assert notes == []
    options = dataclasses.replace(options, **fields)
    for setting in settings:
        options = with_setting(options, setting)
    return plan_from_options(rebuild(old.root, options), options)


def stopped(wf, wd, cfg, monkeypatch, step, spec=None):
    monkeypatch.setenv("PWGUI_FAKE_FAIL", step)
    job = submit_workflow(wf, wd, cfg, spec or RunSpec())
    assert job.wait(timeout_s=30) == "failed"
    monkeypatch.delenv("PWGUI_FAKE_FAIL")
    return job


def test_only_what_changed_runs_again(cfg, tmp_path, monkeypatch) -> None:
    wd = tmp_path / "wf"
    job = stopped(workflow("bands", "dos"), wd, cfg, monkeypatch, "nscf")
    before = read_job(wd)
    old_input = (wd / "steps" / "nscf" / "pw.in").read_text()
    again = retry_workflow(wd, changed(job, "nscf_kspacing=0.2"), cfg, RunSpec(nprocs=2))
    assert again.wait(timeout_s=30) == "done"
    record = read_job(wd)
    for kept in ("scf", "bands"):
        assert record["steps"][kept] == before["steps"][kept]
    earlier = wd / "steps" / "nscf" / "earlier" / "1"
    assert (earlier / "pw.in").read_text() == old_input
    assert {p.name for p in earlier.iterdir()} >= {"pw.in", "pw.out", "CRASH"}
    assert not (wd / "steps" / "nscf" / "CRASH").exists()
    assert (wd / "steps" / "nscf" / "pw.in").read_text() != old_input
    assert record["nprocs"] == 2
    (retry,) = record["retries"]
    assert retry["changes"] == ["nscf_kspacing: default → 0.2", "MPI processes: 1 → 2"]
    assert retry["again"] == ["nscf", "dos"]
    assert retry_lines(record) == ["attempt 2: nscf_kspacing: default → 0.2; MPI processes: 1 → 2"]
    first = json.loads((wd / "workflow.1.json").read_text())
    assert "nscf_kspacing" not in first["steps"][2]["options"]
    _, check = check_workflow(wd)
    assert check is not None
    assert set(check.steps.values()) == {"done"}


def test_a_changed_scf_starts_everything_anew(cfg, tmp_path, monkeypatch) -> None:
    wd = tmp_path / "wf"
    job = stopped(workflow("bands"), wd, cfg, monkeypatch, "bands")
    started = read_job(wd)["steps"]["scf"]["started"]
    (wd / "steps" / "scf" / "out" / "stale").write_text("x")
    again = retry_workflow(wd, changed(job, scf=ScfOptions(mixing_beta=0.3)), cfg)
    assert again.wait(timeout_s=30) == "done"
    assert read_job(wd)["steps"]["scf"]["started"] > started
    assert "mixing_beta = 0.3" in (wd / "steps" / "scf" / "pw.in").read_text()
    assert not (wd / "steps" / "scf" / "out" / "stale").exists()
    assert (wd / "steps" / "scf" / "earlier" / "1" / "pw.out").exists()


def test_ph_recovers_only_with_the_same_mesh(cfg, tmp_path, monkeypatch) -> None:
    def ph_input(wd):
        return (wd / "steps" / "ph" / "ph.in").read_text()

    for setting, recovers in (("phonon_mixing=0.3", True), ("phonon_qspacing=0.9", False)):
        wd = tmp_path / setting
        monkeypatch.setenv("PWGUI_FAKE_HOLD", "ph.x")
        job = submit_workflow(workflow("phonons"), wd, cfg, RunSpec())
        saved = wd / "steps" / "scf" / "out" / "_ph0" / "pwgui.phsave" / "status_run.xml"
        out = wd / "steps" / "ph" / "ph.out"
        while not (saved.exists() and out.exists() and "Representation #" in out.read_text()):
            assert not job.finished
        job.cancel()
        assert job.wait(timeout_s=20) == "cancelled"
        monkeypatch.delenv("PWGUI_FAKE_HOLD")
        assert retry_workflow(wd, changed(job, setting), cfg).wait(timeout_s=30) == "done"
        assert ("recover = .true." in ph_input(wd)) is recovers
        # an output of other settings must not be read as the start of this one
        assert (wd / "steps" / "ph" / "ph.1.out").exists() is recovers
        assert (wd / "steps" / "ph" / "earlier" / "1" / "ph.out").exists() is not recovers
    assert "alpha_mix(1) = 0.3" in ph_input(tmp_path / "phonon_mixing=0.3")


def test_steps_can_be_added_and_dropped(cfg, tmp_path, monkeypatch) -> None:
    wd = tmp_path / "wf"
    job = stopped(workflow("bands", "dos"), wd, cfg, monkeypatch, "nscf")
    again = retry_workflow(wd, changed(job, properties=("bands", "elf")), cfg)
    assert again.wait(timeout_s=30) == "done"
    assert again.step_states() == {"scf": "done", "bands": "done", "elf": "done"}
    assert (wd / "steps" / "nscf" / "pw.in").exists()  # files stay


def test_a_retry_can_fail_be_resumed_and_retried(cfg, tmp_path, monkeypatch) -> None:
    wd = tmp_path / "wf"
    job = stopped(workflow("dos"), wd, cfg, monkeypatch, "nscf")
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "nscf")
    job = retry_workflow(wd, changed(job, "nscf_kspacing=0.2"), cfg)
    assert job.wait(timeout_s=30) == "failed"
    job = resume_workflow(wd, cfg)
    assert job.wait(timeout_s=30) == "failed"
    monkeypatch.delenv("PWGUI_FAKE_FAIL")
    job = retry_workflow(wd, changed(job, "nscf_kspacing=0.3"), cfg)
    assert job.wait(timeout_s=30) == "done"
    nscf = wd / "steps" / "nscf"
    assert sorted(p.name for p in (nscf / "earlier").iterdir()) == ["1", "3"]
    assert (nscf / "earlier" / "3" / "pw.2.out").exists()
    assert [r["attempt"] for r in read_job(wd)["retries"]] == [1, 3]


def test_preparing_changes_nothing(cfg, tmp_path, monkeypatch) -> None:
    wd = tmp_path / "wf"
    job = stopped(workflow("dos"), wd, cfg, monkeypatch, "nscf")
    files = {p: p.stat().st_mtime_ns for p in wd.rglob("*")}
    prepared = prepare_retry(job, changed(job, "nscf_kspacing=0.2"), RunSpec())
    assert prepared.plan.repeated == ("nscf",)
    with pytest.raises(ValidationError):  # refused before anything is moved
        retry_workflow(wd, changed(job, overrides={"system": {"occupations": "nonsense"}}), cfg)
    assert {p: p.stat().st_mtime_ns for p in wd.rglob("*")} == files


def test_running_and_finished_workflows_are_refused(cfg, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_HOLD", "bands")
    wf = workflow("bands")
    job = submit_workflow(wf, tmp_path / "wf", cfg, RunSpec())
    with pytest.raises(RunError, match="stop it first"):
        retry_workflow(tmp_path / "wf", wf, cfg)
    job.cancel()
    assert job.wait(timeout_s=20) == "cancelled"
    monkeypatch.delenv("PWGUI_FAKE_HOLD")
    assert resume_workflow(tmp_path / "wf", cfg).wait(timeout_s=30) == "done"
    with pytest.raises(RunError, match="Nothing to run"):
        retry_workflow(tmp_path / "wf", wf, cfg)


def test_failures_name_the_step(cfg, tmp_path, monkeypatch) -> None:
    job = stopped(workflow("bands"), tmp_path / "wf", cfg, monkeypatch, "bands")
    assert [(step, d.code) for step, d in failures(job)] == [("bands", "run.pw_error")]


def test_an_unconverged_scf_fails_and_its_fix_runs(cfg, tmp_path, monkeypatch) -> None:
    """pw.x ends such a run with JOB DONE and status 0; the bands would read a wrong density."""
    replay = DATA / "qe" / "out" / "si-scf-maxstep.out"
    monkeypatch.setenv("PWGUI_FAKE", f"replay:{replay}")
    wd = tmp_path / "wf"
    job = submit_workflow(workflow("bands"), wd, cfg, RunSpec())
    assert job.wait(timeout_s=30) == "failed"
    assert job.step_states() == {"scf": "failed", "bands": "skipped"}
    found = failures(job)
    assert [(step, d.code) for step, d in found] == [("scf", "scf.not_converged")]
    old = job.workflow()
    fix = suggested_fix([d for _, d in found], workflow_options(old)[0])
    monkeypatch.setenv("PWGUI_FAKE", "")
    changed_wf = plan_from_options(rebuild(old.root, fix.options), fix.options)
    assert retry_workflow(wd, changed_wf, cfg).wait(timeout_s=30) == "done"

    accepted = changed(job, overrides={"electrons": {"scf_must_converge": False}})
    monkeypatch.setenv("PWGUI_FAKE", f"replay:{replay}")
    job = submit_workflow(accepted, tmp_path / "asked", cfg, RunSpec())  # the user's own choice
    job.wait(timeout_s=30)
    assert job.step_states()["scf"] == "done"


def test_archiving_keeps_small_files_only(tmp_path) -> None:
    step = tmp_path / "ph"
    (step / "out").mkdir(parents=True)
    (step / "out" / "x").write_text("x")
    (step / "ph.in").write_text("in")
    (step / "big.cube").write_bytes(b"0" * (6 * 1024 * 1024))
    (step / "link").symlink_to(tmp_path)
    archive_step(step, 1)
    archive_step(step, 2)  # nothing left to move
    assert [str(p.relative_to(step)) for p in sorted(step.rglob("*"))] == [
        "earlier",
        "earlier/1",
        "earlier/1/ph.in",
    ]
    assert tmp_path.exists()
    archive_step(tmp_path / "missing", 1)
