# SPDX-License-Identifier: GPL-3.0-or-later
"""Workflows in projects (M2 WP4): one calculation per step, recording from the job file,
deletion as a unit, and migration 3."""

import dataclasses
import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.project.db import MIGRATIONS, SCHEMA_VERSION, ProjectError, connect, schema_version
from pwgui.core.project.store import Project
from pwgui.core.qe.options import CalcOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import input_rows
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.recipes import plan_workflow

DATA = Path(__file__).parents[2] / "data"
posix = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


@pytest.fixture
def cfg(fake_qe) -> Config:
    return Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))


def si_calc(lib, a=5.431, **options):
    s = Structure.from_ase(bulk("Si", "diamond", a=a), label="Si")
    return build_pw(s, {"Si": lib.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")}, CalcOptions(**options))


def run_in(project: Project, workflow, cfg, timeout=30.0) -> str:
    """Add, submit and wait for ``workflow``; return its id (not yet recorded)."""
    wf_id = project.add_workflow(workflow)
    project.mark_workflow_submitted(wf_id, RunSpec(), "running")
    job = submit_workflow(workflow, project.workflow_dir(wf_id), cfg)
    job.wait(timeout_s=timeout)
    return wf_id


def test_add_workflow_stores_one_calculation_per_step(lib, tmp_path) -> None:
    wf = plan_workflow(si_calc(lib), ["bands", "dos"])
    with Project.create(tmp_path / "p") as p:
        wf_id = p.add_workflow(wf, label="Si props")
        record = p.get_workflow(wf_id)
        assert record.status == "draft"
        assert record.step_names == ["scf", "bands", "nscf", "dos"]
        assert record.workdir == p.root / "calcs" / wf_id
        steps = p.workflow_steps(wf_id)
        assert [c.step for c in steps] == ["scf", "bands", "nscf", "dos"]
        assert [c.program for c in steps] == ["pw.x", "pw.x", "pw.x", "dos.x"]
        assert {c.workflow_id for c in steps} == {wf_id}
        assert steps[1].label == "Si props · bands"
        assert steps[1].workdir == record.workdir / "steps" / "bands"
        assert p.list_structures()[0].id == wf.root.structure.id
        # the root keeps its input (pseudopotentials by md5); the others their step
        assert "parameters" in p.calculation_input(steps[0].id)
        assert ("Step", "bands (bands)") in input_rows(p.calculation_input(steps[1].id))
        with pytest.raises(ProjectError, match="no input of its own"):
            p.load_calculation(steps[1].id, lib)
        again = p.load_workflow(wf_id, lib)
        assert again.recipe() == wf.recipe()
        assert again.root.to_text() == wf.root.to_text()
        assert p.find_workflow(wf_id[:6]).id == wf_id
        assert p.resolve(wf_id[:8]) == ("workflow", wf_id)
        p.rename_workflow(wf_id, "Silicon")
        assert p.get_workflow(wf_id).label == "Silicon"
        assert p.workflow_steps(wf_id)[3].label == "Silicon · dos"
        p.mark_workflow_submitted(wf_id, RunSpec(nprocs=2), "running")
        assert p.active_calculations() == []  # steps are followed through their workflow
        assert [w.id for w in p.active_workflows()] == [wf_id]
        assert {c.status for c in p.workflow_steps(wf_id)} == {"queued"}
        assert p.get_workflow(wf_id).job == {
            "spec": {
                "nprocs": 2,
                "npool": None,
                "omp_threads": 1,
                "extra_args": [],
                "timeout_s": None,
            }
        }


@posix
def test_finished_workflow_is_recorded_step_by_step(lib, cfg, tmp_path) -> None:
    with Project.create(tmp_path / "p") as p:
        wf_id = run_in(p, plan_workflow(si_calc(lib), ["bands", "dos", "pdos"]), cfg)
        sync = p.sync_jobs()
        assert sync.workflows_recorded == [wf_id]
        assert sync.workflows_running == []
        assert p.get_workflow(wf_id).status == "finished"
        assert p.get_workflow(wf_id).finished_at is not None
        steps = {c.step: c for c in p.workflow_steps(wf_id)}
        assert {s: c.status for s, c in steps.items()} == dict.fromkeys(
            ["scf", "bands", "nscf", "dos", "pdos"], "finished"
        )
        assert steps["scf"].energy_ev is not None  # read like a single SCF run
        assert steps["scf"].results["final_structure_id"] == steps["scf"].structure_id
        # bands/nscf XMLs have no total energy: only the run is recorded (WP5 parses them)
        assert steps["bands"].energy_ev is None
        assert steps["dos"].results["run_status"] == "done"
        # the fake programs write dummy files: their analysis fails as a note, not an error
        assert "electronic" not in steps["dos"].results
        assert "no '#' header" in steps["dos"].results["analysis_error"]
        assert len(p.list_structures()) == 1
        assert p.sync_jobs().workflows_recorded == []  # nothing left to do


@posix
def test_step_analysis_is_stored_with_the_step(lib, cfg, tmp_path, post_run) -> None:
    from pwgui.core.qe.results import results_table
    from pwgui.core.workflow.analysis import load_step_results

    real = post_run("si") / "dos" / "pwgui.dos"
    with Project.create(tmp_path / "p") as p:
        wf_id = run_in(p, plan_workflow(si_calc(lib), ["dos"]), cfg)
        workdir = p.get_workflow(wf_id).workdir
        shutil.copy(real, workdir / "steps" / "dos" / "pwgui.dos")  # as if dos.x had run
        p.sync_jobs()
        dos = {c.step: c for c in p.workflow_steps(wf_id)}["dos"]
        assert dos.results["electronic"]["kind"] == "dos"
        assert dos.results["electronic"]["fermi_ev"] == 6.671
        assert "analysis_error" not in dos.results
        assert load_step_results(workdir / "steps" / "dos")["kind"] == "dos"
        labels = [r.label for r in results_table(dos.results)]
        assert "DOS at the Fermi energy" in labels


@posix
def test_failed_step_and_skipped_descendants(lib, cfg, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "nscf")
    with Project.create(tmp_path / "p") as p:
        wf_id = run_in(p, plan_workflow(si_calc(lib), ["bands", "dos", "pdos"]), cfg)
        p.sync_jobs()
        assert p.get_workflow(wf_id).status == "failed"
        steps = {c.step: c for c in p.workflow_steps(wf_id)}
        assert {s: c.status for s, c in steps.items()} == {
            "scf": "finished",
            "bands": "finished",
            "nscf": "failed",
            "dos": "skipped",
            "pdos": "skipped",
        }
        assert "nscf" in steps["dos"].results["summary"]
        assert "Error in routine fake" in steps["nscf"].results["summary"]


@posix
def test_a_retry_with_other_settings_is_recorded(lib, cfg, tmp_path, monkeypatch) -> None:
    from pwgui.core.run.retry import retry_plan, retry_workflow
    from pwgui.core.run.workflow import attach_workflow
    from pwgui.core.workflow.recipes import plan_from_options
    from pwgui.core.workflow.revise import rebuild, with_setting, workflow_options

    monkeypatch.setenv("PWGUI_FAKE_FAIL", "nscf")
    with Project.create(tmp_path / "p") as p:
        wf_id = run_in(p, plan_workflow(si_calc(lib), ["bands", "dos"], name="Si"), cfg)
        p.sync_jobs()
        monkeypatch.delenv("PWGUI_FAKE_FAIL")
        ids = {c.step: c.id for c in p.workflow_steps(wf_id)}
        job = attach_workflow(p.workflow_dir(wf_id))
        old = job.workflow()
        options = with_setting(workflow_options(old)[0], "nscf_kspacing=0.2")
        options = dataclasses.replace(options, properties=("bands", "pdos"))
        changed = plan_from_options(rebuild(old.root, options), options)
        plan = retry_plan(job, changed)
        retry_workflow(job.workdir, changed, cfg).wait(timeout_s=30)
        p.record_retry(wf_id, changed, plan.record())
        p.mark_workflow_submitted(wf_id, RunSpec(), "running", keep=plan.kept)
        steps = {c.step: c for c in p.workflow_steps(wf_id)}
        assert list(steps) == ["scf", "bands", "nscf", "pdos"]
        assert {s: c.status for s, c in steps.items()} == {
            "scf": "finished",
            "bands": "finished",
            "nscf": "queued",
            "pdos": "queued",
        }
        assert {s: steps[s].id for s in ("scf", "bands", "nscf")} == {
            s: ids[s] for s in ("scf", "bands", "nscf")
        }
        p.sync_jobs()
        assert {c.status for c in p.workflow_steps(wf_id)} == {"finished"}
        record = p.get_workflow(wf_id)
        assert record.status == "finished"
        (retry,) = record.job["retries"]
        assert retry["changes"] == ["nscf_kspacing: default → 0.2"]
        assert retry["removed"] == ["dos"]
        loaded = p.load_workflow(wf_id, lib)
        assert [s.to_dict() for s in loaded.steps] == [s.to_dict() for s in changed.steps]


@posix
def test_running_then_cancelled_workflow(lib, cfg, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_HOLD", "dos.x")
    wf = plan_workflow(si_calc(lib), ["bands", "dos"])
    with Project.create(tmp_path / "p") as p:
        wf_id = p.add_workflow(wf)
        p.mark_workflow_submitted(wf_id, RunSpec(), "running")
        job = submit_workflow(wf, p.workflow_dir(wf_id), cfg)
        deadline = time.monotonic() + 20
        while job.current_step() != "dos":
            assert time.monotonic() < deadline
            time.sleep(0.05)
        sync = p.sync_jobs()
        assert [(w.id, j.workdir) for w, j in sync.workflows_running] == [(wf_id, job.workdir)]
        steps = {c.step: c.status for c in p.workflow_steps(wf_id)}
        assert steps == {
            "scf": "finished",
            "bands": "finished",
            "nscf": "finished",
            "dos": "running",
        }
        with pytest.raises(ProjectError, match="Cancel it first"):
            p.plan_deletion(workflow_ids=[wf_id])
        job.cancel()
        assert job.wait(timeout_s=20) == "cancelled"
        p.sync_jobs()
        assert p.get_workflow(wf_id).status == "cancelled"
        assert p.workflow_steps(wf_id)[-1].status == "cancelled"


@posix
def test_relax_root_stores_its_final_structure_only(lib, cfg, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE", f"replay:{DATA / 'qe' / 'out' / 'si-vcrelax.out'}")
    monkeypatch.setenv("PWGUI_FAKE_XML", str(DATA / "qe" / "xml" / "si-vcrelax.xml"))
    monkeypatch.setenv("PWGUI_FAKE_DELAY", "0")
    calc = si_calc(lib, a=5.431 * 1.02, calculation="vc-relax")
    with Project.create(tmp_path / "p") as p:
        wf_id = run_in(p, plan_workflow(calc, ["bands"]), cfg, timeout=60)
        p.sync_jobs()
        steps = {c.step: c for c in p.workflow_steps(wf_id)}
        assert [s.status for s in steps.values()] == ["finished"] * 3
        final = steps["relax"].results["final_structure_id"]
        assert final != steps["relax"].structure_id
        assert {r.id for r in p.list_structures()} == {steps["relax"].structure_id, final}
        assert steps["scf"].results["final_structure_id"] == final  # what it ran on


@posix
def test_lost_workflow(lib, tmp_path) -> None:
    with Project.create(tmp_path / "p") as p:
        wf_id = p.add_workflow(plan_workflow(si_calc(lib), ["dos"]))
        p.mark_workflow_submitted(wf_id, RunSpec(), "running")  # but nothing was started
        sync = p.sync_jobs()
        assert sync.workflows_lost == [wf_id]
        assert p.get_workflow(wf_id).status == "failed"
        assert {c.status for c in p.workflow_steps(wf_id)} == {"failed"}
        assert "lost" in p.workflow_steps(wf_id)[0].results["summary"]


@posix
def test_check_workflow_skips_known_steps(lib, cfg, tmp_path) -> None:
    job = submit_workflow(plan_workflow(si_calc(lib), ["dos"]), tmp_path / "wf", cfg)
    job.wait(timeout_s=30)
    _, check = check_workflow(tmp_path / "wf", known={"scf"})
    assert check is not None
    assert check.state == "done"
    assert set(check.outcomes) == {"nscf", "dos"}
    assert check_workflow(tmp_path / "nothing") == (None, None)


def test_deleting_a_step_deletes_its_workflow(lib, tmp_path) -> None:
    with Project.create(tmp_path / "p") as p:
        wf_id = p.add_workflow(plan_workflow(si_calc(lib), ["bands", "dos"]))
        other = p.add_calculation(si_calc(lib))  # a single run of the same structure stays
        steps = p.workflow_steps(wf_id)
        plan = p.plan_deletion(calc_ids=[steps[2].id])
        assert [w.id for w in plan.workflows] == [wf_id]
        assert {c.id for c in plan.calculations} == {c.id for c in steps}
        assert plan.structures == ()
        assert plan.summary() == "1 workflow (with 4 steps and its work directory)"
        assert p.plan_deletion(workflow_ids=[wf_id]).calculations == plan.calculations
        (p.workflow_dir(wf_id) / "steps").mkdir()
        p.delete(workflow_ids=[wf_id])
        assert p.list_workflows() == []
        assert [c.id for c in p.list_calculations()] == [other]
        assert not p.workflow_dir(wf_id).exists()
        assert p.calc_dir(other).exists()


def test_deleting_a_structure_takes_its_workflows(lib, tmp_path) -> None:
    with Project.create(tmp_path / "p") as p:
        wf = plan_workflow(si_calc(lib), ["dos"])
        wf_id = p.add_workflow(wf)
        plan = p.plan_deletion(structure_ids=[wf.root.structure.id])
        assert [w.id for w in plan.workflows] == [wf_id]
        assert len(plan.calculations) == 3
        assert plan.summary() == "1 workflow (with 3 steps and its work directory) and 1 structure"
        p.delete(structure_ids=[wf.root.structure.id])
        assert p.list_workflows() == []
        assert p.list_calculations() == []
        with pytest.raises(ProjectError, match="No workflow"):
            p.plan_deletion(workflow_ids=["nope"])


def test_migration_2_to_3_keeps_data(tmp_path) -> None:
    db = tmp_path / "v2.sqlite"
    conn = sqlite3.connect(db)
    conn.executescript(MIGRATIONS[0])
    conn.executescript(MIGRATIONS[1])
    conn.execute("INSERT INTO meta VALUES ('schema_version', '2')")
    conn.execute("INSERT INTO structures (id, label) VALUES ('s', 'Si')")
    conn.execute(
        "INSERT INTO calculations (id, structure_id, status, results_json, created_at, "
        "submitted_at, job_json) VALUES ('c', 's', 'queued', '{\"energy_ev\": -1.0}', "
        "'2026-01-01', '2026-01-02', ?)",
        (json.dumps({"spec": {"nprocs": 2}}),),
    )
    conn.commit()
    conn.close()
    conn = connect(db)
    assert schema_version(conn) == SCHEMA_VERSION == 5
    row = conn.execute("SELECT * FROM calculations").fetchone()
    assert (row["id"], row["status"], row["submitted_at"]) == ("c", "queued", "2026-01-02")
    assert json.loads(row["job_json"]) == {"spec": {"nprocs": 2}}
    assert row["workflow_id"] is None
    assert row["step"] is None
    conn.execute("UPDATE calculations SET status = 'skipped'")  # now allowed
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE calculations SET status = 'bogus'")
    indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert {"calculations_structure", "calculations_workflow", "workflows_structure"} <= indexes
    conn.close()
