# SPDX-License-Identifier: GPL-3.0-or-later
"""Detached workflows with the fake QE programs: order, directories, failures, cancellation,
relaxation roots and reattaching."""

import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.results import read_pw_xml
from pwgui.core.run.local import RunSpec, attach
from pwgui.core.run.workflow import WorkflowJob, copy_outdir, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.recipes import plan_workflow
from pwgui.errors import RunError, ValidationError

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")

DATA = Path(__file__).parents[2] / "data"
PROPERTIES = ["bands", "dos", "pdos", "charge_density"]


@pytest.fixture
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def si_calc(lib, **options):
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    return build_pw(s, {"Si": lib.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")}, CalcOptions(**options))


@pytest.fixture
def cfg(fake_qe) -> Config:
    return Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))


def wait_for(predicate, timeout=20.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        time.sleep(0.05)


def test_every_step_runs_in_its_directory(lib, cfg, tmp_path) -> None:
    wf = plan_workflow(si_calc(lib), PROPERTIES)
    job = submit_workflow(wf, tmp_path / "wf", cfg, RunSpec(nprocs=2))
    assert job.wait(timeout_s=30) == "done"
    assert job.step_states() == {
        "scf": "done",
        "bands": "done",
        "nscf": "done",
        "dos": "done",
        "pdos": "done",
        "density": "done",
    }
    steps = tmp_path / "wf" / "steps"
    assert "K_POINTS crystal_b" in (steps / "bands" / "pw.in").read_text()
    assert (steps / "bands" / "out" / "pwgui.save" / "data-file-schema.xml").is_file()
    assert (steps / "dos" / "pwgui.dos").is_file()
    assert (steps / "pdos" / "pwgui.pdos_tot").is_file()
    assert (steps / "density" / "pwgui.plot0.cube").is_file()
    assert (steps / "dos" / "dos.out").read_text().endswith("JOB DONE.\n")
    result = job.step_result("dos")
    assert result is not None
    assert result.ok
    assert result.stdout_path == steps / "dos" / "dos.out"
    nscf = job.step_result("nscf")
    assert nscf is not None
    assert nscf.xml_path == steps / "nscf" / "out" / "pwgui.save" / "data-file-schema.xml"
    commands = {n: e["command"] for n, e in job.info()["steps"].items()}
    assert commands["scf"][0].endswith("mpirun")
    assert commands["dos"][0].endswith("mpirun")  # dos.x divides its tetrahedra over ranks
    assert commands["pdos"][-2:] == ["-in", "projwfc.in"]
    assert job.current_step() is None
    with pytest.raises(RunError, match="step_result"):
        job.result()


def test_a_failed_step_skips_its_descendants_only(lib, cfg, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "nscf")
    job = submit_workflow(plan_workflow(si_calc(lib), PROPERTIES), tmp_path / "wf", cfg)
    assert job.wait(timeout_s=30) == "failed"
    assert job.step_states() == {
        "scf": "done",
        "bands": "done",
        "nscf": "failed",
        "dos": "skipped",
        "pdos": "skipped",
        "density": "done",
    }
    nscf = job.step_result("nscf")
    assert nscf is not None
    assert "Error in routine fake" in (nscf.crash_message or "")
    assert job.step_result("dos") is None
    assert "nscf" in job.info()["steps"]["dos"]["error"]


def test_failed_post_program(lib, cfg, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "projwfc.x")
    job = submit_workflow(plan_workflow(si_calc(lib), ["dos", "pdos"]), tmp_path / "wf", cfg)
    assert job.wait(timeout_s=30) == "failed"
    assert job.step_states()["pdos"] == "failed"
    assert job.step_states()["dos"] == "done"


def test_cancel_stops_the_current_step_and_the_rest(lib, cfg, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_HOLD", "nscf")
    job = submit_workflow(plan_workflow(si_calc(lib), PROPERTIES), tmp_path / "wf", cfg)
    wait_for(lambda: job.current_step() == "nscf" and job.info().get("pid"))
    job.cancel()
    assert job.wait(timeout_s=30) == "cancelled"
    states = job.step_states()
    assert states["scf"] == "done"
    assert states["bands"] == "done"
    assert states["nscf"] == "cancelled"
    assert states["dos"] == states["pdos"] == states["density"] == "cancelled"
    assert job.step_result("density") is None


def test_steps_below_a_relaxation_use_the_relaxed_structure(
    lib, cfg, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("PWGUI_FAKE", f"replay:{DATA / 'qe' / 'out' / 'si-vcrelax.out'}")
    xml = DATA / "qe" / "xml" / "si-vcrelax.xml"
    monkeypatch.setenv("PWGUI_FAKE_XML", str(xml))
    monkeypatch.setenv("PWGUI_FAKE_DELAY", "0")
    strained = Structure.from_ase(bulk("Si", "diamond", a=5.431 * 1.02), label="Si")
    calc = build_pw(
        strained,
        {"Si": lib.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")},
        CalcOptions(calculation="vc-relax"),
    )
    job = submit_workflow(plan_workflow(calc, ["bands"]), tmp_path / "wf", cfg)
    assert job.wait(timeout_s=60) == "done"
    assert list(job.step_states()) == ["relax", "scf", "bands"]
    relaxed = read_pw_xml(xml).structure
    from pwgui.core.qe.pw_read import read_pw_input

    for step in ("scf", "bands"):
        text = (tmp_path / "wf" / "steps" / step / "pw.in").read_text()
        assert "vc-relax" not in text
        written, _ = read_pw_input(tmp_path / "wf" / "steps" / step / "pw.in", lib)
        assert np.allclose(written.structure.cell, relaxed.cell, atol=1e-8)
        assert not np.allclose(written.structure.cell, strained.cell, atol=1e-3)


def test_reattach_after_the_submitter_forgets(lib, cfg, tmp_path) -> None:
    workdir = tmp_path / "wf"
    submit_workflow(plan_workflow(si_calc(lib), ["dos"]), workdir, cfg)  # the handle is dropped
    job = attach(workdir)
    assert isinstance(job, WorkflowJob)
    assert job.wait(timeout_s=30) == "done"
    assert job.workflow().name == "Si"
    assert set(job.step_states().values()) == {"done"}


def test_invalid_workflows_are_refused_before_running(lib, cfg, tmp_path) -> None:
    wf = plan_workflow(si_calc(lib), ["work_function"])  # bulk: no vacuum
    with pytest.raises(ValidationError, match="potential: A work function needs"):
        submit_workflow(wf, tmp_path / "wf", cfg)
    assert not (tmp_path / "wf" / "job.json").exists()


def test_missing_program_is_reported_before_running(lib, fake_qe, tmp_path) -> None:
    partial = tmp_path / "bin"
    partial.mkdir()
    for name in ("pw.x", "dos.x"):
        shutil.copy(fake_qe / name, partial / name)
    with pytest.raises(RunError, match=r"projwfc\.x not found"):
        submit_workflow(
            plan_workflow(si_calc(lib), ["pdos"]), tmp_path / "wf", Config(qe_bin_dir=partial)
        )


def test_copy_outdir_leaves_out_wavefunctions(tmp_path) -> None:
    src = tmp_path / "out"
    save = src / "pwgui.save"
    save.mkdir(parents=True)
    for name in ("data-file-schema.xml", "charge-density.dat", "Si.upf", "wfc1.dat", "wfcup2.hdf5"):
        (save / name).write_text(name)
    (src / "pwgui.wfc1").write_text("x")
    (src / "pwgui.mix1").write_text("x")
    copy_outdir(src, tmp_path / "copy" / "out")
    copied = sorted(p.name for p in (tmp_path / "copy" / "out").rglob("*") if p.is_file())
    assert copied == ["Si.upf", "charge-density.dat", "data-file-schema.xml"]


def test_killed_supervisor_interrupts_the_workflow(lib, cfg, tmp_path, monkeypatch) -> None:
    import os
    import signal

    from pwgui.core.run.jobfile import process_alive

    monkeypatch.setenv("PWGUI_FAKE_HOLD", "nscf")
    job = submit_workflow(plan_workflow(si_calc(lib), ["dos"]), tmp_path / "wf", cfg)

    def nscf_running() -> bool:
        # "current" names the step before its process starts; until then pid and pw_start are
        # still the finished scf's (a race seen on a loaded machine)
        info = job.info()
        return (
            job.current_step() == "nscf"
            and bool(info.get("pw_start"))
            and process_alive(info["pid"], info["pw_start"])
        )

    wait_for(nscf_running)
    info = job.info()
    os.kill(info["supervisor_pid"], signal.SIGKILL)
    wait_for(lambda: job.status() == "interrupted")
    assert job.step_states() == {"scf": "done", "nscf": "interrupted", "dos": "interrupted"}
    assert process_alive(info["pid"], info["pw_start"])  # the step outlived its supervisor
    job.cancel()  # stops the orphaned step's process group
    wait_for(lambda: not process_alive(info["pid"], info["pw_start"]))


def test_steps_report_their_times_targets_and_output(lib, cfg, tmp_path, monkeypatch) -> None:
    """What the GUI monitor shows: each step's state and times, a pw.x step's thresholds, and
    each step's output read incrementally."""
    monkeypatch.setenv("PWGUI_FAKE_HOLD", "dos.x")
    wf = plan_workflow(si_calc(lib), ["dos"])
    job = submit_workflow(wf, tmp_path / "wf", cfg)
    try:
        wait_for(lambda: job.current_step() == "dos")
        steps = {s.name: s for s in job.steps()}
        assert [s.name for s in job.steps()] == ["scf", "nscf", "dos"]
        assert steps["scf"].state == "done"
        assert steps["scf"].elapsed_s is not None
        assert steps["scf"].elapsed_s >= 0
        assert steps["dos"].state == "running"
        assert steps["dos"].finished is None
        assert (steps["nscf"].program, steps["nscf"].parent) == ("pw.x", "scf")
        scf_targets = job.step_targets("scf")
        assert scf_targets is not None
        assert scf_targets.calculation == "scf"
        assert job.step_targets("nscf").calculation == "nscf"
        assert job.step_targets("dos") is None  # post-processing
        assert job.step_output_path("dos") == tmp_path / "wf" / "steps" / "dos" / "dos.out"
        first = job.read_step_output("scf")
        assert any("!" in line for line in first)
        assert first[-1].strip() == "JOB DONE."
        assert job.read_step_output("scf") == []  # nothing new
        assert job.flush_step_output("scf") == []
        assert job.read_step_output("nscf")  # each step has its own position
    finally:
        job.cancel()
        job.wait(timeout_s=20)


def test_hubbard_u_runs_hp_and_reads_its_table(lib, cfg, tmp_path) -> None:
    from pwgui.core.qe.pw_input import HubbardSpec
    from pwgui.core.run.workflow import check_workflow

    calc = si_calc(lib, hubbard=HubbardSpec(u={("Si", "3p"): 0.0}))
    job = submit_workflow(plan_workflow(calc, ["hubbard_u"]), tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=30) == "done"
    assert (job.step_dir("hp") / "hp.in").read_text().startswith("&INPUTHP")
    _, check = check_workflow(tmp_path / "wf")
    assert check is not None
    hp = check.outcomes["hp"]
    assert hp.analysis_error is None
    assert hp.analysis == {"kind": "hubbard", "u": [["Fe", "3d", 5.3578]], "split": []}


def test_load_hubbard_and_use_the_computed_u(lib, cfg, tmp_path, monkeypatch) -> None:
    import dataclasses

    from pwgui.core.qe.hp import SEED_U_EV
    from pwgui.core.qe.options import options_from
    from pwgui.core.qe.pw_input import HubbardSpec
    from pwgui.core.workflow.hubbard import computed_u_options, load_hubbard

    hubbard = HubbardSpec(u={("Si", "3p"): 0.0})
    calc = si_calc(lib, hubbard=hubbard, properties=("bands",))
    wf = plan_workflow(calc, ["bands", "hubbard_u"], name="Si U")
    monkeypatch.setenv("PWGUI_FAKE_HOLD", "hp.x")
    job = submit_workflow(wf, tmp_path / "wf", cfg, RunSpec())
    try:
        wait_for(lambda: job.step_states().get("hp") == "running")
        waiting = load_hubbard(tmp_path / "wf")
        assert waiting.result is None
        assert waiting.error == "The hp.x step has not finished (running)."
        assert waiting.hubbard is None
    finally:
        job.cancel()
        job.wait(timeout_s=30)
    monkeypatch.delenv("PWGUI_FAKE_HOLD")
    table = DATA / "qe" / "hp" / "fe-bcc.Hubbard_parameters.dat"
    si_table = tmp_path / "si.dat"
    si_table.write_text(table.read_text().replace("  Fe  ", "  Si  ").replace("3d", "3p"))
    monkeypatch.setenv("PWGUI_FAKE_HP_DAT", str(si_table))
    job = submit_workflow(wf, tmp_path / "wf2", cfg, RunSpec())
    assert job.wait(timeout_s=30) == "done"
    data = load_hubbard(tmp_path / "wf2")
    assert (data.name, data.step, data.state, data.q_mesh, data.error) == (
        "Si U",
        "hp",
        "done",
        (3, 3, 3),
        "",
    )
    assert data.calculation.hubbard.u == {("Si", "3p"): SEED_U_EV}
    assert data.hubbard == HubbardSpec(u={("Si", "3p"): 5.358})
    assert data.notes == ()
    options, _notes = options_from(data.calculation)
    assert options.scf.conv_thr_ev is not None  # the tight conv_thr hp.x needed
    options = dataclasses.replace(options, properties=("bands", "hubbard_u"))
    revised = computed_u_options(options, data)
    assert revised.hubbard == HubbardSpec(u={("Si", "3p"): 5.358})
    assert revised.properties == ("bands",)
    assert revised.scf.conv_thr_ev is None
    assert computed_u_options(options, waiting) == options


def test_load_hubbard_needs_an_hp_step(lib, cfg, tmp_path) -> None:
    from pwgui.core.workflow.hubbard import load_hubbard
    from pwgui.errors import WorkflowError

    job = submit_workflow(plan_workflow(si_calc(lib), ["dos"]), tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=30) == "done"
    with pytest.raises(WorkflowError, match="no Hubbard U"):
        load_hubbard(tmp_path / "wf")
    with pytest.raises(WorkflowError, match="no workflow"):
        load_hubbard(tmp_path / "nothing")
