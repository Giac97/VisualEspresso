# SPDX-License-Identifier: GPL-3.0-or-later
"""The solvation workflow (M6 WP6): its steps, running recorded steps, results and retries."""

import dataclasses
import sys

import pytest

from pwgui.config import Config
from pwgui.core.qe.environ import SHE_V
from pwgui.core.qe.options import PostOptions
from pwgui.core.run.export import export_workflow_deck
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, submit_workflow
from pwgui.core.workflow.recipes import parse_properties, plan_from_options
from pwgui.core.workflow.render import render_all
from pwgui.core.workflow.revise import (
    plan_retry,
    rebuild,
    suggested_fix,
    with_setting,
    workflow_options,
)
from pwgui.core.workflow.solvation_data import load_solvation, solvation_csv, solvation_rows

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")


def run(workflow, fake_qe, tmp_path):
    cfg = Config(qe_bin_dir=fake_qe, environ_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    job = submit_workflow(workflow, tmp_path / "wf", cfg, RunSpec())
    job.wait(timeout_s=60)
    return job


def test_plan(solvation_workflow) -> None:
    assert parse_properties("environ,solvent") == ["solvation"]
    workflow = solvation_workflow("al")
    assert [(s.name, s.program, s.parent) for s in workflow.steps] == [
        ("scf", "pw.x", None),
        ("solvvac", "pw-environ.x", "scf"),
        ("solvent", "pw-environ.x", "scf"),
    ]
    rendered = render_all(workflow)
    vacuum, solvent = rendered["solvvac"], rendered["solvent"]
    assert vacuum.ok
    assert solvent.ok
    assert vacuum.text == solvent.text  # the environment is the only difference
    assert dict(vacuum.files)["environ.in"] != dict(solvent.files)["environ.in"]


def test_relaxing_moves_the_atoms_in_both_runs(solvation_workflow) -> None:
    rendered = render_all(solvation_workflow("al", PostOptions(solvent_relax=True)))
    for name in ("solvvac", "solvent"):
        assert "calculation = 'relax'" in rendered[name].text
    assert "calculation = 'scf'" in rendered["scf"].text


def test_a_molecule_in_water(solvation_workflow, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("h2o-solvation")))
    job = run(solvation_workflow("h2o"), fake_qe, tmp_path)
    assert job.status() == "done", job.info()
    data = load_solvation(tmp_path / "wf")
    assert data.solvation_kcal_mol == pytest.approx(-5.35, abs=0.02)  # experiment: -6.3
    assert data.model == "sscs"
    assert data.electrostatic_ev < data.solvation_ev < 0
    assert data.solvation_j_m2 is None
    assert data.work_functions_ev is None
    assert data.error == ""
    assert next(r[0].strip() for r in solvation_rows(data)) == "Solvation energy"
    assert solvation_csv(data).count("\n") == 3
    _, check = check_workflow(tmp_path / "wf")  # read like any pw.x run
    assert check.outcomes["solvent"].results.converged


def test_a_metal_slab_in_water(
    solvation_workflow, fake_qe, post_run, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("al-solvation")))
    assert run(solvation_workflow("al"), fake_qe, tmp_path).status() == "done"
    data = load_solvation(tmp_path / "wf")
    vacuum, solvent = data.work_functions_ev
    assert vacuum == pytest.approx(4.19, abs=0.02)  # as from pp.x's vacuum level
    assert solvent == pytest.approx(3.91, abs=0.02)
    assert data.zero_charge_potential_v == pytest.approx(solvent - SHE_V)
    assert data.solvation_j_m2 == pytest.approx(-0.0097, abs=0.0005)
    ethanol = dataclasses.replace(data, permittivity=24.0)
    assert ethanol.zero_charge_potential_v is None  # the electrode's scale is water's
    assert data.notes == ()


def test_a_build_without_environ_fails_the_step(solvation_workflow, fake_qe, tmp_path) -> None:
    job = run(solvation_workflow("al"), fake_qe, tmp_path)  # it prints JOB DONE
    assert job.status() == "failed"
    steps = job.info()["steps"]
    assert steps["scf"]["state"] == "done"
    assert steps["solvent"]["state"] == "failed"
    assert "built without Environ" in steps["solvent"]["error"]
    data = load_solvation(tmp_path / "wf")
    assert data.solvation_ev is None
    assert "solvvac" in data.error


def test_oscillating_scf_gets_soft_spheres(
    solvation_workflow, fake_qe, post_run, tmp_path, monkeypatch
) -> None:
    steps = post_run("h2o-solvation")
    out = steps / "solvent" / "pw-environ.out"
    head = out.read_text().split("\n!")[0]
    out.write_text(
        f"{head}\n     convergence NOT achieved after 100 iterations: stopping\n"
        "     Environ routines\n   JOB DONE.\n"
    )
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(steps))
    workflow = solvation_workflow("h2o", PostOptions(solvent_model="sccs"))
    assert run(workflow, fake_qe, tmp_path).status() == "failed"
    _, check = check_workflow(tmp_path / "wf")
    found = check.outcomes["solvent"].diagnoses
    assert [d.code for d in found] == ["environ.not_converged"]
    options, _ = workflow_options(workflow)
    fixed = suggested_fix(found, options).options
    assert fixed.post.solvent_model == "sscs"
    assert fixed.scf == options.scf


def test_another_solvent_keeps_the_scf(solvation_workflow) -> None:
    workflow = solvation_workflow("h2o")
    options, notes = workflow_options(workflow)
    assert notes == []
    changed = with_setting(options, "solvent_permittivity=36")
    again = plan_from_options(rebuild(workflow.root, changed), changed, workflow.name)
    states = dict.fromkeys(("scf", "solvvac", "solvent"), "done")
    plan = plan_retry(workflow, again, states, started=states)
    assert plan.kept == ("scf", "solvvac")
    assert plan.again == ("solvent",)


def test_deck(solvation_workflow, fake_qe, tmp_path) -> None:
    cfg = Config(qe_bin_dir=fake_qe)  # no build with Environ here: the deck names it anyway
    deck = export_workflow_deck(solvation_workflow("al"), tmp_path / "deck", config=cfg)
    assert (deck / "steps" / "solvent" / "environ.in").is_file()
    script = (deck / "run.sh").read_text()
    assert "PW_ENVIRON=${PW_ENVIRON:-${BIN:+$BIN/}pw.x}" in script
    assert "'Environ routines'" in script


def test_not_an_energy_for_phase_diagrams(
    solvation_workflow, fake_qe, post_run, tmp_path, monkeypatch
) -> None:
    from pwgui.core.project.store import Project
    from pwgui.core.thermo.phases import candidates

    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("al-solvation")))
    workflow = solvation_workflow("al")
    with Project.create(tmp_path / "p.pwgui") as project:
        wf_id = project.add_workflow(workflow)
        cfg = Config(qe_bin_dir=fake_qe, environ_bin_dir=fake_qe)
        workdir = project.workflow_dir(wf_id)
        submit_workflow(workflow, workdir, cfg, RunSpec()).wait(timeout_s=60)
        _, check = check_workflow(workdir)
        project.record_workflow(wf_id, check)
        records = {r.step: r for r in project.list_calculations()}
        assert records["solvent"].energy_ev is not None
        assert [c.id for c in candidates(project)] == [records["scf"].id]
