# SPDX-License-Identifier: GPL-3.0-or-later
"""Transition-state searches (M6 WP5): planning, replayed runs, resuming, projects, decks, CLI."""

import json
import sys
import time

import numpy as np
import pytest
from ase import Atoms

from pwgui.cli.main import main
from pwgui.config import Config
from pwgui.core.project.store import Project
from pwgui.core.run.export import ExportError, export_workflow_deck
from pwgui.core.run.jobfile import read_job
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, resume_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.analysis import analysis_summary
from pwgui.core.workflow.model import Workflow
from pwgui.core.workflow.neb_data import load_neb, neb_csv, path_length
from pwgui.core.workflow.render import render_all
from pwgui.core.workflow.studies import load_study
from pwgui.errors import WorkflowError

posix = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")


@pytest.fixture
def cfg(fake_qe, post_run, monkeypatch) -> Config:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("h3-neb")))
    return Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))


def test_the_plan(h3) -> None:
    wf = h3()
    assert [(s.name, s.program, s.parent) for s in wf.steps] == [
        ("initial", "pw.x", None),
        ("final", "pw.x", "initial"),
        ("neb", "neb.x", "final"),
    ]
    assert wf.study is not None
    assert wf.study.kind == "neb"
    rendered = render_all(wf)
    assert all(r.ok for r in rendered.values()), {n: r.issues for n, r in rendered.items()}
    assert not rendered["neb"].provisional
    final = rendered["final"].calculation
    assert final is not None
    np.testing.assert_allclose(final.structure.positions[:, 0], (2.981, 3.75, 7.148))
    assert "starting_magnetization(1) = 0.5" in str(rendered["final"].text)
    again = Workflow.from_dict(json.loads(json.dumps(wf.to_dict())))
    assert render_all(again)["neb"].text == rendered["neb"].text


def test_what_cannot_be_planned(h3) -> None:
    with pytest.raises(WorkflowError, match="Choose the final structure"):
        h3(scan={"neb_final": None})
    with pytest.raises(WorkflowError, match="fixed cell"):
        h3(calculation="vc-relax")
    other = Structure.from_ase(Atoms("H2", [(1, 1, 1), (2, 1, 1)], cell=[7.5, 4.5, 4.5], pbc=True))
    with pytest.raises(WorkflowError, match="same atoms"):
        h3(scan={"neb_final": other})


def test_issues_of_the_path_stop_the_step(h3) -> None:
    neb = render_all(h3(neb={"images": 3}))["neb"]
    assert neb.text is None
    assert {i.code for i in neb.issues} == {"neb.images"}


def test_relaxed_ends_are_only_known_at_run_time(h3, tmp_path) -> None:
    wf = h3(calculation="relax")
    rendered = render_all(wf)
    assert rendered["neb"].provisional
    assert not rendered["final"].provisional
    assert "calculation = 'relax'" in str(rendered["final"].text)
    assert "calculation = 'scf'" in str(rendered["neb"].text)
    with pytest.raises(ExportError, match="relaxation"):
        export_workflow_deck(wf, tmp_path / "deck")


def test_a_deck_with_the_ends_as_they_are(h3, tmp_path) -> None:
    deck = export_workflow_deck(h3(), tmp_path / "deck", config=Config())
    assert "BEGIN_PATH_INPUT" in (deck / "steps" / "neb" / "neb.in").read_text()
    assert "neb.x" in (deck / "run.sh").read_text()


@posix
def test_a_replayed_run(h3, cfg, tmp_path) -> None:
    job = submit_workflow(h3(), tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=60) == "done"
    _, check = check_workflow(tmp_path / "wf")
    assert check is not None
    analysis = check.outcomes["neb"].analysis
    assert analysis is not None
    assert analysis_summary(analysis) == "barrier 0.154 eV forward, 0.154 eV backward"
    data = load_study(tmp_path / "wf")
    assert data.converged
    assert data.notes == ()
    assert len(data.iterations) == 20
    saddle = data.image(data.band.saddle)
    assert saddle.provenance["params"] == {"image": 3, "images": 5}
    assert path_length(data.band) == pytest.approx(5.13, abs=0.01)
    rows = neb_csv(data.band).splitlines()
    assert rows[0].startswith("image,coordinate,energy_eV")
    assert len(rows) == 6


@posix
def test_the_path_joins_the_relaxed_ends(h3, cfg, tmp_path) -> None:
    """The replayed ends' XML files are what neb.in must hold, not the structures planned."""
    wf = h3(calculation="relax")
    moved = np.array(wf.root.structure.positions)
    moved[0, 0] += 0.2
    wf = h3(calculation="relax", scan={"neb_final": wf.root.structure.with_positions(moved)})
    job = submit_workflow(wf, tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=60) == "done"
    lines = (tmp_path / "wf" / "steps" / "neb" / "neb.in").read_text().splitlines()
    first, last = lines.index("FIRST_IMAGE"), lines.index("LAST_IMAGE")
    x = [[float(line.split()[1]) * 7.5 for line in lines[i + 2 : i + 5]] for i in (first, last)]
    np.testing.assert_allclose(x[0], (0.35, 3.75, 4.519), atol=1e-4)
    np.testing.assert_allclose(x[1], (2.981, 3.75, 7.148), atol=1e-4)


@posix
def test_out_of_steps_then_resumed(h3, cfg, tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "neb.x")
    wd = tmp_path / "wf"
    job = submit_workflow(h3(neb={"max_steps": 20}), wd, cfg, RunSpec())
    assert job.wait(timeout_s=60) == "failed"
    _, check = check_workflow(wd)
    assert check is not None
    assert [d.code for d in check.outcomes["neb"].diagnoses] == ["neb.not_converged"]
    data = load_neb(wd)  # shown as far as it came
    assert data.band is not None
    assert not data.converged
    assert "Resume" in data.notes[0]
    assert main(["workflow", "show", str(wd)]) == 0
    out = capsys.readouterr().out
    assert "did not converge within its steps" in out
    assert "IEEE" not in out

    monkeypatch.delenv("PWGUI_FAKE_FAIL")
    started = read_job(wd)["steps"]["final"]["started"]
    assert resume_workflow(wd, cfg).wait(timeout_s=60) == "done"
    assert read_job(wd)["steps"]["final"]["started"] == started
    text = (wd / "steps" / "neb" / "neb.in").read_text()
    assert "restart_mode = 'restart'" in text
    assert "nstep_path = 40" in text  # 20 more
    assert len(load_neb(wd).iterations) == 20


@posix
def test_progress_and_no_path_yet(h3, cfg, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_HOLD", "neb.x")
    job = submit_workflow(h3(), tmp_path / "wf", cfg, RunSpec())
    deadline = time.monotonic() + 30
    while job.step_progress().text != "path step 1, image 2":
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)
    data = load_neb(tmp_path / "wf")
    assert data.band is None
    assert data.notes == ("No path yet: step neb is running.",)
    job.cancel()
    assert job.wait(timeout_s=20) == "cancelled"


@posix
def test_ends_that_are_not_relaxed_are_noted(h3, cfg, tmp_path) -> None:
    job = submit_workflow(h3(neb={"fmax_ev_ang": 0.001}), tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=60) == "done"
    assert any("ends are not relaxed" in n for n in load_neb(tmp_path / "wf").notes)


@posix
def test_a_project_keeps_both_ends(h3, cfg, tmp_path) -> None:
    project = Project.create(tmp_path / "p.pwgui")
    wf = h3()
    wid = project.add_workflow(wf, "H + H2")
    steps = {c.step: c for c in project.workflow_steps(wid)}
    final = project.get_structure(steps["final"].structure_id)
    np.testing.assert_allclose(final.positions[:, 0], (2.981, 3.75, 7.148))
    assert steps["neb"].structure_id == steps["initial"].structure_id
    workdir = project.get_workflow(wid).workdir
    assert submit_workflow(wf, workdir, cfg, RunSpec()).wait(timeout_s=60) == "done"
    _, check = check_workflow(workdir)
    assert check is not None
    project.record_workflow(wid, check)
    steps = {c.step: c for c in project.workflow_steps(wid)}
    assert {c.status for c in steps.values()} == {"finished"}
    assert steps["final"].results["final_structure_id"] == final.id
    # the workflow goes, the end the user gave stays
    plan = project.plan_deletion(workflow_ids=[wid])
    assert final.id not in {r.id for r in plan.structures}
    project.close()


@posix
def test_cli(h3, cfg, tmp_path, monkeypatch, capsys) -> None:
    wf = h3()
    files = []
    for name, s in (("a", wf.root.structure), ("b", wf.steps[1].options["structure"])):
        s = s if isinstance(s, Structure) else Structure.from_dict(s)
        s.to_ase().write(tmp_path / f"{name}.vasp", format="vasp")
        files.append(str(tmp_path / f"{name}.vasp"))
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(cfg.qe_bin_dir))
    pseudo = str(wf.root.pseudos["H"].path)
    args = ["run", files[0], str(tmp_path / "w"), "--pseudo", f"H={pseudo}", "--study", "neb"]
    args += ["--images", "5", "--keep-order", "--path-threshold", "0.1", "--kspacing", "2"]
    assert main(args) != 0
    assert "Choose the final structure" in capsys.readouterr().err
    assert main([*args, "--final", files[1]]) == 0
    out = capsys.readouterr().out
    assert "barrier: 0.154 eV forward, 0.154 eV backward" in out
    assert "saddle" in out
