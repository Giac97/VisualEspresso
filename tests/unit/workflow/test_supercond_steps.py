# SPDX-License-Identifier: GPL-3.0-or-later
"""The superconductivity property (M6 WP13): steps, replayed runs, steps that are not needed,
another μ*, failures and the CLI."""

import dataclasses
import sys
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.jobfile import has_nan
from pwgui.core.run.local import RunSpec
from pwgui.core.run.retry import retry_workflow
from pwgui.core.run.workflow import check_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.analysis import analysis_summary
from pwgui.core.workflow.model import Workflow
from pwgui.core.workflow.recipes import (
    parse_properties,
    plan_from_options,
    plan_workflow,
    step_properties,
)
from pwgui.core.workflow.render import render_all
from pwgui.core.workflow.revise import rebuild, with_setting, workflow_options
from pwgui.core.workflow.supercond_data import load_supercond, supercond_csv
from pwgui.errors import WorkflowError

DATA = Path(__file__).parents[2] / "data"
# the settings of the al-supercond fixture (tools/make_post_fixtures.py)
FIXTURE = PostOptions(
    phonon_qspacing=1.1,
    wannier_kspacing=0.55,
    wannier_num_wann=4,
    path_density=5,
    supercond_gap="anisotropic",
    supercond_temperatures=(1.5, 2.5),
)
NAMES = [
    *("scf", "enscf", "eproj", "ph", "q2r", "phbands", "phdos"),
    *("epw", "a2f", "tc", "gap"),
]
posix = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos", DATA / "pseudos-metal"])
    library.refresh()
    return library


def al_calc(lib, **options):
    s = Structure.from_ase(bulk("Al", "fcc", a=4.05), label="Al")
    settings = {
        "occupations": "smearing",
        "kspacing": 0.25,
        "overrides": {"system": {"ecutwfc": 30.0, "ecutrho": 120.0}},
        **options,
    }
    return build_pw(s, {"Al": lib.get("Al.pbe-n-kjpaw_psl.1.0.0.UPF")}, CalcOptions(**settings))


def config(fake_qe) -> Config:
    return Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))


def run(lib, fake_qe, workdir, **post):
    wf = plan_workflow(
        al_calc(lib), ["superconductivity"], dataclasses.replace(FIXTURE, **post), name="Al"
    )
    job = submit_workflow(wf, workdir, config(fake_qe), RunSpec(nprocs=2))
    return job, job.wait(timeout_s=90)


def test_the_recipe(lib) -> None:
    wf = plan_workflow(al_calc(lib), ["superconductivity"], FIXTURE)
    assert [s.name for s in wf.steps] == NAMES
    assert wf.step("gap").needs == ("tc",)
    for name in ("enscf", "eproj", "epw", "a2f", "tc", "gap"):
        assert step_properties(wf.step(name)) == ("superconductivity",)
    assert Workflow.from_dict(wf.to_dict()).to_dict() == wf.to_dict()
    assert parse_properties("tc") == ["superconductivity"]
    only_tc = dataclasses.replace(FIXTURE, supercond_gap="none")
    assert plan_workflow(al_calc(lib), ["superconductivity"], only_tc).steps[-1].name == "tc"
    rendered = render_all(wf)
    assert all(r.ok for r in rendered.values()), {n: r.issues for n, r in rendered.items()}
    assert [n for n, r in rendered.items() if r.provisional] == ["epw", "a2f", "tc", "gap"]


def test_not_beside_a_mobility(lib) -> None:
    with pytest.raises(WorkflowError, match="choose one"):
        plan_workflow(al_calc(lib), ["mobility", "superconductivity"], FIXTURE)


@posix
def test_a_replayed_run(lib, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("al-supercond")))
    job, state = run(lib, fake_qe, tmp_path / "wf")
    assert state == "done", job.info()
    _, check = check_workflow(tmp_path / "wf")
    assert check is not None
    assert not [o.analysis_error for o in check.outcomes.values() if o.analysis_error]
    text = {n: analysis_summary(check.outcomes[n].analysis) for n in ("a2f", "tc", "gap")}
    assert text["a2f"].startswith("λ = 0.")
    assert "Allen–Dynes" in text["a2f"]
    assert "isotropic" in text["tc"]
    assert " to " in text["gap"]
    data = load_supercond(tmp_path / "wf")
    assert data.state == "done"
    assert data.error == ""
    assert (data.k_mesh, data.q_mesh) == ((18, 18, 18), (9, 9, 9))
    estimate = data.estimate()
    assert estimate is not None
    assert data.tc is not None
    assert 0.5 * estimate.allen_dynes < data.tc < 2 * estimate.allen_dynes
    assert data.gap_ratio is None  # of the isotropic gap only
    assert len(data.distributions) == 2
    # everything that is wrong with this coarse run
    for part in ("symmetry", "fine k-mesh does not sample", "have no gap"):
        assert any(part in note for note in data.notes), (part, data.notes)
    rows = supercond_csv(data).splitlines()
    assert rows[0] == "energy_mev,a2f,lambda_cumulative"
    assert rows[501:503] == [
        "",
        "temperature_k,gap_mev,lowest_mev,highest_mev,free_energy_mev,converged",
    ]
    assert len(rows) == 505


@posix
def test_steps_without_a_superconductor_are_not_needed(
    lib, fake_qe, post_run, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("al-supercond")))
    job, state = run(lib, fake_qe, tmp_path / "wf", supercond_muc=0.8)
    assert state == "done", job.info()
    states = job.step_states()
    assert (states["a2f"], states["tc"], states["gap"]) == ("done", "skipped", "skipped")
    data = load_supercond(tmp_path / "wf")
    assert data.state == "done"
    assert data.spectrum is not None
    assert data.tc is None
    assert any("Not needed" in note for note in data.notes)
    # a smaller μ* solves the equations on the same coupling
    wf = Workflow.load(tmp_path / "wf" / "workflow.json")
    options, notes = workflow_options(wf)
    assert notes == []
    options = with_setting(options, "supercond_muc=0.1")
    revised = plan_from_options(rebuild(wf.root, options), options, wf.name)
    before = (tmp_path / "wf" / "steps" / "a2f" / "epw.out").stat().st_mtime_ns
    job = retry_workflow(tmp_path / "wf", revised, config(fake_qe))
    assert job.wait(timeout_s=90) == "done", job.info()
    assert (tmp_path / "wf" / "steps" / "a2f" / "epw.out").stat().st_mtime_ns == before
    data = load_supercond(tmp_path / "wf")
    assert data.tc is not None
    assert data.muc == 0.1
    assert not any("Not needed" in note for note in data.notes)


@posix
def test_a_coupling_that_is_not_a_number(lib, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    source = post_run("al-supercond")
    (source / "epw" / "decay.epmate").write_text("#  R   max\n   9.92   NaN\n")
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(source))
    job, state = run(lib, fake_qe, tmp_path / "wf")
    assert state == "failed"
    assert job.step_states()["epw"] == "failed"
    assert has_nan(tmp_path / "wf" / "steps" / "epw", "epw.x")
    _, check = check_workflow(tmp_path / "wf")
    assert check is not None
    assert "epw.nan" in [d.code for d in check.outcomes["epw"].diagnoses]
    data = load_supercond(tmp_path / "wf")
    assert data.spectrum is None
    assert "a2f" in data.error


@posix
def test_the_cli(lib, fake_qe, post_run, tmp_path, monkeypatch, capsys) -> None:
    from pwgui.cli.main import _print_supercond

    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("al-supercond")))
    run(lib, fake_qe, tmp_path / "wf")
    _print_supercond(tmp_path / "wf")
    found = capsys.readouterr()
    assert "Allen–Dynes" in found.out
    assert "anisotropic gap" in found.out
    assert "note: " in found.err
