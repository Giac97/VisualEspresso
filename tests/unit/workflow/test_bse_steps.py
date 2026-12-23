# SPDX-License-Identifier: GPL-3.0-or-later
"""The bse property (M6 WP8): steps, inputs, replayed runs, failures and the CLI."""

import sys
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.analysis import analysis_summary
from pwgui.core.workflow.bse_data import bse_csv, load_bse
from pwgui.core.workflow.recipes import (
    parse_properties,
    plan_workflow,
    step_properties,
    unavailable_properties,
)
from pwgui.core.workflow.render import render_all
from pwgui.errors import WorkflowError

DATA = Path(__file__).parents[2] / "data"
NC = "Si_ONCV_PBE-1.2.upf"
# the settings of the si-gw fixture (tools/make_post_fixtures.py)
FIXTURE = PostOptions(
    path_density=8.0, gw_kspacing=0.7, gw_nbnd=14, gw_block_ry=3.0, gw_rim_points=20000
)
# Yambo 5.3.0's numbers in the fixture (eV)
PINNED = {"gap": 3.148, "lowest": 3.0, "peak": 3.01, "peak_ip": 3.41}
posix = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def si_calc(lib, pseudo=NC):
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    options = CalcOptions(
        occupations="fixed", overrides={"system": {"ecutwfc": 20.0, "ecutrho": 80.0}}
    )
    return build_pw(s, {"Si": lib.get(pseudo)}, options)


def run(lib, fake_qe, workdir, post=FIXTURE):
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"), yambo_bin_dir=fake_qe)
    job = submit_workflow(plan_workflow(si_calc(lib), ["bse"], post), workdir, cfg, RunSpec())
    return job, job.wait(timeout_s=60)


def test_the_recipe_brings_its_gw_run(lib) -> None:
    wf = plan_workflow(si_calc(lib), ["bse"], FIXTURE)
    names = [s.name for s in wf.steps]
    assert names == ["scf", "gwnscf", "p2y", "yinit", "gwbands", "gw", "bse", "excitons"]
    assert [s.name for s in plan_workflow(si_calc(lib), ["gw", "bse"], FIXTURE).steps] == names
    assert wf.step("bse").arguments == ("-I", "../p2y", "-F", "yambo.in", "-J", "eh,../gw/qp")
    assert wf.step("excitons").program == "ypp"
    assert wf.step("excitons").arguments[-1] == "s"
    assert "sorted,../bse/eh,../gw/qp" in wf.step("excitons").arguments
    assert step_properties(wf.step("excitons")) == step_properties(wf.step("bse")) == ("bse",)
    rendered = render_all(wf)
    assert all(r.ok for r in rendered.values()), {n: r.issues for n, r in rendered.items()}
    assert parse_properties("excitons") == ["bse"]


def test_haydock_lists_no_excitons(lib) -> None:
    wf = plan_workflow(si_calc(lib), ["bse"], PostOptions(bse_solver="haydock"))
    assert wf.steps[-1].name == "bse"


def test_refusals(lib) -> None:
    paw = si_calc(lib, "Si.pbe-n-kjpaw_psl.1.0.0.UPF")
    assert "norm-conserving" in unavailable_properties(paw)["bse"]
    assert render_all(plan_workflow(paw, ["bse"]))["bse"].text is None
    wide = render_all(plan_workflow(si_calc(lib), ["bse"], PostOptions(bse_conduction=9)))
    assert wide["bse"].text is None
    assert wide["gw"].text is not None
    assert {i.code for i in wide["bse"].issues} == {"bse.range"}


@posix
def test_results(lib, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-gw")))
    job, state = run(lib, fake_qe, tmp_path / "wf")
    assert state == "done", job.info()
    _, check = check_workflow(tmp_path / "wf")
    assert check is not None
    found = check.outcomes["bse"].analysis
    assert found is not None
    assert found["quantity"] == "epsilon"
    assert "strongest at" in analysis_summary(found)
    assert "Lowest exciton" in analysis_summary(check.outcomes["excitons"].analysis)
    data = load_bse(tmp_path / "wf")
    assert not data.notes
    assert data.spectrum is not None
    assert data.excitons is not None
    assert len(data.excitons.energies_ev) == 27 * 3 * 3  # every pair of bands and k-points
    assert data.direct_gap_ev == pytest.approx(PINNED["gap"], abs=2e-3)
    assert data.excitons.lowest == pytest.approx(PINNED["lowest"], abs=2e-3)
    assert data.binding_ev == pytest.approx(PINNED["gap"] - PINNED["lowest"], abs=4e-3)
    assert data.peak_ev == pytest.approx(PINNED["peak"], abs=0.011)
    assert data.peak_ip_ev == pytest.approx(PINNED["peak_ip"], abs=0.011)
    assert data.peak_ev < data.peak_ip_ev  # the attraction moves absorption down
    lines = bse_csv(data).splitlines()
    assert lines[0].startswith("energy_ev,im_eps,re_eps")
    assert len(lines) == 1002


@posix
def test_energies_of_dft_are_an_error(lib, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    steps = post_run("si-gw")
    report = next((steps / "bse").glob("r-eh_*"))
    report.write_text(report.read_text() + " [WARNING] I/O problems in reading QP database\n")
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(steps))
    _, state = run(lib, fake_qe, tmp_path / "wf")
    assert state == "done"  # as far as Yambo knows
    _, check = check_workflow(tmp_path / "wf")
    assert check is not None
    assert "DFT ones instead" in str(check.outcomes["bse"].analysis_error)
    data = load_bse(tmp_path / "wf")
    assert data.spectrum is None
    assert "DFT ones instead" in data.error


@posix
def test_ypp_without_excitons_fails(lib, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-gw")))
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "ypp")
    job, state = run(lib, fake_qe, tmp_path / "wf")
    assert state == "failed"
    assert job.step_states()["bse"] == "done"
    data = load_bse(tmp_path / "wf")
    assert data.spectrum is not None  # still shown
    assert data.binding_ev is None
    assert data.notes == ("Step excitons: failed.",)


def test_workflows_without_a_spectrum(lib, tmp_path) -> None:
    import json

    wf = plan_workflow(si_calc(lib), ["gw"])
    (tmp_path / "workflow.json").write_text(json.dumps(wf.to_dict()))
    with pytest.raises(WorkflowError, match="no absorption"):
        load_bse(tmp_path)
    wf = plan_workflow(si_calc(lib), ["bse"])
    (tmp_path / "workflow.json").write_text(json.dumps(wf.to_dict()))
    assert "not finished" in load_bse(tmp_path).error
    with pytest.raises(WorkflowError, match="no spectrum"):
        bse_csv(load_bse(tmp_path))


@posix
def test_cli(lib, fake_qe, post_run, tmp_path, monkeypatch, capsys) -> None:
    from pwgui.cli.main import main

    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-gw")))
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(DATA / "pseudos"))
    cif = tmp_path / "si.cif"
    bulk("Si", "diamond", a=5.431).write(cif)
    settings = "--set system.ecutwfc=20 --set system.ecutrho=80 --insulator --quiet"
    prop = "--properties bse --gw-kspacing 0.7 --gw-bands 14 --gw-block 3 --bse-range 3 3"
    where = [str(cif), str(tmp_path / "wf"), "--pseudo", f"Si={NC}"]
    code = main(["run", *where, *settings.split(), *prop.split()])
    out, err = capsys.readouterr()
    assert code == 0, err
    assert "Absorption with excitons" in out
    assert "binding energy" in out
