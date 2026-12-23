# SPDX-License-Identifier: GPL-3.0-or-later
"""The gw property (M6 WP7): steps, inputs, replayed runs, failures, resuming, decks, the CLI."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.export import export_workflow_deck
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, resume_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.analysis import analysis_summary
from pwgui.core.workflow.electronic_data import load_electronic
from pwgui.core.workflow.gw_data import CheckResult, GwData, gw_csv, load_gw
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
    path_density=8.0,
    gw_kspacing=0.7,
    gw_nbnd=14,
    gw_block_ry=3.0,
    gw_rim_points=20000,
    gw_check=True,
)
posix = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def si_calc(lib, pseudo=NC, **options):
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    options.setdefault("occupations", "fixed")
    options.setdefault("overrides", {"system": {"ecutwfc": 20.0, "ecutrho": 80.0}})
    return build_pw(s, {"Si": lib.get(pseudo)}, CalcOptions(**options))


def config(fake_qe) -> Config:
    return Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"), yambo_bin_dir=fake_qe)


# ---------------------------------------------------------------------- planning
def test_the_recipe(lib) -> None:
    wf = plan_workflow(si_calc(lib), ["gw"], FIXTURE)
    assert [(s.name, s.program, s.parent) for s in wf.steps] == [
        ("scf", "pw.x", None),
        ("gwnscf", "pw.x", "scf"),
        ("p2y", "p2y", "gwnscf"),
        ("yinit", "yambo", "p2y"),
        ("gwbands", "pw.x", "scf"),
        ("gw", "yambo", "yinit"),
        *((n, "yambo", "yinit") for n in ("gwb50", "gwb75", "gwg50", "gwg75")),
    ]
    assert all(step_properties(s) == ("gw",) for s in wf.steps[1:])
    assert wf.step("p2y").arguments == ("-I", "../gwnscf/out/pwgui.save")
    assert wf.step("yinit").arguments == ("-I", "../p2y")  # no input file: the setup
    assert wf.step("gw").arguments == ("-I", "../p2y", "-F", "yambo.in", "-J", "qp")
    rendered = render_all(wf)
    assert all(r.ok for r in rendered.values()), {n: r.issues for n, r in rendered.items()}
    assert "force_symmorphic = .true." in str(rendered["gwnscf"].text)
    assert "force_symmorphic" not in str(rendered["scf"].text)
    assert "NGsBlkXp= 1.5  Ry" in str(rendered["gwg50"].text)
    assert "  1 | 7 |" in str(rendered["gwb50"].text)
    assert rendered["gwbands"].kpath is not None
    assert "gwb50" not in [s.name for s in plan_workflow(si_calc(lib), ["gw"]).steps]
    assert parse_properties("GW,g0w0,yambo") == ["gw"]


def test_the_band_run_covers_the_corrected_bands(lib) -> None:
    wide = PostOptions(gw_conduction=20)
    text = str(render_all(plan_workflow(si_calc(lib), ["gw"], wide))["gwbands"].text)
    assert "nbnd = 24" in text


def test_steps_survive_the_recipe_file(lib) -> None:
    from pwgui.core.workflow.model import Workflow

    wf = plan_workflow(si_calc(lib), ["gw"], FIXTURE)
    again = Workflow.from_dict(wf.to_dict())
    texts = {n: r.text for n, r in render_all(wf).items()}
    assert {n: r.text for n, r in render_all(again).items()} == texts


def test_after_a_relaxation(lib) -> None:
    wf = plan_workflow(si_calc(lib, calculation="vc-relax"), ["gw"])
    assert wf.step("gwnscf").parent == "scf"
    assert render_all(wf)["gw"].provisional


def test_refusals_stop_every_step(lib) -> None:
    paw = si_calc(lib, "Si.pbe-n-kjpaw_psl.1.0.0.UPF")
    assert "norm-conserving" in unavailable_properties(paw)["gw"]
    assert "gw" not in unavailable_properties(si_calc(lib))
    rendered = render_all(plan_workflow(paw, ["gw"]))
    for name in ("gwnscf", "p2y", "yinit", "gw"):
        assert rendered[name].text is None
        assert "gw.uspp" in {i.code for i in rendered[name].issues}


# ---------------------------------------------------------------------- replayed runs
@pytest.fixture
def finished(lib, fake_qe, post_run, tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-gw")))
    wf = plan_workflow(si_calc(lib), ["gw"], FIXTURE)
    job = submit_workflow(wf, tmp_path / "wf", config(fake_qe), RunSpec(nprocs=2))
    assert job.wait(timeout_s=90) == "done", job.info()
    return tmp_path / "wf"


@posix
def test_results(finished) -> None:
    _, check = check_workflow(finished)
    assert check is not None
    analysis = check.outcomes["gw"].analysis
    assert analysis is not None
    assert analysis["kind"] == "gw"
    assert analysis_summary(analysis) == ("GW gap 1.13 eV (DFT 0.71), direct 3.15 eV (DFT 2.55)")
    data = load_gw(finished)
    assert not data.notes
    assert data.nbnd == 14
    assert data.block_ry == 3.0
    assert data.bands is not None
    # along the path the edges are between mesh points: DFT there, corrections interpolated
    assert data.bands.dft_gap.gap_ev == pytest.approx(0.561, abs=2e-3)
    assert data.bands.qp_gap.gap_ev == pytest.approx(0.959, abs=2e-3)
    assert data.bands.labels[data.bands.qp_gap.vbm_k] == "Γ"
    # Γ is on both: the same numbers
    assert data.bands.qp_gap.direct_ev == pytest.approx(data.qp_gap.direct_ev, abs=1e-3)
    lines = gw_csv(data).splitlines()
    assert lines[0] == "k1,k2,k3,band,e_dft_ev,e_qp_ev,correction_ev,z"
    assert len(lines) == 1 + 4 * 8


@posix
def test_convergence_ignores_equal_matrices(finished) -> None:
    """50 and 75 % of 3 Ry hold the same G-vectors; both are compared with the full matrix."""
    data = load_gw(finished)
    sizes = [(c.block_ry, c.block_size) for c in data.checks if c.parameter == "block"]
    assert sizes == [(1.5, 27), (2.25, 27), (3.0, 51)]
    changes = data.convergence()  # over the same two bands, which every run corrects
    assert changes["bands"] == pytest.approx(-0.108, abs=2e-3)
    assert changes["block"] == pytest.approx(0.087, abs=2e-3)


def test_convergence_without_a_smaller_matrix() -> None:
    checks = tuple(CheckResult("block", 14, ry, 1.0, 2.0, 27) for ry in (2.0, 2.3, 2.5))
    assert GwData("x", "done", checks=checks).convergence() == {}  # unknown, not converged


@posix
def test_its_bands_are_not_the_band_structure_property(finished) -> None:
    assert load_electronic(finished).bands is None


@posix
def test_failures_that_exit_with_zero(lib, fake_qe, tmp_path, monkeypatch) -> None:
    wf = plan_workflow(si_calc(lib), ["gw"], PostOptions(gw_nbnd=14))
    for program, step, code in (("p2y", "p2y", "gw.symmorphic"), ("yambo", "gw", "gw.yambo")):
        monkeypatch.setenv("PWGUI_FAKE_FAIL", program)
        workdir = tmp_path / program
        job = submit_workflow(wf, workdir, config(fake_qe), RunSpec())
        assert job.wait(timeout_s=60) == "failed"
        states = job.step_states()
        assert states[step] == "failed"
        assert states["gwbands"] == "done"  # another branch
        _, check = check_workflow(workdir)
        assert check is not None
        assert [d.code for d in check.outcomes[step].diagnoses] == [code]
        assert load_gw(workdir).energies is None
        assert "not finished" in load_gw(workdir).error
    assert "Dipole ic" in check.outcomes["gw"].diagnoses[0].message


@posix
def test_a_failed_gw_step_resumes(lib, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "yambo")
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-gw")))
    workdir = tmp_path / "wf"
    wf = plan_workflow(si_calc(lib), ["gw"], FIXTURE)
    job = submit_workflow(wf, workdir, config(fake_qe), RunSpec())
    assert job.wait(timeout_s=60) == "failed"
    for old in (workdir / "steps" / "gw").glob("*-gw_fake"):
        os.utime(old, (1, 1))
    monkeypatch.delenv("PWGUI_FAKE_FAIL")
    job = resume_workflow(workdir, config(fake_qe))
    assert job.wait(timeout_s=60) == "done"
    assert load_gw(workdir).qp_gap.gap_ev == pytest.approx(1.133, abs=1e-3)


@posix
def test_energies_that_are_no_numbers_fail_the_step(
    lib, fake_qe, post_run, tmp_path, monkeypatch
) -> None:
    """Seen with the real Yambo 5.3: every energy NaN, then "Game Over" and exit status 0.
    Resuming computes the step again without its databases."""
    recorded = post_run("si-gw")
    table = recorded / "gw" / "o-qp.qp"
    good = table.read_text()
    rows = [
        line if line.startswith("#") else " ".join([*line.split()[:3], *["NaN"] * 10])
        for line in good.splitlines()
    ]
    table.write_text("\n".join(rows) + "\n")
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(recorded))
    workdir = tmp_path / "wf"
    job = submit_workflow(
        plan_workflow(si_calc(lib), ["gw"], FIXTURE), workdir, config(fake_qe), RunSpec()
    )
    assert job.wait(timeout_s=60) == "failed"
    assert job.step_states()["gw"] == "failed"
    _, check = check_workflow(workdir)
    assert [d.code for d in check.outcomes["gw"].diagnoses] == ["gw.nan"]
    (workdir / "steps" / "gw" / "qp").mkdir(exist_ok=True)
    (workdir / "steps" / "gw" / "qp" / "ndb.QP").write_text("NaN")
    table.write_text(good)
    job = resume_workflow(workdir, config(fake_qe))
    assert job.wait(timeout_s=60) == "done"
    assert not (workdir / "steps" / "gw" / "qp" / "ndb.QP").exists()
    assert load_gw(workdir).qp_gap.gap_ev == pytest.approx(1.133, abs=1e-3)


def test_a_workflow_without_gw(lib, tmp_path) -> None:
    import json

    wf = plan_workflow(si_calc(lib), ["bands"])
    (tmp_path / "workflow.json").write_text(json.dumps(wf.to_dict()))
    with pytest.raises(WorkflowError, match="no GW step"):
        load_gw(tmp_path)


# ---------------------------------------------------------------------- decks and the CLI
@posix
def test_deck_runs_yambo_with_its_own_launcher(lib, fake_qe, tmp_path) -> None:
    import shutil

    own = tmp_path / "yambo"
    own.mkdir()
    for name in ("yambo", "p2y", "mpirun"):
        shutil.copy2(fake_qe / name, own / name)
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"), yambo_bin_dir=own)
    wf = plan_workflow(si_calc(lib), ["gw"], PostOptions(gw_nbnd=14))
    deck = export_workflow_deck(wf, tmp_path / "deck", run_spec=RunSpec(nprocs=2), config=cfg)
    script = (deck / "run.sh").read_text()
    assert f"YAMBO_MPIRUN=${{YAMBO_MPIRUN:-${{MPIRUN:-{own / 'mpirun'}}}}}" in script
    assert 'MPIRUN="$YAMBO_MPIRUN" run_step gw "$YAMBO" yambo.out 1 0' in script
    assert f"YAMBO_MPIRUN={own / 'mpirun'}" in (deck / "README.txt").read_text()
    trace = own / "used.txt"
    mpirun = (own / "mpirun").read_text().replace("#!/bin/sh\n", f"#!/bin/sh\necho x >> {trace}\n")
    (own / "mpirun").write_text(mpirun)
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}

    def run(**extra):
        return subprocess.run(
            ["bash", str(deck / "run.sh")], env={**env, **extra}, capture_output=True, text=True
        )

    # the fake launcher needs a prterun on PATH, as Open MPI 5 does: QE's is there
    proc = run()
    assert proc.returncode == 0, proc.stderr
    assert "all steps finished" in proc.stdout
    assert trace.read_text() == "x\n" * 2  # the setup and the GW run; pw.x uses QE's
    trace.unlink()
    assert run(MPIRUN=str(fake_qe / "mpirun")).returncode == 0  # e.g. srun for everything
    assert not trace.exists()


@posix
def test_cli(lib, fake_qe, post_run, tmp_path, monkeypatch, capsys) -> None:
    from pwgui.cli.main import main

    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-gw")))
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(DATA / "pseudos"))
    cif = tmp_path / "si.cif"
    bulk("Si", "diamond", a=5.431).write(cif)
    settings = "--set system.ecutwfc=20 --set system.ecutrho=80 --insulator --quiet --properties gw"
    gw = "--gw-kspacing 0.7 --gw-bands 14 --gw-block 3 --gw-check"
    where = [str(cif), str(tmp_path / "wf"), "--pseudo", f"Si={NC}"]
    code = main(["run", *where, *settings.split(), *gw.split()])
    out, err = capsys.readouterr()
    assert code == 0, err
    assert "G0W0 (Yambo, 3x3x3 k-points, 14 bands, 3 Ry matrix)" in out
    assert "gap, mesh              0.708       1.133" in out
    assert "the last increase of the bands changed the gap by -108 meV: use more bands" in err
