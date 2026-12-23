# SPDX-License-Identifier: GPL-3.0-or-later
"""The phonons property (M6 WP1): steps, inputs, replayed runs, analysis, export and the CLI."""

import sys
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.export import export_workflow_deck
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.analysis import analysis_summary
from pwgui.core.workflow.phonon_data import dispersion_csv, load_phonons, thermo_csv
from pwgui.core.workflow.recipes import (
    parse_properties,
    plan_workflow,
    step_properties,
    unavailable_properties,
)
from pwgui.core.workflow.render import render_all

DATA = Path(__file__).parents[2] / "data"
PAW = "Si.pbe-n-kjpaw_psl.1.0.0.UPF"
# the settings of the si-phonons fixture (tools/make_post_fixtures.py)
FIXTURE = PostOptions(
    phonon_qspacing=1.0, phonon_dos_qspacing=0.2, phonon_dos_step_cm1=4.0, path_density=10
)
posix = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def si_calc(lib, **options):
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    options.setdefault("occupations", "fixed")
    return build_pw(s, {"Si": lib.get(PAW)}, CalcOptions(**options))


def test_the_recipe(lib) -> None:
    wf = plan_workflow(si_calc(lib), ["phonons"])
    assert [(s.name, s.program, s.parent) for s in wf.steps] == [
        ("scf", "pw.x", None),
        ("ph", "ph.x", "scf"),
        ("q2r", "q2r.x", "ph"),
        ("phbands", "matdyn.x", "q2r"),
        ("phdos", "matdyn.x", "q2r"),
    ]
    assert all(step_properties(s) == ("phonons",) for s in wf.steps[1:])
    rendered = render_all(wf)
    assert all(r.ok for r in rendered.values()), {n: r.issues for n, r in rendered.items()}
    assert "conv_thr = 1.0d-12" in str(rendered["scf"].text)
    assert "outdir = '../scf/out'" in str(rendered["ph"].text)
    assert "fildyn = '../ph/pwgui.dyn'" in str(rendered["q2r"].text)
    assert "flfrc = '../q2r/pwgui.fc'" in str(rendered["phdos"].text)
    assert rendered["phbands"].kpath is not None
    assert rendered["phdos"].kpath is None
    assert parse_properties("phonon,ph") == ["phonons"]


def test_phonons_run_after_the_steps_that_copy_the_scf(lib) -> None:
    """ph.x fills the SCF's outdir with scratch files: nscf and bands steps copy it before."""
    wf = plan_workflow(si_calc(lib), ["phonons", "bands", "dos"])
    names = [s.name for s in wf.steps]
    assert names.index("ph") > max(names.index("bands"), names.index("nscf"))


def test_after_a_relaxation(lib) -> None:
    wf = plan_workflow(si_calc(lib, calculation="vc-relax"), ["phonons"])
    assert wf.step("ph").parent == "scf"
    rendered = render_all(wf)
    assert rendered["phbands"].provisional  # the path is the relaxed cell's


def test_refusals_stop_every_phonon_step(lib) -> None:
    calc = si_calc(lib, functional="HSE")
    assert "phonons" in unavailable_properties(calc)
    assert "phonons" not in unavailable_properties(si_calc(lib))
    rendered = render_all(plan_workflow(calc, ["phonons"]))
    assert rendered["ph"].text is None
    assert "phonon.hybrid" in {i.code for i in rendered["ph"].issues}


def test_the_metal_warning_is_said_once(lib) -> None:
    rendered = render_all(plan_workflow(si_calc(lib, occupations="smearing"), ["phonons"]))
    assert all(r.ok for r in rendered.values())
    found = [n for n, r in rendered.items() if "phonon.metal" in {i.code for i in r.issues}]
    assert found == ["ph"]


def test_user_parameters(lib) -> None:
    import dataclasses

    wf = plan_workflow(si_calc(lib), ["phonons"])

    def with_ph(parameters):
        steps = tuple(
            dataclasses.replace(s, options={**s.options, "parameters": parameters})
            if s.name == "ph"
            else s
            for s in wf.steps
        )
        return render_all(dataclasses.replace(wf, steps=steps))["ph"]

    assert "alpha_mix(1) = 0.3" in str(with_ph({"alpha_mix(1)": 0.3}).text)
    assert "phonon.managed" in {i.code for i in with_ph({"outdir": "x"}).issues}


def test_custom_path_errors_are_issues(lib) -> None:
    rendered = render_all(plan_workflow(si_calc(lib), ["phonons"], PostOptions(path="GQ")))
    assert "kpath.invalid" in {i.code for i in rendered["phbands"].issues}
    assert rendered["phdos"].ok


@posix
def test_a_replayed_run(lib, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-phonons")))
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    wf = plan_workflow(si_calc(lib), ["phonons"], FIXTURE, name="Si")
    job = submit_workflow(wf, tmp_path / "wf", cfg, RunSpec(nprocs=2))
    assert job.wait(timeout_s=60) == "done"
    _, check = check_workflow(tmp_path / "wf")
    assert check is not None
    outcomes = check.outcomes
    assert {n: o.analysis_error for n, o in outcomes.items() if o.analysis_error} == {}
    bands, dos = outcomes["phbands"].analysis, outcomes["phdos"].analysis
    assert bands is not None
    assert dos is not None
    assert not bands["imaginary"]
    assert "517" in analysis_summary(bands)
    assert analysis_summary(dos) == "zero-point energy 124.0 meV"

    data = load_phonons(tmp_path / "wf")
    assert data.error == ""
    assert data.q_mesh == (3, 3, 3)
    assert data.dispersion is not None
    assert data.dispersion.range_cm1[1] == pytest.approx(517.2, abs=0.1)
    assert data.dispersion.epsilon is not None
    branches = data.dispersion.branches()
    assert len(branches) == 6
    assert np.isnan(branches[0][0]).sum() == 1  # the K|U break
    assert data.thermo is not None
    assert list(data.partial_by_kind()) == ["Si"]
    assert data.dos is not None
    assert data.partial_by_kind()["Si"] == pytest.approx(data.dos.total, rel=1e-3, abs=1e-6)
    assert len(dispersion_csv(data.dispersion).splitlines()) == 1 + len(data.dispersion.q)
    assert thermo_csv(data.thermo).splitlines()[0].startswith("T_K,F_eV")


@posix
def test_unfinished_and_failed(lib, fake_qe, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "ph.x")
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    job = submit_workflow(plan_workflow(si_calc(lib), ["phonons"]), tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=60) == "failed"
    data = load_phonons(tmp_path / "wf")
    assert data.dispersion is None
    assert data.thermo is None
    assert "has not finished" in data.error


def test_ph_not_converged_is_diagnosed(tmp_path) -> None:
    """phqscf.f90 prints this and stops, without a CRASH file."""
    from pwgui.core.qe.post_diagnose import diagnose_post
    from pwgui.core.run.local import RunResult

    out = tmp_path / "ph.out"
    result = RunResult("failed", 1, tmp_path, (), 1.0, out, tmp_path / "ph.err", None)
    out.write_text("\n     No convergence has been achieved \n")
    assert [d.code for d in diagnose_post(result)] == ["phonon.not_converged"]
    out.write_text("\n     Convergence has been achieved \n")
    assert diagnose_post(result) == []


def test_export(lib, tmp_path) -> None:
    deck = export_workflow_deck(plan_workflow(si_calc(lib), ["phonons"]), tmp_path / "deck")
    script = (deck / "run.sh").read_text()
    for program in ("ph.x", "q2r.x", "matdyn.x"):
        assert program in script
    assert (deck / "steps" / "phbands" / "kpath.json").is_file()
