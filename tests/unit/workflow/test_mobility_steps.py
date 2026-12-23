# SPDX-License-Identifier: GPL-3.0-or-later
"""The mobility property (M6 WP9): steps, links, replayed runs, failures, resuming and the CLI."""

import dataclasses
import gzip
import json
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
from pwgui.core.workflow.mobility_data import load_mobility, mobility_csv
from pwgui.core.workflow.model import Workflow
from pwgui.core.workflow.recipes import (
    parse_properties,
    plan_workflow,
    step_properties,
    unavailable_properties,
)
from pwgui.core.workflow.render import render_all
from pwgui.errors import PwguiError

DATA = Path(__file__).parents[2] / "data"
# the settings of the si-mobility fixture (tools/make_post_fixtures.py), whose pseudopotential
# lists the 8 wavefunctions the tests' file does not
FIXTURE = PostOptions(
    phonon_qspacing=1.1,
    wannier_kspacing=0.6,
    wannier_num_wann=8,
    path_density=5,
    mobility_temperatures=(300.0, 400.0),
    mobility_fine_kspacing=0.16,
)
NAMES = [
    *("scf", "enscf", "eproj", "ph", "q2r", "phbands", "phdos"),
    *("epw", "mob_electrons", "mob_holes"),
]
# EPW 5.9's numbers in the fixture (cm²/Vs at 300 and 400 K; eV)
PINNED = {"electrons": [1267.43, 650.865], "holes": [8.666, 18.885]}
EDGES = {"electrons": 6.5735, "holes": 6.1081}
posix = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def si_calc(lib, **options):
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    settings = {"occupations": "fixed", **options}
    return build_pw(s, {"Si": lib.get("Si_ONCV_PBE-1.2.upf")}, CalcOptions(**settings))


def config(fake_qe) -> Config:
    return Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))


def run(lib, fake_qe, workdir, post=FIXTURE):
    wf = plan_workflow(si_calc(lib), ["mobility"], post)
    job = submit_workflow(wf, workdir, config(fake_qe), RunSpec(nprocs=2))
    return job, job.wait(timeout_s=90)


def test_the_recipe_brings_the_phonon_steps(lib) -> None:
    wf = plan_workflow(si_calc(lib), ["mobility"], FIXTURE)
    assert [s.name for s in wf.steps] == NAMES
    assert [s.name for s in plan_workflow(si_calc(lib), ["phonons", "mobility"], FIXTURE).steps] \
        == NAMES  # fmt: skip
    assert wf.step("epw").parent == "ph"
    assert wf.step("epw").needs == ("enscf", "eproj")
    assert wf.root.get("electrons", "conv_thr") == 1e-12  # the phonons' SCF
    for name in ("enscf", "eproj", "epw", "mob_holes"):
        assert step_properties(wf.step(name)) == ("mobility",)
    assert Workflow.from_dict(json.loads(json.dumps(wf.to_dict()))).to_dict() == wf.to_dict()
    assert parse_properties("epw") == ["mobility"]
    one = dataclasses.replace(FIXTURE, mobility_carriers="holes")
    assert plan_workflow(si_calc(lib), ["mobility"], one).steps[-2].name == "epw"


def test_only_a_mobility_keeps_the_potentials(lib) -> None:
    text = {
        prop: render_all(plan_workflow(si_calc(lib), [prop], FIXTURE))["ph"].text
        for prop in ("phonons", "mobility")
    }
    assert "fildvscf = 'dvscf'" in text["mobility"]
    assert "fildvscf" not in text["phonons"]


def test_inputs_wait_for_what_they_read(lib, tmp_path) -> None:
    wf = plan_workflow(si_calc(lib), ["mobility"], FIXTURE)
    rendered = render_all(wf)
    assert all(r.ok for r in rendered.values()), {n: r.issues for n, r in rendered.items()}
    waiting = [n for n, r in rendered.items() if r.provisional]
    assert waiting == ["epw", "mob_electrons", "mob_holes"]
    with pytest.raises(PwguiError):  # a deck cannot hold them
        export_workflow_deck(wf, tmp_path / "deck")


def test_beside_wannier90(lib) -> None:
    """Both have a projectability step: each reads its own."""
    wf = plan_workflow(
        si_calc(lib), ["wannier", "mobility"], dataclasses.replace(FIXTURE, wannier_mode="erfc")
    )
    names = [s.name for s in wf.steps]
    assert "wproj" in names
    assert "eproj" in names
    assert all(r.ok for r in render_all(wf).values())


def test_refusals(lib) -> None:
    assert "mobility" not in unavailable_properties(si_calc(lib))
    metal = si_calc(lib, occupations="smearing")
    assert "band gap" in unavailable_properties(metal)["mobility"]
    magnetic = unavailable_properties(si_calc(lib, spin="collinear"))
    assert "spin" in magnetic["mobility"]
    rendered = render_all(plan_workflow(metal, ["mobility"], FIXTURE))
    assert rendered["epw"].text is None
    assert rendered["ph"].text is not None


@posix
def test_results(lib, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-mobility")))
    job, state = run(lib, fake_qe, tmp_path / "wf")
    assert state == "done", job.info()
    steps = tmp_path / "wf" / "steps"
    link = steps / "epw" / "save" / "pwgui.dvscf_q2"
    assert link.is_symlink()
    assert not link.readlink().is_absolute()  # the directory can be moved
    _, check = check_workflow(tmp_path / "wf")
    assert check is not None
    assert "Electron mobility" in analysis_summary(check.outcomes["mob_electrons"].analysis)
    data = load_mobility(tmp_path / "wf")
    assert [m.carrier for m in data.carriers] == ["electrons", "holes"]
    assert data.fine_mesh == (13, 13, 13)
    for m, pinned in zip(data.carriers, PINNED.values(), strict=True):
        assert m.average == pytest.approx(pinned, rel=1e-3)
        assert m.converged
    electrons = data.carriers[0].average
    assert electrons[1] < electrons[0]  # more phonons (the holes need a finer mesh to show it)
    # the window starts at the edges of the interpolated bands
    text = (steps / "mob_electrons" / "epw.in").read_text()
    edge = float(next(x for x in text.splitlines() if "fermi_energy" in x).split("=")[1])
    assert edge == pytest.approx(EDGES["electrons"], abs=1e-3)
    # 4×4×4 k-points: the Wannier functions split silicon's equivalent valleys
    assert any("symmetry" in n and "electrons" in n for n in data.notes)
    # 13×13×13 fine points
    assert any("fine mesh is too coarse for the electrons" in n for n in data.notes)
    # 4×4×4 k-points in the SCF: silicon's Born charges are far from 0
    assert any("Born charges add up" in n for n in data.notes)
    # impurities (WP12), as a run with them would have left its input
    assert not any("impurities" in n for n in data.notes)
    inp = steps / "mob_electrons" / "epw.in"
    results = steps / "mob_electrons" / "results.json.gz"
    for density, resolved in ((1e17, False), (1e21, True)):
        inp.write_text(text.replace("  temps", f"  ii_n = {density:e}\n  temps", 1))
        stored = json.loads(gzip.decompress(results.read_bytes()))
        body = stored if "concentration_cm3" in stored else stored["data"]
        body["concentration_cm3"] = density
        results.write_bytes(gzip.compress(json.dumps(stored).encode()))
        doped = load_mobility(tmp_path / "wf")
        assert doped.impurities_cm3 == density
        assert any("impurities scatter" in n for n in doped.notes) is not resolved
    assert mobility_csv(data).count("\n") == 5
    assert mobility_csv(data).startswith("carrier,temperature_k")


@posix
def test_unconverged_wannier_functions_are_reported(
    lib, fake_qe, post_run, tmp_path, monkeypatch
) -> None:
    source = post_run("si-mobility")
    wout = source / "epw" / "pwgui.wout"
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(source))
    run(lib, fake_qe, tmp_path / "good")
    assert not any("did not converge" in n for n in load_mobility(tmp_path / "good").notes)
    lines = wout.read_text().splitlines()
    last = max(i for i, line in enumerate(lines) if "<-- CONV" in line)
    lines[last] = "    200    -0.342E-01     0.1034482988       15.9305019201      52.61  <-- CONV"
    wout.write_text("\n".join(lines))
    run(lib, fake_qe, tmp_path / "bad")
    assert "Wannier functions did not converge" in load_mobility(tmp_path / "bad").notes[0]


@posix
def test_a_missing_run_leaves_the_other_carrier(
    lib, fake_qe, post_run, tmp_path, monkeypatch
) -> None:
    source = post_run("si-mobility")
    (source / "mob_electrons" / "epw.out").write_text("nothing\n")
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(source))
    run(lib, fake_qe, tmp_path / "wf")
    data = load_mobility(tmp_path / "wf")
    assert [m.carrier for m in data.carriers] == ["holes"]
    assert "mob_electrons" in " ".join(data.notes)


@posix
def test_failure_and_resume(lib, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-mobility")))
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "epw.x")
    job, state = run(lib, fake_qe, tmp_path / "wf")
    assert state == "failed"
    assert job.step_states()["mob_holes"] == "skipped"
    data = load_mobility(tmp_path / "wf")
    assert not data.carriers
    assert "skipped" in data.error
    # scratch of the stopped attempt: the fake refuses to start on it, as links replace links
    stale = tmp_path / "wf" / "steps" / "epw" / "save" / "old"
    stale.write_text("x")
    monkeypatch.delenv("PWGUI_FAKE_FAIL")
    job = resume_workflow(tmp_path / "wf", config(fake_qe))
    assert job.wait(timeout_s=90) == "done", job.info()
    assert not stale.exists()
    assert (tmp_path / "wf" / "steps" / "ph" / "pwgui.dyn0").exists()  # links are not followed
    assert load_mobility(tmp_path / "wf").carriers


@posix
def test_needs_every_step_it_reads(lib, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-mobility")))
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "projwfc.x")
    job, state = run(lib, fake_qe, tmp_path / "wf")
    assert state == "failed"
    assert job.step_states()["ph"] == "done"
    assert job.info()["steps"]["epw"]["error"] == "Not run: step 'eproj' did not finish."
