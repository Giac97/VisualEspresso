# SPDX-License-Identifier: GPL-3.0-or-later
"""The vibrations property (M6 WP3) and the displacements of a dispersion: steps, replayed runs,
analysis, the CLI."""

import sys
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.phonon import PhononError, read_displacements
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.analysis import analysis_summary
from pwgui.core.workflow.phonon_data import load_modes, load_phonons
from pwgui.core.workflow.recipes import parse_properties, plan_workflow, step_properties
from pwgui.core.workflow.render import render_all
from pwgui.core.workflow.vibration_data import load_vibrations, vibrations_csv
from pwgui.errors import WorkflowError

DATA = Path(__file__).parents[2] / "data"
posix = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")


def test_the_recipe(water) -> None:
    wf = water()
    assert [(s.name, s.program, s.parent) for s in wf.steps] == [
        ("scf", "pw.x", None),
        ("vib", "ph.x", "scf"),
    ]
    assert step_properties(wf.step("vib")) == ("vibrations",)
    rendered = render_all(wf)
    assert all(r.ok for r in rendered.values()), {n: r.issues for n, r in rendered.items()}
    assert "K_POINTS automatic" in str(rendered["scf"].text)
    assert "outdir = '../scf/out'" in str(rendered["vib"].text)
    assert parse_properties("ir,vibration") == ["vibrations"]


def test_phonons_and_vibrations_exclude_each_other(water) -> None:
    rendered = render_all(water(["phonons", "vibrations"]))
    assert "vibrations.phonons" in {i.code for i in rendered["vib"].issues}


@posix
def test_a_replayed_run(water, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("h2o-vibrations")))
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    job = submit_workflow(water(), tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=60) == "done"
    _, check = check_workflow(tmp_path / "wf")
    assert check is not None
    analysis = check.outcomes["vib"].analysis
    assert analysis is not None
    assert "zero-point energy 57" in analysis_summary(analysis)
    data = load_vibrations(tmp_path / "wf")
    assert data.modes is not None
    assert data.structure is not None
    assert data.structure.formula == "H2O"
    assert data.modes.displacements.shape == (3, 3, 3)
    assert vibrations_csv(data.modes).splitlines()[1].startswith("1,1616.9")

    (tmp_path / "wf" / "steps" / "vib" / "results.json.gz").unlink()
    assert load_vibrations(tmp_path / "wf").error
    with pytest.raises(WorkflowError, match="matdyn"):
        load_phonons(tmp_path / "wf")


@posix
def test_displacements_along_a_path(fake_qe, post_run, tmp_path, monkeypatch) -> None:
    """The displacements belong to the plotted q-point although Γ is in the file twice."""
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-phonons")))
    lib = PseudoLibrary([DATA / "pseudos"])
    lib.refresh()
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    calc = build_pw(s, {"Si": lib.get("Si_ONCV_PBE-1.2.upf")}, CalcOptions(occupations="fixed"))
    wf = plan_workflow(calc, ["phonons"], PostOptions(phonon_qspacing=1.0, path_density=10))
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    job = submit_workflow(wf, tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=60) == "done"
    check_workflow(tmp_path / "wf")
    bands = load_phonons(tmp_path / "wf").dispersion
    assert bands is not None
    gammas = [i for i, q in enumerate(bands.q) if np.allclose(q, 0)]
    assert len(gammas) > 1
    for i in gammas:
        modes = load_modes(tmp_path / "wf", bands, i)
        assert modes.structure.nat == 2
        optical = modes.displacements[5]
        assert optical[0] == pytest.approx(-optical[1], abs=1e-3)  # the atoms move oppositely
        acoustic = modes.displacements[0]
        assert acoustic[0] == pytest.approx(acoustic[1], abs=1e-3)

    modes_file = tmp_path / "wf" / "steps" / "phbands" / "pwgui.modes"
    with pytest.raises(PhononError, match="q-point"):
        read_displacements(modes_file, 10_000)
    modes_file.unlink()
    with pytest.raises(WorkflowError, match="missing"):
        load_modes(tmp_path / "wf", bands, 0)


@posix
def test_cli(water, fake_qe, post_run, tmp_path, monkeypatch, capsys) -> None:
    from pwgui.cli.main import _print_vibrations

    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("h2o-vibrations")))
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    job = submit_workflow(water(), tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=60) == "done"
    check_workflow(tmp_path / "wf")
    _print_vibrations(tmp_path / "wf")
    out = capsys.readouterr().out
    assert "1616.9" in out
    assert "zero-point energy" in out
