# SPDX-License-Identifier: GPL-3.0-or-later
"""Single excitons of a finished BSE run (M6 WP14): ypp beside the workflow's steps, from the
``si-gw`` and ``si-exciton`` fixtures."""

import dataclasses
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunError, RunSpec
from pwgui.core.run.workflow import submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.exciton import (
    DIRECTORY,
    ExcitonError,
    exciton_wavefunction,
    exciton_weights,
    load_exciton_run,
    path_points,
    wavefunction_notes,
    weights_csv,
)
from pwgui.core.workflow.recipes import plan_workflow

DATA = Path(__file__).parents[2] / "data"
FIXTURE = PostOptions(
    path_density=8.0, gw_kspacing=0.7, gw_nbnd=14, gw_block_ry=3.0, gw_rim_points=20000
)
HOLE = (0.29, 0.29, 0.29)
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")


@pytest.fixture
def cfg(fake_qe) -> Config:
    return Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"), yambo_bin_dir=fake_qe)


@pytest.fixture
def finished(cfg, post_run, tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-gw")))
    monkeypatch.setenv("PWGUI_FAKE_EXCITON", str(post_run("si-exciton")))
    lib = PseudoLibrary([DATA / "pseudos"])
    lib.refresh()
    options = CalcOptions(
        occupations="fixed", overrides={"system": {"ecutwfc": 20.0, "ecutrho": 80.0}}
    )
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    calc = build_pw(s, {"Si": lib.get("Si_ONCV_PBE-1.2.upf")}, options)
    job = submit_workflow(plan_workflow(calc, ["bse"], FIXTURE), tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=60) == "done", job.info()
    return tmp_path / "wf"


def runs(tmp_path, part: str) -> int:
    count = tmp_path / "post" / "si-exciton" / "steps" / f"{part}.count"
    return len(count.read_text().splitlines()) if count.exists() else 0


def test_weights_of_an_exciton(finished, cfg, tmp_path) -> None:
    run = load_exciton_run(finished)
    assert run.count == 243
    weights = exciton_weights(run, 1, cfg)
    assert weights.states == (1, 2, 3)  # silicon's lowest exciton is a triplet of states
    assert weights.energy_ev == pytest.approx(run.data.excitons.lowest)
    assert weights.pairs.share.sum() == pytest.approx(1.0)
    where = next((finished / DIRECTORY).iterdir())
    assert "-I ../../steps/p2y" in (where / "args.txt").read_text()
    assert "../../steps/bse/eh,../../steps/gw/qp" in (where / "args.txt").read_text()
    lines = weights_csv(run, weights).splitlines()
    assert lines[0] == "valence_band,conduction_band,k1,k2,k3,share"
    assert len(lines) == 1 + len(weights.pairs.share)
    assert "-0.000000" not in weights_csv(run, weights)
    # asked again, ypp does not run again
    exciton_weights(run, 1, cfg)
    assert runs(tmp_path, "weights") == 1
    assert [p.name for p in (finished / DIRECTORY).iterdir()] == [where.name]


def test_a_new_bse_run_is_read_again(finished, cfg, tmp_path) -> None:
    run = load_exciton_run(finished)
    exciton_weights(run, 1, cfg)
    (finished / "steps/bse/eh/ndb.BS_diago_Q1").write_text("another run\n")
    exciton_weights(run, 1, cfg)
    assert runs(tmp_path, "weights") == 2


def test_wavefunction_of_an_exciton(finished, cfg, tmp_path) -> None:
    run = load_exciton_run(finished)
    wave = exciton_wavefunction(run, 1, HOLE, cfg)
    assert wave.path.is_file()
    assert finished in wave.path.parents
    assert any("denser mesh" in n for n in wavefunction_notes(run, wave))
    held = dataclasses.replace(wave, spread=0.3)
    assert wavefunction_notes(run, held) == []
    assert wavefunction_notes(run, dataclasses.replace(wave, spread=None)) == []
    assert "vanish" in wavefunction_notes(run, dataclasses.replace(held, node=True))[0]
    exciton_wavefunction(run, 1, (0.5, 0.5, 0.5), cfg)  # another place: another run
    assert runs(tmp_path, "wave") == 2


def test_points_of_the_path_on_the_mesh(finished) -> None:
    run = load_exciton_run(finished)
    found = path_points(run)
    assert len(found) == len(run.qp.kpoints) == 4
    assert len(found[0]) == 2  # the path passes twice through the zone's centre
    for i in found[0]:
        assert run.bands.labels[i] is not None
    # equivalent points have the same energies
    columns = run.qp.bands - 1
    mesh = run.qp.dft_ev
    for k, points in enumerate(found):
        for i in points:
            assert run.bands.dft_all_ev[i, columns] == pytest.approx(mesh[k], abs=2e-3)
    assert path_points(dataclasses.replace(run, bands=None)) == [[], [], [], []]


def test_requests_that_cannot_work(finished, cfg, monkeypatch) -> None:
    run = load_exciton_run(finished)
    for state in (0, 244):
        with pytest.raises(ExcitonError, match="1 to 243"):
            exciton_weights(run, state, cfg)
    with pytest.raises(ExcitonError, match="no weights"):
        exciton_weights(run, 200, cfg)  # ypp wrote other states
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "exciton")  # it exits 0: only its log says so
    with pytest.raises(ExcitonError, match="must be positive"):
        exciton_wavefunction(run, 1, HOLE, cfg)
    left = [p.name for p in (finished / DIRECTORY).iterdir()]
    assert not [n for n in left if n.startswith("wave")]  # a failed run is not used again
    with pytest.raises(RunError):
        exciton_weights(run, 2, dataclasses.replace(cfg, yambo_bin_dir=finished))


def test_stopping(finished, cfg, monkeypatch) -> None:
    run = load_exciton_run(finished)
    monkeypatch.setenv("PWGUI_FAKE_HOLD", "exciton")
    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()
    start = time.monotonic()
    with pytest.raises(ExcitonError, match="Stopped"):
        exciton_weights(run, 1, cfg, stop)
    assert time.monotonic() - start < 10
    assert list((finished / DIRECTORY).iterdir()) == []


def test_runs_without_single_excitons(finished) -> None:
    (finished / "steps/p2y/SAVE/ns.wf").unlink()  # a cluster's mirror
    with pytest.raises(ExcitonError, match="cluster"):
        load_exciton_run(finished)
    shutil.rmtree(finished / "steps/excitons")
    with pytest.raises(ExcitonError):
        load_exciton_run(finished)


def test_cli(finished, fake_qe, monkeypatch, capsys) -> None:
    from pwgui.cli.main import main

    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    assert main(["workflow", "exciton", str(finished)]) == 0
    out, _ = capsys.readouterr()
    assert "Exciton 1 at" in out
    assert "states 1 to 3" in out
    assert "wavefunction" not in out
    assert main(["workflow", "exciton", str(finished), "--hole-atom", "1"]) == 0
    out, err = capsys.readouterr()
    assert ".cube" in out
    assert "denser mesh" in err
    assert main(["workflow", "exciton", str(finished), "--hole", "0.5", "0.5", "0.5"]) == 0
    capsys.readouterr()
    assert main(["workflow", "exciton", str(finished), "--state", "999"]) != 0
    assert "1 to 243" in capsys.readouterr().err
    assert np.all(np.isfinite(load_exciton_run(finished).data.excitons.energies_ev))
