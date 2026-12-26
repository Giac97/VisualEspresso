# SPDX-License-Identifier: GPL-3.0-or-later
"""Lattice thermal conductivity (M9 WP2): the runs, the fit and phono3py on a real calculation
(fixture ``si-phono3py``)."""

import dataclasses
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from pwgui.core.qe.options import CalcOptions, ScanOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.structure import build
from pwgui.core.structure.model import Structure
from pwgui.core.workflow import conductivity as kappa
from pwgui.core.workflow import displacements
from pwgui.core.workflow.conductivity import ConductivitySettings
from pwgui.core.workflow.model import Workflow
from pwgui.core.workflow.recipes import plan_from_options
from pwgui.core.workflow.render import render_all
from pwgui.core.workflow.revise import workflow_options
from pwgui.core.workflow.variants import (
    VariantOptions,
    describe,
    random_displacements,
    variant_structure,
)
from pwgui.errors import WorkflowError

pytest.importorskip("phono3py")
pytest.importorskip("symfc")
DATA = Path(__file__).parents[2] / "data"
posix = pytest.mark.skipif(sys.platform == "win32", reason="fake programs are shell scripts")
SMALL = ConductivitySettings(mesh=(6, 6, 6))


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def si() -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=5.40), label="Si")


def options(**scan) -> CalcOptions:
    return CalcOptions(
        precision="low",
        occupations="fixed",
        kspacing=0.55,
        study="phono3py",
        scan=ScanOptions(**{"phonon_supercell": (2, 2, 2), **scan}),
        overrides={"system": {"ecutwfc": 20.0, "ecutrho": 80.0}},
    )


def plan(lib, structure=None, opts=None) -> Workflow:
    s = structure or si()
    opts = opts or options()
    pseudos = {kind: lib.for_element(s.kind_table()[kind])[0] for kind in dict.fromkeys(s.kinds)}
    return plan_from_options(build_pw(s, pseudos, opts), opts, "Si")


# ------------------------------------------------------------------------------- the runs
def test_random_displacements_are_reproducible() -> None:
    moves = random_displacements(5, 0.03, 7)
    assert np.linalg.norm(moves, axis=1) == pytest.approx(0.03)
    assert random_displacements(5, 0.03, 7).tolist() == moves.tolist()
    assert not np.allclose(random_displacements(5, 0.03, 8), moves)
    # the stored studies depend on this stream: it must never change
    assert moves[0] == pytest.approx([0.02891653, -0.00796988, 0.00056139], abs=1e-8)


def test_the_steps(lib) -> None:
    wf = plan(lib)
    assert [(s.name, s.kind) for s in wf.steps] == [
        ("scf", "pw"),
        *((f"rand_00{i}", "variant") for i in (1, 2, 3, 4)),
    ]
    assert wf.study is not None
    assert wf.study.options["needed"] == 4
    assert Workflow.from_dict(wf.to_dict()).steps == wf.steps
    calc = render_all(wf)["rand_002"].calculation
    assert calc is not None
    assert calc.structure.nat == 16
    assert calc.get("control", "tprnfor") is True
    assert calc.get("electrons", "conv_thr") == pytest.approx(1.6e-13, abs=0)
    moved = calc.structure.positions - build.supercell(si(), (2, 2, 2)).positions
    assert moved == pytest.approx(random_displacements(16, 0.03, 2), abs=1e-7)


def test_the_number_of_runs(lib) -> None:
    wf = plan(lib, opts=options(conductivity_runs=6, conductivity_displacement=0.02))
    assert len(wf.steps) == 7
    assert VariantOptions.from_dict(wf.steps[1].options).random_distance == 0.02
    assert wf.study is not None
    scan = workflow_options(wf)[0].scan
    assert (scan.conductivity_runs, scan.conductivity_displacement) == (6, 0.02)
    assert scan.phonon_supercell == (2, 2, 2)


@pytest.mark.parametrize(
    ("scan", "message"),
    [
        ({"conductivity_displacement": 0.0}, "displacement"),
        ({"conductivity_displacement": 0.5}, "displacement"),
        ({"conductivity_runs": 0}, "number of supercells"),
        ({"phonon_supercell": (0, 1, 1)}, "repeats"),
    ],
)
def test_refused_settings(lib, scan, message) -> None:
    with pytest.raises(WorkflowError, match=message):
        plan(lib, opts=options(**scan))


def test_refused_structures(lib) -> None:
    slab = Atoms("Si", cell=[4, 5, 20], pbc=(True, True, False))
    with pytest.raises(WorkflowError, match="periodic in all"):
        plan(lib, Structure.from_ase(slab), options(phonon_supercell=(1, 1, 1)))
    iron = Structure.from_ase(bulk("Fe", "bcc", a=2.87, cubic=True)).with_kinds(["Fe1", "Fe2"])
    with pytest.raises(WorkflowError, match="Fe1"):
        kappa._model(iron, (1, 1, 1))


def test_variant_options() -> None:
    move = VariantOptions(supercell=(2, 1, 1), random_distance=0.03, random_seed=4)
    assert VariantOptions.from_dict(move.to_dict()) == move
    assert describe(move) == "2×1×1 cells, all atoms moved by 0.03 Å (seed 4)"
    assert variant_structure(si(), move).nat == 4
    for bad in ({"random_distance": 0.1}, {"random_seed": 1}):
        with pytest.raises(WorkflowError, match="distance and a seed"):
            VariantOptions.from_dict(bad)


# ----------------------------------------------------------------------------- the results
@pytest.fixture(scope="module")
def unpacked(tmp_path_factory) -> Path:
    import tarfile

    dest = tmp_path_factory.mktemp("kappa")
    with tarfile.open(DATA / "qe" / "post" / "si-phono3py.tar.gz") as tar:
        tar.extractall(dest, filter="data")
    return dest


@pytest.fixture
def silicon(lib, unpacked, tmp_path, monkeypatch) -> Path:
    """The fixture as a finished study; what it stores is kept between the tests."""
    import json

    from pwgui.core.workflow import studies

    workdir = tmp_path / "si"
    workdir.mkdir()
    (workdir / "steps").symlink_to(unpacked / "steps")
    (unpacked / kappa.STORE).mkdir(exist_ok=True)
    (workdir / kappa.STORE).symlink_to(unpacked / kappa.STORE)
    wf = plan(lib)
    (workdir / "workflow.json").write_text(json.dumps(wf.to_dict()))
    states = {s.name: "done" for s in wf.steps}
    monkeypatch.setattr(studies, "_read_study", lambda _path: (wf, dict(states), {}))
    return workdir


def test_silicon(silicon, monkeypatch) -> None:
    data = kappa.load(silicon, SMALL)
    assert data.error == ""
    result = data.result
    assert result is not None
    assert result.mesh == (6, 6, 6)
    i = result.at(300)
    # a cubic crystal
    assert result.tensor[i, 1:3] == pytest.approx(result.tensor[i, 0], rel=1e-3)
    assert result.tensor[i, 3:] == pytest.approx(0, abs=1e-3 * result.tensor[i, 0])
    assert result.shares.sum(axis=1) == pytest.approx(result.average, rel=1e-6)
    # phonons scatter each other more as it gets hot: about 1/T
    assert result.average[result.at(300)] / result.average[result.at(900)] == pytest.approx(3, 0.25)
    paths, total = result.cumulative(i)
    assert (np.diff(paths) >= 0).all()
    assert total[-1] == pytest.approx(result.average[i], rel=1e-6)
    assert kappa.conductivity_csv(result).count("\n") == 1 + len(result.temperatures)

    def fail(*_args, **_kwargs):
        raise AssertionError("computed again")

    monkeypatch.setattr(kappa, "conductivity", fail)
    again = kappa.load_apart(silicon, SMALL)
    assert again.result is not None
    assert again.result.tensor.tolist() == result.tensor.tolist()


def test_isotopes_and_the_exact_solution(silicon) -> None:
    usual = kappa.load(silicon, SMALL).result
    pure = kappa.load(silicon, dataclasses.replace(SMALL, isotopes=False)).result
    exact = kappa.load(silicon, dataclasses.replace(SMALL, method="exact")).result
    assert usual is not None
    assert pure is not None
    assert exact is not None
    i = usual.at(100)
    assert pure.average[i] > 1.02 * usual.average[i]
    # the approximation counts scattering that does not resist: too low
    assert usual.average[i] < exact.average[i] < 2 * usual.average[i]


@posix
def test_a_process_of_its_own(lib, fake_qe, unpacked, tmp_path, monkeypatch) -> None:
    import json

    from pwgui.config import Config
    from pwgui.core.run.local import RunSpec
    from pwgui.core.run.workflow import submit_workflow

    settings = ConductivitySettings(mesh=(3, 3, 3))
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "workflow.json").write_text(json.dumps(plan(lib).to_dict()))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(kappa, "_load", lambda *_args, **_kwargs: None)
        with pytest.raises(WorkflowError, match=r"phono3py failed: .*pending"):
            kappa.load_apart(empty, settings)
    monkeypatch.setenv("PWGUI_FAKE", "replay")
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(unpacked / "steps"))
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    job = submit_workflow(plan(lib), tmp_path / "run", cfg, RunSpec())
    assert job.wait(timeout_s=60) == "done"
    silicon = tmp_path / "run"
    data = kappa.load_apart(silicon, settings)
    assert data.result is not None
    assert data.result.mesh == (3, 3, 3)
    with pytest.raises(WorkflowError, match="Stopped"):
        kappa.load_apart(silicon, ConductivitySettings(mesh=(4, 4, 4)), lambda: True)
    with pytest.raises(WorkflowError, match="q-mesh"):
        kappa.load(silicon, ConductivitySettings(mesh=(0, 1, 1)))


def test_waiting(silicon, monkeypatch) -> None:
    monkeypatch.setattr(
        displacements.Runs, "waiting", lambda _self, _names: ("running", "Not all runs are done.")
    )
    data = kappa.load(silicon, SMALL)
    assert data.result is None
    assert data.state == "running"
    assert "Not all" in data.error


def test_notes(silicon) -> None:
    runs = displacements.Runs(silicon, kappa.KIND, "")
    data = kappa.load(silicon, SMALL)
    fine = data.result
    assert fine is not None

    def notes(rough=fine, residual=None, runs=runs) -> str:
        return " ".join(kappa._notes(runs, si(), residual, fine, rough))

    def coarser(share: float):
        return dataclasses.replace(fine, mesh=(4, 4, 4), shares=share * fine.shares)

    assert notes() == ""
    assert "denser mesh" in notes(coarser(0.8))
    # what is missing on the fine mesh is about twice the difference between the two
    assert "denser mesh" in notes(coarser(0.91))
    assert notes(coarser(0.97)) == ""
    assert "not at a minimum" in notes(residual=np.full((2, 3), 0.1))
    runs.options = {**runs.options, "needed": 9}
    assert "fewer than the 9" in notes()


def test_endless_mesh() -> None:
    """DFT silicon: 111.7 on 13×13×13, 122.3 on 19×19×19 and 127.5 on 25×25×25 q-points."""
    limit = kappa.endless_mesh(122.3, (19, 19, 19), 111.7, (13, 13, 13))
    assert limit == pytest.approx(145.3, abs=0.1)
    assert kappa.endless_mesh(127.5, (25, 25, 25), 122.3, (19, 19, 19)) == pytest.approx(144, abs=1)
    assert kappa.endless_mesh(5.0, (1, 1, 1), 4.0, (1, 1, 1)) == 5.0


def test_imaginary_phonons_have_no_conductivity(silicon, monkeypatch) -> None:
    real = kappa._stored

    def unstable(*args):
        path, kept = real(*args)
        return path, None if kept is None else dataclasses.replace(kept, lowest_thz=-2.0)

    kappa.load(silicon, SMALL)
    monkeypatch.setattr(kappa, "_stored", unstable)
    data = kappa.load(silicon, SMALL)
    assert data.result is None
    assert "imaginary" in data.error


def test_command(silicon, tmp_path, capsys) -> None:
    from pwgui.cli.main import main

    out = tmp_path / "k.csv"
    assert main(["conductivity", str(silicon), "--mesh", "6", "6", "6", "--csv", str(out)]) == 0
    text = capsys.readouterr().out
    assert "relaxation-time" in text
    assert "mean free paths below 100 nm" in text
    assert out.read_text().startswith("T_K,average_W_mK,xx")


def test_a_run_of_a_program_shares_the_store_without_a_shared_directory(silicon) -> None:
    """A damaged store is computed again."""
    copy = silicon.parent / "copy"
    shutil.copytree(silicon, copy)
    mesh = ConductivitySettings(mesh=(3, 3, 3))
    first = kappa.load(copy, mesh).result
    for path in (copy / kappa.STORE).glob("*.npz"):
        path.write_bytes(b"damaged")
    second = kappa.load(copy, mesh).result
    assert first is not None
    assert second is not None
    assert second.average == pytest.approx(first.average, rel=1e-6)


# ------------------------------------------------------------------------- figure of merit
def transport(**changes):
    from pwgui.core.workflow.transport_data import TransportData

    ones = np.ones((2, 3, 3))
    data = TransportData(
        "t", "btp2t", "done", np.array([300.0, 600.0]), np.array([-0.1, 0.0, 0.1]),
        np.array([[0.1, 0.0, -0.1]] * 2), 1e19 * ones, 2e-4 * ones, 1e14 * ones,
    )  # fmt: skip
    return dataclasses.replace(data, **changes)


def lattice(*tensor: float) -> kappa.Conductivity:
    t = np.array([200.0, 400.0, 800.0])
    zero = np.zeros((3, 1))
    return kappa.Conductivity((1, 1, 1), t, np.outer(400 / t, [*tensor, 0, 0, 0]), zero, zero, 0.0)


def test_figure_of_merit() -> None:
    from pwgui.core.workflow.figure_of_merit import figure_of_merit, lattice_at

    # S²σT = (2e-4)² · 1e19 · 1e-14 · 300 = 1.2; κe = 1
    assert figure_of_merit(transport(), 1e-14, 2.0)[0] == pytest.approx(1.2 / 3)
    assert figure_of_merit(transport(), 1e-14, 0.0)[1] == pytest.approx(2.4)
    kl = lattice_at(lattice(1, 2, 3), np.array([300.0, 600.0]))
    assert kl[0] == pytest.approx([4 / 3, 8 / 3, 4])  # 1/T, exactly
    zt = figure_of_merit(transport(), 1e-14, kl)
    assert zt[0, 1] == pytest.approx([1.2 / (1 + x) for x in kl[0]])
    outside = lattice_at(lattice(1, 1, 1), np.array([100.0, 600.0]))
    assert np.isnan(outside[0]).all()  # never extrapolated
    assert np.isnan(figure_of_merit(transport(), 1e-14, outside)[0]).all()
    for tau, kl_bad in ((0.0, 1.0), (1e-14, -1.0)):
        with pytest.raises(WorkflowError):
            figure_of_merit(transport(), tau, kl_bad)
    with pytest.raises(WorkflowError, match="not finished"):
        figure_of_merit(transport(sigma=None, error="not finished"), 1e-14, 1.0)


def test_figure_of_merit_of_another_crystal(silicon, lib, tmp_path) -> None:
    import json

    from pwgui.core.workflow.figure_of_merit import load_lattice

    mesh = kappa.default_mesh(si())
    assert mesh == (19, 19, 19)
    with pytest.raises(WorkflowError, match="not a study"):
        load_lattice(tmp_path, silicon)
    iron = plan(lib, Structure.from_ase(bulk("Fe", "bcc", a=2.87)), options())
    (tmp_path / "workflow.json").write_text(json.dumps(iron.to_dict()))
    with pytest.MonkeyPatch.context() as patch:
        small = kappa.load(silicon, SMALL)
        patch.setattr("pwgui.core.workflow.figure_of_merit.load_apart", lambda _path: small)
        assert load_lattice(silicon, silicon) is small
        with pytest.raises(WorkflowError, match="of Fe"):
            load_lattice(silicon, tmp_path)


def test_figure_of_merit_command(silicon, monkeypatch, capsys) -> None:
    from pwgui.cli.main import main
    from pwgui.core.workflow import figure_of_merit, transport_data

    small = kappa.load(silicon, SMALL)
    monkeypatch.setattr(figure_of_merit, "load_lattice", lambda *_paths: small)
    monkeypatch.setattr(transport_data, "load_transport", lambda _path: transport())
    run = ["conductivity", str(silicon), "--mesh", "6", "6", "6", "--zt", "x"]
    assert main([*run, "--tau", "10"]) == 0
    assert "Best figure of merit" in capsys.readouterr().out
    assert main(run) != 0
