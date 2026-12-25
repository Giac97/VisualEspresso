# SPDX-License-Identifier: GPL-3.0-or-later
"""Vibrational free energies in phase diagrams (M6 WP4)."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.project.store import Project
from pwgui.core.qe.options import CalcOptions, PostOptions, ScanOptions, build_pw
from pwgui.core.qe.phonon import CM1_EV, PhononDos
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.thermo.compat import check
from pwgui.core.thermo.diagram import evaluate
from pwgui.core.thermo.phases import (
    AxisSpec,
    Phase,
    PhaseDiagramSpec,
    PhaseSpec,
    ReservoirSpec,
    System,
    build_system,
)
from pwgui.core.workflow.phonon_data import load_phonons
from pwgui.core.workflow.recipes import plan_from_options, plan_workflow
from pwgui.units import K_BOLTZMANN_EV

DATA = Path(__file__).parents[2] / "data"


def einstein(cm1: float, nat: int = 1) -> PhononDos:
    """A narrow DOS at ``cm1`` with 3 modes per atom."""
    f = np.linspace(cm1 - 1.0, cm1 + 1.0, 3)
    total = 3 * nat * np.array([0.0, 1.0, 0.0])
    return PhononDos(f, total, np.repeat(total[:, None] / nat, nat, axis=1))


def f_einstein(cm1: float, t: float, nat: int = 1) -> float:
    e = cm1 * CM1_EV
    return (
        3 * nat * (e / 2 + K_BOLTZMANN_EV * t * float(np.log1p(-np.exp(-e / K_BOLTZMANN_EV / t))))
    )


SOFT = Phase("a", "soft", -10.0, {"Si": 1}, 0.0, phonons=einstein(100.0))
HARD = Phase("b", "hard", -10.05, {"Si": 1}, 0.0, phonons=einstein(300.0))


def system(phases, reservoir=None, refs=None, **kw) -> System:
    spec = PhaseDiagramSpec(
        "t",
        tuple(PhaseSpec(p.id) for p in phases),
        (reservoir or ReservoirSpec("Si", "free", "a"),),
        (AxisSpec("T", 10.0, 1000.0, 23),),
        norm="cell",
        vibrations=True,
        **kw,
    )
    return System(spec, tuple(phases), refs or {"Si": replace(SOFT, phonons=None)})


def test_free_energy_of_an_einstein_solid() -> None:
    t = np.array([[300.0, 600.0], [300.0, 0.0]])
    got = SOFT.free_energy(t)
    assert got.shape == t.shape
    assert got[0, 0] == pytest.approx(-10.0 + f_einstein(100.0, 300.0), abs=1e-9)
    assert got[0, 0] == got[1, 0]
    assert got[1, 1] == pytest.approx(-10.0 + 1.5 * 100.0 * CM1_EV)  # the zero-point energy


def test_the_soft_phase_wins_at_high_temperature() -> None:
    """Same composition: only F_vib depends on T, so entropy decides, where the closed form says."""
    d = evaluate(system([HARD, SOFT]))
    (crossing,) = d.crossings
    assert (crossing.below, crossing.above) == ("b", "a")
    t = crossing.value
    assert -10.05 + f_einstein(300.0, t) == pytest.approx(-10.0 + f_einstein(100.0, t), abs=1e-9)
    without = [replace(p, phonons=None) for p in (HARD, SOFT)]
    assert evaluate(system(without)).crossings == ()


def test_a_solid_reservoir_uses_its_phonons() -> None:
    bulk_ref = ReservoirSpec("Si", "solid", "a")
    d = evaluate(system([SOFT, HARD], bulk_ref, {"Si": SOFT}))
    assert d.omega[0] == pytest.approx(np.zeros(23), abs=1e-12)  # in equilibrium with itself


def test_warnings_name_what_is_left_out() -> None:
    codes = {i.code for i in check(system([HARD, SOFT]))}
    assert not codes & {"thermo.no_vibrations", "thermo.gas_zero_point"}
    issues = check(system([HARD, replace(SOFT, phonons=None)]))
    (issue,) = [i for i in issues if i.code == "thermo.no_vibrations"]
    assert issue.level == "warning"
    assert "soft" in issue.message
    assert "hard" not in issue.message

    oxygen = ReservoirSpec("O", "gas", "o2", gas="O2")
    o2 = {"O": Phase("o2", "O2", -20.0, {"O": 2}, 0.0)}
    assert "thermo.gas_zero_point" in {i.code for i in check(system([SOFT], oxygen, o2))}
    shifted = replace(oxygen, shift_ev=0.098)
    assert "thermo.gas_zero_point" not in {i.code for i in check(system([SOFT], shifted, o2))}


def test_format_1_still_loads() -> None:
    spec = system([HARD, SOFT]).spec
    data = spec.to_dict()
    assert PhaseDiagramSpec.from_dict(data) == spec
    del data["vibrations"]
    assert not PhaseDiagramSpec.from_dict({**data, "format": 1}).vibrations


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")
def test_phonons_of_a_project_workflow(tmp_path, fake_qe, post_run, monkeypatch, capsys) -> None:
    from pwgui.cli.main import main

    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-phonons")))
    lib = PseudoLibrary([DATA / "pseudos"])
    lib.refresh()
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    calc = build_pw(
        s, {"Si": lib.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")}, CalcOptions(occupations="fixed")
    )
    # the settings of the si-phonons fixture (tools/make_post_fixtures.py)
    post = PostOptions(
        phonon_qspacing=1.0, phonon_dos_qspacing=0.2, phonon_dos_step_cm1=4.0, path_density=10
    )
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    with Project.create(tmp_path / "p") as p:
        wid = p.add_workflow(plan_workflow(calc, ["phonons"], post), "Si")
        job = submit_workflow(p.load_workflow(wid, lib), p.workflow_dir(wid), cfg, RunSpec())
        assert job.wait(timeout_s=60) == "done"
        _, check_ = check_workflow(p.workflow_dir(wid))
        assert check_ is not None
        p.record_workflow(wid, check_)
        scf = next(c for c in p.workflow_steps(wid) if c.step == "scf")
        assert scf.energy_ev is not None
        spec = PhaseDiagramSpec(
            "Si",
            (PhaseSpec(scf.id),),
            (ReservoirSpec("Si", "free", scf.id),),
            (AxisSpec("T", 100.0, 900.0, 3),),
            norm="cell",
        )
        assert build_system(p, spec).phases[0].phonons is None  # only on request
        built = build_system(p, replace(spec, vibrations=True))
        assert built.phases[0].free_energy(0.0) - scf.energy_ev == pytest.approx(0.124, abs=1e-3)
        assert built.references["Si"].phonons is None
        with monkeypatch.context() as m:  # imaginary modes: no free energy, and an error says so
            unstable = replace(load_phonons(p.workflow_dir(wid)), dos=einstein(-80.0))
            m.setattr("pwgui.core.workflow.phonon_data.load_phonons", lambda _: unstable)
            ((_, why),) = build_system(p, replace(spec, vibrations=True)).missing
            assert "imaginary" in why
        root = str(p.root)
    argv = ["thermo", root, "--phase", scf.id, "--phase", scf.id, "--reservoir"]
    argv += [f"Si=free@{scf.id}", "--norm", "cell", "--temperature", "300:900", "--vibrations"]
    assert main(argv) == 0
    assert "no_vibrations" not in capsys.readouterr().err


def test_a_gas_reference_with_vibrations_has_its_zero_point_energy(
    tmp_path, fake_qe, post_run, water, monkeypatch
) -> None:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("h2o-vibrations")))
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    with Project.create(tmp_path / "p") as p:
        workflow = water()
        wid = p.add_workflow(workflow, "H2O")
        job = submit_workflow(workflow, p.workflow_dir(wid), cfg, RunSpec())
        assert job.wait(timeout_s=60) == "done"
        _, done = check_workflow(p.workflow_dir(wid))
        assert done is not None
        p.record_workflow(wid, done)
        scf = next(c for c in p.workflow_steps(wid) if c.step == "scf")
        spec = PhaseDiagramSpec(
            "H2O",
            (PhaseSpec(scf.id),),
            (
                ReservoirSpec("O", "gas", scf.id, gas="H2O"),
                ReservoirSpec("H", "free", scf.id),
            ),
            (AxisSpec("T", 600.0, 900.0, 2),),
            norm="cell",
        )
        static, full = build_system(p, spec), build_system(p, replace(spec, vibrations=True))
    assert static.references["O"].zero_point_ev is None
    reference = full.references["O"]
    assert reference.phonons is None
    assert reference.zero_point_ev == pytest.approx(0.580, abs=0.005)
    assert "thermo.gas_zero_point" not in {i.code for i in check(full)}
    # μ_O = μ(H2O) − 2 μ_H: the whole zero-point energy goes to O
    shift = evaluate(static).omega - evaluate(full).omega
    assert np.allclose(shift, reference.zero_point_ev)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")
def test_phonons_by_displacements_count_too(tmp_path, fake_qe, post_run, monkeypatch) -> None:
    """The study's own SCF has them; its displaced supercells are no phases."""
    pytest.importorskip("phonopy")
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-phonopy")))
    lib = PseudoLibrary([DATA / "pseudos"])
    lib.refresh()
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    options = CalcOptions(
        occupations="fixed", study="phonopy", scan=ScanOptions(phonon_supercell=(2, 2, 2))
    )
    calc = build_pw(s, {"Si": lib.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")}, options)
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    with Project.create(tmp_path / "p") as p:
        wid = p.add_workflow(plan_from_options(calc, options, "Si"), "Si")
        job = submit_workflow(p.load_workflow(wid, lib), p.workflow_dir(wid), cfg, RunSpec())
        assert job.wait(timeout_s=60) == "done"
        _, check_ = check_workflow(p.workflow_dir(wid))
        assert check_ is not None
        p.record_workflow(wid, check_)
        steps = {c.step: c for c in p.workflow_steps(wid)}
        scf, moved = steps["scf"], steps["disp_001"]
        spec = PhaseDiagramSpec(
            "Si",
            (PhaseSpec(scf.id), PhaseSpec(moved.id)),
            (ReservoirSpec("Si", "free", scf.id),),
            (AxisSpec("T", 100.0, 900.0, 3),),
            norm="cell",
            vibrations=True,
        )
        built = build_system(p, spec)
    assert scf.energy_ev is not None
    (phase,) = built.phases
    assert phase.free_energy(0.0) - scf.energy_ev == pytest.approx(0.1216, abs=1e-3)
    assert [i for i, _ in built.missing] == [moved.id]  # a displaced supercell is no phase
