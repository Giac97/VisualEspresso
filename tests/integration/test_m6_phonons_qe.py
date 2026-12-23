# SPDX-License-Identifier: GPL-3.0-or-later
"""Phonons with real ph.x, q2r.x and matdyn.x (M6 WP1). Needs them on PATH and
PWGUI_TEST_PSEUDO_DIR from ``tools/fetch_test_pseudos.py``. The settings are coarse: the numbers
are checked against physics (Si's optical mode, stability, 3 modes per atom), not pinned."""

import os
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, resume_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.model import Workflow
from pwgui.core.workflow.phonon_data import load_phonons
from pwgui.core.workflow.recipes import plan_workflow

pytestmark = pytest.mark.qe
SI = "Si.pz-vbc.UPF"


def si_run() -> tuple[Workflow, Config, RunSpec]:
    missing = [p for p in ("pw.x", "ph.x", "q2r.x", "matdyn.x") if shutil.which(p) is None]
    directory = os.environ.get("PWGUI_TEST_PSEUDO_DIR")
    if missing or not directory or not (Path(directory) / SI).is_file():
        pytest.skip(f"needs {', '.join(missing) or f'{SI} in PWGUI_TEST_PSEUDO_DIR'}")
    lib = PseudoLibrary([Path(directory)])
    lib.refresh()
    s = Structure.from_ase(bulk("Si", "diamond", a=5.40), label="Si")
    options = CalcOptions(
        precision="low",
        occupations="fixed",
        kspacing=0.55,
        overrides={"system": {"ecutwfc": 18.0, "ecutrho": 72.0}},
    )
    post = PostOptions(phonon_qspacing=1.1, phonon_dos_qspacing=0.25, path="GX")
    wf = plan_workflow(build_pw(s, {"Si": lib.get(SI)}, options), ["phonons"], post, name="Si")
    mpirun = os.environ.get("PWGUI_TEST_MPIRUN")
    pw = shutil.which("pw.x")
    assert pw is not None
    cfg = Config(qe_bin_dir=Path(pw).parent, mpirun=mpirun)
    return wf, cfg, RunSpec(nprocs=2 if mpirun else 1)


def test_si_phonons(tmp_path) -> None:
    wf, cfg, spec = si_run()
    job = submit_workflow(wf, tmp_path / "wf", cfg, spec)
    assert job.wait(timeout_s=800) == "done"
    _, check = check_workflow(tmp_path / "wf")
    assert check is not None
    assert not [o.analysis_error for o in check.outcomes.values() if o.analysis_error]
    data = load_phonons(tmp_path / "wf")
    assert data.q_mesh == (2, 2, 2)
    assert data.dispersion is not None
    gamma = data.dispersion.frequencies_cm1[0]
    assert gamma[:3] == pytest.approx(np.zeros(3), abs=0.1)  # the acoustic sum rule
    assert gamma[3:] == pytest.approx(np.full(3, 518.0), abs=15)  # experiment: 520
    assert not data.dispersion.imaginary
    assert data.thermo is not None
    assert data.thermo.zero_point / 2 == pytest.approx(0.062, abs=0.003)


def test_an_interrupted_ph_run_is_resumed(tmp_path) -> None:
    """Stopped in the second q-point (M6 WP2): the first is not computed again, and the result is
    that of an uninterrupted run."""
    wf, cfg, spec = si_run()
    job = submit_workflow(wf, tmp_path / "wf", cfg, spec)
    deadline = time.monotonic() + 400
    while not job.step_progress().text.startswith("q-point 2 of 3, representation 2"):
        assert not job.finished, job.step_states()
        assert time.monotonic() < deadline
        time.sleep(0.02)
    job.cancel()
    assert job.wait(timeout_s=30) == "cancelled"
    again = resume_workflow(tmp_path / "wf", cfg)
    assert again.wait(timeout_s=800) == "done"
    out = (tmp_path / "wf" / "steps" / "ph" / "ph.out").read_text()
    assert "Done" in out  # representations of the first attempt
    # ph.x may pass by the first q-point again, but iterates only from the second on
    before = out.partition("Calculation of q =   -")[0]
    assert "iter #" not in before
    check_workflow(tmp_path / "wf")
    data = load_phonons(tmp_path / "wf")
    assert data.dispersion is not None
    assert data.dispersion.frequencies_cm1[0][3:] == pytest.approx(np.full(3, 518.0), abs=15)
    assert data.dispersion.epsilon is not None  # from the first attempt's tensors


def test_cl2_vibration(tmp_path) -> None:
    """A linear homonuclear molecule: one vibration (PBE ≈ 540 cm⁻¹, experiment 560), no IR."""
    from ase import Atoms

    from pwgui.core.qe.kpoints import KGamma
    from pwgui.core.workflow.vibration_data import load_vibrations

    chlorine = "Cl.pbe-n-kjpaw_psl.1.0.0.UPF"
    _, cfg, spec = si_run()
    directory = Path(os.environ["PWGUI_TEST_PSEUDO_DIR"])
    if not (directory / chlorine).is_file():
        pytest.skip(f"needs {chlorine}")
    lib = PseudoLibrary([directory])
    lib.refresh()
    atoms = Atoms("Cl2", [[0, 0, 0], [0, 0, 2.01]], cell=[6.0, 6.0, 7.0], pbc=True)
    atoms.center()
    options = CalcOptions(
        calculation="relax",
        precision="low",
        occupations="fixed",
        kpoints=KGamma(),
        overrides={"system": {"ecutwfc": 35.0, "ecutrho": 200.0}},
    )
    calc = build_pw(Structure.from_ase(atoms, label="Cl2"), {"Cl": lib.get(chlorine)}, options)
    job = submit_workflow(plan_workflow(calc, ["vibrations"]), tmp_path / "wf", cfg, spec)
    assert job.wait(timeout_s=800) == "done"
    check_workflow(tmp_path / "wf")
    modes = load_vibrations(tmp_path / "wf").modes
    assert modes is not None
    assert len(modes.frequencies_cm1) == 1
    assert modes.frequencies_cm1[0] == pytest.approx(545, abs=30)
    assert modes.infrared == pytest.approx([0.0], abs=0.5)
