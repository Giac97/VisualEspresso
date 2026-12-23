# SPDX-License-Identifier: GPL-3.0-or-later
"""Phonons with real ph.x, q2r.x and matdyn.x (M6 WP1). Needs them on PATH and
PWGUI_TEST_PSEUDO_DIR from ``tools/fetch_test_pseudos.py``. The settings are coarse: the numbers
are checked against physics (Si's optical mode, stability, 3 modes per atom), not pinned."""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.phonon_data import load_phonons
from pwgui.core.workflow.recipes import plan_workflow

pytestmark = pytest.mark.qe
SI = "Si.pz-vbc.UPF"


def test_si_phonons(tmp_path) -> None:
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
    job = submit_workflow(wf, tmp_path / "wf", cfg, RunSpec(nprocs=2 if mpirun else 1))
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
