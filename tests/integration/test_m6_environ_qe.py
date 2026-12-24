# SPDX-License-Identifier: GPL-3.0-or-later
"""Implicit solvation (M6 WP6) with the real pw.x and one built with Environ.

PWGUI_TEST_ENVIRON is the directory of the second pw.x. Files: ``tools/fetch_test_pseudos.py``.
"""

import os
import shutil
from pathlib import Path

import pytest

from pwgui.config import Config
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import submit_workflow
from pwgui.core.workflow.solvation_data import load_solvation

pytestmark = [pytest.mark.qe, pytest.mark.environ]


@pytest.fixture
def setup():
    pw, own = shutil.which("pw.x"), os.environ.get("PWGUI_TEST_ENVIRON")
    pseudos = Path(os.environ.get("PWGUI_TEST_PSEUDO_DIR") or "missing")
    if pw is None or not pseudos.is_dir():
        pytest.skip("needs pw.x and PWGUI_TEST_PSEUDO_DIR")
    cfg = Config(
        qe_bin_dir=Path(pw).parent,
        mpirun=os.environ.get("PWGUI_TEST_MPIRUN"),
        environ_bin_dir=Path(own) if own else None,
    )
    if cfg.find_executable("pw-environ.x") is None:
        pytest.skip("needs a pw.x built with Environ (PWGUI_TEST_ENVIRON)")
    return cfg, pseudos


def solve(setup, solvation_workflow, case, tmp_path):
    cfg, pseudos = setup
    workflow = solvation_workflow(case, pseudo_dir=pseudos)
    spec = RunSpec(nprocs=2 if cfg.mpirun else 1)
    job = submit_workflow(workflow, tmp_path / "wf", cfg, spec)
    assert job.wait(timeout_s=600) == "done", job.info()
    return load_solvation(tmp_path / "wf")


def test_water_in_water(setup, solvation_workflow, tmp_path) -> None:
    data = solve(setup, solvation_workflow, "h2o", tmp_path)
    assert data.solvation_kcal_mol == pytest.approx(-5.35, abs=0.05)


def test_aluminium_in_water(setup, solvation_workflow, tmp_path) -> None:
    data = solve(setup, solvation_workflow, "al", tmp_path)
    vacuum, solvent = data.work_functions_ev
    assert vacuum == pytest.approx(4.19, abs=0.02)
    assert solvent == pytest.approx(3.91, abs=0.03)
