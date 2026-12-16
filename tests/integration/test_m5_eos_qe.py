# SPDX-License-Identifier: GPL-3.0-or-later
"""A Si equation of state with real pw.x (qe marker, M5 WP3): 7 volumes over ±6 % at Low
precision, read back and fitted (M5.md §0: a₀ 5.4715 Å, B₀ 91.6 GPa).

Needs pw.x on PATH and PWGUI_TEST_PSEUDO_DIR with Si.pbe-n-kjpaw_psl.1.0.0.UPF.
PWGUI_TEST_MPIRUN runs it on 2 ranks (7 runs of about 8 s each).
"""

import os
import shutil
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.studies import eos_structure, load_eos, plan_study

pytestmark = pytest.mark.qe

PSEUDO = "Si.pbe-n-kjpaw_psl.1.0.0.UPF"


def test_si_equation_of_state(tmp_path) -> None:
    pseudo_dir = os.environ.get("PWGUI_TEST_PSEUDO_DIR")
    if shutil.which("pw.x") is None or not pseudo_dir:
        pytest.skip("needs pw.x and PWGUI_TEST_PSEUDO_DIR")
    lib = PseudoLibrary([Path(pseudo_dir)])
    lib.refresh()
    try:
        pseudo = lib.get(PSEUDO)
    except Exception:
        pytest.skip(f"{PSEUDO} not in PWGUI_TEST_PSEUDO_DIR")
    options = CalcOptions(precision="low", occupations="fixed", study="eos")
    s = Structure.from_ase(bulk("Si", "diamond", a=5.47), label="Si")
    calc = build_pw(s, {"Si": pseudo}, options)
    mpirun = os.environ.get("PWGUI_TEST_MPIRUN")
    cfg = Config(qe_bin_dir=Path(shutil.which("pw.x") or "").parent, mpirun=mpirun)
    workflow = plan_study(calc, options, "Si")
    assert workflow.study.options["relax_ions"] is False
    job = submit_workflow(workflow, tmp_path / "wf", cfg, RunSpec(nprocs=2 if mpirun else 1))
    assert job.wait(timeout_s=800) == "done", job.status()

    data = load_eos(tmp_path / "wf")
    assert data.notes == ()
    assert len(data.points) == 7
    fit = data.fit
    assert fit is not None, data.fit_error
    assert fit.issues == ()
    a0 = (4 * fit.v0) ** (1 / 3)  # the cubic cell holds 4 primitive cells
    assert a0 == pytest.approx(5.47, abs=0.01)
    assert 88 <= fit.b0_gpa <= 93
    # pw.x's stress agrees with the fit's -dE/dV (both from the same runs)
    for p in data.points:
        assert p.pressure_gpa == pytest.approx(float(fit.pressure_gpa([p.volume])[0]), abs=1.0)
    assert eos_structure(data).volume == pytest.approx(fit.v0, rel=1e-9)
