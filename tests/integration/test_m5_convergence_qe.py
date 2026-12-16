# SPDX-License-Identifier: GPL-3.0-or-later
"""A Si convergence test with real pw.x (qe marker, M5 WP2): the study runs as one workflow,
its runs are read back from their XML, and the suggestions are reproducible and within the
scan.

Needs pw.x on PATH and PWGUI_TEST_PSEUDO_DIR with Si.pbe-n-kjpaw_psl.1.0.0.UPF.
PWGUI_TEST_MPIRUN runs it on 2 ranks (5 runs of about 4 s each).
"""

import os
import shutil
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, ScanOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.studies import load_convergence, plan_study, suggested_options

pytestmark = pytest.mark.qe

PSEUDO = "Si.pbe-n-kjpaw_psl.1.0.0.UPF"


def test_si_convergence(tmp_path) -> None:
    pseudo_dir = os.environ.get("PWGUI_TEST_PSEUDO_DIR")
    if shutil.which("pw.x") is None or not pseudo_dir:
        pytest.skip("needs pw.x and PWGUI_TEST_PSEUDO_DIR")
    lib = PseudoLibrary([Path(pseudo_dir)])
    lib.refresh()
    try:
        pseudo = lib.get(PSEUDO)
    except Exception:
        pytest.skip(f"{PSEUDO} not in PWGUI_TEST_PSEUDO_DIR")
    options = CalcOptions(
        precision="low",
        ecutwfc_ry=30.0,
        ecutrho_ry=240.0,
        kspacing=0.3,
        occupations="fixed",
        study="convergence",
        scan=ScanOptions(
            convergence=("ecutwfc", "kspacing"), ecutwfc_ry=(20.0, 45.0), kspacings=(0.6, 0.15)
        ),
    )
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    calc = build_pw(s, {"Si": pseudo}, options)
    mpirun = os.environ.get("PWGUI_TEST_MPIRUN")
    cfg = Config(qe_bin_dir=Path(shutil.which("pw.x") or "").parent, mpirun=mpirun)
    workflow = plan_study(calc, options, "Si")
    assert len(workflow.steps) == 5
    job = submit_workflow(workflow, tmp_path / "wf", cfg, RunSpec(nprocs=2 if mpirun else 1))
    assert job.wait(timeout_s=800) == "done", job.status()

    data = load_convergence(tmp_path / "wf")
    assert data.notes == ()
    ecut = data.scans["ecutwfc"]
    assert [d.point.value for d in ecut.deltas] == [20.0, 30.0, 45.0]
    assert ecut.deltas[0].energy_mev_per_atom > 5  # 20 Ry is too low for this PAW file
    assert ecut.converged
    assert ecut.suggested is not None
    assert ecut.suggested.value == 30.0
    k = data.scans["kspacing"]
    assert [d.point.label for d in k.deltas] == ["4×4×4", "7×7×7", "14×14×14"]
    assert k.converged
    assert k.suggested is not None
    assert k.suggested.value == 0.3
    chosen = suggested_options(options, data)
    assert (chosen.ecutwfc_ry, chosen.ecutrho_ry, chosen.kspacing) == (30.0, 240.0, 0.3)
