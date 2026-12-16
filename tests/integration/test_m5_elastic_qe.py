# SPDX-License-Identifier: GPL-3.0-or-later
"""Si elastic constants with real pw.x (qe marker, M5 WP4): e1 and e4 at ±0.5 % and ±1 %
(ions relaxed under shear), Low precision, against M5.md §0 (C11 153.6, C12 57.1, C44 74.4 GPa;
B₀ of the EOS 91.6 GPa).

Al (a metal) needs denser k-points and wider smearing than Low gives: at Low (9³ mesh,
0.01 Ry) the shear stresses are k-point noise and the fit reports `elastic.noisy` and
`elastic.unstable`. Its values are pinned from a first run with the settings below.

Needs pw.x on PATH and PWGUI_TEST_PSEUDO_DIR with Si.pbe-n-kjpaw_psl.1.0.0.UPF and
Al.pbe-n-kjpaw_psl.1.0.0.UPF. PWGUI_TEST_MPIRUN runs them on 2 ranks (Si: 8 runs of 10–25 s;
Al: 8 runs of 3–12 s).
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
from pwgui.core.workflow.studies import load_elastic, plan_study

pytestmark = pytest.mark.qe


def run_study(tmp_path, atoms, pseudo_name: str, options: CalcOptions):
    pseudo_dir = os.environ.get("PWGUI_TEST_PSEUDO_DIR")
    if shutil.which("pw.x") is None or not pseudo_dir:
        pytest.skip("needs pw.x and PWGUI_TEST_PSEUDO_DIR")
    lib = PseudoLibrary([Path(pseudo_dir)])
    lib.refresh()
    try:
        pseudo = lib.get(pseudo_name)
    except Exception:
        pytest.skip(f"{pseudo_name} not in PWGUI_TEST_PSEUDO_DIR")
    s = Structure.from_ase(atoms)
    calc = build_pw(s, {s.elements[0]: pseudo}, options)
    mpirun = os.environ.get("PWGUI_TEST_MPIRUN")
    cfg = Config(qe_bin_dir=Path(shutil.which("pw.x") or "").parent, mpirun=mpirun)
    workflow = plan_study(calc, options)
    job = submit_workflow(workflow, tmp_path / "wf", cfg, RunSpec(nprocs=2 if mpirun else 1))
    assert job.wait(timeout_s=850) == "done", job.status()
    return workflow, load_elastic(tmp_path / "wf")


def test_si_elastic_constants(tmp_path) -> None:
    options = CalcOptions(precision="low", occupations="fixed", study="elastic")
    workflow, data = run_study(
        tmp_path, bulk("Si", "diamond", a=5.47), "Si.pbe-n-kjpaw_psl.1.0.0.UPF", options
    )
    assert workflow.study.options["relax_ions"] == {"e1": False, "e4": True}
    assert data.notes == ()
    assert len(data.points) == 8
    fit = data.fit
    assert fit is not None, data.fit_error
    assert fit.issues == ()
    assert fit.c[0, 0] == pytest.approx(153.6, rel=0.03)
    assert fit.c[0, 1] == pytest.approx(57.1, rel=0.03)
    assert fit.c[3, 3] == pytest.approx(74.4, rel=0.03)  # relaxed ions (unrelaxed: 98.7)
    assert fit.moduli.bulk_hill == pytest.approx(91.6, rel=0.03)  # B₀ of the EOS
    assert fit.moduli.stable


def test_al_elastic_constants(tmp_path) -> None:
    options = CalcOptions(precision="normal", kspacing=0.12, degauss_ev=0.27, study="elastic")
    workflow, data = run_study(
        tmp_path, bulk("Al", "fcc", a=4.04), "Al.pbe-n-kjpaw_psl.1.0.0.UPF", options
    )
    assert workflow.study.options["relax_ions"] == {"e1": False, "e4": False}  # one atom
    fit = data.fit
    assert fit is not None, data.fit_error
    assert fit.issues == ()
    # pinned from the first run (2026-12-16); K agrees with PBE's B₀ of Al (≈ 77 GPa)
    assert fit.c[0, 0] == pytest.approx(104.2, rel=0.03)
    assert fit.c[0, 1] == pytest.approx(64.4, rel=0.03)
    assert fit.c[3, 3] == pytest.approx(22.1, rel=0.05)
    assert fit.moduli.bulk_hill == pytest.approx(77.7, rel=0.03)
