# SPDX-License-Identifier: GPL-3.0-or-later
"""Superconductivity of Al (M6 WP13) with the real pw.x, ph.x and epw.x, then a retry with a μ* that
leaves nothing to solve.

Needs them on PATH and ``Al.pbe-n-kjpaw_psl.1.0.0.UPF`` (tools/fetch_test_pseudos.py) in
PWGUI_TEST_PSEUDO_DIR. The meshes are far too coarse for a Tc, and PWGui has to say so.
"""

import os
import shutil
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.run.retry import retry_workflow
from pwgui.core.run.workflow import WORKFLOW_FILE, check_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.model import Workflow
from pwgui.core.workflow.recipes import plan_from_options, plan_workflow
from pwgui.core.workflow.revise import rebuild, with_setting, workflow_options
from pwgui.core.workflow.supercond_data import load_supercond

pytestmark = pytest.mark.qe
AL = "Al.pbe-n-kjpaw_psl.1.0.0.UPF"


def test_aluminium(tmp_path) -> None:
    programs = ("pw.x", "projwfc.x", "ph.x", "q2r.x", "matdyn.x", "epw.x")
    missing = [p for p in programs if shutil.which(p) is None]
    directory = os.environ.get("PWGUI_TEST_PSEUDO_DIR")
    if missing or not directory or not (Path(directory) / AL).is_file():
        pytest.skip(f"needs {', '.join(missing) or f'{AL} in PWGUI_TEST_PSEUDO_DIR'}")
    lib = PseudoLibrary([Path(directory)])
    lib.refresh()
    s = Structure.from_ase(bulk("Al", "fcc", a=4.05), label="Al")
    options = CalcOptions(
        precision="low",
        occupations="smearing",
        kspacing=0.25,
        overrides={"system": {"ecutwfc": 30.0, "ecutrho": 120.0}},
    )
    post = PostOptions(
        phonon_qspacing=1.1,
        wannier_kspacing=0.55,
        phonon_dos_qspacing=0.3,
        path_density=5,
        supercond_gap="isotropic",
    )
    pw, mpirun = shutil.which("pw.x"), os.environ.get("PWGUI_TEST_MPIRUN")
    assert pw is not None
    cfg = Config(qe_bin_dir=Path(pw).parent, mpirun=mpirun)
    calc = build_pw(s, {"Al": lib.get(AL)}, options)
    wf = plan_workflow(calc, ["superconductivity"], post, name="Al")
    job = submit_workflow(wf, tmp_path / "wf", cfg, RunSpec(nprocs=4 if mpirun else 1))
    assert job.wait(timeout_s=800) == "done", job.info()
    _, check = check_workflow(tmp_path / "wf")
    assert check is not None
    assert not [o.analysis_error for o in check.outcomes.values() if o.analysis_error]
    data = load_supercond(tmp_path / "wf")
    assert data.spectrum is not None
    assert data.tc is not None
    assert 0.3 < data.spectrum.coupling < 0.7
    assert data.spectrum.coupling == pytest.approx(data.spectrum.summed_lambda, rel=0.02)
    assert data.gap_ratio == pytest.approx(3.53, abs=0.15)  # weak coupling, whatever λ is
    gaps = [g.gap for g in data.gaps if g.converged]
    assert len(gaps) >= 6
    assert gaps == sorted(gaps, reverse=True)
    assert any("symmetry" in note for note in data.notes)
    # another μ*: the coupling stays, and there is no Tc to look for
    wf = Workflow.load(tmp_path / "wf" / WORKFLOW_FILE)
    options, notes = workflow_options(wf)
    assert notes == []
    options = with_setting(options, "supercond_muc=0.4")
    changed = plan_from_options(rebuild(wf.root, options), options, wf.name)
    a2f = tmp_path / "wf" / "steps" / "a2f" / "epw.out"
    before = a2f.stat().st_mtime_ns
    job = retry_workflow(tmp_path / "wf", changed, cfg)
    assert job.wait(timeout_s=60) == "done", job.info()
    assert a2f.stat().st_mtime_ns == before
    assert job.step_states()["tc"] == job.step_states()["gap"] == "skipped"
    assert load_supercond(tmp_path / "wf").tc is None
