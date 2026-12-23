# SPDX-License-Identifier: GPL-3.0-or-later
"""Phonon-limited mobility of Si (M6 WP9) with the real pw.x, ph.x and epw.x, stopped in the
coupling step and resumed.

Needs them on PATH and ``Si.pz-vbc.UPF`` (tools/fetch_test_pseudos.py) in PWGUI_TEST_PSEUDO_DIR.
The meshes are far too coarse for a mobility: the Wannier functions, and so the numbers, even
depend on the number of ranks of pw.x (electrons at 300 K: 754, 1196 and 1267 cm²/Vs on 1, 2 and 4
ranks). So the resumed run is compared with the same number of ranks (QE 7.5, EPW 5.9), and PWGui
has to say that the result is unreliable.
"""

import os
import shutil
import time
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.run.retry import retry_workflow
from pwgui.core.run.workflow import (
    WORKFLOW_FILE,
    check_workflow,
    resume_workflow,
    submit_workflow,
)
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.mobility_data import load_mobility
from pwgui.core.workflow.model import Workflow
from pwgui.core.workflow.recipes import plan_from_options, plan_workflow
from pwgui.core.workflow.revise import rebuild, with_setting, workflow_options

pytestmark = pytest.mark.qe
SI = "Si.pz-vbc.UPF"


def test_silicon_mobility(tmp_path) -> None:
    programs = ("pw.x", "projwfc.x", "ph.x", "q2r.x", "matdyn.x", "epw.x")
    missing = [p for p in programs if shutil.which(p) is None]
    directory = os.environ.get("PWGUI_TEST_PSEUDO_DIR")
    if missing or not directory or not (Path(directory) / SI).is_file():
        pytest.skip(f"needs {', '.join(missing) or f'{SI} in PWGUI_TEST_PSEUDO_DIR'}")
    lib = PseudoLibrary([Path(directory)])
    lib.refresh()
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    options = CalcOptions(
        precision="low",
        occupations="fixed",
        kspacing=0.6,
        overrides={"system": {"ecutwfc": 16.0, "ecutrho": 64.0}},
    )
    post = PostOptions(
        phonon_qspacing=1.1,
        wannier_kspacing=0.6,
        phonon_dos_qspacing=0.4,
        path_density=5,
        mobility_temperatures=(300.0, 400.0),
        mobility_fine_kspacing=0.16,
        mobility_hall="z",
    )
    pw, mpirun = shutil.which("pw.x"), os.environ.get("PWGUI_TEST_MPIRUN")
    assert pw is not None
    cfg = Config(qe_bin_dir=Path(pw).parent, mpirun=mpirun)
    wf = plan_workflow(build_pw(s, {"Si": lib.get(SI)}, options), ["mobility"], post, name="Si")
    job = submit_workflow(wf, tmp_path / "wf", cfg, RunSpec(nprocs=2 if mpirun else 1))
    # stop the coupling step after it has written files of its own
    epw = tmp_path / "wf" / "steps" / "epw"
    deadline = time.monotonic() + 400
    while not (epw / "pwgui.ukk").exists():
        assert not job.finished, job.info()
        assert time.monotonic() < deadline
        time.sleep(0.02)
    job.cancel()
    assert job.wait(timeout_s=30) == "cancelled"
    job = resume_workflow(tmp_path / "wf", cfg)
    assert job.wait(timeout_s=600) == "done", job.info()
    _, check = check_workflow(tmp_path / "wf")
    assert check is not None
    assert not [o.analysis_error for o in check.outcomes.values() if o.analysis_error]
    data = load_mobility(tmp_path / "wf")
    electrons, holes = data.carriers
    assert (electrons.carrier, holes.carrier) == ("electrons", "holes")
    assert electrons.converged
    assert holes.converged
    assert any("symmetry" in note for note in data.notes)
    assert electrons.average[0] > electrons.average[1] > 0
    if mpirun:  # an uninterrupted run on 2 ranks
        assert electrons.average == pytest.approx([1195.9, 622.4], rel=0.02)
        assert holes.average == pytest.approx([9.96, 20.8], rel=0.05)
    assert electrons.hall_factor is not None
    assert holes.hall_factor is not None
    # ionized impurities (WP12) on the same coupling: only the carriers' steps run again
    wf = Workflow.load(tmp_path / "wf" / WORKFLOW_FILE)
    options, notes = workflow_options(wf)
    assert notes == []
    options = with_setting(options, "mobility_impurities_cm3=1e18")
    changed = plan_from_options(rebuild(wf.root, options), options, wf.name)
    coupling = (epw / "epw.out").stat().st_mtime_ns
    job = retry_workflow(tmp_path / "wf", changed, cfg)
    assert job.wait(timeout_s=300) == "done", job.info()
    assert (epw / "epw.out").stat().st_mtime_ns == coupling
    doped = load_mobility(tmp_path / "wf")
    assert doped.impurities_cm3 == 1e18
    for before, after in zip(data.carriers, doped.carriers, strict=True):
        assert after.average_serta[0] < before.average_serta[0]
