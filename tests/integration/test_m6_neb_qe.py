# SPDX-License-Identifier: GPL-3.0-or-later
"""A transition state with real neb.x (M6 WP5). Needs pw.x and neb.x on PATH and
PWGUI_TEST_PSEUDO_DIR from ``tools/fetch_test_pseudos.py``. The settings are coarse: the path is
checked against symmetry and the size of the barrier, not pinned."""

import os
import shutil
from pathlib import Path

import pytest
from ase import Atoms

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, NebOptions, ScanOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, resume_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.neb_data import load_neb
from pwgui.core.workflow.recipes import plan_from_options

pytestmark = pytest.mark.qe
HYDROGEN = "H.pbe-kjpaw_psl.1.0.0.UPF"


def test_h_takes_an_atom_from_h2(tmp_path) -> None:
    """H + H2 → H2 + H on a line: both sides are the same, and the saddle has two equal bonds. The
    run is stopped after three steps and resumed."""
    missing = [p for p in ("pw.x", "neb.x") if shutil.which(p) is None]
    directory = os.environ.get("PWGUI_TEST_PSEUDO_DIR")
    if missing or not directory or not (Path(directory) / HYDROGEN).is_file():
        pytest.skip(f"needs {', '.join(missing) or f'{HYDROGEN} in PWGUI_TEST_PSEUDO_DIR'}")
    lib = PseudoLibrary([Path(directory)])
    lib.refresh()

    def end(*xs: float) -> Structure:
        atoms = Atoms("H3", [(x, 2.25, 2.25) for x in xs], cell=[7.5, 4.5, 4.5], pbc=True)
        return Structure.from_ase(atoms).with_magmoms([0.5] * 3)

    options = CalcOptions(
        precision="low",
        spin="collinear",
        kspacing=2.0,
        study="neb",
        scan=ScanOptions(
            neb=NebOptions(images=5, fmax_ev_ang=0.2, max_steps=3),
            neb_final=end(2.981, 3.75, 7.148),
            neb_keep_order=True,
        ),
        overrides={"system": {"ecutwfc": 25.0, "ecutrho": 125.0}},
    )
    calc = build_pw(end(0.352, 3.75, 4.519), {"H": lib.get(HYDROGEN)}, options)
    mpirun = os.environ.get("PWGUI_TEST_MPIRUN")
    pw = shutil.which("pw.x")
    assert pw is not None
    cfg = Config(qe_bin_dir=Path(pw).parent, mpirun=mpirun)
    spec = RunSpec(nprocs=2 if mpirun else 1)
    wd = tmp_path / "wf"
    job = submit_workflow(plan_from_options(calc, options, "H + H2"), wd, cfg, spec)
    assert job.wait(timeout_s=400) == "failed"  # out of steps
    _, check = check_workflow(wd)
    assert check is not None
    assert [d.code for d in check.outcomes["neb"].diagnoses] == ["neb.not_converged"]
    first = load_neb(wd)
    assert first.band is not None
    assert first.band.steps == 3

    state = ""
    for _ in range(12):  # three more steps each time
        state = resume_workflow(wd, cfg).wait(timeout_s=400)
        if state == "done":
            break
    assert state == "done"
    data = load_neb(wd)
    band = data.band
    assert band is not None
    assert data.converged
    assert [i.index for i in data.iterations] == list(range(1, len(data.iterations) + 1))
    assert band.saddle == 2
    assert band.reaction_ev == pytest.approx(0.0, abs=0.02)
    assert 0.05 < band.forward_ev < 0.35  # PBE: about 0.15 eV
    x = band.positions[2][:, 0]
    # stopped at 0.2 eV/Å on a flat antisymmetric stretch: runs differ by about 0.03 Å
    assert x[1] - x[0] == pytest.approx(x[2] - x[1], abs=0.06)
