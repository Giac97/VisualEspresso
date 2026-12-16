# SPDX-License-Identifier: GPL-3.0-or-later
"""Hubbard U by linear response with real pw.x and hp.x (qe marker, M5 WP5): bcc Fe, Fe-3d
seeded at U = 0, Low precision, 2×2×2 q-points. U is pinned from the first run (2026-12-16:
5.358 eV, the same settings run by hand); hp.x's 7.5 table and the workflow's analysis read it.

Needs pw.x and hp.x on PATH and PWGUI_TEST_PSEUDO_DIR with Fe.pbe-spn-kjpaw_psl.0.2.1.UPF.
PWGUI_TEST_MPIRUN runs it on 2 ranks (SCF about 10 s, hp.x 3–4 min).
"""

import os
import shutil
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import HubbardSpec
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.hubbard import load_hubbard
from pwgui.core.workflow.recipes import plan_from_options

pytestmark = pytest.mark.qe

PSEUDO = "Fe.pbe-spn-kjpaw_psl.0.2.1.UPF"


def test_fe_bcc_hubbard_u(tmp_path) -> None:
    pseudo_dir = os.environ.get("PWGUI_TEST_PSEUDO_DIR")
    if shutil.which("pw.x") is None or shutil.which("hp.x") is None or not pseudo_dir:
        pytest.skip("needs pw.x, hp.x and PWGUI_TEST_PSEUDO_DIR")
    lib = PseudoLibrary([Path(pseudo_dir)])
    lib.refresh()
    try:
        pseudo = lib.get(PSEUDO)
    except Exception:
        pytest.skip(f"{PSEUDO} not in PWGUI_TEST_PSEUDO_DIR")
    s = Structure.from_ase(bulk("Fe", "bcc", a=2.83), label="Fe").with_magmoms([2.5])
    options = CalcOptions(
        precision="low",
        hubbard=HubbardSpec("ortho-atomic", {("Fe", "3d"): 0.0}),
        properties=("hubbard_u",),
        post=PostOptions(hp_q_spacing=1.6),  # 2×2×2
    )
    workflow = plan_from_options(build_pw(s, {"Fe": pseudo}, options), options, "Fe U")
    mpirun = os.environ.get("PWGUI_TEST_MPIRUN")
    cfg = Config(qe_bin_dir=Path(shutil.which("pw.x") or "").parent, mpirun=mpirun)
    job = submit_workflow(workflow, tmp_path / "wf", cfg, RunSpec(nprocs=2 if mpirun else 1))
    assert job.wait(timeout_s=850) == "done", job.status()

    _, check = check_workflow(tmp_path / "wf")
    assert check is not None
    assert check.outcomes["hp"].analysis_error is None
    data = load_hubbard(tmp_path / "wf")
    assert data.q_mesh == (2, 2, 2)
    assert data.result is not None, data.error
    (site,) = data.result.sites
    assert (site.kind, site.manifold) == ("Fe", "3d")
    assert site.u_ev == pytest.approx(5.358, abs=0.05)
    assert data.hubbard == HubbardSpec(
        "ortho-atomic", {("Fe", "3d"): pytest.approx(5.358, abs=0.05)}
    )
