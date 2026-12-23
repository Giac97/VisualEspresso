# SPDX-License-Identifier: GPL-3.0-or-later
"""G0W0 (M6 WP7) and absorption with excitons (WP8) of Si with the real pw.x and Yambo, on 2
ranks when a launcher is given.

Needs ``Si.pz-vbc.UPF`` (tools/fetch_test_pseudos.py) in PWGUI_TEST_PSEUDO_DIR and Yambo:
PWGUI_TEST_YAMBO is its bin directory (its own environment, with its own mpirun), else PATH.
The settings are coarse; the numbers are pinned from the first run (QE 7.5, Yambo 5.3.0).
"""

import os
import shutil
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.exciton import hole_position
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.bse_data import load_bse
from pwgui.core.workflow.exciton import (
    exciton_wavefunction,
    exciton_weights,
    load_exciton_run,
)
from pwgui.core.workflow.gw_data import load_gw
from pwgui.core.workflow.recipes import plan_workflow

pytestmark = [pytest.mark.qe, pytest.mark.yambo]
SI = "Si.pz-vbc.UPF"


@pytest.fixture
def config() -> Config:
    pw, pseudos = shutil.which("pw.x"), os.environ.get("PWGUI_TEST_PSEUDO_DIR")
    own = os.environ.get("PWGUI_TEST_YAMBO")
    cfg = Config(
        qe_bin_dir=Path(pw).parent if pw else None,
        mpirun=os.environ.get("PWGUI_TEST_MPIRUN"),
        yambo_bin_dir=Path(own) if own else None,
    )
    if pw is None or not pseudos or not (Path(pseudos) / SI).is_file():
        pytest.skip(f"needs pw.x and {SI} in PWGUI_TEST_PSEUDO_DIR")
    if cfg.find_executable("yambo") is None or cfg.find_executable("p2y") is None:
        pytest.skip("needs yambo and p2y (PWGUI_TEST_YAMBO)")
    return cfg


def test_silicon_gap(config, tmp_path) -> None:
    lib = PseudoLibrary([Path(os.environ["PWGUI_TEST_PSEUDO_DIR"])])
    lib.refresh()
    s = Structure.from_ase(bulk("Si", "diamond", a=5.43), label="Si")
    options = CalcOptions(
        occupations="fixed",
        kspacing=0.5,
        overrides={"system": {"ecutwfc": 16.0, "ecutrho": 64.0}},
    )
    post = PostOptions(
        path_density=5.0, gw_kspacing=0.7, gw_nbnd=14, gw_block_ry=3.0, gw_rim_points=20000
    )
    wf = plan_workflow(build_pw(s, {"Si": lib.get(SI)}, options), ["gw", "bse"], post)
    ranks = 2 if config.mpirun else 1
    job = submit_workflow(wf, tmp_path / "wf", config, RunSpec(nprocs=ranks))
    assert job.wait(timeout_s=600) == "done", job.info()
    _, check = check_workflow(tmp_path / "wf")
    assert check is not None
    assert check.outcomes["gw"].analysis is not None
    data = load_gw(tmp_path / "wf")
    assert not data.notes
    assert data.bands is not None
    # one run on N ranks, not N copies of a serial run (another MPI's launcher)
    report = next((tmp_path / "wf" / "steps" / "gw").glob("r-qp*")).read_text()
    assert f"MPI Cores           :  {ranks}" in report or ranks == 1
    assert data.qp_gap.gap_ev - data.dft_gap.gap_ev > 0.3  # the gap opens
    assert data.bands.qp_gap.direct_ev == pytest.approx(data.qp_gap.direct_ev, abs=0.02)
    # the BSE run reads the GW run's screening instead of computing it again
    report = next((tmp_path / "wf" / "steps" / "bse").glob("r-eh*")).read_text()
    assert "[RD./../gw/qp//ndb.pp]" in report
    assert "//ndb.pp]" not in report.replace("[RD./../gw/qp//ndb.pp]", "")
    absorption = load_bse(tmp_path / "wf")
    assert not absorption.notes
    assert absorption.spectrum is not None
    assert absorption.excitons is not None
    assert absorption.direct_gap_ev == pytest.approx(data.qp_gap.direct_ev, abs=1e-6)
    assert absorption.binding_ev is not None
    assert absorption.binding_ev > 0.02  # far too large on this mesh, but bound
    assert absorption.peak_ev < absorption.peak_ip_ev
    print(data.dft_gap, data.qp_gap, data.bands.qp_gap, absorption.binding_ev)
    # single excitons with the real ypp (M6 WP14)
    run = load_exciton_run(tmp_path / "wf")
    weights = exciton_weights(run, 1, config)
    assert 1 in weights.states
    assert weights.pairs.share.sum() == pytest.approx(1.0)
    hole = hole_position(s, 0, 0.5)
    wave = exciton_wavefunction(run, 1, hole, config)
    assert len(wave.volume.numbers) == 2 * 27
    assert not wave.node
    assert wave.spread is not None
    assert wave.spread < 1.0  # the electron stays near the hole
