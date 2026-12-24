# SPDX-License-Identifier: GPL-3.0-or-later
"""GW and BSE with spin (M6 WP15) with the real pw.x and Yambo.

Needs norm-conserving files in PWGUI_TEST_PSEUDO_DIR that no fixed address serves: H and He
(``*_ONCV_PBE-1.0.oncvpsp.upf`` of the SSSP library, which PWGui downloads) and, for spin–orbit
coupling, a fully relativistic ``Si_r.upf`` (ONCVPSP). Yambo as in ``test_m6_gw_qe.py``.
"""

import dataclasses
import os
import shutil
from pathlib import Path

import pytest

from pwgui.config import Config
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import submit_workflow
from pwgui.core.workflow.bse_data import load_bse
from pwgui.core.workflow.gw_data import load_gw

pytestmark = [pytest.mark.qe, pytest.mark.yambo]
FILES = {
    "hhe": ("H_ONCV_PBE-1.0.oncvpsp.upf", "He_ONCV_PBE-1.0.oncvpsp.upf"),
    "si-soc": ("Si_r.upf",),
}


def run(spin_workflow, case, tmp_path, **system):
    pw, own = shutil.which("pw.x"), os.environ.get("PWGUI_TEST_YAMBO")
    pseudos = Path(os.environ.get("PWGUI_TEST_PSEUDO_DIR") or "missing")
    cfg = Config(
        qe_bin_dir=Path(pw).parent if pw else None,
        mpirun=os.environ.get("PWGUI_TEST_MPIRUN"),
        yambo_bin_dir=Path(own) if own else None,
    )
    if pw is None or not all((pseudos / f).is_file() for f in FILES[case]):
        pytest.skip(f"needs pw.x and {', '.join(FILES[case])} in PWGUI_TEST_PSEUDO_DIR")
    if cfg.find_executable("yambo") is None:
        pytest.skip("needs yambo and p2y (PWGUI_TEST_YAMBO)")
    wf = spin_workflow(case, pseudo_dir=pseudos, **system)
    job = submit_workflow(wf, tmp_path / "wf", cfg, RunSpec(nprocs=2 if cfg.mpirun else 1))
    assert job.wait(timeout_s=600) == "done", job.info()
    data, absorption = load_gw(tmp_path / "wf"), load_bse(tmp_path / "wf")
    assert not data.error
    assert not data.notes + absorption.notes
    assert absorption.binding_ev is not None
    assert absorption.binding_ev > 0
    return data


@pytest.mark.parametrize("system", [{}, {"tot_magnetization": 1}], ids=["free", "fixed"])
def test_a_ferromagnetic_insulator(spin_workflow, tmp_path, system) -> None:
    data = run(spin_workflow, "hhe", tmp_path, **system)
    assert [c.occupied for c in data.energies.channels()] == [2, 1]
    assert data.dft_gap.gap_ev == pytest.approx(5.153, abs=0.01)
    assert data.qp_gap.gap_ev == pytest.approx(10.07, abs=0.05)
    assert (data.qp_gap.vbm_spin, data.qp_gap.cbm_spin) == (0, 1)


def test_spin_orbit_coupling(spin_workflow, tmp_path) -> None:
    data = run(spin_workflow, "si-soc", tmp_path)
    assert data.energies.occupied == 8
    assert data.qp_gap.direct_ev == pytest.approx(3.04, abs=0.05)
    assert dataclasses.is_dataclass(data.bands)
