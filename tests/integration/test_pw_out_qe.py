# SPDX-License-Identifier: GPL-3.0-or-later
"""pw.out parsing and diagnosis against the real pw.x (qe marker).

Needs pw.x on PATH and PWGUI_TEST_PSEUDO_DIR with Si.pbe-n-kjpaw_psl.1.0.0.UPF; PWGUI_TEST_MPIRUN
runs on 2 ranks.
"""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, ScfOptions, build_pw
from pwgui.core.qe.pseudos import PseudoInfo, PseudoLibrary
from pwgui.core.qe.pw_out import PwOutParser, diagnose_run, read_pw_out
from pwgui.core.qe.results import read_pw_xml
from pwgui.core.run.local import RunSpec, run_pw
from pwgui.core.structure.model import Structure

pytestmark = pytest.mark.qe

PSEUDO = "Si.pbe-n-kjpaw_psl.1.0.0.UPF"


@pytest.fixture(scope="module")
def setup() -> tuple[PseudoInfo, Config, RunSpec]:
    pw = shutil.which("pw.x")
    pseudo_dir = os.environ.get("PWGUI_TEST_PSEUDO_DIR")
    if pw is None or not pseudo_dir:
        pytest.skip("needs pw.x on PATH and PWGUI_TEST_PSEUDO_DIR")
    lib = PseudoLibrary([Path(pseudo_dir)])
    lib.refresh()
    try:
        pseudo = lib.get(PSEUDO)
    except Exception:
        pytest.skip(f"{PSEUDO} not in PWGUI_TEST_PSEUDO_DIR")
    mpirun = os.environ.get("PWGUI_TEST_MPIRUN")
    cfg = Config(qe_bin_dir=Path(pw).parent, mpirun=mpirun)
    return pseudo, cfg, RunSpec(nprocs=2 if mpirun else 1)


def test_unconverged_scf_is_diagnosed_live_and_from_file(setup, tmp_path) -> None:
    pseudo, cfg, spec = setup
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    options = CalcOptions(precision="low", kspacing=0.5, scf=ScfOptions(max_steps=2))
    live = PwOutParser()
    result = run_pw(
        build_pw(s, {"Si": pseudo}, options),
        tmp_path,
        cfg,
        spec,
        on_line=lambda ln: live.feed(ln + "\n"),
    )
    live.finish()
    from_file = read_pw_out(result.stdout_path)
    assert live.progress == from_file  # what the monitor sees is what the file says
    assert from_file.scf_converged is False
    assert [d.code for d in diagnose_run(result)] == ["scf.not_converged"]


def test_relax_steps(setup, tmp_path) -> None:
    """A displaced atom (along [111], keeping C3v symmetry: few k-points) relaxes back."""
    pseudo, cfg, spec = setup
    atoms = bulk("Si", "diamond", a=5.431)
    atoms.positions[1] += 0.06
    s = Structure.from_ase(atoms, label="Si")
    calc = build_pw(
        s, {"Si": pseudo}, CalcOptions(calculation="relax", precision="low", kspacing=0.5)
    )
    result = run_pw(calc, tmp_path, cfg, spec)
    assert result.ok, result.summary()
    progress = read_pw_out(result.stdout_path)
    assert progress.relax == "converged"
    assert diagnose_run(result) == []
    steps = progress.steps
    assert len(steps) >= 2
    assert steps[-1].energy_ev < steps[0].energy_ev
    assert steps[-1].max_force_ev_ang < 0.05  # Low: 0.05 eV/Å
    assert steps[0].max_force_ev_ang > steps[-1].max_force_ev_ang
    assert result.xml_path is not None
    final = read_pw_xml(result.xml_path, pw_out=result.stdout_path)
    assert final.steps == steps
    bond = final.structure.positions[1] - final.structure.positions[0]
    assert np.allclose(bond, [5.431 / 4] * 3, atol=0.01)  # back to the ideal site
    assert np.allclose(steps[-1].positions_ang, final.structure.positions, atol=1e-6)
