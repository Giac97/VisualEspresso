# SPDX-License-Identifier: GPL-3.0-or-later
"""pw.x accepts what the writer produces (needs pw.x on PATH and PWGUI_TEST_PSEUDO_DIR)."""

import dataclasses
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import HubbardSpec, PwCalculation
from pwgui.core.structure.model import Structure

pytestmark = pytest.mark.qe

PW = shutil.which("pw.x")
PSEUDO_DIR = os.environ.get("PWGUI_TEST_PSEUDO_DIR")


@pytest.fixture(scope="module")
def library() -> PseudoLibrary:
    if PW is None:
        pytest.skip("pw.x not on PATH")
    if not PSEUDO_DIR:
        pytest.skip("PWGUI_TEST_PSEUDO_DIR not set")
    lib = PseudoLibrary([Path(PSEUDO_DIR)])
    lib.refresh()
    return lib


def run_pw(calc: PwCalculation, workdir: Path) -> str:
    (workdir / "pw.in").write_text(calc.to_text())
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    assert PW is not None
    proc = subprocess.run(
        [PW, "-in", "pw.in"], cwd=workdir, env=env, capture_output=True, text=True, timeout=300
    )
    crash = workdir / "CRASH"
    assert not crash.exists(), crash.read_text()
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-2000:]
    return proc.stdout


def test_si_scf_runs(library, tmp_path) -> None:
    si = library.choose("Si")
    if si is None:
        pytest.skip("no Si pseudopotential in PWGUI_TEST_PSEUDO_DIR")
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    calc = PwCalculation.default_scf(s, {"Si": si}, kspacing=0.5)
    out = run_pw(calc, tmp_path)
    assert "JOB DONE" in out
    assert re.search(r"^!\s+total energy\s+=\s+-[\d.]+ Ry", out, re.M)
    assert "number of atomic types    =            1" in out


def test_afm_kinds_and_hubbard_are_read(library, tmp_path) -> None:
    fe = library.choose("Fe")
    if fe is None:
        pytest.skip("no Fe pseudopotential in PWGUI_TEST_PSEUDO_DIR")
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
    atoms.set_initial_magnetic_moments([2.5, -2.5])
    s = Structure.from_ase(atoms, label="Fe-AFM").with_kinds_from_magmoms()
    calc = PwCalculation.default_scf(s, {"Fe": fe}, kspacing=0.8)
    params = calc.params()
    params["system"].update(ecutwfc=25.0, ecutrho=200.0)
    params["electrons"].update(electron_maxstep=1, scf_must_converge=False)
    params["control"].update(tprnfor=False, tstress=False)
    calc = dataclasses.replace(
        calc, parameters=params, hubbard=HubbardSpec(u={("Fe1", "3d"): 4.0, ("Fe2", "3d"): 4.0})
    )
    out = run_pw(calc, tmp_path)
    assert "number of atomic types    =            2" in out
    assert re.search(r"Fe1\s+3d\s+4\.0", out) or "Hubbard U" in out, out[:4000]
    # starting magnetization by kind: one +, one −
    mags = re.findall(
        r"^\s+(Fe[12])\s+([-\d.]+)\s*$", out.split("Starting magnetic structure")[1][:400], re.M
    )
    assert {k for k, v in mags if float(v) > 0} == {"Fe1"}
    assert {k for k, v in mags if float(v) < 0} == {"Fe2"}
