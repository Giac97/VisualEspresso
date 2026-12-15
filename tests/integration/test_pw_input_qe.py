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


IBRAV_INPUTS = {
    "fcc-tpiba": """&CONTROL
  pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 2, celldm(1) = 10.26, nat = 2, ntyp = 1, ecutwfc = 20.0, ecutrho = 160.0
/
&ELECTRONS
  conv_thr = 1e-8
/
ATOMIC_SPECIES
  Si 28.086 {si}
ATOMIC_POSITIONS alat
  Si 0.00 0.00 0.00
  Si 0.25 0.25 0.25
K_POINTS tpiba
  2
  0.25 0.25 0.25 1.0
  0.25 0.25 0.75 3.0
""",
    "hexagonal": """&CONTROL
  pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 4, A = 3.8, C = 6.3, nat = 2, ntyp = 1, ecutwfc = 20.0, ecutrho = 160.0
  occupations = 'smearing', degauss = 0.02
/
&ELECTRONS
  conv_thr = 1e-8
/
ATOMIC_SPECIES
  Si 28.086 {si}
ATOMIC_POSITIONS crystal
  Si 0.3333333333 0.6666666667 0.25
  Si 0.6666666667 0.3333333333 0.75
K_POINTS automatic
  3 3 2 0 0 0
""",
}


def _energy_and_symmetry(out: str) -> tuple[float, str]:
    energy = re.search(r"^!\s+total energy\s+=\s+(-[\d.]+) Ry", out, re.M)
    sym = re.search(r"^\s*(\d+ Sym\. Ops\.|No symmetry found)", out, re.M)
    assert energy is not None
    assert sym is not None
    return float(energy.group(1)), sym.group(1)


@pytest.mark.parametrize("name", sorted(IBRAV_INPUTS))
def test_ibrav_input_rewritten_by_pwgui_is_the_same_calculation(library, tmp_path, name) -> None:
    """pw.x on an ibrav ≠ 0 input and on PWGui's ibrav = 0 rewrite: same energy, same
    symmetry (the latgen port and the tpiba → crystal k-point conversion)."""
    from pwgui.core.qe.pw_read import read_pw_input

    si = library.choose("Si")
    if si is None:
        pytest.skip("no Si pseudopotential in PWGUI_TEST_PSEUDO_DIR")
    original, rewritten = tmp_path / "original", tmp_path / "pwgui"
    original.mkdir()
    rewritten.mkdir()
    text = IBRAV_INPUTS[name].format(pseudo_dir=si.path.parent, si=si.filename)
    (original / "pw.in").write_text(text)
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    assert PW is not None
    proc = subprocess.run(
        [PW, "-in", "pw.in"], cwd=original, env=env, capture_output=True, text=True, timeout=300
    )
    assert proc.returncode == 0, proc.stdout[-3000:]
    calc, notes = read_pw_input(original / "pw.in", library)
    assert notes == []
    assert "ibrav = 0" in calc.to_text()
    e0, sym0 = _energy_and_symmetry(proc.stdout)
    e1, sym1 = _energy_and_symmetry(run_pw(calc, rewritten))
    assert sym1 == sym0
    assert e1 == pytest.approx(e0, abs=1e-6)
