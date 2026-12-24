# SPDX-License-Identifier: GPL-3.0-or-later
"""Molecular dynamics with a real pw.x (M7 WP3): the cell of a vc-md run moves, and the energy of a
run without a thermostat is conserved."""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.md import averages, load_trajectory
from pwgui.core.qe.options import CalcOptions, MdOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.results import read_pw_xml
from pwgui.core.run.local import RunSpec, run_pw, xml_path_for
from pwgui.core.structure.model import Structure

pytestmark = pytest.mark.qe
PSEUDO = "Si.pz-vbc.UPF"


@pytest.mark.parametrize("calculation", ["md", "vc-md"])
def test_silicon(calculation, tmp_path) -> None:
    pw, folder = shutil.which("pw.x"), os.environ.get("PWGUI_TEST_PSEUDO_DIR")
    if pw is None or not folder:
        pytest.skip("needs pw.x and PWGUI_TEST_PSEUDO_DIR")
    library = PseudoLibrary([Path(folder)])
    library.refresh()
    if not (Path(folder) / PSEUDO).is_file():
        pytest.skip(f"needs {PSEUDO}")
    cfg = Config(qe_bin_dir=Path(pw).parent, mpirun=os.environ.get("PWGUI_TEST_MPIRUN"))
    atoms = bulk("Si", "diamond", a=5.43)
    atoms.positions[1] += (0.05, 0.0, -0.03)
    options = CalcOptions(
        calculation=calculation,
        precision="low",
        ecutwfc_ry=12,
        ecutrho_ry=48,
        kspacing=0.9,
        occupations="fixed",  # cold smearing lets the energy jump on this mesh
        md=MdOptions(steps=12, temperature_k=600),
    )
    calc = build_pw(Structure.from_ase(atoms, label="Si"), {"Si": library.get(PSEUDO)}, options)
    assert [i for i in calc.validate() if i.code.startswith("md.")] == []
    run_pw(calc, tmp_path / "run", cfg, RunSpec())
    results = read_pw_xml(xml_path_for(calc, tmp_path / "run"), pw_out=tmp_path / "run" / "pw.out")
    t = load_trajectory(tmp_path / "run")
    assert len(t) == 12
    assert t.temperature[0] == pytest.approx(600, rel=0.02)
    assert t.cell_moves == (calculation == "vc-md")
    assert np.ptp(t.conserved) < 0.1 * np.ptp(t.potential)
    assert averages(t).drift_mev_atom_ps is not None
    assert results.pressure_gpa == pytest.approx(t.pressure[-1], abs=0.01)
