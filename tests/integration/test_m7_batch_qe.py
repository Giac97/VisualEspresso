# SPDX-License-Identifier: GPL-3.0-or-later
"""A batch (M7 WP1) with the real pw.x: energies of one method, so they can be compared."""

import os
import shutil
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.batch import add_batch, plan_batch, run_batch
from pwgui.core.compare import compare, load_runs
from pwgui.core.project.store import Project
from pwgui.core.qe.options import CalcOptions
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.structure.model import Structure

pytestmark = pytest.mark.qe


def test_aluminium_prefers_fcc(tmp_path) -> None:
    pw, folder = shutil.which("pw.x"), os.environ.get("PWGUI_TEST_PSEUDO_DIR")
    if pw is None or not folder:
        pytest.skip("needs pw.x and PWGUI_TEST_PSEUDO_DIR")
    library = PseudoLibrary([Path(folder)])
    library.refresh()
    if not library.for_element("Al"):
        pytest.skip("needs an Al pseudopotential")
    cells = {
        "fcc": bulk("Al", "fcc", a=4.05),
        "bcc": bulk("Al", "bcc", a=3.24),
        "sc": bulk("Al", "sc", a=2.73),
    }
    structures = [Structure.from_ase(atoms, label=name) for name, atoms in cells.items()]
    cfg = Config(
        qe_bin_dir=Path(pw).parent, mpirun=os.environ.get("PWGUI_TEST_MPIRUN"), max_parallel=2
    )
    plan = plan_batch(structures, CalcOptions(precision="low", kspacing=0.14), library)
    assert len(plan.runnable) == 3
    with Project.create(tmp_path / "al.pwgui") as project:
        batch = add_batch(project, "Al", plan, RunSpec(nprocs=1), md5=library.md5)
        run_batch(project, batch, cfg, library)
        table = compare(load_runs(project))
    energy = {r.label: r.values["relative_ev"] for r in table.runs}
    assert table.notes == ()
    assert energy["fcc"] == 0
    assert energy["fcc"] < energy["bcc"] < energy["sc"]
    assert energy["bcc"] == pytest.approx(0.096, abs=0.01)  # 0.05 at 0.3 Å⁻¹
