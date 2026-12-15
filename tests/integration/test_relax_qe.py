# SPDX-License-Identifier: GPL-3.0-or-later
"""M1 acceptance with the real pw.x (qe marker): a Si vc-relax from a 2 %-strained cell, built by
``build_pw`` and run detached in a project. It converges to the pinned lattice and the relaxed
structure is recorded as a child of the input.

Needs pw.x on PATH and PWGUI_TEST_PSEUDO_DIR with Si.pbe-n-kjpaw_psl.1.0.0.UPF; PWGUI_TEST_MPIRUN
runs it on 2 ranks. The same input made ``tests/data/qe/xml/si-vcrelax.xml`` (QE 7.5, 2 ranks).
"""

import math
import os
import shutil
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.project.store import Project
from pwgui.core.qe.options import CalcOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.results import read_pw_xml
from pwgui.core.run.local import RunSpec, submit
from pwgui.core.structure.model import Structure

pytestmark = pytest.mark.qe

PSEUDO = "Si.pbe-n-kjpaw_psl.1.0.0.UPF"
#: |a1| of the relaxed primitive cell (Å), from si-vcrelax.xml: conventional a = 5.4695 Å
A_PRIMITIVE_REF = 3.867519


def test_si_vc_relax_detached_in_project(tmp_path, data_dir) -> None:
    pw = shutil.which("pw.x")
    pseudo_dir = os.environ.get("PWGUI_TEST_PSEUDO_DIR")
    if pw is None or not pseudo_dir:
        pytest.skip("needs pw.x on PATH and PWGUI_TEST_PSEUDO_DIR")
    lib = PseudoLibrary([Path(pseudo_dir)])
    lib.refresh()
    try:
        si_pseudo = lib.get(PSEUDO)
    except Exception:
        pytest.skip(f"{PSEUDO} not in PWGUI_TEST_PSEUDO_DIR")
    mpirun = os.environ.get("PWGUI_TEST_MPIRUN")
    cfg = Config(qe_bin_dir=Path(pw).parent, mpirun=mpirun)
    spec = RunSpec(nprocs=2 if mpirun else 1)

    strained = Structure.from_ase(bulk("Si", "diamond", a=5.431 * 1.02), label="Si")
    calc = build_pw(
        strained, {"Si": si_pseudo}, CalcOptions(calculation="vc-relax", precision="low")
    )
    with Project.create(tmp_path / "Si") as p:
        cid = p.add_calculation(calc, "Si vc-relax")
        job = submit(calc, p.calc_dir(cid), cfg, spec)
        p.mark_submitted(cid, spec, "running")
        assert job.wait(timeout_s=300) == "done", job.message
        assert p.sync_jobs().recorded == [cid]

        record = p.get_calculation(cid)
        assert record.status == "finished", record.results
        assert record.results["converged"]
        final = p.get_structure(record.results["final_structure_id"])
        a = final.cellpar()[0]
        assert a == pytest.approx(A_PRIMITIVE_REF, abs=1e-3)
        assert 5.44 < a * math.sqrt(2) < 5.50  # conventional lattice constant, PBE PAW
        reference = read_pw_xml(data_dir / "qe" / "xml" / "si-vcrelax.xml")
        assert reference.structure is not None
        assert reference.structure.cellpar()[0] == pytest.approx(A_PRIMITIVE_REF, abs=1e-6)

        # the relaxed structure is a child of the input, made by this calculation
        assert final.id != strained.id
        assert final.provenance["parent"] == strained.id
        assert final.provenance["calculation"] == cid
        assert {r.id for r in p.list_structures()} == {strained.id, final.id}
