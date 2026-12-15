# SPDX-License-Identifier: GPL-3.0-or-later
"""run_pw + read_pw_xml against the real pw.x (qe marker).

Needs pw.x on PATH and PWGUI_TEST_PSEUDO_DIR with Si.pbe-n-kjpaw_psl.1.0.0.UPF (pslibrary). Set
PWGUI_TEST_MPIRUN to the launcher matching pw.x's MPI to run on 2 ranks (serial otherwise).
"""

import os
import shutil
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.pw_setup import apply_settings
from pwgui.core.qe.results import read_pw_xml
from pwgui.core.run.local import RunSpec, run_pw
from pwgui.core.structure.model import Structure
from pwgui.units import RY_EV

pytestmark = pytest.mark.qe

PSEUDO = "Si.pbe-n-kjpaw_psl.1.0.0.UPF"
#: tests/data/qe/xml/si-fixed.xml: QE 7.5, same input, 2 MPI ranks
REFERENCE_RY = -93.45129406


def test_si_reference_energy(tmp_path, data_dir) -> None:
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
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    calc = PwCalculation.default_scf(s, {"Si": si_pseudo}, kspacing=0.4)
    calc = apply_settings(calc, ["ecutwfc=30", "ecutrho=240", "occupations=fixed", "nbnd=8"])
    mpirun = os.environ.get("PWGUI_TEST_MPIRUN")
    cfg = Config(qe_bin_dir=Path(pw).parent, mpirun=mpirun)
    result = run_pw(calc, tmp_path, cfg, RunSpec(nprocs=2 if mpirun else 1))
    assert result.ok, result.summary() + "\n" + result.stdout_path.read_text()[-2000:]
    assert result.xml_path is not None
    r = read_pw_xml(result.xml_path)
    assert r.converged
    assert r.energy_ev == pytest.approx(REFERENCE_RY * RY_EV, abs=1e-4)
    assert r.gap_ev == pytest.approx(0.7087, abs=1e-3)
    reference = read_pw_xml(data_dir / "qe" / "xml" / "si-fixed.xml")
    assert r.energy_ev == pytest.approx(reference.energy_ev, abs=1e-4)


def test_exported_deck_runs_unchanged(tmp_path) -> None:
    """`bash run.sh` in an exported deck finishes with JOB DONE (M0 acceptance)."""
    import subprocess

    from pwgui.core.run.export import export_deck

    pw = shutil.which("pw.x")
    pseudo_dir = os.environ.get("PWGUI_TEST_PSEUDO_DIR")
    if pw is None or not pseudo_dir:
        pytest.skip("needs pw.x on PATH and PWGUI_TEST_PSEUDO_DIR")
    lib = PseudoLibrary([Path(pseudo_dir)])
    lib.refresh()
    si_pseudo = lib.choose("Si")
    if si_pseudo is None:
        pytest.skip("no Si pseudopotential in PWGUI_TEST_PSEUDO_DIR")
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    calc = apply_settings(
        PwCalculation.default_scf(s, {"Si": si_pseudo}, kspacing=0.5), ["ecutwfc=25", "ecutrho=200"]
    )
    mpirun = os.environ.get("PWGUI_TEST_MPIRUN")
    cfg = Config(qe_bin_dir=Path(pw).parent, mpirun=mpirun)
    deck = export_deck(
        calc, tmp_path / "deck", run_spec=RunSpec(nprocs=2 if mpirun else 1), config=cfg
    )
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}  # nothing from the developer's shell
    proc = subprocess.run(
        ["bash", "run.sh"], cwd=deck, env=env, capture_output=True, text=True, timeout=300
    )
    assert proc.returncode == 0, proc.stderr + (deck / "pw.out").read_text()[-2000:]
    assert "JOB DONE" in (deck / "pw.out").read_text()
    assert read_pw_xml(deck / "out" / "pwgui.save" / "data-file-schema.xml").converged


def test_scf_recorded_in_project(tmp_path) -> None:
    """A real SCF in a project: finished, energy stored, and no spurious 'final' structure
    (the XML geometry equals the input after the bohr round trip)."""
    from pwgui.core.project.store import Project

    pw = shutil.which("pw.x")
    pseudo_dir = os.environ.get("PWGUI_TEST_PSEUDO_DIR")
    if pw is None or not pseudo_dir:
        pytest.skip("needs pw.x on PATH and PWGUI_TEST_PSEUDO_DIR")
    lib = PseudoLibrary([Path(pseudo_dir)])
    lib.refresh()
    si_pseudo = lib.choose("Si")
    if si_pseudo is None:
        pytest.skip("no Si pseudopotential in PWGUI_TEST_PSEUDO_DIR")
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    calc = apply_settings(
        PwCalculation.default_scf(s, {"Si": si_pseudo}, kspacing=0.5), ["ecutwfc=25", "ecutrho=200"]
    )
    with Project.create(tmp_path / "P") as p:
        cid = p.add_calculation(calc)
        run = run_pw(calc, p.calc_dir(cid), Config(qe_bin_dir=Path(pw).parent))
        p.record_result(cid, run, read_pw_xml(run.xml_path, pbc=s.pbc))
        record = p.get_calculation(cid)
        assert record.status == "finished"
        assert record.results["final_structure_id"] == s.id
        assert len(p.list_structures()) == 1
        assert p.load_calculation(cid, lib).to_text() == calc.to_text()


def test_detached_scf_attached_from_reopened_project(tmp_path) -> None:
    """M1 WP3: a detached SCF on 2 ranks (if configured) goes on after its submitter forgets it;
    reopening the project attaches it, and the finished run is recorded by sync_jobs()."""
    from pwgui.core.project.store import Project
    from pwgui.core.run.local import submit

    pw = shutil.which("pw.x")
    pseudo_dir = os.environ.get("PWGUI_TEST_PSEUDO_DIR")
    if pw is None or not pseudo_dir:
        pytest.skip("needs pw.x on PATH and PWGUI_TEST_PSEUDO_DIR")
    lib = PseudoLibrary([Path(pseudo_dir)])
    lib.refresh()
    si_pseudo = lib.choose("Si")
    if si_pseudo is None:
        pytest.skip("no Si pseudopotential in PWGUI_TEST_PSEUDO_DIR")
    mpirun = os.environ.get("PWGUI_TEST_MPIRUN")
    cfg = Config(qe_bin_dir=Path(pw).parent, mpirun=mpirun)
    spec = RunSpec(nprocs=2 if mpirun else 1)
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    calc = apply_settings(
        PwCalculation.default_scf(s, {"Si": si_pseudo}, kspacing=0.5), ["ecutwfc=25", "ecutrho=200"]
    )
    with Project.create(tmp_path / "P") as p:
        cid = p.add_calculation(calc, "detached")
        submit(calc, p.calc_dir(cid), cfg, spec)  # the handle is dropped: only the files remain
        p.mark_submitted(cid, spec, "running")
    with Project.open(tmp_path / "P.pwgui") as p:
        sync = p.sync_jobs()
        if sync.running:  # still going: attach and follow it like the GUI does
            ((record, job),) = sync.running
            assert record.id == cid
            assert job.wait(timeout_s=120) == "done"
            sync = p.sync_jobs()
        assert sync.recorded == [cid]
        record = p.get_calculation(cid)
        assert record.status == "finished", record.results
        assert record.results["diagnoses"] == []
        run = run_pw(calc, tmp_path / "attached", cfg, spec)  # the same run, followed directly
        assert record.energy_ev == pytest.approx(read_pw_xml(run.xml_path).energy_ev, abs=1e-6)
