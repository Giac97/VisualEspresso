# SPDX-License-Identifier: GPL-3.0-or-later
"""M2 acceptance with the real programs (qe marker; docs/implementation/M2.md §3 and §4).

Each case is a workflow at Low precision, submitted like a GUI run (``submit_workflow``) and
read back through the viewers' loaders (``load_electronic``, ``load_work_function``). The
numbers are pinned from our own QE 7.5 runs; the literature only bounds them.

Needs pw.x, dos.x, projwfc.x and pp.x on PATH and PWGUI_TEST_PSEUDO_DIR with the files of
``tools/fetch_test_pseudos.py``. PWGUI_TEST_MPIRUN runs every step on 2 ranks.
"""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk, fcc111

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, build_pw
from pwgui.core.qe.post_out import read_projwfc_out
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.results import read_pw_xml
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import attach_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.electronic_data import load_electronic
from pwgui.core.workflow.recipes import plan_workflow
from pwgui.core.workflow.volumetric import load_work_function

pytestmark = pytest.mark.qe

PROGRAMS = ("pw.x", "dos.x", "projwfc.x", "pp.x")
SI = "Si.pbe-n-kjpaw_psl.1.0.0.UPF"
FE = "Fe.pbe-spn-kjpaw_psl.0.2.1.UPF"
AL = "Al.pbe-n-kjpaw_psl.1.0.0.UPF"


@pytest.fixture(scope="module")
def env():
    missing = [p for p in PROGRAMS if shutil.which(p) is None]
    pseudo_dir = os.environ.get("PWGUI_TEST_PSEUDO_DIR")
    if missing or not pseudo_dir:
        pytest.skip(f"needs {', '.join(missing) or 'PWGUI_TEST_PSEUDO_DIR'}")
    lib = PseudoLibrary([Path(pseudo_dir)])
    lib.refresh()
    mpirun = os.environ.get("PWGUI_TEST_MPIRUN")
    cfg = Config(qe_bin_dir=Path(shutil.which("pw.x") or "").parent, mpirun=mpirun)
    return lib, cfg, RunSpec(nprocs=2 if mpirun else 1)


def pseudo(env, name: str):
    try:
        return env[0].get(name)
    except Exception:
        pytest.skip(f"{name} not in PWGUI_TEST_PSEUDO_DIR (tools/fetch_test_pseudos.py)")


def run(env, workflow, workdir: Path) -> Path:
    _, cfg, spec = env
    job = submit_workflow(workflow, workdir, cfg, spec)
    state = job.wait(timeout_s=600)
    assert state == "done", (job.step_states(), job.info().get("steps"))
    return workdir


@pytest.fixture(scope="module")
def silicon(env, tmp_path_factory):
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    options = CalcOptions(precision="low", occupations="fixed")
    calc = build_pw(s, {"Si": pseudo(env, SI)}, options)
    workflow = plan_workflow(calc, ["bands", "dos"], options.post, name="Si")
    return load_electronic(run(env, workflow, tmp_path_factory.mktemp("si") / "wf"))


def test_silicon_bands(silicon) -> None:
    """Indirect gap, VBM at Γ, CBM on Γ–X at 0.8–0.9 of the way to X; the gap pinned."""
    bands, edges = silicon.bands, silicon.edges
    assert not edges.metal
    assert not edges.direct
    assert 0.55 <= edges.gap_ev <= 0.65  # literature bounds (PBE)
    assert edges.gap_ev == pytest.approx(GAP_SI, abs=0.01)
    assert np.linalg.norm(bands.kpoints[edges.vbm_k]) < 1e-6  # Γ
    ticks = list(bands.ticks)
    (gamma_d, gamma), (x_d, x) = ticks[0], ticks[1]
    assert (gamma, x) == ("Γ", "X")
    fraction = (bands.distances[edges.cbm_k] - gamma_d) / (x_d - gamma_d)
    assert 0.8 <= fraction <= 0.9


def test_silicon_dos(silicon) -> None:
    """8 electrons below E_F, and no states in the gap the bands show."""
    dos = silicon.dos
    assert dos is not None
    fermi = dos.fermi_ev
    assert fermi is not None
    assert np.interp(fermi, dos.energies_ev, dos.integrated) == pytest.approx(8.0, abs=0.05)
    edges = silicon.edges  # the same SCF potential: the energies compare directly
    inside = (dos.energies_ev > edges.vbm_ev + 0.1) & (dos.energies_ev < edges.cbm_ev - 0.1)
    assert inside.any()
    assert np.max(dos.total[inside]) < 1e-3


def test_iron_pdos(env, tmp_path) -> None:
    """Spin-polarized bcc Fe: the moment pinned, carried by the d states; a small spilling."""
    atoms = bulk("Fe", "bcc", a=2.83)
    atoms.set_initial_magnetic_moments([2.5])
    options = CalcOptions(precision="low")
    calc = build_pw(Structure.from_ase(atoms, label="Fe"), {"Fe": pseudo(env, FE)}, options)
    workdir = run(env, plan_workflow(calc, ["pdos"], options.post, name="Fe"), tmp_path / "wf")
    data = load_electronic(workdir)
    pdos = data.pdos
    assert pdos is not None
    assert pdos.nspin == 2
    scf = attach_workflow(workdir).step_result("scf")
    assert scf is not None
    assert scf.xml_path is not None
    moment = read_pw_xml(scf.xml_path).total_magnetization
    assert moment is not None
    assert 2.1 <= moment <= 2.4  # literature bounds (PBE)
    assert moment == pytest.approx(MOMENT_FE, abs=0.02)
    e = pdos.energies_ev
    below = e <= data.pdos_fermi_ev

    def polarization(values) -> float:
        up, down = values
        return float(np.trapezoid((up - down)[below], e[below]))

    orbitals = pdos.by_orbital()
    d = polarization(orbitals["d"])
    assert d > 0.9 * moment
    for name in set(orbitals) - {"d"}:
        assert abs(polarization(orbitals[name])) < 0.2 * d
    spilling = read_projwfc_out(workdir / "steps" / "pdos" / "projwfc.out").spilling
    assert spilling is not None
    assert spilling < SPILLING_FE


def test_aluminium_work_function(env, tmp_path) -> None:
    """A 3-layer Al(111) slab: a flat vacuum plateau and the work function pinned."""
    atoms = fcc111("Al", size=(1, 1, 3), a=4.04, vacuum=6.0)
    options = CalcOptions(precision="low")
    calc = build_pw(Structure.from_ase(atoms, label="Al(111)"), {"Al": pseudo(env, AL)}, options)
    workflow = plan_workflow(calc, ["work_function"], name="Al(111)")
    profile = load_work_function(run(env, workflow, tmp_path / "wf"), "potential")
    assert profile.axis == 2
    lo, hi = profile.vacuum_region
    plateau = profile.planar[(profile.z >= lo) & (profile.z <= hi)]
    assert plateau.size > 3
    assert np.ptp(plateau) < 0.05  # flat within 0.05 eV
    assert 3.8 <= profile.work_function_ev <= 4.4  # bounds for a thin slab (M2.md §4)
    assert profile.work_function_ev == pytest.approx(WF_AL, abs=0.05)


def test_detached_workflow_is_recorded_from_the_reopened_project(env, tmp_path) -> None:
    """A bands workflow goes on after its submitter forgets it; reopening the project
    attaches it, and sync_jobs records every step."""
    from pwgui.core.project.store import Project

    _, cfg, spec = env
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    options = CalcOptions(precision="low", occupations="fixed")
    calc = build_pw(s, {"Si": pseudo(env, SI)}, options)
    workflow = plan_workflow(calc, ["bands"], name="Si bands")
    with Project.create(tmp_path / "P") as p:
        wf_id = p.add_workflow(workflow)
        submit_workflow(workflow, p.workflow_dir(wf_id), cfg, spec)  # the handle is dropped
        p.mark_workflow_submitted(wf_id, spec, "running")
    with Project.open(tmp_path / "P.pwgui") as p:
        sync = p.sync_jobs()
        for _, job in sync.workflows_running:
            assert job.wait(timeout_s=300) == "done"
        if sync.workflows_running:
            sync = p.sync_jobs()
        assert sync.workflows_recorded == [wf_id]
        steps = p.workflow_steps(wf_id)
        assert [(c.step, c.status) for c in steps] == [
            ("scf", "finished"),
            ("bands", "finished"),
        ]
        assert steps[1].results["electronic"]["gap_ev"] == pytest.approx(GAP_SI, abs=0.01)
        assert p.get_workflow(wf_id).status == "finished"


#: pinned from our QE 7.5 runs (2026-12-16, Low precision, the test pseudopotentials)
GAP_SI = 0.572  # eV
MOMENT_FE = 2.227  # μB per atom
SPILLING_FE = 0.01  # a bound (0.0012 in our run)
#: 3 layers at Low precision (9×9 k); 13×13 gives 3.93 eV and 5 layers 4.15 eV: three-layer
#: Al slabs sit low (quantum-size effect), the vacuum (6 Å) is converged to 0.005 eV
WF_AL = 3.858  # eV
