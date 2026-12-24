# SPDX-License-Identifier: GPL-3.0-or-later
"""A custom flow (M7 WP4) with the real pw.x and dos.x: MD, a variable-cell relaxation and two
single points with settings of their own, each on the final structure of the run above it."""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.project.store import Project
from pwgui.core.qe.options import CalcOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.results import read_pw_xml
from pwgui.core.run.local import RunSpec, run_pw, xml_path_for
from pwgui.core.run.workflow import STEPS_DIR, check_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.electronic_data import load_electronic
from pwgui.core.workflow.flow import Flow, FlowStep, plan_flow

pytestmark = pytest.mark.qe
PSEUDO = "Si.pz-vbc.UPF"


def test_silicon(tmp_path) -> None:
    pw, folder = shutil.which("pw.x"), os.environ.get("PWGUI_TEST_PSEUDO_DIR")
    if pw is None or not folder or not (Path(folder) / PSEUDO).is_file():
        pytest.skip(f"needs pw.x and {PSEUDO} in PWGUI_TEST_PSEUDO_DIR")
    library = PseudoLibrary([Path(folder)])
    library.refresh()
    pseudos = {"Si": library.get(PSEUDO)}
    cfg = Config(qe_bin_dir=Path(pw).parent, mpirun=os.environ.get("PWGUI_TEST_MPIRUN"))
    flow = Flow(
        "si",
        (
            FlowStep("heat", "md", None, {"md.steps": 4, "md.temperature_k": 300}),
            FlowStep("relax", "vc-relax", "heat", {"relax.fmax_ev_ang": 0.05}),
            FlowStep("coarse", "scf", "relax"),
            FlowStep("coarse-dos", "dos", "coarse"),
            FlowStep("fine", "scf", "coarse", {"ecutwfc_ry": 16, "ecutrho_ry": 64}),
            FlowStep("fine-dos", "dos", "fine"),
        ),
        {"ecutwfc_ry": 12, "ecutrho_ry": 48, "kspacing": 0.9, "occupations": "fixed"},
    )
    s = Structure.from_ase(bulk("Si", "diamond", a=5.6), label="Si")
    workflow = plan_flow(flow, s, pseudos)
    with Project.create(tmp_path / "p.pwgui") as project:
        wf_id = project.add_workflow(workflow, "si", md5=library.md5)
        project.mark_workflow_submitted(wf_id, RunSpec(), "running")
        workdir = project.workflow_dir(wf_id)
        job = submit_workflow(workflow, workdir, cfg, RunSpec())
        assert job.wait(110) == "done", job.step_states()
        _, check = check_workflow(workdir)
        project.record_workflow(wf_id, check)
        ids = {c.step: (c.results or {}).get("final_structure_id") for c in
               project.workflow_steps(wf_id)}  # fmt: skip

    def result(name):
        calc = workflow.calculation_of(name)
        return read_pw_xml(xml_path_for(calc, workdir / STEPS_DIR / name))

    runs = {n: result(n) for n in ("heat", "relax", "coarse", "fine")}
    assert abs(runs["heat"].structure.volume - s.volume) < 1e-3
    assert runs["relax"].structure.volume < 0.99 * s.volume  # 5.6 Å is too large
    for name in ("coarse", "fine"):
        assert np.allclose(runs[name].structure.cell, runs["relax"].structure.cell, atol=1e-5)
        assert ids[name] == ids["relax"] != ids["heat"]
    # the second single point is what a run of its own gives
    options = CalcOptions(ecutwfc_ry=16, ecutrho_ry=64, kspacing=0.9, occupations="fixed")
    mesh = build_pw(s, pseudos, options).kpoints
    alone = build_pw(runs["relax"].structure, pseudos, CalcOptions(**{
        **{k: getattr(options, k) for k in ("ecutwfc_ry", "ecutrho_ry", "occupations")},
        "kpoints": mesh}))  # fmt: skip
    run_pw(alone, tmp_path / "alone", cfg, RunSpec())
    energy = read_pw_xml(xml_path_for(alone, tmp_path / "alone")).energy_ev
    assert runs["fine"].energy_ev == pytest.approx(energy, abs=1e-5)
    assert runs["coarse"].energy_ev - energy > 0.01
    coarse, fine = (load_electronic(workdir, step=n) for n in ("coarse-dos", "fine-dos"))
    assert (coarse.calculation, fine.calculation) == ("coarse", "fine")
    assert coarse.dos.fermi_ev != fine.dos.fermi_ev
