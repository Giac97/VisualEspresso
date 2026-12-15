# SPDX-License-Identifier: GPL-3.0-or-later
"""Post-processing inputs against the real programs (qe marker): after a Si SCF, bands.x, dos.x,
projwfc.x and pp.x read the inputs PWGui writes and produce the files the parsers will read.

Needs pw.x and the post-processing programs on PATH and PWGUI_TEST_PSEUDO_DIR with
Si.pbe-n-kjpaw_psl.1.0.0.UPF. PWGUI_TEST_MPIRUN runs them on 2 ranks.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.kpath import kpath
from pwgui.core.qe.options import build_bands, build_nscf
from pwgui.core.qe.post import NamelistInput
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.pw_setup import apply_settings
from pwgui.core.run.local import RunSpec, build_command, run_environment, run_pw
from pwgui.core.structure.model import Structure

pytestmark = pytest.mark.qe

PSEUDO = "Si.pbe-n-kjpaw_psl.1.0.0.UPF"
#: "k = 0.0000 0.5000 0.0000 (  180 PWs)   bands (ev):" (pw.x print_ks_energies)
K_LINE = re.compile(r"k =\s*(-?\d+\.\d{4})\s*(-?\d+\.\d{4})\s*(-?\d+\.\d{4}) \(.*bands \(ev\)")
PROGRAMS = ("pw.x", "bands.x", "dos.x", "projwfc.x", "pp.x")


@pytest.fixture(scope="module")
def scf(tmp_path_factory):
    """A converged Si SCF (Low-precision settings): its directory, calculation and config."""
    missing = [p for p in PROGRAMS if shutil.which(p) is None]
    pseudo_dir = os.environ.get("PWGUI_TEST_PSEUDO_DIR")
    if missing or not pseudo_dir:
        pytest.skip(f"needs {', '.join(missing) or 'PWGUI_TEST_PSEUDO_DIR'}")
    lib = PseudoLibrary([Path(pseudo_dir)])
    lib.refresh()
    try:
        pseudo = lib.get(PSEUDO)
    except Exception:
        pytest.skip(f"{PSEUDO} not in PWGUI_TEST_PSEUDO_DIR")
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    calc = apply_settings(
        PwCalculation.default_scf(s, {"Si": pseudo}, kspacing=0.4),
        ["ecutwfc=30", "ecutrho=240", "occupations=fixed", "nbnd=8"],
    )
    mpirun = os.environ.get("PWGUI_TEST_MPIRUN")
    cfg = Config(qe_bin_dir=Path(shutil.which("pw.x") or "").parent, mpirun=mpirun)
    spec = RunSpec(nprocs=2 if mpirun else 1)
    workdir = tmp_path_factory.mktemp("si-scf")
    result = run_pw(calc, workdir, cfg, spec)
    assert result.ok, result.summary()
    return workdir, calc, cfg, spec


def run_post(scf, inp: NamelistInput, workdir: Path | None = None) -> str:
    workdir = workdir or scf[0]
    _, _, cfg, spec = scf
    name = f"{inp.program}.in"
    (workdir / name).write_text(inp.to_text())
    done = subprocess.run(
        build_command(cfg, f"{inp.program}.x", spec, input_name=name),
        cwd=workdir,
        env=run_environment(cfg, spec),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    out = done.stdout + done.stderr
    assert done.returncode == 0, out[-3000:]
    assert "JOB DONE" in out, out[-3000:]
    return out


@pytest.mark.parametrize(
    ("program", "parameters", "produced"),
    [
        ("dos", {"dos": {"degauss": 0.01, "DeltaE": 0.05}}, ["pwgui.dos"]),
        ("projwfc", {"projwfc": {"degauss": 0.01, "DeltaE": 0.05}}, ["pwgui.pdos_tot"]),
        ("bands", {}, ["pwgui.bands"]),
        ("pp", {"inputpp": {"plot_num": 0}}, ["pwgui.plot0.cube"]),
        ("pp", {"inputpp": {"plot_num": 11}}, ["pwgui.plot11.cube"]),
    ],
)
def test_program_reads_the_input(scf, program, parameters, produced) -> None:
    workdir, calc, _, _ = scf
    inp = NamelistInput(program, parameters, parent=calc)
    assert not [i for i in inp.validate() if i.level == "error"]
    run_post(scf, inp)
    for name in produced:
        path = workdir / name
        assert path.is_file(), f"{program}.x did not write {name}"
        assert path.stat().st_size > 0


def branch(scf, name: str) -> Path:
    """A step's directory, starting from a copy of the SCF's outdir (decision D3)."""
    workdir, calc, _, _ = scf
    target = workdir.parent / f"{workdir.name}-{name}"
    shutil.copytree(workdir / calc.params()["control"]["outdir"], target / "out")
    return target


def test_bands_and_nscf_steps(scf) -> None:
    """pw.x runs the bands and nscf inputs from a copy of the SCF; dos.x and projwfc.x then read
    the nscf (tetrahedra, no smearing width)."""
    _, calc, cfg, spec = scf
    path = kpath(calc.structure, density=3.0)
    for name, child in (("bands", build_bands(calc, path.to_klist())), ("nscf", build_nscf(calc))):
        assert not [i for i in child.validate() if i.level == "error"]
        workdir = branch(scf, name)
        result = run_pw(child, workdir, cfg, spec)
        assert result.ok, result.summary() + "\n" + result.stdout_path.read_text()[-2000:]
        out = result.stdout_path.read_text()
        if name == "bands":
            assert "Band Structure Calculation" in out
            # pw.x's own expansion of crystal_b (with the K|U break) is KPath.kpoints():
            # printed in Cartesian units of 2π/alat, alat = |a1| for ibrav = 0
            printed = np.array([[float(v) for v in m] for m in K_LINE.findall(out)])
            alat = np.linalg.norm(calc.structure.cell[0])
            expected = path.cartesian(path.kpoints()) * alat / (2 * np.pi)
            assert printed.shape == expected.shape
            assert np.allclose(printed, expected, atol=2e-4)
        else:
            for program, produced in (("dos", "pwgui.dos"), ("projwfc", "pwgui.pdos_tot")):
                run_post(scf, NamelistInput(program, {}, parent=child), workdir)
                assert (workdir / produced).stat().st_size > 0


PRODUCED = ("dos/pwgui.dos", "pdos/pwgui.pdos_tot", "density/pwgui.plot0.cube")


def test_workflow_runs_detached(scf, tmp_path) -> None:
    """The supervisor runs SCF, bands, nscf, dos.x, projwfc.x and pp.x with the real programs,
    each in its own directory; bands and nscf start from copies of the SCF's outdir. The
    project records every step."""
    from pwgui.core.project.store import Project
    from pwgui.core.qe.options import PostOptions
    from pwgui.core.run.workflow import submit_workflow
    from pwgui.core.workflow.recipes import plan_workflow

    _, calc, cfg, spec = scf
    properties = ["bands", "dos", "pdos", "charge_density"]
    wf = plan_workflow(calc, properties, PostOptions(path_density=3.0))
    with Project.create(tmp_path / "p") as project:
        wf_id = project.add_workflow(wf)
        project.mark_workflow_submitted(wf_id, spec, "running")
        job = submit_workflow(wf, project.workflow_dir(wf_id), cfg, spec)
        state = job.wait(timeout_s=300)
        states = job.step_states()
        assert state == "done", (states, job.info().get("steps"))
        steps = project.workflow_dir(wf_id) / "steps"
        for produced in PRODUCED:
            assert (steps / produced).stat().st_size > 0, produced
        assert "Band Structure Calculation" in (steps / "bands" / "pw.out").read_text()
        assert project.sync_jobs().workflows_recorded == [wf_id]
        recorded = project.workflow_steps(wf_id)
        assert [c.status for c in recorded] == ["finished"] * 6
        assert recorded[0].energy_ev is not None
        assert project.get_workflow(wf_id).status == "finished"
        # every post-processing step was analyzed (WP5)
        by_step = {c.step: c.results for c in recorded}
        for name in ("bands", "dos", "pdos", "density"):
            assert "analysis_error" not in by_step[name], by_step[name]["analysis_error"]
        assert by_step["bands"]["electronic"]["metal"] is False
        assert 0.3 < by_step["bands"]["electronic"]["gap_ev"] < 1.0  # Si, PBE
        assert by_step["pdos"]["electronic"]["fermi_ev"] is not None  # from the nscf XML
        assert by_step["density"]["electronic"]["integral"] == pytest.approx(8.0, abs=0.01)


def test_workflow_deck_runs_with_the_real_programs(scf, tmp_path) -> None:
    """An exported workflow deck's run.sh runs every step (pseudopotentials two levels up,
    copied outdirs for bands and nscf)."""
    from pwgui.core.qe.options import PostOptions
    from pwgui.core.run.export import export_workflow_deck
    from pwgui.core.workflow.recipes import plan_workflow

    _, calc, cfg, spec = scf
    wf = plan_workflow(
        calc, ["bands", "dos", "pdos", "charge_density"], PostOptions(path_density=3.0)
    )
    deck = export_workflow_deck(wf, tmp_path / "deck", run_spec=spec, config=cfg)
    proc = subprocess.run(
        ["bash", str(deck / "run.sh")],
        env=run_environment(cfg, spec),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "all steps finished" in proc.stdout
    for produced in PRODUCED:
        assert (deck / "steps" / produced).stat().st_size > 0, produced
