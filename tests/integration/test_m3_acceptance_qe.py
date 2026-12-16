# SPDX-License-Identifier: GPL-3.0-or-later
"""M3 acceptance with the real programs (qe marker; docs/implementation/M3.md §3 and §4).

Pt(111) slabs built by PWGui's builders, their work function computed by a workflow with the
dipole correction Auto turns on, read back through the viewer's loader. The O case repeats
the ``pt-o-slab`` fixture's settings, so its numbers are the fixture's.

Needs pw.x and pp.x on PATH and PWGUI_TEST_PSEUDO_DIR with the Pt and O files of
``tools/fetch_test_pseudos.py``; pymatgen (the ``builders`` extra). PWGUI_TEST_MPIRUN runs
them on 2 ranks (about 2 minutes each).
"""

import os
import shutil
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe import dipole
from pwgui.core.qe.options import CalcOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.recipes import plan_workflow
from pwgui.core.workflow.volumetric import WorkFunctionProfile, load_work_function

pytestmark = pytest.mark.qe
pytest.importorskip("pymatgen", reason="slabs need the builders extra")

PROGRAMS = ("pw.x", "pp.x")
PT = "Pt.pbe-n-kjpaw_psl.1.0.0.UPF"
OXYGEN = "O.pbe-n-kjpaw_psl.1.0.0.UPF"
#: the fixture's settings (tools/make_post_fixtures.py, pt-o-slab)
OPTIONS = CalcOptions(
    precision="low", kspacing=0.4, ecutrho_ry=200.0, properties=("work_function",)
)


@pytest.fixture(scope="module")
def env():
    missing = [p for p in PROGRAMS if shutil.which(p) is None]
    pseudo_dir = os.environ.get("PWGUI_TEST_PSEUDO_DIR")
    if missing or not pseudo_dir:
        pytest.skip(f"needs {', '.join(missing) or 'PWGUI_TEST_PSEUDO_DIR'}")
    lib = PseudoLibrary([Path(pseudo_dir)])
    lib.refresh()
    pseudos = {}
    for element, name in (("Pt", PT), ("O", OXYGEN)):
        try:
            pseudos[element] = lib.get(name)
        except Exception:
            pytest.skip(f"{name} not in PWGUI_TEST_PSEUDO_DIR (tools/fetch_test_pseudos.py)")
    mpirun = os.environ.get("PWGUI_TEST_MPIRUN")
    cfg = Config(qe_bin_dir=Path(shutil.which("pw.x") or "").parent, mpirun=mpirun)
    return pseudos, cfg, RunSpec(nprocs=2 if mpirun else 1)


def pt_111() -> Structure:
    from pwgui.core.structure.surface import SlabSpec, build_slab

    pt = Structure.from_ase(bulk("Pt", "fcc", a=3.97), label="Pt")
    return build_slab(pt, SlabSpec("111", layers=3, vacuum=14.0))


def work_function(env, structure: Structure, workdir: Path) -> WorkFunctionProfile:
    pseudos, cfg, spec = env
    used = {e: pseudos[e] for e in set(structure.symbols)}
    calc = build_pw(structure, used, OPTIONS)
    assert dipole.sawtooth_from(calc.params()) is not None  # Auto: on for a work function
    workflow = plan_workflow(calc, ["work_function"], name=structure.label)
    job = submit_workflow(workflow, workdir, cfg, spec)
    state = job.wait(timeout_s=800)
    assert state == "done", (job.step_states(), job.info().get("steps"))
    return load_work_function(workdir, "potential")


def test_clean_pt_111(env, tmp_path) -> None:
    """Both surfaces are the same: their work functions agree."""
    profile = work_function(env, pt_111(), tmp_path / "wf")
    top, bottom = profile.sides
    assert abs(top.work_function_ev - bottom.work_function_ev) < 0.02
    for side in (top, bottom):
        assert 5.5 <= side.work_function_ev <= 6.0  # M3.md §4 (PBE literature 5.7–5.8 eV)
        assert side.work_function_ev == pytest.approx(WF_PT, abs=0.05)


def test_oxygen_raises_its_side(env, tmp_path) -> None:
    from pwgui.core.structure.sites import AdsorbateSpec, add_adsorbate

    s = add_adsorbate(pt_111(), AdsorbateSpec("O", site=2))  # the fcc hollow
    assert s.label.endswith("+ O at hollow (fcc)")
    top, bottom = work_function(env, s, tmp_path / "wf").sides
    assert 0.1 <= top.work_function_ev - bottom.work_function_ev <= 0.6  # M3.md §3
    assert top.work_function_ev == pytest.approx(WF_PT_O_TOP, abs=0.05)
    assert bottom.work_function_ev == pytest.approx(WF_PT_O_BOTTOM, abs=0.05)


#: pinned from our QE 7.5 runs (2026-12-16; the pt-o-slab fixture's settings)
WF_PT = 5.79  # eV, M3.md §0
WF_PT_O_TOP = 6.073  # eV, the fixture
WF_PT_O_BOTTOM = 5.769  # eV
