# SPDX-License-Identifier: GPL-3.0-or-later
"""Variant steps (M5 WP1): cell deformations, variant calculations, the workflow model's study,
rendering, export and runs with the fake programs."""

import sys
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.kpoints import KMesh
from pwgui.core.qe.options import CalcOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.export import ExportError, export_workflow_deck
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, submit_workflow
from pwgui.core.structure import edit
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.model import Step, Study, Workflow
from pwgui.core.workflow.render import render_all, render_step
from pwgui.core.workflow.variants import (
    VariantOptions,
    describe,
    strain_steps,
    variant_calculation,
)
from pwgui.errors import StructureError, WorkflowError
from pwgui.units import RY_BOHR_TO_EV_ANG

DATA = Path(__file__).parents[2] / "data"
SI = "Si.pbe-n-kjpaw_psl.1.0.0.UPF"


@pytest.fixture
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def si() -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=5.47), label="Si")


def si_calc(lib, **options):
    return build_pw(si(), {"Si": lib.get(SI)}, CalcOptions(**options))


def e1(x: float) -> VariantOptions:
    return VariantOptions.from_dict({"strain": [x, 0, 0, 0, 0, 0]})


# ---------------------------------------------------------------------- deformations
def test_strain_deforms_the_cell_and_keeps_fractional_positions() -> None:
    s = si()
    out = edit.strained(s, [0.01, 0, 0, 0.02, 0, 0])
    eps = edit.voigt_strain([0.01, 0, 0, 0.02, 0, 0])
    assert eps[1, 2] == eps[2, 1] == pytest.approx(0.01)  # engineering shear: e4 = 2 ε_yz
    assert np.allclose(out.cell, s.cell @ (np.eye(3) + eps).T)
    assert np.allclose(out.scaled_positions, s.scaled_positions)
    assert out.volume == pytest.approx(s.volume * np.linalg.det(np.eye(3) + eps))
    assert out.provenance["parent"] == s.id
    assert out.provenance["op"] == "strain"


@pytest.mark.parametrize(
    "strain",
    [
        [[0, 0.01, 0], [0, 0, 0], [0, 0, 0]],  # not symmetric: a rotation
        [0.3, 0, 0, 0, 0, 0],  # too large
        [0.01, 0, 0],  # neither 3×3 nor Voigt
    ],
)
def test_bad_strains_are_refused(strain) -> None:
    with pytest.raises(StructureError):
        edit.strained(si(), strain)


def test_volume_scaling() -> None:
    s = si()
    out = edit.volume_scaled(s, 0.94)
    assert out.volume == pytest.approx(0.94 * s.volume)
    assert np.allclose(out.scaled_positions, s.scaled_positions)
    with pytest.raises(StructureError):
        edit.volume_scaled(s, 3.0)


# ---------------------------------------------------------------------- variant calculations
def test_options_round_trip_and_voigt_input() -> None:
    opts = VariantOptions.from_dict({"strain": [0, 0, 0, 0.01, 0, 0], "relax_ions": True})
    assert opts.strain is not None
    assert opts.strain[1][2] == pytest.approx(0.005)
    assert VariantOptions.from_dict(opts.to_dict()) == opts
    assert VariantOptions(ecutwfc_ry=40.0).to_dict() == {"ecutwfc_ry": 40.0}
    with pytest.raises(WorkflowError):
        VariantOptions.from_dict({"strian": [0.01, 0, 0, 0, 0, 0]})


def test_strained_variant_keeps_the_mesh_and_computes_stress(lib) -> None:
    parent = si_calc(lib, precision="low")
    calc = variant_calculation(parent, parent.structure, e1(0.01))
    assert calc.get("control", "calculation") == "scf"
    assert calc.get("control", "tstress") is True
    assert calc.get("control", "tprnfor") is True
    assert calc.kpoints == parent.kpoints  # one mesh for the whole scan
    assert calc.structure.cell[0] == pytest.approx(parent.structure.cell[0] * [1.01, 1, 1])
    assert "ions" not in calc.params()


def test_cutoff_and_kspacing_variants(lib) -> None:
    parent = si_calc(lib, precision="low")
    calc = variant_calculation(
        parent, parent.structure, {"ecutwfc_ry": 50.0, "ecutrho_ry": 400.0, "kspacing": 0.15}
    )
    assert calc.get("system", "ecutwfc") == 50.0
    assert calc.get("system", "ecutrho") == 400.0
    assert isinstance(calc.kpoints, KMesh)
    assert calc.kpoints != parent.kpoints
    assert calc.structure.id == parent.structure.id  # no deformation asked


def test_relaxing_variant_relaxes_ions_at_fixed_cell(lib) -> None:
    parent = si_calc(lib, calculation="vc-relax")
    calc = variant_calculation(parent, parent.structure, {"relax_ions": True, "fmax_ev_ang": 0.01})
    assert calc.get("control", "calculation") == "relax"
    assert calc.get("control", "forc_conv_thr") == pytest.approx(0.01 / RY_BOHR_TO_EV_ANG, 1e-3)
    assert calc.params()["ions"] == {"ion_dynamics": "bfgs"}
    assert "cell" not in calc.params()  # the parent's vc-relax settings are gone
    assert not calc.validate() or all(i.level != "error" for i in calc.validate())


def test_describe() -> None:
    assert describe(e1(0.005)) == "strain e1 +0.50 %"
    assert describe({"volume_scale": 0.97, "relax_ions": True}) == "V × 0.97, ions relaxed"
    assert describe({}) == "unchanged"
    assert len(strain_steps([[1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0]], [-0.01, 0.01])) == 4


# ---------------------------------------------------------------------- the workflow model
def scan(calc, variants, study=None) -> Workflow:
    steps = [Step("scf", "pw")]
    steps += [Step(f"v{i}", "variant", "scf", v.to_dict()) for i, v in enumerate(variants)]
    return Workflow("scan", calc, tuple(steps), study)


def test_study_round_trips_and_old_recipes_still_load(lib) -> None:
    calc = si_calc(lib)
    wf = scan(calc, [e1(0.01)], Study("elastic", {"magnitudes": [0.01]}))
    again = Workflow.from_recipe(wf.recipe(), calc)
    assert again.study == wf.study
    assert again.steps == wf.steps
    assert Workflow.from_dict(wf.to_dict()).study == wf.study
    old = {"format": 1, "name": "x", "steps": [{"name": "scf", "kind": "pw", "parent": None}]}
    assert Workflow.from_recipe(old, calc).study is None
    with pytest.raises(WorkflowError):
        Workflow.from_recipe({**wf.recipe(), "study": {"kind": "phonons"}}, calc)
    with pytest.raises(WorkflowError):
        Workflow.from_recipe({**wf.recipe(), "format": 99}, calc)


def test_a_variant_reruns_pw_x_only(lib) -> None:
    calc = si_calc(lib)
    with pytest.raises(WorkflowError, match=r"dos\.x"):
        Workflow(
            "x",
            calc,
            (
                Step("scf", "pw"),
                Step("nscf", "nscf", "scf"),
                Step("dos", "dos", "nscf"),
                Step("v", "variant", "dos", {}),
            ),
        )


# ---------------------------------------------------------------------- rendering and export
def test_variants_of_an_scf_are_rendered_now(lib) -> None:
    wf = scan(si_calc(lib), [e1(-0.01), e1(0.01)])
    rendered = render_all(wf)
    for name in ("v0", "v1"):
        assert rendered[name].ok
        assert not rendered[name].provisional
        assert rendered[name].copy_from is None  # from scratch
    assert rendered["v1"].calculation.structure.volume > rendered["v0"].calculation.structure.volume


def test_variants_of_an_scf_ignore_its_stored_structure(lib) -> None:
    # the supervisor stores an SCF's final structure (read back from its XML, through bohr):
    # the variants still deform the exact input structure
    wf = scan(si_calc(lib), [e1(0.01)])
    stored = edit.volume_scaled(wf.root.structure, 0.98)
    rendered = render_step(wf, "v0", {"scf": stored})
    expected = edit.strained(wf.root.structure, e1(0.01).strain)
    assert rendered.calculation.structure.id == expected.id


def test_variants_of_a_relaxation_wait_for_its_structure(lib, tmp_path) -> None:
    wf = scan(si_calc(lib, calculation="relax"), [e1(0.01)])
    assert render_step(wf, "v0").provisional
    relaxed = edit.volume_scaled(wf.root.structure, 0.98)
    final = render_step(wf, "v0", {"scf": relaxed})
    assert not final.provisional
    assert final.calculation.structure.volume == pytest.approx(relaxed.volume * 1.01)
    with pytest.raises(ExportError, match="relaxation"):
        export_workflow_deck(wf, tmp_path / "deck")


def test_impossible_variant_is_an_issue_not_a_crash(lib) -> None:
    wf = Workflow("x", si_calc(lib), (Step("scf", "pw"), Step("v", "variant", "scf", {})))
    bad = Workflow(
        "x",
        wf.root,
        (Step("scf", "pw"), Step("v", "variant", "scf", {"volume_scale": 5.0})),
    )
    issues = render_step(bad, "v").issues
    assert [i.code for i in issues] == ["variant.invalid"]
    assert render_step(wf, "v").ok


def test_variants_of_an_scf_export(lib, tmp_path) -> None:
    wf = scan(si_calc(lib), [e1(0.01)])
    deck = export_workflow_deck(wf, tmp_path / "deck")
    assert (deck / "steps" / "v0" / "pw.in").is_file()


# ---------------------------------------------------------------------- runs
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")
def test_variants_run_and_are_read_like_scf_steps(lib, fake_qe, tmp_path) -> None:
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    wf = scan(si_calc(lib), [e1(-0.01), e1(0.01)], Study("elastic"))
    job = submit_workflow(wf, tmp_path / "wf", cfg, RunSpec(nprocs=2))
    assert job.wait(timeout_s=30) == "done"
    assert job.step_states() == {"scf": "done", "v0": "done", "v1": "done"}
    text = (tmp_path / "wf" / "steps" / "v1" / "pw.in").read_text()
    assert "tstress = .true." in text
    _, check = check_workflow(tmp_path / "wf")
    assert check is not None
    assert check.outcomes["v1"].results is not None
    assert check.outcomes["v1"].results.energy_ev == check.outcomes["scf"].results.energy_ev
    assert job.workflow().study == Study("elastic")
