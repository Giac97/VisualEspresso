# SPDX-License-Identifier: GPL-3.0-or-later
"""Workflow model, recipes and rendering (no runs)."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111

from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.model import Step, Workflow
from pwgui.core.workflow.recipes import plan_workflow
from pwgui.core.workflow.render import render_all, render_step, workflow_issues
from pwgui.errors import WorkflowError

PAW = "Si.pbe-n-kjpaw_psl.1.0.0.UPF"
ALL = ["bands", "dos", "pdos", "charge_density", "work_function"]


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([Path(__file__).parents[2] / "data" / "pseudos"])
    library.refresh()
    return library


def si() -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")


def calc_for(lib, structure=None, **options):
    return build_pw(structure or si(), {"Si": lib.get(PAW)}, CalcOptions(**options))


def shape(workflow: Workflow) -> list[tuple[str, str, str | None]]:
    return [(s.name, s.kind, s.parent) for s in workflow.steps]


def test_recipes_share_one_scf_and_one_nscf(lib) -> None:
    wf = plan_workflow(calc_for(lib), ["bands", "dos", "pdos", "charge_density"])
    assert shape(wf) == [
        ("scf", "pw", None),
        ("bands", "bands", "scf"),
        ("nscf", "nscf", "scf"),
        ("dos", "dos", "nscf"),
        ("pdos", "projwfc", "nscf"),
        ("density", "pp", "scf"),
    ]
    assert wf.name == "Si"
    assert [s.name for s in wf.descendants("nscf")] == ["dos", "pdos"]
    assert [s.name for s in wf.ancestors("pdos")] == ["nscf", "scf"]
    assert wf.step("pdos").program == "projwfc.x"
    assert wf.step("pdos").input_name == "projwfc.in"
    assert wf.step("pdos").output_name == "projwfc.out"


def test_relaxation_comes_first(lib) -> None:
    wf = plan_workflow(calc_for(lib, calculation="vc-relax"), ["dos"])
    assert shape(wf)[:3] == [
        ("relax", "pw", None),
        ("scf", "scf", "relax"),
        ("nscf", "nscf", "scf"),
    ]


def test_root_alone_and_refused_roots(lib) -> None:
    assert shape(plan_workflow(calc_for(lib), [])) == [("scf", "pw", None)]
    assert shape(plan_workflow(calc_for(lib, calculation="md"), [])) == [("md", "pw", None)]
    with pytest.raises(WorkflowError, match="Start from an SCF"):
        plan_workflow(calc_for(lib, calculation="md"), ["dos"])
    with pytest.raises(WorkflowError, match="optics"):
        plan_workflow(calc_for(lib), ["optics"])  # type: ignore[list-item]


@pytest.mark.parametrize(
    ("steps", "match"),
    [
        ((Step("scf", "pw"), Step("scf", "nscf", "scf")), "Two steps"),
        ((Step("scf", "pw"), Step("dos", "dos", "nscf"), Step("nscf", "nscf", "scf")), "before"),
        ((Step("scf", "nscf"),), "root step"),
        ((Step("scf", "pw"), Step("x", "pw")), "root"),
        ((Step("scf", "pw"), Step("../x", "dos", "scf")), "Invalid step name"),
    ],
)
def test_invalid_workflows(lib, steps, match) -> None:
    with pytest.raises(WorkflowError, match=match):
        Workflow("w", calc_for(lib), steps)


def test_json_round_trip(lib) -> None:
    wf = plan_workflow(calc_for(lib), ALL, PostOptions(path_density=10.0), name="Si props")
    data = json.loads(json.dumps(wf.to_dict()))
    again = Workflow.from_dict(data)
    assert shape(again) == shape(wf)
    assert again.name == "Si props"
    texts = {n: r.text for n, r in render_all(wf).items()}
    assert {n: r.text for n, r in render_all(again).items()} == texts
    with pytest.raises(WorkflowError, match="format"):
        Workflow.from_dict({**data, "format": 99})


def test_rendered_inputs(lib) -> None:
    wf = plan_workflow(calc_for(lib), ["bands", "dos", "pdos", "charge_density"])
    rendered = render_all(wf)
    assert all(r.ok for r in rendered.values()), {n: r.issues for n, r in rendered.items()}
    assert "calculation = 'bands'" in rendered["bands"].text
    assert "K_POINTS crystal_b" in rendered["bands"].text
    assert "occupations = 'tetrahedra_opt'" in rendered["nscf"].text
    assert rendered["bands"].copy_from == "scf"
    assert rendered["nscf"].copy_from == "scf"
    assert rendered["dos"].copy_from is None
    assert "  outdir = '../nscf/out'\n" in rendered["dos"].text
    assert "degauss" not in rendered["dos"].text  # tetrahedra: dos.x integrates as pw.x did
    assert "  outdir = '../scf/out'\n" in rendered["density"].text
    assert "  plot_num = 0\n" in rendered["density"].text
    assert render_all(wf)["bands"].text == rendered["bands"].text  # deterministic


def test_smearing_broadening_reaches_dos(lib) -> None:
    wf = plan_workflow(calc_for(lib), ["dos"], PostOptions(nscf_occupations="smearing"))
    text = render_step(wf, "dos").text
    assert "  degauss = 0.01\n" in text


def test_step_options_reach_the_inputs(lib) -> None:
    post = PostOptions(nbnd=24, path="GX", path_density=10.0, nscf_kspacing=0.5)
    wf = plan_workflow(calc_for(lib), ["bands", "dos"], post)
    rendered = render_all(wf)
    assert "nbnd = 24" in rendered["bands"].text
    assert "K_POINTS crystal_b\n  2\n" in rendered["bands"].text
    assert "  5 5 5 0 0 0" in rendered["nscf"].text


def test_steps_below_a_relaxation_use_its_final_structure(lib) -> None:
    wf = plan_workflow(calc_for(lib, calculation="vc-relax"), ["bands"])
    planned = render_all(wf)
    assert "calculation = 'scf'" in planned["scf"].text
    assert "cell_dofree" not in planned["scf"].text
    assert "forc_conv_thr" not in planned["scf"].text
    relaxed = Structure.from_ase(bulk("Si", "diamond", a=5.47), label="Si relaxed")
    scf = render_step(wf, "scf", {"relax": relaxed})
    assert scf.calculation is not None
    assert scf.calculation.structure is relaxed
    bands = render_step(wf, "bands", {"relax": relaxed})
    assert bands.calculation is not None
    assert bands.calculation.structure is relaxed
    assert np.allclose(bands.calculation.structure.cell, relaxed.cell)


def test_planned_issues(lib) -> None:
    assert [
        i for _, i in workflow_issues(plan_workflow(calc_for(lib), ALL[:4])) if i.level == "error"
    ] == []
    bulk_wf = plan_workflow(calc_for(lib), ["work_function"])
    assert ("potential", "workfunction.no_vacuum") in {
        (n, i.code) for n, i in workflow_issues(bulk_wf)
    }
    molecule = Structure.from_ase(Atoms("Si2", positions=[[0, 0, 0], [0, 0, 2.3]], cell=[9, 9, 9]))
    mol_wf = plan_workflow(calc_for(lib, molecule), ["bands"])
    rendered = render_step(mol_wf, "bands")
    assert rendered.text is None
    assert [i.code for i in rendered.issues] == ["kpath.not_periodic"]
    custom = plan_workflow(calc_for(lib), ["bands"], PostOptions(path="GQ"))
    assert [i.code for i in render_step(custom, "bands").issues] == ["kpath.invalid"]


def test_work_function_on_a_slab(lib) -> None:
    slab = Structure.from_ase(fcc111("Si", size=(1, 1, 3), a=5.431, vacuum=6.0), label="slab")
    wf = plan_workflow(calc_for(lib, slab), ["work_function"], work_function_axis=2)
    rendered = render_step(wf, "potential")
    assert rendered.ok, rendered.issues
    assert "  plot_num = 11\n" in rendered.text
    sideways = dataclasses.replace(
        wf,
        steps=(
            wf.steps[0],
            dataclasses.replace(
                wf.steps[1], options={"plot_num": 11, "work_function": True, "axis": 0}
            ),
        ),
    )
    assert "workfunction.axis_no_vacuum" in {
        i.code for i in render_step(sideways, "potential").issues
    }


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("bands,dos", ["bands", "dos"]),
        (" Bands , PDOS ,, ", ["bands", "pdos"]),
        ("density,spin,workfunction", ["charge_density", "spin_density", "work_function"]),
        ("work-function,charge_density,elf", ["work_function", "charge_density", "elf"]),
        ("dos,dos", ["dos"]),
        (["bands", "spin-density"], ["bands", "spin_density"]),
    ],
)
def test_parse_properties(text, expected) -> None:
    from pwgui.core.workflow.recipes import parse_properties

    assert parse_properties(text) == expected


def test_parse_properties_rejects_unknown_names() -> None:
    from pwgui.core.workflow.recipes import parse_properties

    with pytest.raises(WorkflowError, match="Unknown properties phonons, gap"):
        parse_properties("bands,phonons,gap")


def test_recipe_round_trip(lib) -> None:
    wf = plan_workflow(calc_for(lib), ["bands", "pdos"], name="Si")
    recipe = json.loads(json.dumps(wf.recipe()))
    assert "root" not in recipe
    again = Workflow.from_recipe(recipe, wf.root)
    assert again.steps == wf.steps
    assert again.name == "Si"
    with pytest.raises(WorkflowError, match="format"):
        Workflow.from_recipe({**recipe, "format": 99}, wf.root)
