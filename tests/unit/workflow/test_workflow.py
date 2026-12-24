# SPDX-License-Identifier: GPL-3.0-or-later
"""Workflow model, recipes and rendering (no runs)."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111

from pwgui.core.qe.hp import SCF_CONV_THR_RY, SEED_U_EV
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import HubbardSpec
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.model import Step, Workflow
from pwgui.core.workflow.recipes import plan_workflow, step_properties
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
    with pytest.raises(WorkflowError, match="neb"):
        plan_workflow(calc_for(lib), ["neb"])  # type: ignore[list-item]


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
        ("hubbard,U,hp,hubbard_u", ["hubbard_u"]),
    ],
)
def test_parse_properties(text, expected) -> None:
    from pwgui.core.workflow.recipes import parse_properties

    assert parse_properties(text) == expected


def test_parse_properties_rejects_unknown_names() -> None:
    from pwgui.core.workflow.recipes import parse_properties

    with pytest.raises(WorkflowError, match="Unknown properties neb, gap"):
        parse_properties("bands,neb,gap")


def test_recipe_round_trip(lib) -> None:
    wf = plan_workflow(calc_for(lib), ["bands", "pdos"], name="Si")
    recipe = json.loads(json.dumps(wf.recipe()))
    assert "root" not in recipe
    again = Workflow.from_recipe(recipe, wf.root)
    assert again.steps == wf.steps
    assert again.name == "Si"
    with pytest.raises(WorkflowError, match="format"):
        Workflow.from_recipe({**recipe, "format": 99}, wf.root)


# ---------------------------------------------------------------- the dialog's views (WP6)
def test_plan_from_options_carries_the_dos_settings(lib) -> None:
    from pwgui.core.workflow.recipes import plan_from_options
    from pwgui.units import RY_EV

    post = PostOptions(dos_step_ev=0.05, dos_broadening_ev=0.1, nscf_kspacing=0.3)
    options = CalcOptions(properties=("dos", "pdos"), post=post)
    wf = plan_from_options(calc_for(lib, properties=("dos", "pdos"), post=post), options)
    assert [s.name for s in wf.steps] == ["scf", "nscf", "dos", "pdos"]
    assert dict(wf.step("dos").options) == {"dos_step_ev": 0.05, "dos_broadening_ev": 0.1}
    rendered = render_all(wf)
    for name, namelist in (("dos", "&DOS"), ("pdos", "&PROJWFC")):
        text = rendered[name].text or ""
        assert namelist in text
        assert "deltae = 0.05" in text.lower()
        degauss = next(ln for ln in text.splitlines() if "degauss" in ln)
        assert float(degauss.split("=")[1].replace("d", "e")) == pytest.approx(0.1 / RY_EV)
    # by default a 0.05 eV step (dos.x's own 0.01 eV made its tetrahedron DOS slow)
    plain = plan_from_options(calc_for(lib), CalcOptions(properties=("dos",)))
    assert dict(plain.step("dos").options) == {"dos_step_ev": 0.05}
    assert "deltae = 0.05" in (render_all(plain)["dos"].text or "").lower()
    # None keeps the program's default, as recipes made before WP10 do
    own = PostOptions(dos_step_ev=None)
    native = plan_from_options(calc_for(lib), CalcOptions(properties=("dos",), post=own))
    assert dict(native.step("dos").options) == {}
    assert "DeltaE" not in (render_all(native)["dos"].text or "")


def test_work_function_axis_from_post_options(lib) -> None:
    wf = plan_workflow(calc_for(lib), ["work_function"], PostOptions(work_function_axis=2))
    assert wf.step("potential").options["axis"] == 2
    explicit = plan_workflow(calc_for(lib), ["work_function"], PostOptions(), work_function_axis=1)
    assert explicit.step("potential").options["axis"] == 1


def test_step_properties(lib) -> None:
    from pwgui.core.workflow.recipes import step_properties

    wf = plan_workflow(calc_for(lib, calculation="relax"), [*ALL, "spin_density", "elf"])
    assert {s.name: step_properties(s) for s in wf.steps} == {
        "relax": (),
        "scf": (),
        "bands": ("bands",),
        "nscf": ("dos", "pdos"),
        "dos": ("dos",),
        "pdos": ("pdos",),
        "density": ("charge_density",),
        "potential": ("work_function",),
        "spin": ("spin_density",),
        "elf": ("elf",),
    }


def test_unavailable_properties(lib) -> None:
    from pwgui.core.workflow.recipes import PROPERTIES, unavailable_properties

    assert set(unavailable_properties(calc_for(lib))) == {
        "spin_density",
        "hubbard_u",
        "optics",  # the PAW file
        "tddfpt",
        "eels",
        "gw",
        "bse",
        "mobility",
        "solvation",  # a bulk crystal
    }
    assert set(unavailable_properties(calc_for(lib, spin="collinear"))) == {
        "hubbard_u",
        "wannier",
        "optics",
        "tddfpt",
        "eels",
        "gw",
        "bse",
        "mobility",
        "superconductivity",  # spin
        "solvation",
    }
    noncollinear = unavailable_properties(calc_for(lib, spin="noncollinear"))
    assert set(noncollinear) == {
        "spin_density",
        "elf",
        "hubbard_u",
        "wannier",
        "optics",
        "tddfpt",
        "eels",
        "gw",
        "bse",
        "mobility",  # smearing
        "solvation",
    }
    moments = {"starting_magnetization": {"Si": 0.3}}
    magnet = unavailable_properties(calc_for(lib, spin="noncollinear", per_kind=moments))
    assert set(magnet) == {*noncollinear, "phonons", "vibrations", "superconductivity"}
    soc = unavailable_properties(calc_for(lib, spin="soc", occupations="fixed"))
    assert not {"phonons", "vibrations", "mobility"} & set(soc)
    assert "superconductivity" in soc  # fixed occupations
    assert "Hubbard (DFT+U) section" in noncollinear["hubbard_u"]
    hubbard = HubbardSpec(u={("Si", "3p"): 0.0})
    assert set(unavailable_properties(calc_for(lib, spin="collinear", hubbard=hubbard))) == {
        "wannier",
        "optics",
        "tddfpt",
        "eels",
        "gw",
        "bse",
        "mobility",
        "superconductivity",
        "solvation",
    }
    md = unavailable_properties(calc_for(lib, calculation="md"))
    assert set(md) == set(PROPERTIES)
    assert "calculation='md'" in md["bands"]


def test_steps_below_a_relaxation_are_provisional(lib) -> None:
    relaxed = plan_workflow(calc_for(lib, calculation="relax"), ["bands", "dos"])
    rendered = render_all(relaxed)
    assert {n: r.provisional for n, r in rendered.items()} == {
        "relax": False,
        "scf": True,
        "bands": True,
        "nscf": True,
        "dos": True,
    }
    final = render_all(relaxed, {"relax": si()})
    assert not any(r.provisional for r in final.values())
    plain = render_all(plan_workflow(calc_for(lib), ["bands"]))
    assert not any(r.provisional for r in plain.values())


def test_hubbard_u_recipe(lib) -> None:
    """hp.x reads the SCF; the root lists Hubbard atoms first, seeds U = 0 and converges tightly."""
    hubbard = HubbardSpec(u={("Si", "3p"): 0.0})
    wf = plan_workflow(calc_for(lib, hubbard=hubbard), ["hubbard_u"])
    assert shape(wf) == [("scf", "pw", None), ("hp", "hp", "scf")]
    assert wf.step("hp").program == "hp.x"
    assert wf.root.hubbard.u == {("Si", "3p"): SEED_U_EV}
    assert wf.root.get("electrons", "conv_thr") == SCF_CONV_THR_RY
    rendered = render_all(wf)
    assert rendered["hp"].issues == ()
    assert rendered["hp"].text == (
        "&INPUTHP\n  prefix = 'pwgui'\n  outdir = '../scf/out'\n  nq1 = 3\n  nq2 = 3\n"
        "  nq3 = 3\n  conv_thr_chi = 1.0d-6\n/\n"
    )
    post = PostOptions(hp_q_spacing=2.0, hp_conv_thr_chi=1e-8)
    relaxed = plan_workflow(
        calc_for(lib, calculation="relax", hubbard=hubbard), ["hubbard_u"], post
    )
    assert shape(relaxed) == [("relax", "pw", None), ("scf", "scf", "relax"), ("hp", "hp", "scf")]
    text = render_step(relaxed, "hp").text
    assert "nq1 = 2" in text
    assert "conv_thr_chi = 1.0d-8" in text
    assert step_properties(relaxed.step("hp")) == ("hubbard_u",)


def test_hubbard_u_needs_manifolds(lib) -> None:
    wf = plan_workflow(calc_for(lib), ["hubbard_u"])
    assert [(n, i.code) for n, i in workflow_issues(wf) if i.level == "error"] == [
        ("hp", "hp.no_hubbard")
    ]


def test_property_programs_are_the_planned_ones(lib) -> None:
    from pwgui.core.workflow.recipes import PROPERTIES, PROPERTY_PROGRAMS

    hubbard = HubbardSpec(u={("Si", "3p"): 0.0})
    calc = calc_for(lib, spin="collinear", hubbard=hubbard)
    assert set(PROPERTY_PROGRAMS) == set(PROPERTIES)
    for prop in PROPERTIES:
        workflow = plan_workflow(calc, [prop])
        served = {
            s.program for s in workflow.steps if prop in step_properties(s) or s.kind == "nscf"
        }
        assert served <= set(PROPERTY_PROGRAMS[prop]), prop
        assert set(PROPERTY_PROGRAMS[prop]) <= {s.program for s in workflow.steps}, prop


def test_properties_missing_programs(fake_qe, tmp_path, monkeypatch) -> None:
    from pwgui.config import Config
    from pwgui.core.workflow.recipes import properties_missing_programs

    assert properties_missing_programs(Config(qe_bin_dir=fake_qe, environ_bin_dir=fake_qe)) == {}
    partial = tmp_path / "bin"
    partial.mkdir()
    monkeypatch.setenv("PATH", str(partial))  # btp2 or bader may be installed here
    for program in ("pw.x", "dos.x"):
        (partial / program).symlink_to(fake_qe / program)
    missing = properties_missing_programs(Config(qe_bin_dir=partial))
    assert set(missing) == {
        "pdos", "charge_density", "spin_density", "elf", "work_function", "hubbard_u",
        "wannier", "optics", "tddfpt", "eels", "bader", "transport", "phonons", "vibrations",
        "gw",
        "bse",
        "mobility",
        "superconductivity",
        "solvation",
    }  # fmt: skip
    assert missing["hubbard_u"].startswith("hp.x not found in")
    assert "Quantum ESPRESSO" in missing["hubbard_u"]
