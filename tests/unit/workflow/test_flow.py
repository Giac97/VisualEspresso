# SPDX-License-Identifier: GPL-3.0-or-later
"""Custom flows (M7 WP4): the tree, its checks, the planned workflow, files, runs and the CLI."""

import dataclasses
import json
import sys

import pytest
from ase import Atoms
from ase.build import bulk
from ase.io import write

from pwgui.cli.main import main
from pwgui.config import Config
from pwgui.core.batch import BatchError, plan_batch
from pwgui.core.compare import compare, load_runs
from pwgui.core.project.store import Project
from pwgui.core.qe.kpoints import KMesh
from pwgui.core.qe.options import PROPERTIES, CalcOptions, PostOptions
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import input_rows
from pwgui.core.run.export import export_workflow_deck
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.thermo.phases import PhaseSpec, load_phase
from pwgui.core.workflow.electronic_data import load_electronic
from pwgui.core.workflow.flow import (
    EXAMPLES,
    REPEATABLE,
    Flow,
    FlowError,
    FlowStep,
    check_flow,
    find_flow,
    flows_dir,
    plan_flow,
    property_options,
    read_flow,
    save_flow,
    saved_flows,
    step_settings,
)
from pwgui.core.workflow.model import Step, Workflow
from pwgui.core.workflow.recipes import plan_workflow
from pwgui.core.workflow.render import moves_atoms, render_all, render_step
from pwgui.core.workflow.revise import workflow_options
from pwgui.errors import WorkflowError

from ...conftest import DATA

posix = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos", DATA / "pseudos-metal"])
    library.refresh()
    return library


def silicon(a: float = 5.43) -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=a), label=f"Si {a}")


def files(lib, structure):
    return {e: lib.for_element(e)[0] for e in structure.elements}


def flow(*steps, **kwargs) -> Flow:
    return Flow("test", tuple(FlowStep(*s) for s in steps), **kwargs)


TWO = flow(
    ("coarse", "vc-relax", None, {"precision": "low", "relax.fmax_ev_ang": 0.1}),
    ("fine", "scf", "coarse", {"precision": "high", "electrons.mixing_beta": 0.3}),
    ("bands", "bands", "fine", {"path_density": 10}),
    ("dos", "dos", "fine"),
    ("pdos", "pdos", "fine"),
    settings={"kspacing": 0.3},
)


def codes(f: Flow) -> set[str]:
    return {i.code for _, i in check_flow(f)}


def shape(wf: Workflow) -> list[tuple[str, str, str | None]]:
    return [(s.name, s.kind, s.parent) for s in wf.steps]


# ---------------------------------------------------------------------------- planning
def test_each_calculation_has_its_own_settings(lib) -> None:
    s = silicon()
    wf = plan_flow(TWO, s, files(lib, s))
    assert shape(wf) == [
        ("coarse", "pw", None),
        ("fine", "calc", "coarse"),
        ("bands", "bands", "fine"),
        ("fine-nscf", "nscf", "fine"),
        ("dos", "dos", "fine-nscf"),
        ("pdos", "projwfc", "fine-nscf"),  # one dense run for both
    ]
    coarse, fine = wf.calculation_of("coarse"), wf.calculation_of("dos")
    assert coarse.get("system", "ecutwfc") < fine.get("system", "ecutwfc")
    assert fine.get("electrons", "mixing_beta") == 0.3
    assert coarse.get("electrons", "mixing_beta") is None  # not inherited in either direction
    assert fine.get("control", "forc_conv_thr") is None
    assert coarse.kpoints == fine.kpoints  # the flow's common spacing
    assert wf.step("bands").options["path_density"] == 10
    assert "relax" not in dict(input_rows({"step": wf.step("fine").to_dict()}))
    # a second DOS with other settings needs a dense run of its own
    more = dataclasses.replace(
        TWO, steps=(*TWO.steps, FlowStep("dos2", "dos", "fine", {"nscf_kspacing": 0.1}))
    )
    names = [n for n, _, _ in shape(plan_flow(more, s, files(lib, s)))]
    assert names[-2:] == ["dos2-nscf", "dos2"]


def test_steps_wait_for_the_final_structure(lib) -> None:
    s, larger = silicon(), silicon(5.6)
    wf = plan_flow(TWO, s, files(lib, s))
    assert moves_atoms(wf, "coarse")
    assert not moves_atoms(wf, "fine")
    assert [n for n, r in render_all(wf).items() if r.provisional] == [
        "fine", "bands", "fine-nscf", "dos", "pdos",
    ]  # fmt: skip
    known = {"coarse": larger}
    rendered = render_step(wf, "fine", known)
    assert not rendered.provisional
    assert rendered.calculation.structure == larger
    assert "calculation = 'scf'" in rendered.text
    assert render_step(wf, "bands", known).calculation.structure == larger
    # below an SCF nothing waits, and the exact input structure is used again
    plain = flow(("a", "scf"), ("b", "scf", "a", {"precision": "low"}))
    second = render_all(plan_flow(plain, s, files(lib, s)))["b"]
    assert not second.provisional
    assert second.calculation.structure == s
    # MD ends on another structure too
    hot = plan_flow(flow(("hot", "md"), ("cold", "relax", "hot")), s, files(lib, s))
    assert render_all(hot)["cold"].provisional
    assert "nosym" not in render_all(hot)["cold"].text


def test_a_relaxation_with_properties(lib) -> None:
    s = silicon()
    wf = plan_flow(flow(("opt", "relax"), ("dos", "dos", "opt")), s, files(lib, s))
    assert shape(wf) == [
        ("opt", "pw", None),
        ("opt-scf", "scf", "opt"),
        ("opt-nscf", "nscf", "opt-scf"),
        ("dos", "dos", "opt-nscf"),
    ]


MOLECULES = {"tddfpt", "vibrations", "solvation"}
NORM_CONSERVING = {"optics", "eels", "gw", "bse", "mobility", "superconductivity"}


def system_for(prop):
    """A structure on which ``prop`` can be computed, its pseudopotentials, options and settings."""
    library = PseudoLibrary([DATA / "pseudos-nc", DATA / "pseudos-metal"])
    library.refresh()
    base, settings = CalcOptions(occupations="fixed", kspacing=0.6), {}
    if prop in MOLECULES:
        atoms = Atoms("H2", [[0, 0, 0], [0, 0, 0.74]], cell=[8] * 3)
        atoms.center()
    elif prop in NORM_CONSERVING:
        atoms = bulk("He", "fcc", a=4.2)
        if prop in ("mobility", "superconductivity"):
            settings = {"wannier_num_wann": 4}
    elif prop == "hubbard_u":
        library = PseudoLibrary([DATA / "pseudos"])
        library.refresh()
        atoms = bulk("Fe", "bcc", a=2.86)
    elif prop == "work_function":
        atoms = Atoms("Al2", [[0, 0, 5], [0, 0, 7]], cell=[2.9, 2.9, 20], pbc=True)
    else:
        library = PseudoLibrary([DATA / "pseudos"])
        library.refresh()
        atoms = bulk("Si", "diamond", a=5.43)
    if prop == "spin_density":
        base = dataclasses.replace(base, spin="collinear")
    if prop in ("superconductivity", "hubbard_u", "work_function", "fermi_surface"):
        base = dataclasses.replace(base, occupations="smearing")
    s = Structure.from_ase(atoms)
    return s, files(library, s), base, settings


@pytest.mark.parametrize("prop", PROPERTIES)
def test_properties_below_a_later_calculation(prop) -> None:
    """They get the inputs they have in a workflow of their own, only their SCF's name differs."""
    s, pseudos, base, settings = system_for(prop)
    step = ("p", prop, "scf", settings)
    # the first calculation has other settings, which must not reach them
    first = ("start", "scf", None, {"precision": "low", "electrons.mixing_beta": 0.1})
    wf = plan_flow(flow(first, ("scf", "scf", "start"), step), s, pseudos, base)
    root = plan_flow(flow(("scf", "scf"), step), s, pseudos, base).root
    alone = plan_workflow(root, [prop], PostOptions(**settings))
    got, want = render_all(wf), render_all(alone)
    ours = [n for n in got if n not in ("start", "scf")]
    theirs = [n for n in want if n != "scf"]
    assert len(ours) == len(theirs) > 0
    assert got["scf"].text == want["scf"].text
    for a, b in zip(ours, theirs, strict=True):
        assert got[a].step.kind == want[b].step.kind
        text = got[a].text
        assert text is not None, got[a].issues
        assert text.replace("../scf-nscf/", "../nscf/") == want[b].text
        assert got[a].issues == want[b].issues
        assert got[a].links == want[b].links
        if prop not in REPEATABLE:
            assert got[a].step == want[b].step


def test_u_follows_the_labels(lib) -> None:
    atoms = Atoms("Fe2", [[0, 0, 0], [1.43] * 3], cell=[2.86] * 3, pbc=True)
    s = Structure.from_ase(atoms).replace(op="labels", kinds=("Fe1", "Fe2"))
    f = flow(("a", "scf"), ("u", "scf", "a", {"hubbard": {"Fe-3d": 4, "Fe2-3d": 3, "O-2p": 1}}))
    wf = plan_flow(f, s, files(lib, s))
    assert wf.root.hubbard is None
    assert wf.calculation_of("u").hubbard.u == {("Fe1", "3d"): 4.0, ("Fe2", "3d"): 3.0}
    text = render_all(wf)["u"].text
    assert "U Fe1-3d 4" in text
    assert codes(flow(("a", "scf", None, {"hubbard": {"Xx-3d": 4}}))) == {"flow.setting"}


def test_hubbard_atoms_come_first_in_the_whole_flow(lib) -> None:
    atoms = Atoms("SiFe", [[0, 0, 0], [1.5] * 3], cell=[3.0] * 3, pbc=True)
    s = Structure.from_ase(atoms)
    f = flow(("opt", "relax"), ("u", "scf", "opt"), ("hp", "hubbard_u", "u"))
    wf = plan_flow(f, s, files(lib, s))
    assert wf.root.structure.symbols[0] == "Fe"
    assert wf.calculation_of("hp").hubbard is not None
    assert wf.root.hubbard is None


# ---------------------------------------------------------------------------- checks
@pytest.mark.parametrize(
    ("steps", "code"),
    [
        ([], "flow.empty"),
        ([("a b", "scf")], "flow.name"),
        ([("a", "scf"), ("a", "scf", "a")], "flow.name"),
        ([("a", "phononz")], "flow.kind"),
        ([("a", "bands")], "flow.root"),
        ([("a", "scf", "b")], "flow.root"),
        ([("a", "scf"), ("b", "bands")], "flow.after"),
        ([("a", "scf"), ("b", "bands", "c"), ("c", "scf", "a")], "flow.after"),
        ([("a", "scf"), ("b", "bands", "a"), ("c", "dos", "b")], "flow.after"),
        ([("a", "md"), ("b", "bands", "a")], "flow.after_md"),
        ([("a", "scf"), ("b", "phonons", "a"), ("c", "phonons", "a")], "flow.once"),
        ([("a", "scf", None, {"kspacin": 0.2})], "flow.setting"),
        ([("a", "scf", None, {"kspacing": "fine"})], "flow.setting"),
        ([("a", "scf", None, {"spin": "up"})], "flow.setting"),
        ([("a", "scf", None, {"precision": None})], "flow.setting"),
        ([("a", "scf", None, {"relax.fmax_ev_ang": 0.1})], "flow.setting"),
        ([("a", "scf", None, {"control.outdir": "x"})], "flow.setting"),
        ([("a", "scf", None, {"system.nat": 3})], "flow.setting"),
        ([("a", "scf", None, {"system.ecut": 3})], "flow.setting"),
        ([("a", "scf"), ("b", "bands", "a", {"gw_nbnd": 3})], "flow.setting"),
        ([("a", "scf"), ("b", "bands", "a", {"electrons.mixing_beta": 0.3})], "flow.setting"),
    ],
)
def test_what_is_wrong_with_a_flow(lib, steps, code) -> None:
    f = flow(*steps)
    assert codes(f) == {code}
    with pytest.raises(FlowError) as exc:
        plan_flow(f, silicon(), files(lib, silicon()))
    assert code in {i.code for _, i in exc.value.issues}


def test_correct_flows_have_no_issues() -> None:
    assert codes(TWO) == set()
    for example in EXAMPLES:
        assert codes(example) == set()
    ok = flow(
        ("a", "vc-md", None, {"relax.press_gpa": 1, "md.steps": 20}),
        ("b", "relax", "a", {"ecutwfc_ry": 40, "vdw": None}),
        ("c", "dos", "b", {"nbnd": 12}),
        ("d", "eels", "b", {"eels_q": [0.1, 0, 0]}),
        settings={"system.nosym": True, "relax.fmax_ev_ang": 0.05},
    )
    assert codes(ok) == set()
    unused = dataclasses.replace(flow(("a", "scf")), settings={"md.steps": 3})
    assert codes(unused) == {"flow.setting"}


def test_properties_that_share_steps(lib) -> None:
    s = silicon()
    pair = (("a", "scf"), ("g", "gw", "a", {"gw_block_ry": 8}))
    with pytest.raises(FlowError) as exc:
        plan_flow(flow(*pair, ("b", "bse", "a")), s, files(lib, s))
    assert [i.code for _, i in exc.value.issues] == ["flow.conflict"]
    wf = plan_flow(flow(*pair, ("b", "bse", "a", {"gw_block_ry": 8})), s, files(lib, s))
    assert [n for n, _, _ in shape(wf)].count("gw") == 1
    # phonons and a mobility below different calculations both need a step "ph"
    clash = flow(("a", "scf"), ("p", "phonons", "a"), ("b", "scf", "a"), ("m", "mobility", "b"))
    with pytest.raises(FlowError) as exc:
        plan_flow(clash, s, files(lib, s))
    assert [i.code for _, i in exc.value.issues] == ["flow.steps"]


def test_every_setting_belongs_to_a_step() -> None:
    """A new PostOptions field must be a setting of the property it is for."""
    known = {name for p in PROPERTIES for name in step_settings(p)}
    assert {f.name for f in dataclasses.fields(PostOptions)} == known
    f = flow(("a", "scf"), ("t", "transport", "a", {"transport_temperatures": [300, 400]}))
    assert property_options(f, "t").transport_temperatures == (300.0, 400.0)


# ---------------------------------------------------------------------------- the model
def test_calculations_follow_calculations(lib) -> None:
    s = silicon()
    wf = plan_flow(TWO, s, files(lib, s))
    data = wf.step("fine").options
    with pytest.raises(WorkflowError, match="starts from the structure"):
        Workflow(
            "w",
            wf.root,
            (Step("scf", "pw"), Step("n", "nscf", "scf"), Step("b", "calc", "n", data)),
        )
    again = Workflow.from_dict(json.loads(json.dumps(wf.to_dict())))
    assert {n: r.text for n, r in render_all(again).items()} == {
        n: r.text for n, r in render_all(wf).items()
    }
    assert Flow.from_dict(again.flow) == TWO
    with pytest.raises(WorkflowError, match="custom flow"):
        workflow_options(wf)


# ---------------------------------------------------------------------------- files
def test_files(tmp_path) -> None:
    assert Flow.from_dict(json.loads(json.dumps(TWO.to_dict()))) == TWO
    path = save_flow(TWO)
    assert path == flows_dir() / "test.json"
    assert find_flow("test") == find_flow(str(path)) == TWO
    assert find_flow("anneal") is next(f for f in EXAMPLES if f.name == "anneal")
    with pytest.raises(FlowError, match="already"):
        save_flow(TWO)
    save_flow(dataclasses.replace(TWO, description="new"), overwrite=True)
    (flows_dir() / "broken.json").write_text("{")
    flows, problems = saved_flows()
    assert [(f.name, f.description) for f in flows] == [("test", "new")]
    assert len(problems) == 1
    with pytest.raises(FlowError, match="No flow"):
        find_flow("nothing")
    with pytest.raises(FlowError, match="name"):
        save_flow(dataclasses.replace(TWO, name="../x"))
    step = '{"name": "a", "kind": "scf", "settings": 3}'
    for text in (
        "[]",
        '{"format": 99}',
        '{"format": 1, "steps": 3}',
        '{"format": 1, "steps": [3]}',
        '{"format": 1, "steps": [], "x": 1}',
        f'{{"format": 1, "steps": [{step}]}}',
    ):
        (tmp_path / "f.json").write_text(text)
        with pytest.raises(FlowError):
            read_flow(tmp_path / "f.json")


# ---------------------------------------------------------------------------- batches, decks
def test_batch(lib) -> None:
    al = Structure.from_ase(bulk("Al", "fcc", a=4.05), label="Al")
    fe = Structure.from_ase(bulk("Fe", "bcc", a=2.86), label="Fe")
    plan = plan_batch([silicon(), al, fe], CalcOptions(), lib, flow=TWO)
    assert all(i.ok for i in plan.items)

    def cut(item, step):
        return item.workflow.calculation_of(step).get("system", "ecutwfc")

    for step in ("coarse", "fine"):  # each step has the same cutoffs for every structure
        assert len({cut(i, step) for i in plan.items}) == 1
    assert cut(plan.items[0], "coarse") < cut(plan.items[0], "fine")
    own = plan_batch([silicon(), al, fe], CalcOptions(), lib, flow=TWO, own_cutoffs=True)
    assert len({cut(i, "fine") for i in own.items}) > 1
    with pytest.raises(BatchError) as exc:
        plan_batch([al], CalcOptions(properties=("dos",)), lib, flow=TWO)
    assert exc.value.code == "batch.flow"


def test_deck(lib, tmp_path) -> None:
    s = silicon()
    f = flow(("a", "scf"), ("b", "scf", "a", {"precision": "low"}), ("dos", "dos", "b"))
    deck = export_workflow_deck(plan_flow(f, s, files(lib, s)), tmp_path / "deck")
    assert "calculation = 'scf'" in (deck / "steps" / "b" / "pw.in").read_text()
    script = (deck / "run.sh").read_text()
    assert script.index("# a: pw.x (pw)") < script.index("# b: pw.x (calc)")
    assert "pseudo_dir = '../../" in (deck / "steps" / "b" / "pw.in").read_text()


# ---------------------------------------------------------------------------- running
@posix
def test_run_and_record(lib, tmp_path, fake_qe) -> None:
    s = silicon()
    f = flow(
        ("opt", "relax", None, {"precision": "low"}),
        ("a", "scf", "opt"),
        ("a-dos", "dos", "a"),
        ("b", "scf", "a", {"precision": "high", "kspacing": 0.5}),
        ("b-dos", "dos", "b"),
    )
    cfg = Config(qe_bin_dir=fake_qe)
    with Project.create(tmp_path / "p.pwgui") as project:
        wf = plan_flow(f, s, files(lib, s))
        wf_id = project.add_workflow(wf, "flow", md5=lib.md5)
        project.mark_workflow_submitted(wf_id, RunSpec(), "running")
        workdir = project.workflow_dir(wf_id)
        job = submit_workflow(wf, workdir, cfg, RunSpec())
        assert job.wait(60) == "done"
        _, check = check_workflow(workdir)
        project.record_workflow(wf_id, check)
        steps = {c.step: c for c in project.workflow_steps(wf_id)}
        assert {c.status for c in steps.values()} == {"finished"}
        runs = load_runs(project)
        assert [r.label for r in runs] == ["flow", "flow · a", "flow · b"] or [
            r.label for r in runs
        ] == ["flow · opt", "flow · a", "flow · b"]
        assert runs[0].id == wf_id
        assert runs[2].id == steps["b"].id
        assert runs[1].values["ecutwfc"] < runs[2].values["ecutwfc"]
        assert [r.id for r in load_runs(project, [steps["b"].id])] == [steps["b"].id]
        assert len(load_runs(project, [wf_id])) == 3
        table = compare(runs)
        assert "relative_ev" not in table.runs[2].values or table.notes  # other cutoffs
        # its energy is that of its own settings, on the structure it started from
        phase = load_phase(project, PhaseSpec(steps["b"].id))
        assert phase.settings["ecutwfc"] == runs[2].values["ecutwfc"]
        final = steps["opt"].results["final_structure_id"]
        assert steps["a"].results["final_structure_id"] == final
        assert steps["b"].results["final_structure_id"] == final
        again = project.load_workflow(wf_id, lib)
        assert again.recipe() == wf.recipe()
        assert isinstance(again.calculation_of("b").kpoints, KMesh)
        assert load_electronic(workdir, step="b-dos").calculation == "b"
        assert load_electronic(workdir).calculation == "a"


@posix
def test_a_failed_calculation_stops_what_follows(lib, tmp_path, fake_qe, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "relax")
    s = silicon()
    f = flow(("a", "scf"), ("b", "relax", "a"), ("c", "scf", "b"), ("d", "scf", "a"))
    job = submit_workflow(
        plan_flow(f, s, files(lib, s)), tmp_path / "w", Config(qe_bin_dir=fake_qe), RunSpec()
    )
    job.wait(60)
    assert job.step_states() == {"a": "done", "b": "failed", "c": "skipped", "d": "done"}


@posix
def test_cli(capsys, tmp_path, monkeypatch, fake_qe) -> None:
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", f"{DATA / 'pseudos'}:{DATA / 'pseudos-metal'}")
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    assert main(["flow", "list"]) == 0
    assert "relax-twice" in capsys.readouterr().out
    assert main(["flow", "show", "relax-twice"]) == 0
    assert "    fine (vc-relax)" in capsys.readouterr().out
    assert main(["flow", "show", "relax-twice", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    data["steps"][3]["settings"] = {"nscf_kspacing": 0.3}
    data["steps"] = [s for s in data["steps"] if s["kind"] != "bands"]
    mine = tmp_path / "mine.json"
    mine.write_text(json.dumps(data))
    assert main(["flow", "save", str(mine), "--name", "mine"]) == 0
    assert main(["flow", "settings", "gw"]) == 0
    assert "gw_block_ry" in capsys.readouterr().out
    assert main(["flow", "settings", "xx"]) == 1
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps({**data, "steps": data["steps"][1:]}))
    assert main(["flow", "show", str(broken)]) == 1
    assert "flow.root" in capsys.readouterr().err

    cif = str(tmp_path / "si.cif")
    write(cif, bulk("Si", "diamond", a=5.43))
    assert main(["run", cif, str(tmp_path / "w"), "--flow", "mine", "--quiet"]) == 0
    assert "fine-nscf" in capsys.readouterr().out
    assert main(["run", cif, str(tmp_path / "x"), "--flow", "mine", "--properties", "dos"]) == 1
    assert main(["run", cif, str(tmp_path / "x"), "--flow", "mine", "--calc", "relax"]) == 1
    assert main(["export", cif, str(tmp_path / "d"), "--flow", "mine"]) == 1  # a relaxation first
    capsys.readouterr()
    project = ["--project", str(tmp_path / "p.pwgui")]
    assert main(["batch", "run", cif, *project, "--flow", "mine"]) == 0
    assert "finished" in capsys.readouterr().out
