# SPDX-License-Identifier: GPL-3.0-or-later
"""Batches (M7 WP1): one setup over many structures, the project record, running, the CLI."""

import dataclasses
import sys

import pytest
from ase import Atoms
from ase.build import bulk
from ase.io import write

from pwgui.cli.main import main
from pwgui.config import Config
from pwgui.core.batch import (
    BatchError,
    add_batch,
    batch_options,
    item_summary,
    plan_batch,
    run_batch,
)
from pwgui.core.project.store import Project, ProjectError
from pwgui.core.qe.kpoints import KList, KMesh
from pwgui.core.qe.options import CalcOptions, ScanOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import HubbardSpec
from pwgui.core.run.local import RunSpec
from pwgui.core.structure.model import Structure
from pwgui.errors import PseudoError

from ..conftest import DATA

posix = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos", DATA / "pseudos-metal"])
    library.refresh()
    return library


def silicon(a: float = 5.43) -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=a), label=f"Si {a}")


def aluminium() -> Structure:
    return Structure.from_ase(bulk("Al", "fcc", a=4.05), label="Al")


def iron(*labels: str) -> Structure:
    atoms = Atoms("Fe2", [[0, 0, 0], [1.43] * 3], cell=[2.86] * 3, pbc=True)
    s = Structure.from_ase(atoms, label="Fe " + "/".join(labels))
    return s.replace(op="labels", kinds=labels) if labels else s


def system(item):
    return item.calculation.params()["system"]


def codes(item) -> set[str]:
    return {i.code for _, i in item.issues}


def test_every_run_has_the_same_cutoffs(lib) -> None:
    alone = [plan_batch([s], CalcOptions(), lib).items[0] for s in (silicon(), iron())]
    assert system(alone[0])["ecutwfc"] != system(alone[1])["ecutwfc"]
    plan = plan_batch([silicon(), iron()], CalcOptions(), lib)
    si, fe = plan.items
    assert si.ok
    assert fe.ok
    highest = max(system(i)["ecutwfc"] for i in alone)
    assert system(si)["ecutwfc"] == system(fe)["ecutwfc"] == highest
    assert system(si)["ecutrho"] == system(fe)["ecutrho"]
    small, large = plan_batch([silicon(), silicon(8.0)], CalcOptions(), lib).items
    assert small.calculation.kpoints != large.calculation.kpoints  # the mesh follows the cell
    assert si.calculation.params()["control"]["title"] == "Si 5.43"
    own = plan_batch([silicon(), iron()], CalcOptions(), lib, own_cutoffs=True)
    assert [system(i)["ecutwfc"] for i in own.items] == [system(i)["ecutwfc"] for i in alone]


def test_one_bad_structure_stops_nothing(lib) -> None:
    gold = Structure.from_ase(bulk("Au"), label="Au")  # no pseudopotential
    plan = plan_batch([silicon(), gold, silicon()], CalcOptions(), lib)
    assert [i.label for i in plan.items] == ["Si 5.43", "Au"]  # each structure once
    assert [i.label for i in plan.runnable] == ["Si 5.43"]
    assert codes(plan.items[1]) == {"batch.pseudo"}
    assert item_summary(plan.items[1])["cutoffs"] == ""
    with pytest.raises(BatchError) as exc:
        plan_batch([], CalcOptions(), lib)
    assert exc.value.code == "batch.empty"
    with pytest.raises(PseudoError, match="Au"):
        plan_batch([silicon()], CalcOptions(), lib, pseudos={"Au": "Au.upf"})


def test_properties_are_checked_per_structure(lib) -> None:
    molecule = Atoms("Si2", [[0, 0, 0], [0, 0, 2.2]], cell=[8] * 3)
    molecule.center()
    pair = [silicon(), Structure.from_ase(molecule, label="Si2")]
    plan = plan_batch(pair, CalcOptions(properties=("dos",)), lib)
    assert [s.name for s in plan.items[0].workflow.steps] == ["scf", "nscf", "dos"]
    assert plan.items[0].ok
    solvated = plan_batch(pair, CalcOptions(properties=("solvation",)), lib)
    assert [i.ok for i in solvated.items] == [False, True]  # a crystal has no surface
    study = plan_batch([silicon()], CalcOptions(study="eos"), lib)
    assert study.items[0].workflow.study.kind == "eos"


def test_settings_of_one_structure_for_all(lib) -> None:
    s = silicon()
    info = lib.for_element("Si")[0]
    template = build_pw(s, {"Si": info}, CalcOptions())
    shown = template.params()["system"]
    typed = CalcOptions(
        ecutwfc_ry=shown["ecutwfc"],
        ecutrho_ry=shown["ecutrho"],
        kpoints=KMesh((4, 4, 4)),
        title="x",
    )
    options = batch_options(typed, template)
    assert (options.ecutwfc_ry, options.ecutrho_ry, options.title) == (None, None, "")
    assert options.kpoints is None
    again = build_pw(s, {"Si": info}, options)
    assert again.kpoints == KMesh((4, 4, 4))
    higher = dataclasses.replace(typed, ecutwfc_ry=shown["ecutwfc"] + 20)
    assert batch_options(higher, template).ecutwfc_ry == shown["ecutwfc"] + 20  # kept: chosen
    for bad, code in (
        ({"kpoints": KMesh((4, 4, 4), (1, 1, 1))}, "batch.kpoints"),
        ({"kpoints": KMesh((1, 4, 9))}, "batch.kpoints"),
        ({"kpoints": KList([[0, 0, 0]], [1.0])}, "batch.kpoints"),
        ({"study": "neb"}, "batch.neb"),
    ):
        with pytest.raises(BatchError) as exc:
            batch_options(CalcOptions(**bad), template)
        assert exc.value.code == code


def test_values_by_label_follow_the_element(lib) -> None:
    s = iron("Fe1", "Fe2")
    info = lib.for_element("Fe")[0]
    options = CalcOptions(
        spin="collinear",
        hubbard=HubbardSpec("atomic", {("Fe1", "3d"): 4.0, ("Fe2", "3d"): 5.0}),
        per_kind={"starting_magnetization": {"Fe1": 0.5, "Fe2": -0.5}},
    )
    options = batch_options(options, build_pw(s, {"Fe": info}, options))
    plan = plan_batch([s, iron(), silicon()], options, lib)
    same, plain, other = (i.calculation for i in plan.items)
    assert same.hubbard.u == {("Fe1", "3d"): 4.0, ("Fe2", "3d"): 5.0}
    assert same.per_kind["starting_magnetization"] == {"Fe1": 0.5, "Fe2": -0.5}
    assert plain.hubbard.u == {("Fe", "3d"): 4.0}
    assert plain.per_kind["starting_magnetization"] == {"Fe": 0.5}
    assert other.hubbard is None
    assert "starting_magnetization" not in other.per_kind


def test_values_that_depend_on_the_structure_are_named(lib) -> None:
    fixed = CalcOptions(overrides={"system": {"nbnd": 12}})
    assert "batch.one_value" in codes(plan_batch([silicon()], fixed, lib).items[0])
    given = plan_batch([silicon()], CalcOptions(), lib, settings=["system.nbnd=12"]).items[0]
    assert "batch.one_value" in codes(given)
    assert system(given)["nbnd"] == 12
    assert "batch.one_value" not in codes(plan_batch([silicon()], CalcOptions(), lib).items[0])


@posix
def test_running_a_batch(lib, fake_qe, tmp_path, monkeypatch) -> None:
    """At most two at once; a failure stops nothing; an interrupted batch continues."""
    monkeypatch.setenv("PWGUI_FAKE", "sleep")
    monkeypatch.setenv("PWGUI_FAKE_SLEEP", "0.3")
    cfg = Config(qe_bin_dir=fake_qe, max_parallel=2)
    plan = plan_batch([silicon(a) for a in (5.3, 5.4, 5.5, 5.6)], CalcOptions(), lib)
    changes: list[tuple[str, str]] = []
    most = 0
    with Project.create(tmp_path / "p.pwgui") as project:
        batch = add_batch(project, "Si cells", plan, RunSpec(), md5=lib.md5)
        assert [m.status for m in project.batch_members(batch)] == ["queued"] * 4

        def stop(record, error) -> None:
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            run_batch(project, batch, cfg, lib, on_change=stop, poll_s=0.05)
        states = [m.status for m in project.batch_members(batch)]
        assert states == ["running", "running", "queued", "queued"]

        def changed(record, error) -> None:
            nonlocal most
            changes.append((record.label, record.status))
            running = [m for m in project.batch_members(batch) if m.status == "running"]
            most = max(most, len(running))

        run_batch(project, batch, cfg, lib, on_change=changed, poll_s=0.05)
        assert most <= 2
        assert all(m.status not in ("queued", "running") for m in project.batch_members(batch))
        assert ("Si 5.6", "running") in changes


@posix
def test_a_run_that_cannot_start(lib, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    errors = []
    with Project.create(tmp_path / "p.pwgui") as project:
        plan = plan_batch([silicon()], CalcOptions(properties=("dos",)), lib)
        batch = add_batch(project, "b", plan, RunSpec(), md5=lib.md5)
        cfg = Config(qe_bin_dir=tmp_path)
        run_batch(project, batch, cfg, lib, on_change=lambda r, e: errors.append((r.status, e)))
    assert [s for s, _ in errors] == ["failed"]
    assert "pw.x" in errors[0][1]


def test_the_record(lib, tmp_path) -> None:
    with Project.create(tmp_path / "p.pwgui") as project:
        ids = [
            add_batch(project, name, plan_batch([silicon(a), aluminium()], CalcOptions(), lib),
                      RunSpec())
            for name, a in (("first", 5.4), ("second", 5.5))
        ]  # fmt: skip
        assert [b.name for b in project.list_batches()] == ["first", "second"]
        assert project.find_batch().id == ids[1]
        assert project.find_batch("fir").id == project.find_batch(ids[0][:8]).id == ids[0]
        with pytest.raises(ProjectError, match="No batch"):
            project.find_batch("third")
        members = project.batch_members(ids[0])
        assert [m.batch_id for m in members] == [ids[0]] * 2
        for m in members:
            project.set_status(m.id, "cancelled")
        project.delete([members[0].id])
        assert len(project.list_batches()) == 2
        project.delete([members[1].id])  # the last one takes the batch with it
        assert [b.id for b in project.list_batches()] == [ids[1]]
        with pytest.raises(ProjectError, match="No run"):
            project.add_batch("x", ["nope"], [])
        assert len(project.list_batches()) == 1  # nothing half-written


@posix
def test_cli(capsys, tmp_path, monkeypatch, fake_qe) -> None:
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", f"{DATA / 'pseudos'}:{DATA / 'pseudos-metal'}")
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    files = []
    for a in (5.4, 5.5):
        files.append(str(tmp_path / f"si{a}.cif"))
        write(files[-1], bulk("Si", "diamond", a=a))
    project = ["--project", str(tmp_path / "p.pwgui")]
    assert main(["batch", "run", *files, *project, "--dry-run"]) == 0
    assert capsys.readouterr().out.count("ready") == 2
    assert not (tmp_path / "p.pwgui").exists()
    assert main(["batch", "run", *files, *project, "--name", "cells", "--properties", "dos"]) == 0
    out = capsys.readouterr().out
    assert out.count("finished") == 2
    assert main(["batch", "show", *project]) == 0
    assert "cells" in capsys.readouterr().out
    assert main(["batch", "show", "cells", *project]) == 0
    assert capsys.readouterr().out.count("finished") == 2
    assert main(["batch", "continue", *project]) == 0  # nothing left to run
    write(tmp_path / "au.cif", bulk("Au"))
    assert main(["batch", "run", str(tmp_path / "au.cif"), *project]) == 1
    assert "batch.pseudo" in capsys.readouterr().err


@pytest.mark.parametrize("study", ["phonopy", "qha"])
def test_a_supercell_becomes_a_width(lib, study) -> None:
    from pwgui.core.workflow.displacements import supercell_for

    template = silicon()
    options = CalcOptions(study=study, scan=ScanOptions(phonon_supercell=(2, 2, 2)))
    calc = build_pw(template, {"Si": lib.get("Si_ONCV_PBE-1.2.upf")}, options)
    scan = batch_options(options, calc).scan
    assert scan.phonon_supercell is None
    assert supercell_for(template, scan.phonon_width) == (2, 2, 2)
    assert supercell_for(silicon(12.0), scan.phonon_width) == (1, 1, 1)
