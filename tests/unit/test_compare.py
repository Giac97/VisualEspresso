# SPDX-License-Identifier: GPL-3.0-or-later
"""The comparison table (M7 WP2): reading runs, ΔE, formation energies, the CLI."""

import csv
import dataclasses
import io
import sys

import pytest

from pwgui.cli.main import main
from pwgui.config import Config
from pwgui.core.compare import (
    QUANTITIES,
    Run,
    _analysis_values,
    compare,
    comparison_csv,
    default_quantities,
    load_runs,
    method_differences,
    parse_quantities,
    sort_key,
    value_text,
)
from pwgui.core.project.store import Project
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, submit_workflow
from pwgui.errors import PwguiError

METHOD = {
    "functional": "PBE",
    "ecutwfc": 40.0,
    "ecutrho": 160.0,
    "vdw_corr": None,
    "pseudos": {"Al": "a", "Ni": "n"},
    "hubbard": {},
}


def run(label: str, energy_atom: float, comparable: bool = True, **composition: int) -> Run:
    atoms = sum(composition.values())
    settings = {**METHOD, "pseudos": {e: METHOD["pseudos"][e] for e in composition}}
    values = {"energy_ev": energy_atom * atoms, "energy_atom_ev": energy_atom, "nat": float(atoms)}
    formula = "".join(f"{e}{n}" for e, n in composition.items())
    return Run(
        label, "calculation", label, formula, "finished", composition, values, settings,
        comparable=comparable,
    )  # fmt: skip


def with_method(r: Run, **settings) -> Run:
    return dataclasses.replace(r, settings={**r.settings, **settings})


def value(table, label: str, key: str):
    return next(r for r in table.runs if r.label == label).values.get(key)


AL, AL_BCC, NI = run("Al", -10.0, Al=1), run("Al bcc", -9.9, Al=2), run("Ni", -20.0, Ni=1)
ALNI, AL3NI = run("AlNi", -15.6, Al=1, Ni=1), run("Al3Ni", -12.9, Al=3, Ni=1)


def test_energy_relative_to_the_lowest_of_a_composition() -> None:
    table = compare([AL_BCC, AL, NI])
    assert value(table, "Al bcc", "relative_ev") == pytest.approx(0.1)
    assert value(table, "Al", "relative_ev") == 0
    assert value(table, "Ni", "relative_ev") == 0
    assert table.notes == ()
    table = compare([AL_BCC, AL, NI], reference="Al bcc")
    assert value(table, "Al", "relative_ev") == pytest.approx(-0.1)
    assert value(table, "Ni", "relative_ev") is None  # another composition
    assert "Ni" in table.notes[0]
    with pytest.raises(PwguiError, match="not among"):
        compare([AL], reference="gone")
    with pytest.raises(PwguiError, match="no converged energy"):
        compare([run("Al", -1.0, comparable=False, Al=1)], reference="Al")


def test_formation_energy_needs_the_elements() -> None:
    table = compare([AL_BCC, AL, NI, ALNI, AL3NI])
    assert value(table, "AlNi", "formation_ev") == pytest.approx(-15.6 + 15.0)
    assert value(table, "Al3Ni", "formation_ev") == pytest.approx(-12.9 + 12.5)  # lowest Al
    assert value(table, "Al", "formation_ev") is None
    assert value(compare([AL, ALNI]), "AlNi", "formation_ev") is None  # no Ni
    again = compare([r for r in table.runs if r.label != "Ni"])  # nothing left from before
    assert value(again, "AlNi", "formation_ev") is None


@pytest.mark.parametrize(
    ("settings", "word"),
    [
        ({"ecutwfc": 60.0}, "ecutwfc"),
        ({"functional": "PBESOL"}, "functional"),
        ({"vdw_corr": "dft-d3"}, "van der Waals"),
        ({"pseudos": {"Al": "other"}}, "pseudopotential of Al"),
        ({"hubbard": {"Al": "3p 1 eV"}}, "Hubbard U on Al"),
    ],
)
def test_other_methods_are_not_compared(settings, word) -> None:
    other = with_method(AL_BCC, **settings)
    assert method_differences(AL, AL_BCC) == []
    assert any(word in d for d in method_differences(AL, other))
    table = compare([AL, other, NI, ALNI], reference="Al")
    assert value(table, "Al bcc", "relative_ev") is None
    assert any(word in n and "Al bcc" in n for n in table.notes)
    assert value(table, "AlNi", "formation_ev") == pytest.approx(-0.6)  # from the Al that fits


def test_unconverged_runs_do_not_count() -> None:
    broken = run("Al broken", -99.0, comparable=False, Al=1)
    table = compare([AL, broken])
    assert value(table, "Al", "relative_ev") == 0
    assert value(table, "Al broken", "relative_ev") is None
    assert "Al broken" in table.notes[0]


def test_analyses_become_quantities() -> None:
    assert _analysis_values({"kind": "bands", "metal": True, "gap_ev": 0.0}) == {
        "path_gap_ev": "metal"
    }
    assert _analysis_values({"kind": "bands", "metal": False, "gap_ev": 0.6}) == {
        "path_gap_ev": 0.6
    }
    sides = {"lower": {"work_function_ev": 4.2}, "upper": {"work_function_ev": 5.0}}
    two = _analysis_values({"kind": "work_function", "work_function_ev": 4.6, "sides": sides})
    assert two["work_function_ev"] == "4.200 / 5.000"
    mobility = {"kind": "mobility", "carrier": "holes", "mobility": [900.0, 400.0]}
    assert _analysis_values({**mobility, "temperatures": [200.0, 300.0]}) == {
        "mobility_holes": 400.0
    }
    assert _analysis_values({**mobility, "temperatures": [100.0, 200.0]}) == {}  # not near 300 K
    assert _analysis_values({"kind": "gw", "gap_ev": float("nan")}) == {}
    assert _analysis_values({"kind": "unknown", "gap_ev": 1.0}) == {}


def test_columns_sorting_and_text() -> None:
    table = compare([AL, NI])
    assert "relative_ev" not in [q.key for q in default_quantities(table)]  # only zeros
    assert "relative_ev" in [q.key for q in default_quantities(compare([AL, AL_BCC]))]
    values = [None, "metal", 2.0, -1.0]
    assert sorted(values, key=sort_key) == [-1.0, 2.0, "metal", None]
    assert value_text(QUANTITIES["gap_ev"], 1.23456) == "1.235"
    assert value_text(QUANTITIES["gap_ev"], None) == ""
    assert [q.key for q in parse_quantities("gap_ev, nat,gap_ev")] == ["gap_ev", "nat"]
    with pytest.raises(PwguiError, match="nope"):
        parse_quantities("nope")
    rows = list(csv.reader(io.StringIO(comparison_csv(table, parse_quantities("energy_atom_ev")))))
    assert rows[0] == ["id", "run", "formula", "status", "Energy per atom (eV)"]
    assert float(rows[1][-1]) == -10.0


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")
def test_a_project(solvation_workflow, fake_qe, post_run, tmp_path, monkeypatch, capsys) -> None:
    """A recorded workflow (Al slab, vacuum and water) and a run that never started."""
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("al-solvation")))
    workflow = solvation_workflow("al")
    root = tmp_path / "p.pwgui"
    with Project.create(root) as project:
        wf_id = project.add_workflow(workflow, "Al slab")
        project.add_calculation(workflow.root, "draft")
        cfg = Config(qe_bin_dir=fake_qe, environ_bin_dir=fake_qe)
        submit_workflow(workflow, project.workflow_dir(wf_id), cfg, RunSpec()).wait(timeout_s=60)
        _, check = check_workflow(project.workflow_dir(wf_id))
        project.record_workflow(wf_id, check)
        batch = project.add_batch("slabs", [], [wf_id])
        (found,) = load_runs(project)
        assert load_runs(project, ["nope"]) == []
        step = project.workflow_steps(wf_id)[1].id
    assert (found.kind, found.id, found.batch_id) == ("workflow", wf_id, batch)
    assert found.comparable
    values = found.values
    assert values["energy_atom_ev"] == pytest.approx(values["energy_ev"] / 3)
    assert values["solvation_ev"] < 0
    assert "volume_atom" not in values  # a slab's vacuum is no volume
    assert (values["ecutwfc"], values["ecutrho"]) == (20.0, 160.0)
    assert "×" in values["kpoints"]
    assert 0.2 < values["kspacing"] <= 0.45
    assert found.settings["pseudos"].keys() == {"Al"}

    out = tmp_path / "t.csv"
    assert main(["compare", str(root), "--batch", "slabs", "--csv", str(out)]) == 0
    assert "Solvation energy (eV)" in capsys.readouterr().out
    assert "Solvation energy (eV)" in out.read_text()
    args = ["compare", str(root), step[:8], "--quantities", "nat", "--sort", "nat"]
    assert main(args) == 0  # a step stands for its workflow
    assert "Al slab" in capsys.readouterr().out
    assert main(["compare", str(root), "--list"]) == 0
    assert "solvation_ev" in capsys.readouterr().out
    assert main(["compare", str(root), "--quantities", "nope"]) == 1
    with Project.create(tmp_path / "empty.pwgui"):
        pass
    assert main(["compare", str(tmp_path / "empty.pwgui")]) == 1
