# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase diagrams in the GUI (M5 WP6a): the setup form over a project's finished runs, the
one-axis Ω lines with crossings and the two-axis map."""

import dataclasses
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.core.project.store import Project
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.thermo.phases import PhaseDiagramSpec
from pwgui.gui.documents.phase_diagram import PhaseDiagramDocument
from tests.gui.test_convergence import window  # noqa: F401  (fixture)
from tests.unit.thermo.test_project_phases import add_run

pytestmark = pytest.mark.gui

DATA = Path(__file__).parents[1] / "data"


@pytest.fixture
def project(tmp_path):
    lib = PseudoLibrary([DATA / "pseudos"])
    lib.refresh()
    p = Project.create(tmp_path / "thermo")  # the window closes it
    # per-atom energies: 2 atoms at -155.00, 8 atoms at -154.9 (above the 2-atom cell)
    add_run(p, lib, bulk("Si", "diamond", a=5.431), -310.0)
    add_run(p, lib, bulk("Si", "diamond", a=5.431, cubic=True), -1239.2)
    return p


def labels(project) -> list[str]:
    return [c.label for c in project.list_calculations()]


def test_one_axis_lines_and_crossing_from_the_menu(qtbot, window, project) -> None:  # noqa: F811
    window.set_project(project)
    doc = window.open_phase_diagram()
    assert isinstance(doc, PhaseDiagramDocument)
    assert window.tab_title(doc) == "Phase diagram: Phase diagram"
    a, b = (c.id for c in doc.candidates)
    doc.set_phase(a)
    doc.set_phase(b)
    assert list(doc._rows) == ["Si"]  # one reservoir row per species of the ticked phases
    doc.set_reservoir("Si", "free", reference=a)
    doc.norm.setCurrentIndex(doc.norm.findData("cell"))
    doc.set_axis("x", "dmu.Si", -1.0, 1.0, 41)
    doc.compute()
    assert [i for i in doc.issues() if i.level == "error"] == []
    names = doc.plot.curve_names()
    assert len(names) == 2
    # with μ = -155 + d: Ω_A = -2d, Ω_B = 0.8 - 8d, so they cross at d = 2/15, Ω = -4/15
    ((below, above, value, _),) = doc.crossings()
    assert value == pytest.approx(2 / 15, abs=1e-9)
    assert below != above
    ((px, py),) = doc.plot.points()["crossings"]
    assert (px, py) == (pytest.approx(2 / 15, abs=1e-9), pytest.approx(-4 / 15, abs=1e-9))
    assert doc.table.rowCount() == 1
    assert doc.csv_button.isEnabled()


def test_two_axes_make_a_region_map_with_legend(qtbot, window, project) -> None:  # noqa: F811
    window.set_project(project)
    doc = window.open_phase_diagram()
    a, b = (c.id for c in doc.candidates)
    doc.set_phase(a)
    doc.set_phase(b)
    doc.set_reservoir("Si", "free", reference=a)
    doc.norm.setCurrentIndex(doc.norm.findData("cell"))
    doc.set_axis("x", "dmu.Si", -1.0, 1.0, 21)
    doc.set_axis("y", "T", 300.0, 900.0, 7)
    doc.compute()
    regions = doc.map.regions()
    assert sum(regions.values()) == 21 * 7
    assert all(v > 0 for v in regions.values())  # both phases appear
    assert doc.map.boundaries()  # the line d = 2/15, solved between grid points
    assert all(abs(x - 2 / 15) < 1e-9 for x, _ in doc.map.boundaries())
    assert doc.legend.rowCount() == 2
    assert doc.stack.currentIndex() == 1


def test_issues_are_shown_with_a_prefix_and_block_the_diagram(qtbot, window, project) -> None:  # noqa: F811
    window.set_project(project)
    doc = window.open_phase_diagram()
    a, b = (c.id for c in doc.candidates)
    doc.set_phase(a)
    doc.set_phase(b)
    doc.set_reservoir("Si", "solid")  # reference: the first pure Si run
    doc.set_axis("x", "T", 300.0, 900.0, 5)
    doc.set_phase(b, checked=False)  # a single phase has nothing to cross
    doc.compute()
    # one phase is fine to draw; now break the reference
    doc.set_phase(b)
    doc._rows["Si"]["ref"].clear()
    doc.compute()
    codes = [i.code for i in doc.issues()]
    assert "thermo.missing_reference" in codes
    assert doc.issue_label.text().startswith("Error:")
    assert doc.diagram is None
    assert not doc.csv_button.isEnabled()


def test_save_to_project_and_reopen(qtbot, window, project) -> None:  # noqa: F811
    window.set_project(project)
    doc = window.open_phase_diagram()
    a, b = (c.id for c in doc.candidates)
    doc.set_phase(a, surfaces=0, correction=0.05)
    doc.set_phase(b)
    doc.set_reservoir("Si", "free", reference=a, shift_ev=0.2, fixed=0.3)
    doc.set_axis("x", "dmu.Si", -2.0, 2.0, 30)
    doc.name.setText("Si polymorphs")
    doc.save_button.click()
    (rec,) = project.list_diagrams()
    spec = PhaseDiagramSpec.from_dict(rec.spec)
    assert spec.name == "Si polymorphs"
    assert [p.correction_ev for p in spec.phases] == [0.05, 0.0]
    assert spec.reservoirs[0].shift_ev == 0.2
    assert spec.axes[0].points == 30
    doc.save_button.click()  # saving again updates it
    assert len(project.list_diagrams()) == 1
    again = window.open_phase_diagram(spec, rec.id)
    assert again.spec() == spec
    assert again.saved_combo.count() == 2  # "New diagram" and the saved one


def test_needs_a_project_with_finished_runs(qtbot, window, tmp_path) -> None:  # noqa: F811
    assert window.open_phase_diagram() is None  # session mode
    window.set_project(Project.create(tmp_path / "empty"))
    assert window.open_phase_diagram() is None
    assert window.phase_diagram_documents() == []


def test_loading_a_saved_diagram_replaces_the_form(qtbot, window, project) -> None:  # noqa: F811
    window.set_project(project)
    doc = window.open_phase_diagram()
    a, b = (c.id for c in doc.candidates)
    doc.set_phase(a, surfaces=1)
    doc.set_reservoir("Si", "free", reference=a)
    doc.save_button.click()
    (rec,) = project.list_diagrams()
    doc = window.open_phase_diagram()
    doc.set_phase(b)  # not part of the saved diagram
    doc.saved_combo.setCurrentIndex(1)
    assert [p.id for p in doc.spec().phases] == [a]
    assert doc.diagram_id == rec.id
    # back to "New diagram": saving adds one and leaves the saved one alone
    doc.saved_combo.setCurrentIndex(0)
    doc.set_phase(b)
    doc.save_button.click()
    assert len(project.list_diagrams()) == 2
    kept = next(r for r in project.list_diagrams() if r.id == rec.id)
    assert len(kept.spec["phases"]) == 1


def test_a_deleted_reference_is_not_replaced_by_another(qtbot, window, project) -> None:  # noqa: F811
    window.set_project(project)
    doc = window.open_phase_diagram()
    a, b = (c.id for c in doc.candidates)
    doc.set_phase(a)
    doc.set_phase(b)
    doc.set_reservoir("Si", "solid", reference=a)
    spec = doc.spec()
    gone = dataclasses.replace(spec.reservoirs[0], reference="0" * 32)
    doc.set_spec(dataclasses.replace(spec, reservoirs=(gone,)))
    assert doc.reservoir_spec("Si").reference is None
    doc.compute()
    assert "thermo.missing_reference" in [i.code for i in doc.issues()]


def test_fixed_temperature_without_a_temperature_axis(qtbot, window, project) -> None:  # noqa: F811
    window.set_project(project)
    doc = window.open_phase_diagram()
    a = doc.candidates[0].id
    doc.set_phase(a)
    doc.set_reservoir("Si", "free", reference=a)
    doc.set_axis("x", "dmu.Si", -1.0, 1.0, 5)
    doc.set_axis("y", "T", 300.0, 900.0, 5)
    assert not doc.temperature.isEnabled()
    doc.y_axis.setCurrentIndex(0)
    assert doc.temperature.isEnabled()


def test_a_compound_gas_adds_a_row_for_its_other_element(qtbot, window, tmp_path) -> None:  # noqa: F811
    lib = PseudoLibrary([DATA / "pseudos"])
    lib.refresh()
    project = Project.create(tmp_path / "gas")
    oxide = bulk("Si", "diamond", a=5.431)
    cid = add_run(project, lib, oxide, -310.0)
    window.set_project(project)
    doc = window.open_phase_diagram()
    doc.candidates[0] = dataclasses.replace(doc.candidates[0], composition={"Si": 1, "O": 2})
    doc.set_phase(cid)
    assert list(doc._rows) == ["O", "Si"]
    doc.set_reservoir("O", "H2O")
    assert list(doc._rows) == ["H", "O", "Si"]
    assert doc.reservoir_spec("O").gas == "H2O"
    doc.set_reservoir("O", "O2")
    assert list(doc._rows) == ["O", "Si"]


def test_vibrations_are_part_of_the_spec(qtbot, window, project) -> None:  # noqa: F811
    window.set_project(project)
    doc = window.open_phase_diagram()
    a, b = (c.id for c in doc.candidates)
    doc.set_phase(a)
    doc.set_phase(b)
    doc.set_reservoir("Si", "free", reference=a)
    assert not doc.spec().vibrations
    doc.vibrations.setChecked(True)
    doc.compute()
    assert "thermo.no_vibrations" in {i.code for i in doc.issues()}  # these runs have no phonons
    assert doc.diagram is not None  # a warning only
    doc.set_spec(dataclasses.replace(doc.spec(), vibrations=False))
    assert not doc.vibrations.isChecked()
