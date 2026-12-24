# SPDX-License-Identifier: GPL-3.0-or-later
"""The comparison document (M7 WP2) and its menu entry."""

import pytest

from pwgui.core.project.store import BatchRecord, Project
from pwgui.gui.documents.compare import CompareDocument
from pwgui.gui.main_window import MainWindow

from ..unit.test_compare import AL, AL_BCC, ALNI, NI, run

pytestmark = pytest.mark.gui


@pytest.fixture
def runs():
    first = [AL_BCC, AL, NI, ALNI]
    return [type(r)(**{**vars(r), "batch_id": "b" if r is not NI else None}) for r in first]


@pytest.fixture
def doc(qtbot, runs, tmp_path) -> CompareDocument:
    doc = CompareDocument(lambda: (runs, [BatchRecord("b", "alloys", "")]), "p", tmp_path)
    qtbot.addWidget(doc)
    return doc


def column(doc: CompareDocument, title: str) -> list[str]:
    titles = [doc.table.horizontalHeaderItem(i).text() for i in range(doc.table.columnCount())]
    i = titles.index(title)
    return [doc.table.item(row, i).text() for row in range(doc.table.rowCount())]


def test_table(doc) -> None:
    assert column(doc, "Run") == ["Al bcc", "Al", "Ni", "AlNi"]  # as they were made
    assert column(doc, "ΔE per atom (eV)") == ["0.1000", "0.0000", "0.0000", "0.0000"]
    assert column(doc, "Formation energy per atom (eV)")[3] == "-0.6000"
    doc.table.sortItems(3)
    assert column(doc, "Run") == ["Ni", "AlNi", "Al", "Al bcc"]  # by energy per atom
    doc.reference.setCurrentIndex(doc.reference.findData("Al bcc"))
    assert column(doc, "Run") == ["Ni", "AlNi", "Al", "Al bcc"]  # still sorted
    assert column(doc, "ΔE per atom (eV)") == ["", "", "-0.1000", "0.0000"]
    assert "another composition" in doc.notes.text()


def test_choosing_runs(doc, runs) -> None:
    doc.show_batch("b")
    assert [r.label for r in doc.shown_runs()] == ["Al bcc", "Al", "AlNi"]
    assert "Formation energy per atom (eV)" not in [
        doc.table.horizontalHeaderItem(i).text() for i in range(doc.table.columnCount())
    ]  # Ni is not in the table
    assert doc.status.text() == "3 runs, 1 not shown"
    doc.filter.setText("bcc")
    assert column(doc, "Run") == ["Al bcc"]
    assert column(doc, "Energy per atom (eV)") == ["-9.90000"]
    doc.filter.clear()
    doc.show_batch("")
    doc.table.selectRow(0)
    doc.hide_button.click()
    assert column(doc, "Run") == ["Al", "Ni", "AlNi"]
    doc.show_button.click()
    assert doc.table.rowCount() == 4
    runs.append(run("new", -9.0, Al=1))
    doc.refresh_button.click()
    assert doc.table.rowCount() == 5


def test_columns_and_plot(doc) -> None:
    actions = {a.data(): a for a in doc.columns.menu().actions() if a.data()}
    assert actions["energy_atom_ev"].isChecked()
    assert not actions["energy_ev"].isChecked()
    actions["energy_ev"].trigger()
    assert column(doc, "Total energy (eV)")[0] == "-19.800000"
    actions["energy_atom_ev"].trigger()
    assert doc.quantities()[0].key == "energy_ev"
    assert doc.y_axis.currentData() == "formation_ev"
    doc.x_axis.setCurrentIndex(doc.x_axis.findData("nat"))
    doc.y_axis.setCurrentIndex(doc.y_axis.findData("formation_ev"))
    assert doc.plot.points()["runs"] == [(2.0, pytest.approx(-0.6))]
    assert doc.plot.point_labels()["runs"] == ["AlNi"]
    doc.y_axis.setCurrentIndex(doc.y_axis.findData("energy_atom_ev"))
    (low_x, high_x), (low_y, high_y) = doc.plot.ranges()
    points = doc.plot.points()["runs"]
    assert len(points) == 4
    assert all(low_x < x < high_x and low_y < y < high_y for x, y in points)


def test_open_and_export(qtbot, doc, tmp_path, monkeypatch) -> None:
    opened = []
    doc.run_activated.connect(lambda kind, ident: opened.append((kind, ident)))
    doc.table.sortItems(3)
    doc.table.doubleClicked.emit(doc.table.model().index(0, 0))
    assert opened == [("calculation", "Ni")]
    target = tmp_path / "t.csv"
    monkeypatch.setattr(doc, "ask_csv_path", lambda: str(target))
    doc.export_button.click()
    qtbot.waitUntil(lambda: "Wrote" in doc.status.text(), timeout=5000)
    assert target.read_text().startswith("id,run,formula,status")


def test_main_window(qtbot, tmp_path, runs, monkeypatch) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    assert window.open_comparison() is None  # no project
    window.set_project(Project.create(tmp_path / "study.pwgui"))
    window.act_compare.trigger()
    (doc,) = window.comparison_documents()
    assert window.tab_title(doc) == "Comparison: study"
    assert doc.status.text() == "0 runs"
    assert not doc.export_button.isEnabled()
    monkeypatch.setattr("pwgui.gui.main_window.load_runs", lambda p: runs)
    window.act_compare.trigger()  # the same document, read again
    assert window.comparison_documents() == [doc]
    assert doc.table.rowCount() == 4
    calls = []
    monkeypatch.setattr(window, "open_project_calculation", calls.append)
    monkeypatch.setattr(window, "open_project_workflow", calls.append)
    doc.run_activated.emit("workflow", "w")
    doc.run_activated.emit("calculation", "c")
    assert calls == ["w", "c"]
    window.set_project(Project.create(tmp_path / "other.pwgui"))
    doc.refresh()
    assert doc.status.text() == "The project is closed."
