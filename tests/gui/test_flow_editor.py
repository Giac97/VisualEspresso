# SPDX-License-Identifier: GPL-3.0-or-later
"""The editor of custom workflows (M7 WP5): draw a flow, save it, run it over structures."""

import sys

import pytest
from ase.build import bulk
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication, QComboBox, QDialog, QMessageBox

from pwgui.config import Config
from pwgui.core.project.store import Project
from pwgui.core.qe.options import CALCULATIONS, PROPERTIES
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.flow import EXAMPLES, Flow, find_flow, flows_dir, read_flow
from pwgui.gui.dialogs.batch import BatchDialog
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.documents.flow import FlowDocument
from pwgui.gui.main_window import MainWindow
from pwgui.gui.widgets.flow_canvas import KIND_TEXT, card_lines

from ..conftest import DATA

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts"),
]


@pytest.fixture
def window(qtbot, fake_qe, monkeypatch):
    window = MainWindow()
    qtbot.addWidget(window)
    window.config = Config(qe_bin_dir=fake_qe, pseudo_dirs=(DATA / "pseudos",), max_parallel=2)
    monkeypatch.setattr(window, "ask_save_flows", lambda docs: "discard")
    window.resize(1300, 850)
    window.show()
    yield window
    window.close()


@pytest.fixture
def example(window) -> FlowDocument:
    return window.open_flow(EXAMPLES[0])


def click(qtbot, doc: FlowDocument, name: str) -> None:
    qtbot.mouseClick(doc.canvas.viewport(), Qt.MouseButton.LeftButton, pos=place(doc, name))


def place(doc: FlowDocument, name: str) -> QPoint:
    return doc.canvas.mapFromScene(doc.canvas.rects()[name].center())


def cell(doc: FlowDocument, setting: str):
    return doc.settings_table.item(doc._names().index(setting), 1)


def tree(doc: FlowDocument) -> dict[str, str | None]:
    return {s.name: s.after for s in doc.flow.steps}


def test_every_kind_has_a_text() -> None:
    assert set(KIND_TEXT) == {*CALCULATIONS, *PROPERTIES}


def test_build_a_flow(qtbot, window) -> None:
    doc = window.new_flow()
    assert not doc.run_button.isEnabled()
    menu = doc.add_property.menu()
    menu.aboutToShow.emit()
    assert not any(a.isEnabled() for a in menu.actions())
    menu = doc.add_calculation.menu()
    menu.aboutToShow.emit()
    next(a for a in menu.actions() if a.text() == KIND_TEXT["relax"]).trigger()
    doc.add("dos")
    doc.add("scf")  # the DOS is selected: after its calculation
    assert tree(doc) == {"relax": None, "dos": "relax", "scf": "relax"}
    assert doc.run_button.isEnabled()
    assert window.tab_title(doc) == "Workflow: my-workflow *"
    window.act_undo.trigger()
    assert tree(doc) == {"relax": None, "dos": "relax"}
    window.act_redo.trigger()
    assert "scf" in tree(doc)


def test_cards_do_not_overlap(window) -> None:
    doc = window.new_flow()
    for kind in ("relax", "dos", "scf", "bands", "pdos", "scf", "vc-relax"):
        doc.add(kind)
    doc.select("relax")
    doc.add("scf")
    doc.add("elf")
    rects = list(doc.canvas.rects().values())
    assert len(rects) == 9
    assert not any(a.intersects(b) for i, a in enumerate(rects) for b in rects[i + 1 :])


def test_click_drag_and_keys(qtbot, window, example) -> None:
    doc, view = example, example.canvas.viewport()
    click(qtbot, doc, "dos")
    assert doc.selected == "dos"
    assert doc.name_edit.text() == "dos"
    start, end = place(doc, "dos"), place(doc, "coarse")
    qtbot.mousePress(view, Qt.MouseButton.LeftButton, pos=start)
    qtbot.mouseMove(view, start + QPoint(-30, 0))
    qtbot.mouseMove(view, end)
    qtbot.mouseRelease(view, Qt.MouseButton.LeftButton, pos=end)
    assert tree(doc)["dos"] == "coarse"
    before = doc.flow
    start = place(doc, "coarse")  # the first step cannot move
    qtbot.mousePress(view, Qt.MouseButton.LeftButton, pos=start)
    qtbot.mouseMove(view, place(doc, "fine"))
    qtbot.mouseRelease(view, Qt.MouseButton.LeftButton, pos=place(doc, "fine"))
    assert doc.flow == before
    qtbot.keyClick(doc.canvas, Qt.Key.Key_Right)
    assert doc.selected == "fine"
    qtbot.keyClick(doc.canvas, Qt.Key.Key_Down)
    assert doc.selected == "bands"
    qtbot.keyClick(doc.canvas, Qt.Key.Key_Delete)
    assert "bands" not in tree(doc)
    assert doc.selected == "fine"
    qtbot.keyClick(doc.canvas, Qt.Key.Key_Escape)
    assert doc.selected is None
    assert doc.name_edit.text() == "relax-twice"


def test_form(window, example) -> None:
    doc = example
    doc.select("fine")
    doc.name_edit.setText("accurate")
    doc.name_edit.editingFinished.emit()
    assert tree(doc)["bands"] == "accurate"
    doc.name_edit.setText("coarse")
    doc.name_edit.editingFinished.emit()
    assert "already a step" in doc.message.text()
    assert doc.name_edit.text() == "accurate"
    doc.kind_combo.setCurrentIndex(doc.kind_combo.findData("scf"))
    doc.kind_combo.activated.emit(0)
    assert doc.flow.step("accurate").kind == "scf"
    doc.select("dos")
    doc.after_combo.setCurrentIndex(doc.after_combo.findData("coarse"))
    doc.after_combo.activated.emit(0)
    assert tree(doc)["dos"] == "coarse"


def test_settings(qtbot, window, example) -> None:
    doc = example
    doc.select("fine")
    assert cell(doc, "precision").text() == "high"
    cell(doc, "kspacing").setText("0.25")
    assert doc.flow.step("fine").settings == {"precision": "high", "kspacing": 0.25}
    cell(doc, "kspacing").setText("dense")
    assert "expected number" in doc.message.text()
    assert cell(doc, "kspacing").text() == "0.25"
    cell(doc, "kspacing").setText("")
    assert doc.flow.step("fine").settings == {"precision": "high"}
    assert doc.message.text() == ""
    doc.variable_edit.setText("electrons.nothing")
    doc.variable_button.click()
    assert "not a variable" in doc.message.text()
    doc.variable_edit.setText("electrons.mixing_beta")
    doc.variable_button.click()
    cell(doc, "electrons.mixing_beta").setText("0.3")
    assert doc.flow.step("fine").settings["electrons.mixing_beta"] == 0.3
    doc.only_set.setChecked(True)
    shown = [n for i, n in enumerate(doc._names()) if not doc.settings_table.isRowHidden(i)]
    assert shown == ["precision", "electrons.mixing_beta"]
    doc.select(None)  # settings of all calculations
    doc.only_set.setChecked(False)
    cell(doc, "functional").setText("PBEsol")
    assert doc.flow.settings == {"functional": "PBEsol"}


def test_choose_a_value_from_its_list(qtbot, window, example) -> None:
    doc, table = example, example.settings_table
    doc.select("fine")
    item = cell(doc, "precision")
    table.setCurrentItem(item)
    table.editItem(item)
    combo = table.viewport().findChild(QComboBox)
    combo.setCurrentIndex(combo.findData("low"))
    table.setCurrentCell(0, 0)
    qtbot.waitUntil(lambda: doc.flow.step("fine").settings["precision"] == "low", timeout=3000)


def test_problems_are_listed_and_marked(window, example) -> None:
    doc = example
    doc.select("coarse")
    doc.kind_combo.setCurrentIndex(doc.kind_combo.findData("md"))
    doc.kind_combo.activated.emit(0)
    doc.add("dos")
    assert doc.issues.count() == 1
    assert "Error:" in doc.issues.item(0).text()
    assert doc.canvas._cards["dos-2"].wrong
    assert not doc.run_button.isEnabled()
    doc.select(None)
    doc.issues.itemClicked.emit(doc.issues.item(0))
    assert doc.selected == "dos-2"


def test_card_text() -> None:
    step = EXAMPLES[2].steps[0]
    assert card_lines(step)[0] == "Molecular dynamics"
    assert card_lines(step)[-1] == "and 2 more"


def test_save_and_open(qtbot, window, example, monkeypatch) -> None:
    doc = example
    doc.name_edit.setText("mine")
    doc.name_edit.editingFinished.emit()
    assert doc.modified
    doc.save_button.click()
    assert not doc.modified
    assert find_flow("mine") == doc.flow
    window.flow_menu.aboutToShow.emit()
    action = next(a for a in window.flow_menu.actions() if a.text() == "mine")
    action.trigger()
    assert window.flow_documents() == [doc]  # the same document
    asked = []
    monkeypatch.setattr(window, "ask_overwrite_flow", lambda name: asked.append(name) or False)
    other = window.open_flow(Flow("mine", EXAMPLES[1].steps))
    assert not window.save_flow_document(other)
    assert asked == ["mine"]
    assert find_flow("mine") == doc.flow
    monkeypatch.setattr(
        "pwgui.gui.main_window.QFileDialog.getSaveFileName",
        lambda *a: (str(flows_dir().parent / "out.json"), ""),
    )
    other.export_button.click()
    assert read_flow(flows_dir().parent / "out.json") == other.flow


def test_an_unfinished_flow_is_not_saved(window, monkeypatch) -> None:
    said = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: said.append(a[2]))
    doc = window.new_flow()
    assert not window.save_flow_document(doc)
    assert "no steps" in said[0]


@pytest.mark.parametrize("choice", ["cancel", "discard", "save"])
def test_closing_asks(window, example, monkeypatch, choice) -> None:
    index = window.documents.indexOf(example)
    example.add("scf")
    monkeypatch.setattr(window, "ask_save_flows", lambda docs: choice)
    assert window.close_tab(index) is (choice != "cancel")
    assert bool(window.flow_documents()) is (choice == "cancel")
    assert (flows_dir() / "relax-twice.json").exists() is (choice == "save")
    monkeypatch.setattr(window, "ask_save_flows", lambda docs: "discard")


def test_run_over_structures(qtbot, window, monkeypatch, tmp_path) -> None:
    window.project = Project.create(tmp_path / "q.pwgui")
    for a in (5.40, 5.45, 5.50):
        s = Structure.from_ase(bulk("Si", "diamond", a=a), label=f"Si {a}")
        window.open_structure(s, "test")
    doc = window.new_flow()
    for kind in ("scf", "dos", "scf"):
        doc.add(kind)
    cell(doc, "precision").setText("low")
    seen = {}

    def setup(dialog: CalculationSetupDialog) -> int:
        nav = dialog.nav
        seen["sections"] = [
            nav.item(i).text() for i in range(nav.count()) if not nav.item(i).isHidden()
        ]
        dialog.nprocs.setValue(2)
        dialog.run_button.click()
        return dialog.result()

    def run(dialog: BatchDialog) -> int:
        assert not dialog.ticked()
        dialog.tick_all.click()
        qtbot.waitUntil(dialog.queue_button.isEnabled, timeout=20000)
        dialog.setup_button.click()
        qtbot.waitUntil(dialog.queue_button.isEnabled, timeout=20000)
        seen["status"] = dialog.status.text()
        dialog.queue_button.click()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(CalculationSetupDialog, "exec", setup)
    monkeypatch.setattr(BatchDialog, "exec", run)
    doc.run_button.click()
    assert seen["sections"] == ["Pseudopotentials", "Resources"]
    assert "3 ready" in seen["status"]
    jobs = window.job_manager.jobs
    assert len(jobs) == 3
    assert all(j.spec.nprocs == 2 for j in jobs)
    qtbot.waitUntil(lambda: all(j.finished for j in jobs), timeout=60000)
    assert [j.status for j in jobs] == ["done"] * 3
    (batch,) = window.project.list_batches()
    assert batch.name == "my-workflow"
    for wf in window.project.list_workflows():
        assert window.project.load_workflow(wf.id, window.pseudo_library()).flow == (
            doc.flow.to_dict()
        )
    QApplication.processEvents()
