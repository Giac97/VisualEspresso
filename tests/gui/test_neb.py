# SPDX-License-Identifier: GPL-3.0-or-later
"""Transition states in the GUI (M6 WP5): the setup dialog, the document, the main window."""

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QDialog

from pwgui.config import Config
from pwgui.core.qe.options import NebOptions
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.neb_data import load_neb
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.documents.neb import NebDocument, neb_summary
from pwgui.gui.main_window import MainWindow
from pwgui.gui.theme import ThemeMode

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts"),
]


@pytest.fixture
def finished(h3, fake_qe, post_run, tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("h3-neb")))
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    job = submit_workflow(h3(), tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=60) == "done"
    return tmp_path / "wf"


def ends(h3) -> tuple[Structure, Structure]:
    wf = h3()
    return wf.root.structure, Structure.from_dict(wf.steps[1].options["structure"])


def test_document(qtbot, finished, tmp_path, monkeypatch) -> None:
    doc = NebDocument(load_neb(finished), finished)
    qtbot.addWidget(doc)
    doc.show()
    assert doc.summary.text().startswith("Barrier 0.154 eV forward, 0.154 eV backward")
    assert "converged after 20 steps" in doc.summary.text()
    assert not doc.notes.isVisible()
    assert len(doc.profile_plot.points()["Images"]) == 5
    assert max(doc.profile_plot.curves()["Interpolation"][1]) == pytest.approx(0.154, abs=0.01)
    assert len(doc.error_plot.curves()["Error"][0]) == 20
    assert doc.error_plot.lines()["threshold"][0] == 0.1
    assert [doc.table.item(i, 4).text() for i in range(5)] == ["initial", "", "saddle", "", "final"]

    assert doc.image == 2  # the saddle
    assert doc.view is not None
    np.testing.assert_allclose(doc.view.atoms.positions, doc.data.band.positions[2])
    doc.table.selectRow(4)
    assert doc.image == 4
    assert doc.image_label.text() == "Image 5 of 5"
    np.testing.assert_allclose(doc.view.atoms.positions, doc.data.band.positions[4])
    doc.advance()  # back from the end
    assert doc.image == 3
    assert doc.table.currentRow() == 3
    doc.play_button.click()
    assert doc.play_button.text() == "Stop"
    doc.hide()
    assert not doc.play_button.isChecked()
    doc.show()

    opened = []
    doc.structure_requested.connect(opened.append)
    doc.open_button.click()
    assert opened[0].label == "H + H2 (image 4)"
    target = tmp_path / "path.csv"
    monkeypatch.setattr(doc, "ask_csv_path", lambda: str(target))
    doc.export_button.click()
    qtbot.waitUntil(lambda: "Wrote" in doc.status.text(), timeout=5000)
    assert target.read_text().startswith("image,")
    doc.restyle()
    doc.dispose()


def test_summary_without_a_barrier_and_notes(qtbot, finished) -> None:
    data = load_neb(finished)
    band = dataclasses.replace(data.band, energies_ev=np.arange(5.0))
    data = dataclasses.replace(data, band=band, notes=("not converged",), converged=False)
    assert neb_summary(data).startswith("No barrier")
    doc = NebDocument(data, finished)
    qtbot.addWidget(doc)
    doc.show()
    assert doc.notes.text() == "Warning: not converged"
    assert doc.notes.isVisible()
    assert doc.image == 0
    doc.dispose()


def test_setup_dialog(qtbot, h3) -> None:
    first, last = ends(h3)
    dialog = CalculationSetupDialog(first, Config.load())
    qtbot.addWidget(dialog)
    assert dialog.neb_box.isHidden()
    dialog.set_calculation_type("neb")
    dialog.refresh()
    assert not dialog.neb_box.isHidden()
    assert dialog.start_box.isHidden()
    options = dialog.options()
    assert (options.study, options.calculation) == ("neb", "relax")
    assert dialog.relax_box.isEnabled()
    texts = [dialog.issues.item(i).text() for i in range(dialog.issues.count())]
    assert any("Choose the final structure" in text for text in texts)

    dialog.add_final_structures([("Product", last)])
    assert dialog.final_structure() is None  # offered, not chosen
    dialog.neb_final.setCurrentIndex(1)
    assert "atoms move" in dialog.neb_note.text()
    dialog.neb_keep_order.setChecked(True)
    assert "by 2.63 Å" in dialog.neb_note.text()
    dialog.neb_ends.setCurrentIndex(dialog.neb_ends.findData("scf"))
    dialog.neb_images.setValue(9)
    dialog.neb_climbing.setChecked(False)
    dialog.refresh()
    assert not dialog.relax_box.isEnabled()
    options = dialog.options()
    assert options.calculation == "scf"
    assert options.scan.neb == NebOptions(images=9, climbing=False)
    assert options.scan.neb_final == last
    assert list(dialog.rendered) == ["initial", "final", "neb"]
    assert "num_of_images = 9" in str(dialog.rendered["neb"].text)

    other = CalculationSetupDialog(first, Config.load())
    qtbot.addWidget(other)
    other.set_options(options)
    assert other.options().scan == options.scan
    assert other.options().calculation == "scf"


def test_final_structure_from_a_file(qtbot, h3, tmp_path, monkeypatch) -> None:
    first, last = ends(h3)
    dialog = CalculationSetupDialog(first, Config.load())
    qtbot.addWidget(dialog)
    dialog.set_calculation_type("neb")
    good, bad = tmp_path / "b.vasp", tmp_path / "c.vasp"
    last.to_ase().write(good, format="vasp")
    monkeypatch.setattr(dialog, "ask_final_file", lambda: str(good))
    dialog.neb_file.click()
    assert dialog.neb_final.currentText() == "b.vasp"
    assert dialog.final_structure() is not None
    bad.write_text("nothing")
    monkeypatch.setattr(dialog, "ask_final_file", lambda: str(bad))
    dialog.neb_file.click()
    assert dialog.neb_note.text().startswith("Error:")
    assert dialog.neb_final.currentText() == "b.vasp"  # as it was


@pytest.fixture
def window(qtbot, fake_qe, monkeypatch):
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w.job_manager.stop_all()
    w.close_project()


def test_menu_offers_the_structures_that_fit(window, h3, monkeypatch) -> None:
    first, last = ends(h3)
    window.open_structure(last, "test")
    window.open_example("Si (diamond)")
    window.open_structure(first, "test")
    offered = []

    def fake_exec(dialog) -> int:
        texts = [dialog.neb_final.itemText(i) for i in range(dialog.neb_final.count())]
        offered.append((dialog.options().study, texts[1:]))
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(CalculationSetupDialog, "exec", fake_exec)
    window.act_neb.trigger()
    assert offered == [("neb", ["H + H2"])]


def test_the_study_opens_from_its_folder(qtbot, window, finished) -> None:
    window.open_study(finished, "H + H2")
    qtbot.waitUntil(lambda: bool(window.study_documents()), timeout=10000)
    (doc,) = window.study_documents()
    assert isinstance(doc, NebDocument)
    assert window.tab_title(doc) == "NEB: H + H2"
    before = len(window.structure_documents())
    doc.open_button.click()
    assert len(window.structure_documents()) == before + 1
    window.set_theme(ThemeMode.DARK)
    window.close_tab(window.documents.indexOf(doc))
    assert not window.study_documents()
