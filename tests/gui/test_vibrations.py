# SPDX-License-Identifier: GPL-3.0-or-later
"""The vibrations document, the mode animation and the setup dialog (M6 WP3)."""

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

from pwgui.config import Config
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, submit_workflow
from pwgui.core.workflow.vibration_data import load_vibrations
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.documents.vibrations import VibrationDocument, vibration_summary
from pwgui.gui.main_window import MainWindow

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts"),
]


@pytest.fixture
def finished(water, fake_qe, post_run, tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("h2o-vibrations")))
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    job = submit_workflow(water(), tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=60) == "done"
    check_workflow(tmp_path / "wf")
    return tmp_path / "wf"


def test_document(qtbot, finished, tmp_path, monkeypatch) -> None:
    doc = VibrationDocument(load_vibrations(finished), finished)
    qtbot.addWidget(doc)
    doc.show()
    assert doc.table.rowCount() == 3
    assert doc.table.item(0, 1).text().startswith("1616.9")
    assert "Warning: translations and rotations" in doc.summary.text()  # 40 Ry
    x, y = doc.plot.curves()["Infrared"]
    assert abs(x[int(np.argmax(y))] - 1617) < 5

    view = doc.mode_view
    assert view.view is not None
    rest = view.view.atoms.positions.copy()
    view.play_button.click()
    assert view.running
    view.advance()
    assert not np.allclose(view.view.atoms.positions, rest)
    doc.table.selectRow(2)
    assert "3921" in view.note.text()
    assert view.running  # the next mode goes on playing
    doc.hide()
    assert not view.running
    doc.show()
    assert view.running
    view.play_button.click()
    assert not view.running

    target = tmp_path / "out.csv"
    monkeypatch.setattr(doc, "ask_csv_path", lambda: str(target))
    doc.export_button.click()
    qtbot.waitUntil(lambda: "Wrote" in doc.infrared_note.text(), timeout=5000)
    assert target.read_text().startswith("mode,")
    doc.restyle()
    doc.dispose()


def test_without_born_charges(qtbot, finished) -> None:
    data = load_vibrations(finished)
    assert data.modes is not None
    metal = dataclasses.replace(data, modes=dataclasses.replace(data.modes, infrared=None))
    doc = VibrationDocument(metal, finished)
    qtbot.addWidget(doc)
    assert "No infrared" in doc.infrared_note.text()
    assert doc.table.item(0, 2).text() == "—"
    unstable = dataclasses.replace(
        data.modes, frequencies_cm1=data.modes.frequencies_cm1 - [2000, 0, 0]
    )
    assert "imaginary modes" in vibration_summary(dataclasses.replace(data, modes=unstable))
    doc.dispose()


def test_main_window_opens_it(qtbot, finished) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.open_vibrations(finished, "H2O")
    qtbot.waitUntil(lambda: bool(window.vibration_documents()), timeout=10000)
    (doc,) = window.vibration_documents()
    assert window.tab_title(doc) == "Vibrations: H2O"
    window.close_tab(window.documents.indexOf(doc))
    assert window.vibration_documents() == []


def test_setup_dialog(qtbot, water, tmp_path) -> None:
    from pwgui.core.qe.pseudos import PseudoLibrary

    lib = PseudoLibrary([tmp_path / "water-pseudos"])
    lib.refresh()
    dialog = CalculationSetupDialog(water().root.structure, Config(), library=lib)
    qtbot.addWidget(dialog)
    dialog.set_calculation_type("vibrations")
    assert dialog.properties() == ("vibrations",)
    assert dialog.ph_tr2.isEnabled()
    assert not dialog.ph_qspacing.isEnabled()
