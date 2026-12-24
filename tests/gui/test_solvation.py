# SPDX-License-Identifier: GPL-3.0-or-later
"""The solvation document, the setup dialog and the menus (M6 WP6)."""

import dataclasses
import sys
from pathlib import Path

import pytest

from pwgui.config import Config
from pwgui.core.qe.options import PostOptions
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import submit_workflow
from pwgui.core.workflow.solvation_data import load_solvation
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.documents.solvation import SolvationDocument
from pwgui.gui.main_window import MainWindow

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts"),
]


@pytest.fixture
def finished(solvation_workflow, fake_qe, post_run, tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("al-solvation")))
    cfg = Config(qe_bin_dir=fake_qe, environ_bin_dir=fake_qe)
    job = submit_workflow(solvation_workflow("al"), tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=60) == "done"
    return tmp_path / "wf"


def rows(doc: SolvationDocument) -> dict[str, str]:
    table = doc.table
    return {
        table.item(i, 0).text().strip(): table.item(i, 1).text() for i in range(table.rowCount())
    }


def test_document(qtbot, finished, tmp_path, monkeypatch) -> None:
    data = load_solvation(finished)
    doc = SolvationDocument(data, finished)
    qtbot.addWidget(doc)
    shown = rows(doc)
    assert shown["Work function in vacuum"].startswith("4.19")
    assert "vs SHE" in shown["Potential of zero charge"]
    assert "SCCS" in doc.summary.text()
    assert doc.notes.isHidden()
    target = tmp_path / "out.csv"
    monkeypatch.setattr(doc, "ask_csv_path", lambda: str(target))
    doc.export_button.click()
    qtbot.waitUntil(lambda: "Wrote" in doc.status.text(), timeout=5000)
    assert target.read_text().startswith("run,energy_eV")
    noted = SolvationDocument(dataclasses.replace(data, notes=("Too thin.",)), finished)
    qtbot.addWidget(noted)
    assert noted.notes.text() == "Note: Too thin."


def test_main_window_opens_it(qtbot, finished) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    assert window.workflow_actions["Implicit Solvation (Environ)"].isEnabled()
    window.open_solvation(finished, "Al")
    qtbot.waitUntil(lambda: bool(window.solvation_documents()), timeout=10000)
    (doc,) = window.solvation_documents()
    assert window.tab_title(doc) == "Solvation: Al"
    window.open_solvation(finished, "Al")  # read again, not twice
    qtbot.waitUntil(lambda: window.solvation_documents() not in ([], [doc]), timeout=10000)
    assert len(window.solvation_documents()) == 1


def dialog_for(qtbot, workflow, folder) -> CalculationSetupDialog:
    lib = PseudoLibrary([folder])
    lib.refresh()
    dialog = CalculationSetupDialog(workflow.root.structure, Config(), library=lib)
    qtbot.addWidget(dialog)
    return dialog


def test_dialog(qtbot, solvation_workflow, tmp_path) -> None:
    dialog = dialog_for(qtbot, solvation_workflow("h2o"), tmp_path / "solvation-pseudos")
    assert not dialog.solvent_permittivity.isEnabled()
    dialog.property_checks["solvation"].setChecked(True)
    assert dialog.properties() == ("solvation",)
    assert dialog.solvent_permittivity.isEnabled()
    assert not dialog.solvent_tension.isEnabled()
    assert dialog.post_options().solvent_surface_tension is None
    dialog.solvent_fitted.setChecked(False)
    assert dialog.solvent_tension.isEnabled()
    dialog.solvent_tension.setValue(20.0)
    assert dialog.post_options().solvent_surface_tension == 20.0
    dialog.refresh()
    assert "&ENVIRON" in dialog._step_previews["solvent"].toPlainText()  # environ.in too

    post = PostOptions(
        solvent_model="sccs",
        solvent_permittivity=36.0,
        solvent_surface_tension=28.0,
        solvent_pressure=0.1,
        solvent_relax=True,
    )
    options = dataclasses.replace(dialog.options(), post=post)
    dialog.set_options(options)
    found = dialog.post_options()
    for f in dataclasses.fields(PostOptions):
        if f.name.startswith("solvent_"):
            assert getattr(found, f.name) == getattr(post, f.name), f.name


def test_a_crystal_has_no_surface(qtbot, tmp_path, solvation_workflow) -> None:
    from ase.build import bulk

    from pwgui.core.structure.model import Structure

    workflow = solvation_workflow("al")
    al = Structure.from_ase(bulk("Al", "fcc", a=4.05))
    root = dataclasses.replace(workflow.root, structure=al)
    crystal = dataclasses.replace(workflow, root=root)
    dialog = dialog_for(qtbot, crystal, tmp_path / "solvation-pseudos")
    assert not dialog.property_checks["solvation"].isEnabled()
