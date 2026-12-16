# SPDX-License-Identifier: GPL-3.0-or-later
"""M3 acceptance (WP9): from a database search to a slab's two work functions, GUI only.

1. search Materials Project for Pt (elements from the periodic table) and import mp-126 into
a new project; 2. cut a Pt(111) slab, 3 layers; 3. put O in the fcc hollow; 4. tick Work
function in the setup dialog: the dipole correction turns on by itself; 5. Run; 6. the
potential step opens the work-function plot with one value per surface; 7. the project keeps
every structure as a child of the one before, back to the database entry.

The search answers are recorded ones (``tests/data/optimade``), and the fake programs replay a
real QE 7.5 run of this slab (the ``pt-o-slab`` fixture). No text is typed anywhere.
"""

import sys
from pathlib import Path

import pytest
from PySide6.QtWidgets import QDialog

from pwgui.core.structure import optimade
from pwgui.gui.dialogs.builders import AdsorbateDialog, SlabDialog
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.dialogs.database_search import ElementPicker
from pwgui.gui.main_window import MainWindow
from tests.gui.test_workflow_runs import monitor_rows
from tests.unit.structure.test_optimade import Fake, recorded

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform == "win32", reason="the fake programs are POSIX scripts"),
]
DATA = Path(__file__).parents[1] / "data"


def test_from_a_database_to_two_work_functions(
    qtbot, fake_qe, post_run, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(DATA / "pseudos_pt_o"))
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("pt-o-slab")))
    fake = Fake(mp=recorded("mp_pt"), alexandria=recorded("alexandria_pt"), cod=recorded("cod_pt"))
    monkeypatch.setattr(optimade, "_download", fake)
    monkeypatch.setattr(MainWindow, "ask_save_structures", lambda self, docs: "discard")

    window = MainWindow()
    qtbot.addWidget(window)
    project = window.new_project(tmp_path / "Platinum")
    assert project is not None

    # 1. search Materials Project for elemental Pt and import mp-126
    search = window.open_database_search()
    for key, box in search.provider_checks.items():
        box.setChecked(key == "mp")

    def pick_pt(picker: ElementPicker) -> QDialog.DialogCode:
        picker.buttons["Pt"].click()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ElementPicker, "exec", pick_pt)
    search.pick_button.click()
    search.nelements_max.setValue(1)
    assert search.search_button.isEnabled()
    search.search_button.click()
    qtbot.waitUntil(lambda: not search.searching(), timeout=10000)
    assert [url.split("/")[2] for url in fake.urls] == ["optimade.materialsproject.org"]
    assert search.select("mp", "mp-126")
    qtbot.waitUntil(search.import_button.isEnabled, timeout=10000)
    assert "Fm-3m (#225) cubic" in search.info.text()
    search.import_button.click()
    search.close()
    bulk = window.current_structure().structure
    assert bulk.provenance["id"] == "mp-126"

    # 2. a Pt(111) slab, 3 layers (the fixture's vacuum)
    def cut(dialog: SlabDialog) -> QDialog.DialogCode:
        assert dialog.miller.text() == "111"  # the default
        dialog.layers.setValue(3)
        dialog.vacuum.setValue(14.0)
        dialog.build_button.click()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(SlabDialog, "exec", cut)
    window.build_actions["slab"].trigger()
    slab = window.current_structure().structure
    assert slab.label == "Pt(111), 3 layers"

    # 3. O in the fcc hollow
    def adsorb(dialog: AdsorbateDialog) -> QDialog.DialogCode:
        dialog.select_site("hollow (fcc)")
        dialog.build_button.click()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(AdsorbateDialog, "exec", adsorb)
    window.build_actions["adsorbate"].trigger()
    with_o = window.current_structure().structure
    assert with_o.formula == "OPt3"

    # 4.-5. the work function, with the dipole correction Auto turns on; Run
    def setup(dialog: CalculationSetupDialog) -> int:
        assert dialog.dipole.currentData() == "auto"
        dialog.property_checks["work_function"].setChecked(True)
        dialog.refresh()
        assert dialog.dipole_note.text().startswith("On: the two surfaces differ.")
        parameters = dialog.parameters()
        assert parameters["control"]["dipfield"] is True
        assert parameters["system"]["eamp"] == 0.0
        issues = [dialog.issues.item(i).text() for i in range(dialog.issues.count())]
        assert dialog.run_button.isEnabled(), issues
        dialog.run_button.click()
        return dialog.result()

    monkeypatch.setattr(CalculationSetupDialog, "exec", setup)
    window.act_new_calc.trigger()
    (job,) = window.job_manager.jobs
    window.jobs.table.selectRow(0)
    window.jobs.monitor_button.click()
    (monitor,) = window.monitor_documents()
    qtbot.waitUntil(lambda: job.finished, timeout=30000)
    assert job.status == "done", job.message
    qtbot.waitUntil(lambda: all(r[2] == "done" for r in monitor_rows(monitor)), timeout=10000)
    by_step = {r[0]: r for r in monitor_rows(monitor)}
    assert list(by_step) == ["scf", "potential"]
    assert by_step["potential"][5] == "work function 6.073 eV (top), 5.769 eV (bottom)"

    # 6. the potential step: the plot with both surfaces' work functions
    monitor.step_requested.emit(job, "potential")
    qtbot.waitUntil(lambda: bool(window.volume_documents()), timeout=10000)
    (doc,) = window.volume_documents()
    qtbot.waitUntil(lambda: doc.profile is not None, timeout=10000)
    assert doc.tabs.currentIndex() == doc.wf_index
    top, bottom = doc.profile.sides
    assert top.work_function_ev == pytest.approx(6.073, abs=1e-3)
    assert bottom.work_function_ev == pytest.approx(5.769, abs=1e-3)
    assert doc.wf_plot.title == "Work function Φ = 6.073 eV (top), 5.769 eV (bottom)"
    assert "dipole" in doc.wf_plot.regions()

    # 7. every structure is a child of the one before, back to the database entry
    records = {r.id: r for r in window.project.list_structures()}
    assert records[with_o.id].parent_id == slab.id
    assert records[slab.id].parent_id == bulk.id
    assert records[bulk.id].parent_id is None
    stored = window.project.get_structure(bulk.id)
    assert stored.provenance["source"] == "optimade"
    assert stored.provenance["url"].startswith("https://optimade.materialsproject.org/")
    (wf,) = window.project.list_workflows()
    assert window.project.get_workflow(wf.id).structure_id == with_o.id
    doc.dispose()
    window.close_project()
