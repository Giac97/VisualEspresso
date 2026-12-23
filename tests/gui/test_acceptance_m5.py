# SPDX-License-Identifier: GPL-3.0-or-later
"""M5 acceptance (WP12): from the Si example to Wannier functions whose interpolated bands follow
the DFT bands, through the GUI only.

1. open the Si example and create a project; 2. tick Wannier functions in the setup dialog;
3. Run; 4. the monitor follows the six steps to the end; 5. the finished ``w90`` step opens the
Wannier document: four functions, their spreads and centres, and the interpolated bands against
the DFT bands with the deviation in the frozen window; 6. the project holds the workflow.

The fake programs replay a real run of Wannier90 and QE 7.5 (the ``si-wannier`` fixture). No
text is typed anywhere.
"""

import sys
from pathlib import Path

import pytest

from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.main_window import MainWindow
from tests.gui.test_workflow_runs import monitor_rows

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform == "win32", reason="the fake programs are POSIX scripts"),
]
DATA = Path(__file__).parents[1] / "data"
STEPS = ["scf", "wnscf", "w90pp", "pw2wan", "w90", "wbands"]


def test_from_structure_to_wannier_bands(qtbot, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(DATA / "pseudos"))
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-wannier")))

    window = MainWindow()
    qtbot.addWidget(window)
    (si_action,) = [a for a in window.example_actions if a.text() == "Si (diamond)"]
    si_action.trigger()
    project = window.new_project(tmp_path / "Silicon")
    assert project is not None
    (structure,) = project.list_structures()

    def setup(dialog: CalculationSetupDialog) -> int:
        assert dialog.calc_type.currentData() == "scf"
        dialog.property_checks["wannier"].setChecked(True)
        dialog.w90_mode.setCurrentIndex(dialog.w90_mode.findData("isolated"))  # the replayed run
        dialog.w90_num_wann.setValue(4)  # the synthetic test pseudopotentials list no PP_CHI
        issues = [dialog.issues.item(i).text() for i in range(dialog.issues.count())]
        assert dialog.run_button.isEnabled(), issues
        dialog.run_button.click()
        return dialog.result()

    monkeypatch.setattr(CalculationSetupDialog, "exec", setup)
    window.act_new_calc.trigger()
    (job,) = window.job_manager.jobs
    assert job.is_workflow

    window.jobs.table.selectRow(0)
    window.jobs.monitor_button.click()
    (monitor,) = window.monitor_documents()
    qtbot.waitUntil(lambda: job.finished, timeout=30000)
    assert job.status == "done", job.message
    qtbot.waitUntil(lambda: all(r[2] == "done" for r in monitor_rows(monitor)), timeout=10000)
    assert [r[0] for r in monitor_rows(monitor)] == STEPS

    monitor.step_requested.emit(job, "w90")
    qtbot.waitUntil(lambda: bool(window.wannier_documents()), timeout=10000)
    (doc,) = window.wannier_documents()
    assert "4 Wannier functions" in doc.summary.text()
    assert doc.table.rowCount() == 4
    assert set(doc.band_plot.curves()) == {"Wannier", "DFT"}
    assert "largest deviation" in doc.deviation.text()

    (wf,) = window.project.list_workflows()
    qtbot.waitUntil(lambda: window.project.get_workflow(wf.id).status == "finished")
    steps = window.project.workflow_steps(wf.id)
    assert [(s.step, s.status) for s in steps] == [(name, "finished") for name in STEPS]
    assert window.project.get_workflow(wf.id).structure_id == structure.id
    window.close_project()
