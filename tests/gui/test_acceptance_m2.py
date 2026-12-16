# SPDX-License-Identifier: GPL-3.0-or-later
"""M2 acceptance (WP10): from a structure to its bands and DOS through the GUI only.

1. open the Si example and create a project; 2. tick Band structure, DOS and PDOS in the
setup dialog (an SCF at the default settings); 3. Run; 4. the workflow monitor follows the
steps to the end; 5. the finished bands step opens the band and DOS document with the gap;
6. the project tree holds the workflow with its steps.

The fake programs replay a real QE 7.5 Si workflow (the ``si`` post-processing fixture) step
by step (``PWGUI_FAKE_STEPS``). No text is typed anywhere.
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


def test_from_structure_to_bands_and_dos(qtbot, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(DATA / "pseudos"))
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si")))

    window = MainWindow()
    qtbot.addWidget(window)

    # 1. the Si example, in a new project
    (si_action,) = [a for a in window.example_actions if a.text() == "Si (diamond)"]
    si_action.trigger()
    project = window.new_project(tmp_path / "Silicon")
    assert project is not None
    (structure,) = project.list_structures()

    # 2.-3. tick the properties on the default SCF, then Run
    def setup(dialog: CalculationSetupDialog) -> int:
        assert dialog.calc_type.currentData() == "scf"
        for prop in ("bands", "dos", "pdos"):
            dialog.property_checks[prop].setChecked(True)
        issues = [dialog.issues.item(i).text() for i in range(dialog.issues.count())]
        assert dialog.run_button.isEnabled(), issues
        dialog.run_button.click()
        return dialog.result()

    monkeypatch.setattr(CalculationSetupDialog, "exec", setup)
    window.act_new_calc.trigger()
    (job,) = window.job_manager.jobs
    assert job.is_workflow

    # 4. the monitor, from the Jobs panel, follows every step to the end
    window.jobs.table.selectRow(0)
    window.jobs.monitor_button.click()
    (monitor,) = window.monitor_documents()
    qtbot.waitUntil(lambda: job.finished, timeout=30000)
    assert job.status == "done", job.message
    qtbot.waitUntil(lambda: all(r[2] == "done" for r in monitor_rows(monitor)), timeout=10000)
    rows = monitor_rows(monitor)
    assert [r[0] for r in rows] == ["scf", "bands", "nscf", "dos", "pdos"]
    by_step = {r[0]: r for r in rows}
    assert by_step["bands"][5].startswith("gap 0.574 eV (indirect)")

    # 5. the finished bands step opens the band structure and DOS with the gap
    monitor.step_requested.emit(job, "bands")
    qtbot.waitUntil(lambda: bool(window.electronic_documents()), timeout=10000)
    (doc,) = window.electronic_documents()
    assert "Band gap 0.574 eV (indirect" in doc.summary.text()
    assert doc.bands_plot.title == "Band structure: indirect gap 0.574 eV"
    assert doc.bands_plot.point_labels() == {"edges": ["VBM", "CBM"]}
    assert doc.side_by_side()
    assert doc.dos_plot.curve_names() == ["Total", "Si"]
    assert doc.notes.text() == ""

    # 6. the project holds the workflow under its structure, every step finished
    (wf,) = window.project.list_workflows()
    qtbot.waitUntil(lambda: window.project.get_workflow(wf.id).status == "finished")
    steps = window.project.workflow_steps(wf.id)
    assert [(s.step, s.status) for s in steps] == [
        (name, "finished") for name in ("scf", "bands", "nscf", "dos", "pdos")
    ]
    assert window.project.get_workflow(wf.id).structure_id == structure.id
    window.refresh_project()
    tree = window.explorer.item_texts(window.explorer.structures)
    assert any("workflow, 5 steps" in line for line in tree), tree
    window.close_project()
