# SPDX-License-Identifier: GPL-3.0-or-later
"""Workflows run from the GUI (M2 WP6) with the fake programs: queued, followed step by step,
recorded in the project as their steps finish, and picked up again when the project reopens."""

import sys

import pytest

from pwgui.core.project.store import Project
from pwgui.core.qe.options import CalcOptions, build_pw
from pwgui.core.run.local import RunSpec
from pwgui.core.workflow.recipes import plan_workflow
from pwgui.gui.main_window import MainWindow

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform == "win32", reason="fake programs are POSIX scripts"),
]


@pytest.fixture
def window(qtbot, fake_qe, monkeypatch):
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    w = MainWindow()
    w.config = w.config.with_value("qe.bin_dir", str(fake_qe))
    qtbot.addWidget(w)
    yield w
    w.job_manager.stop_all()
    w.close_project()


def si_workflow(window, properties=("bands", "dos")):
    doc = window.open_example("Si (diamond)")
    library = window.pseudo_library()
    calc = build_pw(doc.structure, {"Si": library.choose("Si")}, CalcOptions())
    return plan_workflow(calc, properties)


def test_workflow_recorded_step_by_step_in_the_project(qtbot, window, tmp_path) -> None:
    workflow = si_workflow(window)
    window.new_project(tmp_path / "Study")
    job = window.submit_workflow(workflow, RunSpec(), "Si props")
    project = window.project
    (record,) = project.list_workflows()
    assert job.workdir == project.workflow_dir(record.id)
    assert job.project_workflow == (project.root, record.id)
    qtbot.waitUntil(lambda: job.finished, timeout=30000)
    assert job.status == "done", job.message
    assert job.message == "4 of 4 steps finished"
    assert job.steps == dict.fromkeys(["scf", "bands", "nscf", "dos"], "done")
    qtbot.waitUntil(lambda: project.get_workflow(record.id).status == "finished", timeout=5000)
    steps = {c.step: c for c in project.workflow_steps(record.id)}
    assert {s: c.status for s, c in steps.items()} == dict.fromkeys(steps, "finished")
    assert steps["scf"].energy_ev is not None
    # the fake dos.x writes a dummy file: its analysis is a note, not a failure
    assert "analysis_error" in steps["dos"].results
    assert job.check is None  # taken by the main window


def test_session_workflow_runs_in_the_runs_directory(qtbot, window) -> None:
    job = window.submit_workflow(si_workflow(window, ["charge_density"]), RunSpec(), "Si rho")
    assert job.project_workflow is None
    qtbot.waitUntil(lambda: job.finished, timeout=30000)
    assert job.status == "done", job.message
    assert (job.workdir / "steps" / "density" / "pp.out").exists()


def test_failed_step_is_reported(qtbot, window, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "bands")
    window.new_project(tmp_path / "Study")
    job = window.submit_workflow(si_workflow(window), RunSpec(), "Si props")
    qtbot.waitUntil(lambda: job.finished, timeout=30000)
    assert job.status == "failed"
    assert job.message.startswith("step bands: failed")
    (record,) = window.project.list_workflows()
    qtbot.waitUntil(lambda: window.project.get_workflow(record.id).status == "failed", timeout=5000)
    steps = {c.step: c.status for c in window.project.workflow_steps(record.id)}
    assert steps["bands"] == "failed"
    assert steps["scf"] == "finished"


def test_cancelled_workflow(qtbot, window, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_HOLD", "bands")
    window.new_project(tmp_path / "Study")
    job = window.submit_workflow(si_workflow(window), RunSpec(), "Si props")
    qtbot.waitUntil(lambda: job.step == "bands", timeout=15000)
    assert job.message == "step 2 of 4: bands (pw.x)"
    window.job_manager.stop(job)
    qtbot.waitUntil(lambda: job.finished, timeout=15000)
    assert job.status == "cancelled"
    (record,) = window.project.list_workflows()
    qtbot.waitUntil(
        lambda: window.project.get_workflow(record.id).status == "cancelled", timeout=5000
    )


def test_running_workflow_is_picked_up_when_the_project_reopens(
    qtbot, window, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("PWGUI_FAKE_HOLD", "bands")
    window.new_project(tmp_path / "Study")
    first = window.submit_workflow(si_workflow(window), RunSpec(), "Si props")
    qtbot.waitUntil(lambda: first.step == "bands", timeout=15000)
    root = window.project.root
    (record,) = window.project.list_workflows()
    window.job_manager.shutdown()  # as if the window had closed with the workflow running
    window.close_project()
    window.job_manager = type(window.job_manager)(window.config, window)
    window.job_manager.job_changed.connect(window._record_job)
    window.open_project(root)
    qtbot.waitUntil(lambda: bool(window.job_manager.jobs), timeout=10000)
    (adopted,) = window.job_manager.jobs
    assert adopted.project_workflow == (root, record.id)
    assert "scf" in adopted.known_steps  # recorded on reopening
    steps = {c.step: c.status for c in window.project.workflow_steps(record.id)}
    assert steps["scf"] == "finished"
    window.job_manager.stop(adopted)
    qtbot.waitUntil(lambda: adopted.finished, timeout=15000)
    qtbot.waitUntil(
        lambda: window.project.get_workflow(record.id).status == "cancelled", timeout=5000
    )
    with Project.open(root) as p:
        assert p.get_workflow(record.id).status == "cancelled"


def test_workflow_menu_opens_the_setup_on_properties(window, monkeypatch) -> None:
    from PySide6.QtWidgets import QDialog

    from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog

    opened = []

    def fake_exec(dialog) -> int:
        opened.append((dialog.properties(), dialog.nav.currentItem().text()))
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(CalculationSetupDialog, "exec", fake_exec)
    window.open_example("Si (diamond)")
    assert set(window.workflow_actions) == {
        "Band Structure",
        "DOS / PDOS",
        "Charge Density / ELF",
        "Work Function",
    }
    window.workflow_actions["DOS / PDOS"].trigger()
    window.workflow_actions["Band Structure"].trigger()
    assert opened == [(("dos", "pdos"), "Properties"), (("bands",), "Properties")]
