# SPDX-License-Identifier: GPL-3.0-or-later
"""Workflows run from the GUI (M2 WP6) with the fake programs: queued, followed step by step,
recorded in the project as their steps finish, and picked up again when the project reopens."""

import sys

import numpy as np
import pytest

from pwgui.core.project.store import Project
from pwgui.core.qe.electronic import BandStructure
from pwgui.core.qe.options import CalcOptions, build_pw
from pwgui.core.run.local import RunSpec, attach
from pwgui.core.workflow.electronic_data import ElectronicData
from pwgui.core.workflow.flow import Flow, FlowStep, plan_flow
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


def test_resume_from_the_jobs_panel_and_the_project_tree(
    qtbot, window, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("PWGUI_FAKE_HOLD", "bands")
    window.new_project(tmp_path / "Study")
    job = window.submit_workflow(si_workflow(window), RunSpec(), "Si props")
    qtbot.waitUntil(lambda: job.step == "bands", timeout=15000)
    assert not window.jobs.resume_button.isEnabled()
    window.job_manager.stop(job)
    (record,) = window.project.list_workflows()
    project = window.project
    qtbot.waitUntil(lambda: project.get_workflow(record.id).status == "cancelled", timeout=15000)
    assert window.jobs.resume_button.isEnabled()

    window.jobs.resume_button.click()  # still held: stop it a second time
    qtbot.waitUntil(lambda: len(window.job_manager.jobs) == 2, timeout=10000)
    second = window.job_manager.jobs[-1]
    statuses = {c.step: c.status for c in project.workflow_steps(record.id)}
    assert statuses["scf"] == "finished"  # kept
    assert statuses["nscf"] == "queued"
    assert project.get_workflow(record.id).status == "running"
    qtbot.waitUntil(lambda: second.step == "bands", timeout=15000)
    window.job_manager.stop(second)
    qtbot.waitUntil(lambda: project.get_workflow(record.id).status == "cancelled", timeout=15000)

    monkeypatch.delenv("PWGUI_FAKE_HOLD")
    menu = window.explorer.workflow_menu(record.id)
    next(a for a in menu.actions() if a.text() == "Resume").trigger()
    qtbot.waitUntil(lambda: len(window.job_manager.jobs) == 3, timeout=10000)
    third = window.job_manager.jobs[-1]
    qtbot.waitUntil(lambda: third.finished, timeout=30000)
    assert third.status == "done", third.message
    qtbot.waitUntil(lambda: project.get_workflow(record.id).status == "finished", timeout=5000)
    assert {c.status for c in project.workflow_steps(record.id)} == {"finished"}
    menu = window.explorer.workflow_menu(record.id)
    assert "Resume" not in [a.text() for a in menu.actions()]
    assert not window.jobs.resume_button.isEnabled()


def test_the_message_says_how_far_ph_got(qtbot, window, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_HOLD", "ph.x")
    doc = window.open_example("Si (diamond)")
    pseudos = {"Si": window.pseudo_library().choose("Si")}
    calc = build_pw(doc.structure, pseudos, CalcOptions(occupations="fixed"))
    job = window.submit_workflow(plan_workflow(calc, ["phonons"]), RunSpec(), "Si ph")
    text = "step 2 of 5: ph (ph.x), q-point 1 of 3, representation 2 of 2"
    qtbot.waitUntil(lambda: job.message == text, timeout=15000)
    # the monitor draws ph.x's convergence instead of the SCF's, in a plot and a table
    monitor = window.open_monitor(job)
    qtbot.waitUntil(lambda: "residue" in monitor.step_plots, timeout=5000)
    xs, ys = monitor.step_plots["residue"].series()
    assert len(xs) == len(ys) == monitor.series_table.rowCount() > 0
    assert monitor.step_plots["residue"].isVisibleTo(monitor)
    assert not monitor.plot_area.isVisibleTo(monitor)
    assert monitor.bar.isVisibleTo(monitor)
    assert monitor.bar.value() == round(1000 / 6)  # half of the first of three q-points
    assert monitor_rows(monitor)[1][5].startswith("q-point 1 of 3, representation 2 of 2")
    monitor.pick_step("scf")
    assert not monitor.step_plots["residue"].isVisibleTo(monitor)
    window.job_manager.stop(job)
    qtbot.waitUntil(lambda: job.finished, timeout=15000)
    assert not monitor.bar.isVisibleTo(monitor)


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
        "Hubbard U (hp.x)",
        "Wannier Functions",
        "Optical Spectra (epsilon.x)",
        "Molecular Absorption (TDDFPT)",
        "Electron Energy Loss (TDDFPT)",
        "Bader Charges",
        "Transport (BoltzTraP2)",
        "Fermi Surface",
        "Phonons (DFPT)",
        "Molecular Vibrations (DFPT)",
        "Quasiparticle Bands (GW)",
        "Absorption with Excitons (BSE)",
        "Carrier Mobility (EPW)",
        "Superconductivity (EPW)",
        "Implicit Solvation (Environ)",
    }
    window.workflow_actions["DOS / PDOS"].trigger()
    window.workflow_actions["Band Structure"].trigger()
    assert opened == [(("dos", "pdos"), "Properties"), (("bands",), "Properties")]


def monitor_rows(monitor) -> list[list[str]]:
    table = monitor.workflow_table
    return [
        [table.item(r, c).text() for c in range(table.columnCount())]
        for r in range(table.rowCount())
    ]


def test_monitor_follows_the_steps(qtbot, window, tmp_path, monkeypatch) -> None:
    """M2 WP7: the monitor of a running workflow lists its steps with their state, times and
    outcome, shows every step's output under a header, plots the latest pw.x step, and Stop
    cancels the workflow. A running step opens its workflow's monitor."""
    from pwgui.gui.documents.monitor import MonitorDocument
    from pwgui.gui.jobs import step_header

    monkeypatch.setenv("PWGUI_FAKE_HOLD", "dos.x")
    window.new_project(tmp_path / "Study")
    job = window.submit_workflow(si_workflow(window), RunSpec(), "Si props")
    (record,) = window.project.list_workflows()
    qtbot.waitUntil(lambda: job.step == "dos" and "nscf" in job.step_messages, timeout=20000)
    window.open_project_workflow(record.id)
    monitor = window.documents.currentWidget()
    assert isinstance(monitor, MonitorDocument)
    assert monitor.job is job
    assert window.documents.tabText(window.documents.currentIndex()) == "Monitor: Si props"
    assert monitor.workflow_table.isVisibleTo(monitor)
    rows = monitor_rows(monitor)
    assert [r[:3] for r in rows] == [
        ["scf", "pw.x", "done"],
        ["bands", "pw.x", "done"],
        ["nscf", "pw.x", "done"],
        ["dos", "dos.x", "running"],
    ]
    assert rows[0][5].startswith("E = ")
    assert all(r[3] and r[4] for r in rows)  # started, elapsed (also while running)
    assert "step 4 of 4: dos (dos.x)" in monitor.detail.text()
    assert "nscf" not in monitor.detail.text()  # its header describes the running step
    assert not monitor.plot_area.isVisibleTo(monitor)  # an nscf run has no SCF to plot
    assert job.progress_step == "nscf"
    assert job.targets is not None
    assert job.targets.calculation == "nscf"
    # one output tab per step that started, on the running one until the user picks another
    tabs = monitor.step_tabs
    assert [tabs.tabText(i) for i in range(tabs.count())] == ["scf", "bands", "nscf", "dos"]
    assert "JOB DONE." in monitor.step_outputs["scf"].toPlainText()
    assert monitor.shown_step() == "dos"
    monitor.pick_step("scf")
    assert tabs.currentWidget() is monitor.step_outputs["scf"]
    assert monitor.shown_step() == "scf"
    monitor.pick_step("dos")
    assert tabs.currentWidget() is monitor.step_outputs["dos"]
    # the jobs panel shows every step's output in turn
    output = "\n".join(job.output)
    for name, program in (("scf", "pw.x"), ("bands", "pw.x"), ("nscf", "pw.x"), ("dos", "dos.x")):
        assert step_header(name, program) in output
    assert output.index(step_header("scf", "pw.x")) < output.index(step_header("dos", "dos.x"))
    assert not monitor.results_button.isVisibleTo(monitor)
    assert "workflow" in monitor.stop_button.toolTip()

    dos = next(c for c in window.project.workflow_steps(record.id) if c.step == "dos")
    window.documents.setCurrentIndex(0)
    window.open_project_calculation(dos.id)  # running: its workflow's monitor
    assert window.documents.currentWidget() is monitor

    monitor.stop_button.click()
    qtbot.waitUntil(lambda: job.finished, timeout=15000)
    assert job.status == "cancelled"
    assert monitor_rows(monitor)[3][2] == "cancelled"
    qtbot.waitUntil(
        lambda: window.project.get_workflow(record.id).status == "cancelled", timeout=5000
    )
    monitor.step_requested.emit(job, "scf")  # a double-click on a step: its results
    assert window.results_documents()
    assert window.results_documents()[-1].source.project_calc[1] == next(
        c.id for c in window.project.workflow_steps(record.id) if c.step == "scf"
    )


def test_finished_workflow_opens_from_its_directory(qtbot, window, tmp_path) -> None:
    """A workflow that no job of this window follows (it finished before the project was
    reopened) opens as a monitor read from its directory, with the recorded outcomes."""
    from pwgui.gui.documents.monitor import MonitorDocument

    window.new_project(tmp_path / "Study")
    job = window.submit_workflow(si_workflow(window), RunSpec(), "Si props")
    (record,) = window.project.list_workflows()
    qtbot.waitUntil(lambda: job.finished, timeout=30000)
    qtbot.waitUntil(
        lambda: window.project.get_workflow(record.id).status == "finished", timeout=5000
    )
    window.job_manager.jobs.clear()  # as after reopening the project
    window.open_project_workflow(record.id)
    qtbot.waitUntil(lambda: bool(window.monitor_documents()), timeout=10000)
    (monitor,) = window.monitor_documents()
    assert isinstance(monitor, MonitorDocument)
    assert window.documents.tabText(window.documents.indexOf(monitor)) == "Workflow: Si props"
    assert monitor.job.status == "done"
    assert monitor.job.project_workflow == (window.project.root, record.id)
    rows = monitor_rows(monitor)
    assert [r[2] for r in rows] == ["done"] * 4
    assert rows[0][5].startswith("E = ")
    assert rows[3][5].startswith("analysis failed")  # the fake dos.x writes no real DOS
    assert "JOB DONE." in monitor.step_outputs["bands"].toPlainText()
    assert not monitor.stop_button.isEnabled()
    window.open_project_workflow(record.id)  # the same tab again
    assert len(window.monitor_documents()) == 1


def test_session_step_points_at_its_folder(qtbot, window) -> None:
    job = window.submit_workflow(si_workflow(window, ["charge_density"]), RunSpec(), "Si rho")
    qtbot.waitUntil(lambda: job.finished, timeout=30000)
    monitor = window.open_monitor(job)
    assert [r[0] for r in monitor_rows(monitor)] == ["scf", "density"]
    rows = monitor_rows(monitor)
    assert rows[0][5].startswith("E = ")
    assert rows[1][5].startswith("analysis failed")  # the fake pp.x writes no real cube
    monitor.step_requested.emit(job, "scf")
    assert str(job.workdir / "steps" / "scf") in window.statusBar().currentMessage()
    # a finished pp.x step opens the volumetric document, which says why it shows nothing
    monitor.step_requested.emit(job, "density")
    qtbot.waitUntil(lambda: bool(window.volume_documents()), timeout=10000)
    (doc,) = window.volume_documents()
    qtbot.waitUntil(lambda: doc.info.text().startswith("Error: cannot read"), timeout=10000)
    assert doc.volume is None


def test_the_calculations_of_a_flow_open_their_own_bands(qtbot, window, monkeypatch) -> None:
    doc = window.open_example("Si (diamond)")
    flow = Flow(
        "two",
        (
            FlowStep("a", "scf"),
            FlowStep("a-bands", "bands", "a"),
            FlowStep("b", "scf", "a", {"precision": "low"}),
            FlowStep("b-bands", "bands", "b"),
        ),
    )
    library = window.pseudo_library()
    workflow = plan_flow(flow, doc.structure, {"Si": library.choose("Si")})
    job = window.submit_workflow(workflow, RunSpec(), "two")
    qtbot.waitUntil(lambda: job.finished, timeout=30000)
    assert job.status == "done", job.message
    line = np.linspace(0, 1, 5)
    bands = BandStructure(
        np.array([[[-1 - x, 1 + x] for x in line]]),
        np.outer(line, [1, 0, 0]),
        line,
        ((0.0, "G"), (1.0, "X")),
        0.0,
        2,
    )
    asked = []

    def load(workdir, name, step=None):
        asked.append(step)
        source = step.split("-")[0] if step else "a"
        return ElectronicData(name, bands=bands, calculation=source)

    monkeypatch.setattr("pwgui.gui.main_window.load_electronic", load)
    for step, count in (("a-bands", 1), ("b-bands", 2), ("a-bands", 2)):
        window.open_workflow_step(job, step)
        qtbot.waitUntil(lambda n=count: len(window.electronic_documents()) == n, timeout=5000)
        want = step.split("-")[0]
        qtbot.waitUntil(
            lambda w=want: window.documents.currentWidget().data.calculation == w, timeout=5000
        )
    assert asked == ["a-bands", "b-bands", "a-bands"]
    titles = [window.tab_title(d) for d in window.electronic_documents()]
    assert "Bands & DOS: two · b" in titles


def test_retrying_a_flow_says_why_not(qtbot, window, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "relax")
    doc = window.open_example("Si (diamond)")
    flow = Flow("two", (FlowStep("a", "scf"), FlowStep("b", "relax", "a")))
    library = window.pseudo_library()
    workflow = plan_flow(flow, doc.structure, {"Si": library.choose("Si")})
    job = window.submit_workflow(workflow, RunSpec(), "two")
    qtbot.waitUntil(lambda: job.finished, timeout=30000)
    window._retry_workflow(attach(job.workdir), "two", (True, True, True), None)
    qtbot.waitUntil(lambda: "custom flow" in window.statusBar().currentMessage(), timeout=5000)
    assert job.workdir not in window._resuming  # resuming it is still possible
