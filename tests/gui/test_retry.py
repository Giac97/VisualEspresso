# SPDX-License-Identifier: GPL-3.0-or-later
"""Retry with Changes… (M6 WP11): the setup dialog on a stopped workflow, and running it again."""

import json
import sys

import pytest

from pwgui.core.qe.options import CalcOptions, build_pw
from pwgui.core.qe.pw_out import Diagnosis
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import submit_workflow
from pwgui.core.workflow.recipes import plan_from_options
from pwgui.gui import main_window
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.main_window import MainWindow

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform == "win32", reason="fake programs are POSIX scripts"),
]
NOT_CONVERGED = Diagnosis("scf.not_converged", "The SCF did not converge.", "Lower the mixing.")


@pytest.fixture
def window(qtbot, fake_qe, monkeypatch):
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    w = MainWindow()
    w.config = w.config.with_value("qe.bin_dir", str(fake_qe))
    qtbot.addWidget(w)
    yield w
    w.job_manager.stop_all()
    w.close_project()


def si_workflow(window, *properties, **options):
    doc = window.open_example("Si (diamond)")
    chosen = CalcOptions(occupations="fixed", properties=properties, **options)
    pseudos = {"Si": window.pseudo_library().choose("Si")}
    return plan_from_options(build_pw(doc.structure, pseudos, chosen), chosen, "Si props")


@pytest.fixture
def failed(window, tmp_path, monkeypatch):
    """A workflow whose nscf step failed."""
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "nscf")
    job = submit_workflow(
        si_workflow(window, "bands", "dos"), tmp_path / "wf", window.config, RunSpec(nprocs=1)
    )
    assert job.wait(timeout_s=30) == "failed"
    monkeypatch.delenv("PWGUI_FAKE_FAIL")
    return job


def retry_dialog(qtbot, window, job, found=()):
    workflow = job.workflow()
    dialog = CalculationSetupDialog(
        workflow.root.structure, window.config, window, library=window.pseudo_library()
    )
    qtbot.addWidget(dialog)
    dialog.set_retry(job, workflow, found)
    return dialog


def test_the_dialog_says_what_is_kept(qtbot, window, failed) -> None:
    dialog = retry_dialog(qtbot, window, failed)
    assert dialog.properties() == ("bands", "dos")
    assert dialog.retry_plan.changes == ()
    assert dialog.retry_plan.kept == ("scf", "bands")
    assert dialog.run_button.text() == "Retry"
    assert dialog.run_button.isEnabled()
    assert dialog.export_button.isHidden()
    assert not dialog.target.isEnabled()

    dialog.nscf_kspacing.setValue(0.2)
    dialog.refresh()
    assert "nscf_kspacing: default → 0.2" in dialog.retry_note.text()
    assert "Run again: nscf, dos" in dialog.retry_note.text()
    dialog.mixing_beta.setValue(0.3)
    dialog.refresh()
    assert dialog.retry_plan.kept == ()

    dialog.set_calculation_type("relax")
    dialog.refresh()
    assert dialog.retry_plan is None
    assert "keeps the type" in dialog.retry_note.text()
    assert not dialog.run_button.isEnabled()


def test_the_diagnosis_is_filled_in(qtbot, window, failed) -> None:
    dialog = retry_dialog(qtbot, window, failed, [("scf", NOT_CONVERGED)])
    assert dialog.mixing_beta.value() == pytest.approx(0.3)
    assert dialog.maxstep.value() == 200
    assert "scf failed: The SCF did not converge." in dialog.origin.text()
    assert "Filled in: The SCF did not converge: mixing β 0.3" in dialog.origin.text()
    assert "electrons.mixing_beta: default → 0.3" in dialog.retry_note.text()
    phonon = Diagnosis("phonon.not_converged", "ph.x did not converge.", "")
    dialog = retry_dialog(qtbot, window, failed, [("ph", phonon)])
    assert dialog.ph_mixing.value() == pytest.approx(0.3)
    assert dialog.post_options().phonon_mixing == pytest.approx(0.3)
    # nothing is filled in where no setting helps: the suggestion is shown instead
    other = Diagnosis("run.pw_error", "pw.x stopped.", "Read pw.out.")
    dialog = retry_dialog(qtbot, window, failed, [("nscf", other)])
    assert dialog.retry_plan.changes == ()
    assert "Read pw.out." in dialog.origin.text()


def test_a_finished_workflow_needs_a_change(qtbot, window, tmp_path) -> None:
    job = submit_workflow(si_workflow(window, "bands"), tmp_path / "done", window.config, RunSpec())
    assert job.wait(timeout_s=30) == "done"
    dialog = retry_dialog(qtbot, window, job)
    assert not dialog.run_button.isEnabled()
    assert "change one first" in dialog.run_button.toolTip()
    dialog.path_density.setValue(5.0)
    dialog.refresh()
    assert dialog.run_button.isEnabled()
    assert dialog.retry_plan.again == ("bands",)


def test_retry_from_the_panel_and_the_project_tree(qtbot, window, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "nscf")
    window.new_project(tmp_path / "Study")
    job = window.submit_workflow(si_workflow(window, "bands", "dos"), RunSpec(), "Si props")
    assert not window.jobs.retry_button.isEnabled()
    project = window.project
    (record,) = project.list_workflows()
    qtbot.waitUntil(lambda: project.get_workflow(record.id).status == "failed", timeout=20000)
    assert job.finished

    dialogs = []

    def closed(dialog) -> int:
        dialogs.append(dialog)
        return CalculationSetupDialog.DialogCode.Rejected

    monkeypatch.setattr(CalculationSetupDialog, "exec", closed)
    before = (job.workdir / "job.json").read_text()
    window.jobs.retry_button.click()
    qtbot.waitUntil(lambda: len(dialogs) == 1, timeout=10000)
    assert "nscf failed" in dialogs[0].origin.text()
    assert (job.workdir / "job.json").read_text() == before
    assert len(window.job_manager.jobs) == 1

    def accepted(dialog) -> int:
        dialog.nscf_kspacing.setValue(0.2)
        dialog.run_button.click()
        assert dialog.workflow_request is not None
        return CalculationSetupDialog.DialogCode.Accepted

    monkeypatch.setattr(CalculationSetupDialog, "exec", accepted)
    monkeypatch.delenv("PWGUI_FAKE_FAIL")
    menu = window.explorer.workflow_menu(record.id)
    qtbot.waitUntil(lambda: not window._resuming, timeout=5000)
    next(a for a in menu.actions() if a.text() == "Retry with Changes…").trigger()
    qtbot.waitUntil(lambda: len(window.job_manager.jobs) == 2, timeout=10000)
    again = window.job_manager.jobs[-1]
    qtbot.waitUntil(lambda: again.finished, timeout=30000)
    assert again.status == "done", again.message
    qtbot.waitUntil(lambda: project.get_workflow(record.id).status == "finished", timeout=5000)
    assert {c.status for c in project.workflow_steps(record.id)} == {"finished"}
    (retry,) = project.get_workflow(record.id).job["retries"]
    assert retry["changes"] == ["nscf_kspacing: default → 0.2"]
    assert retry["kept"] == ["scf", "bands"]
    assert "retries" in json.loads((job.workdir / "job.json").read_text())
    assert not window.jobs.retry_button.isEnabled()


def test_a_failed_retry_is_reported(qtbot, window, failed, monkeypatch) -> None:
    def refuse(*_args):
        raise main_window.PwguiError("no launcher")

    monkeypatch.setattr(main_window, "retry_job", refuse)
    monkeypatch.setattr(
        CalculationSetupDialog,
        "exec",
        lambda d: (d.run_button.click(), CalculationSetupDialog.DialogCode.Accepted)[1],
    )
    window._retry_workflow(failed, "Si props", (True, True, True), None)
    qtbot.waitUntil(
        lambda: "cannot retry: no launcher" in window.statusBar().currentMessage(), timeout=10000
    )
    assert window.job_manager.jobs == []
    assert not window._resuming
