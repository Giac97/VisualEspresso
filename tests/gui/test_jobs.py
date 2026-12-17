# SPDX-License-Identifier: GPL-3.0-or-later
"""Running jobs from the GUI, with the fake pw.x from tests/conftest.py (no QE needed)."""

import logging
import sys

import pytest
from ase.build import bulk
from PySide6.QtWidgets import QMessageBox

from pwgui.config import Config, default_runs_dir
from pwgui.core.structure.model import Structure
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.jobs import JobManager, work_directory
from pwgui.gui.main_window import MainWindow
from pwgui.gui.widgets.jobs_panel import JobsPanel

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform == "win32", reason="fake pw.x is a POSIX script"),
]


@pytest.fixture
def fake_env(fake_qe, monkeypatch):
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    return fake_qe


def si() -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si diamond")


@pytest.fixture
def dialog(qtbot, fake_env):
    d = CalculationSetupDialog(si(), Config.load())
    qtbot.addWidget(d)
    d.refresh()
    return d


def wait_finished(qtbot, job, timeout=15000) -> None:
    qtbot.waitUntil(lambda: job.finished, timeout=timeout)


# ------------------------------------------------------------------ dialog
def test_run_button_enabled_when_runnable(dialog) -> None:
    assert dialog.run_button.isEnabled(), dialog.run_button.toolTip()
    dialog.run_button.click()
    assert dialog.result() == CalculationSetupDialog.DialogCode.Accepted
    calc, spec = dialog.run_request
    assert calc.to_text() == dialog.preview.toPlainText()
    assert spec.nprocs == dialog.nprocs.value()


def test_run_button_disabled_with_reason(dialog) -> None:
    dialog.ecutrho.setValue(20)  # error: ecutrho < 4 × ecutwfc
    dialog.refresh()
    assert not dialog.run_button.isEnabled()
    assert "Fix the errors" in dialog.run_button.toolTip()
    dialog.ecutrho.setValue(400)
    dialog.target.setCurrentIndex(dialog.target.findData("export"))
    dialog.refresh()
    assert "export only" in dialog.run_button.toolTip()


def test_run_button_disabled_without_pw_x(qtbot) -> None:
    d = CalculationSetupDialog(si(), Config.load())  # default test env: empty QE bin dir
    qtbot.addWidget(d)
    d.refresh()
    assert not d.run_button.isEnabled()
    assert "pw.x not found" in d.run_button.toolTip()
    assert "Export a deck" in d.run_button.toolTip()


def test_run_spec_pools(dialog) -> None:
    dialog.nprocs.setMaximum(8)
    dialog.nprocs.setValue(4)
    dialog.npool.setValue(2)
    dialog.threads.setValue(1)
    spec = dialog.run_spec()
    assert (spec.nprocs, spec.npool, spec.omp_threads) == (4, 2, 1)
    dialog.npool.setValue(1)
    assert dialog.run_spec().npool is None


# ------------------------------------------------------------------ job manager + panel
def test_job_runs_and_reports_results(qtbot, fake_env, dialog, tmp_path, caplog) -> None:
    manager = JobManager(Config.load())
    panel = JobsPanel(None, manager)
    qtbot.addWidget(panel)
    calc = dialog.calculation()
    with caplog.at_level(logging.INFO, logger="pwgui.jobs"):
        job = manager.submit(calc, dialog.run_spec(), "Si diamond", tmp_path / "w")
        wait_finished(qtbot, job)
    assert job.status == "done", job.message
    assert job.results is not None
    assert job.results.homo_ev == pytest.approx(6.2089, abs=1e-4)
    assert job.message.startswith("E = -1271.46962")
    assert panel.model.item(0, 1).text() == "Done"
    assert panel.model.item(0, 2).text() == job.message
    assert panel.selected_job() is job
    assert "JOB DONE." in panel.output.toPlainText()
    assert "# HOMO" in panel.output.toPlainText()
    assert panel.open_button.isEnabled()
    assert not panel.stop_button.isEnabled()
    assert any("Total energy" in r.getMessage() for r in caplog.records)


def test_jobs_run_one_at_a_time_and_stop(qtbot, fake_env, dialog, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE", "sleep")
    manager = JobManager(Config.load())
    panel = JobsPanel(None, manager)
    qtbot.addWidget(panel)
    calc, spec = dialog.calculation(), dialog.run_spec()
    first = manager.submit(calc, spec, "a", tmp_path / "a")
    second = manager.submit(calc, spec, "b", tmp_path / "b")
    assert (first.status, second.status) == ("running", "queued")
    manager.stop(second)
    assert second.status == "cancelled"
    panel.table.selectRow(0)
    assert panel.stop_button.isEnabled()
    panel.stop_selected()
    wait_finished(qtbot, first)
    assert first.status == "cancelled"
    assert panel.model.item(0, 1).text() == "Stopped"
    assert not manager.active()


def test_failed_job(qtbot, fake_env, dialog, tmp_path, monkeypatch, caplog) -> None:
    monkeypatch.setenv("PWGUI_FAKE", "crash")
    manager = JobManager(Config.load())
    with caplog.at_level(logging.ERROR, logger="pwgui.jobs"):
        job = manager.submit(dialog.calculation(), dialog.run_spec(), "x", tmp_path / "x")
        wait_finished(qtbot, job)
    assert job.status == "failed"
    assert "cdiaghg" in job.message
    assert any("cdiaghg" in r.getMessage() for r in caplog.records)
    assert [d.code for d in job.diagnoses] == ["scf.cholesky"]


def test_job_that_cannot_start(qtbot, dialog, tmp_path) -> None:
    manager = JobManager(Config(qe_bin_dir=tmp_path / "nothing"))
    job = manager.submit(dialog.calculation(), dialog.run_spec(), "x", tmp_path / "x")
    wait_finished(qtbot, job)
    assert job.status == "error"
    assert "pw.x not found" in job.message


def test_work_directory_name(tmp_path) -> None:
    path = work_directory("Si diamond/../x", 7, tmp_path)
    assert path.parent == tmp_path
    assert path.name.endswith("-Si_diamond_.._x-7")


# ------------------------------------------------------------------ main window
def test_run_from_main_window(qtbot, fake_env, monkeypatch) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    assert not window.act_run.isEnabled()  # no structure yet
    window.open_example("Si (diamond)")
    assert window.act_run.isEnabled()

    def accept_and_run(self) -> int:
        assert self.nav.currentItem().text() == "Resources"
        assert self.run_button.isDefault()
        self._request_run()
        return self.result()

    monkeypatch.setattr(CalculationSetupDialog, "exec", accept_and_run)
    window.act_run.trigger()
    (job,) = window.job_manager.jobs
    assert job.name == window.current_structure().structure.label
    assert job.workdir.parent == default_runs_dir()  # tests/conftest.py: a temporary directory
    wait_finished(qtbot, job)
    assert job.status == "done"
    assert window.jobs.model.rowCount() == 1


def test_close_with_running_job_asks(qtbot, fake_env, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE", "sleep")
    window = MainWindow()
    qtbot.addWidget(window)
    dialog = CalculationSetupDialog(si(), window.config)
    qtbot.addWidget(dialog)
    job = window.submit_job(dialog.calculation(), dialog.run_spec(), "Si")
    qtbot.waitUntil(lambda: job.local is not None, timeout=5000)
    answers = iter(["cancel", "stop"])
    monkeypatch.setattr(MainWindow, "ask_quit_with_jobs", lambda self, active: next(answers))
    assert not window.close()
    assert job.status == "running"
    assert window.close()
    assert job.status == "cancelled"
    assert job.local.status() == "cancelled"


# ------------------------------------------------------------------ export (WP8)
def test_export_deck_from_dialog(qtbot, dialog, tmp_path) -> None:
    assert dialog.export_button.isEnabled()
    written = []
    dialog.export_to(tmp_path / "deck", on_done=written.append)
    qtbot.waitUntil(lambda: bool(written), timeout=10000)
    deck = written[0]
    assert dialog.last_export == deck
    assert (deck / "pw.in").read_text().startswith("&CONTROL")
    assert (deck / "run.sh").exists()
    assert dialog.export_button.isEnabled()


def test_export_button_disabled_with_errors(dialog) -> None:
    dialog.ecutrho.setValue(20)
    dialog.refresh()
    assert not dialog.export_button.isEnabled()
    assert "Fix the errors" in dialog.export_button.toolTip()


def test_export_choose_directory_flow(qtbot, dialog, tmp_path, monkeypatch) -> None:
    from PySide6.QtWidgets import QFileDialog

    target = tmp_path / "busy"
    target.mkdir()
    (target / "keep.txt").write_text("x")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(target))
    asked = []
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: asked.append(1) or QMessageBox.StandardButton.No
    )
    dialog._choose_export_dir()
    assert asked == [1]
    assert not (target / "pw.in").exists()  # declined
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: shown.append(a[2]))
    dialog._choose_export_dir()
    qtbot.waitUntil(lambda: bool(shown), timeout=10000)
    assert (target / "pw.in").exists()
    assert (target / "keep.txt").exists()
    assert "bash run.sh" in shown[0]


def test_export_failure_is_shown(qtbot, dialog, tmp_path, monkeypatch) -> None:
    target = tmp_path / "busy"
    target.mkdir()
    (target / "x").write_text("x")
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warnings.append(a[2]))
    dialog.export_to(target)  # not empty, no overwrite
    qtbot.waitUntil(lambda: bool(warnings), timeout=10000)
    assert "is not empty" in warnings[0]


def test_file_menu_export_opens_dialog_in_export_mode(qtbot, fake_env, monkeypatch) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    assert not window.act_export.isEnabled()
    window.open_example("Si (diamond)")
    assert window.act_export.isEnabled()
    seen = {}

    def fake_exec(self) -> int:
        seen["target"] = self.target.currentData()
        seen["default"] = self.export_button.isDefault()
        return 0

    monkeypatch.setattr(CalculationSetupDialog, "exec", fake_exec)
    window.act_export.trigger()
    assert seen == {"target": "export", "default": True}
