# SPDX-License-Identifier: GPL-3.0-or-later
"""Detached jobs in the GUI (M1 WP3): quit leaves them running, reopening the project attaches
them, queued ones restart, parallel jobs. Fake pw.x, no QE."""

import sys

import pytest

from pwgui.core.project.store import Project
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.run.jobfile import process_alive
from pwgui.core.run.local import RunSpec
from pwgui.gui.jobs import JobManager
from pwgui.gui.main_window import MainWindow

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform == "win32", reason="fake pw.x is a POSIX script"),
]


@pytest.fixture
def fake_env(fake_qe, monkeypatch):
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    monkeypatch.setenv("PWGUI_FAKE", "sleep")
    return fake_qe


def make_window(qtbot) -> MainWindow:
    w = MainWindow()
    qtbot.addWidget(w)
    return w


def si_calc(window: MainWindow) -> PwCalculation:
    doc = window.open_example("Si (diamond)")
    return PwCalculation.default_scf(doc.structure, {"Si": window.pseudo_library().choose("Si")})


def test_quit_leaves_job_running_and_reopen_attaches_it(
    qtbot, fake_env, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("PWGUI_FAKE_SLEEP", "3")
    first = make_window(qtbot)
    first.new_project(tmp_path / "Study")
    job = first.submit_job(si_calc(first), RunSpec(), "Si long")
    qtbot.waitUntil(lambda: job.local is not None and job.local.status() == "running", timeout=5000)
    asked = []
    monkeypatch.setattr(
        MainWindow, "ask_quit_with_jobs", lambda self, active: asked.append(active) or "leave"
    )
    assert first.close()
    assert asked == [[job]]
    info = job.local.info()
    assert process_alive(info["supervisor_pid"], info["supervisor_start"])  # still running
    with Project.open(tmp_path / "Study.pwgui") as p:
        (record,) = p.list_calculations()
        assert record.status == "running"

    second = make_window(qtbot)
    second.open_project(tmp_path / "Study.pwgui")
    qtbot.waitUntil(lambda: len(second.job_manager.jobs) == 1, timeout=5000)
    (attached,) = second.job_manager.jobs
    assert attached.name == "Si long"
    assert attached.project_calc == (tmp_path / "Study.pwgui", record.id)
    assert attached.status == "running"
    qtbot.waitUntil(lambda: attached.finished, timeout=15000)
    assert attached.status == "done"
    assert attached.results is not None
    assert attached.targets is not None  # read back from job.json, for the monitor
    assert attached.targets.calculation == "scf"
    assert attached.progress is not None
    assert attached.progress.job_done
    assert "JOB DONE." in "\n".join(attached.output)
    record = second.project.get_calculation(record.id)
    assert record.status == "finished"
    assert record.energy_ev is not None
    second.close_project()


def test_finished_while_closed_is_recorded_on_open(qtbot, fake_env, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_SLEEP", "0.5")
    first = make_window(qtbot)
    first.new_project(tmp_path / "Study")
    job = first.submit_job(si_calc(first), RunSpec(), "Si quick")
    qtbot.waitUntil(lambda: job.local is not None, timeout=5000)
    local = job.local
    monkeypatch.setattr(MainWindow, "ask_quit_with_jobs", lambda self, active: "leave")
    assert first.close()
    assert local.wait(timeout_s=10) == "done"

    second = make_window(qtbot)
    second.open_project(tmp_path / "Study.pwgui")
    qtbot.waitUntil(
        lambda: second.project.list_calculations()[0].status == "finished", timeout=5000
    )
    assert second.job_manager.jobs == []  # recorded, nothing to follow
    texts = second.explorer.calculation_texts()
    assert texts[0].startswith("Si quick  ·  done")
    second.close_project()


def test_queued_job_restarts_when_project_reopens(qtbot, fake_env, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_SLEEP", "0.5")
    first = make_window(qtbot)
    first.new_project(tmp_path / "Study")
    calc = si_calc(first)
    running = first.submit_job(calc, RunSpec(), "first")
    queued = first.submit_job(calc, RunSpec(nprocs=1, timeout_s=60), "second")
    assert queued.status == "queued"
    monkeypatch.setattr(MainWindow, "ask_quit_with_jobs", lambda self, active: "leave")
    qtbot.waitUntil(lambda: running.local is not None, timeout=5000)
    assert first.close()
    with Project.open(tmp_path / "Study.pwgui") as p:
        statuses = {r.label: r.status for r in p.list_calculations()}
    assert statuses == {"first": "running", "second": "queued"}

    second = make_window(qtbot)
    second.open_project(tmp_path / "Study.pwgui")
    qtbot.waitUntil(lambda: len(second.job_manager.jobs) == 2, timeout=10000)
    restarted = next(j for j in second.job_manager.jobs if j.name == "second")
    assert restarted.spec == RunSpec(nprocs=1, timeout_s=60)
    qtbot.waitUntil(lambda: all(j.finished for j in second.job_manager.jobs), timeout=20000)
    statuses = {r.label: r.status for r in second.project.list_calculations()}
    assert statuses == {"first": "finished", "second": "finished"}
    second.close_project()


def test_quit_and_stop(qtbot, fake_env, tmp_path, monkeypatch) -> None:
    window = make_window(qtbot)
    window.new_project(tmp_path / "Study")
    job = window.submit_job(si_calc(window), RunSpec(), "Si")
    qtbot.waitUntil(lambda: job.local is not None and job.local.status() == "running", timeout=5000)
    answers = iter(["cancel", "stop"])
    monkeypatch.setattr(MainWindow, "ask_quit_with_jobs", lambda self, active: next(answers))
    assert not window.close()
    assert job.status == "running"
    info = job.local.info()
    assert window.close()
    assert not process_alive(info["pid"], info["pw_start"])
    assert job.local.status() == "cancelled"
    with Project.open(tmp_path / "Study.pwgui") as p:
        assert p.list_calculations()[0].status == "cancelled"


def test_parallel_jobs(qtbot, fake_env, tmp_path, monkeypatch) -> None:
    from pwgui.config import Config

    finish = tmp_path / "finish"
    monkeypatch.setenv("PWGUI_FAKE_UNTIL", str(finish))
    window = make_window(qtbot)
    calc = si_calc(window)
    manager = JobManager(Config(qe_bin_dir=fake_env, max_parallel=2))
    jobs = [manager.submit(calc, RunSpec(), n, tmp_path / n) for n in ("a", "b", "c")]
    assert [j.status for j in jobs] == ["running", "running", "queued"]
    started = [tmp_path / n / "pw.out" for n in ("a", "b")]
    qtbot.waitUntil(lambda: all(p.is_file() and p.stat().st_size for p in started), timeout=20000)
    assert [j.status for j in jobs] == ["running", "running", "queued"]  # two at the same time
    finish.touch()
    qtbot.waitUntil(lambda: all(j.finished for j in jobs), timeout=30000)
    assert [j.status for j in jobs] == ["done", "done", "done"]


def test_quit_question_texts(qtbot, fake_env, tmp_path, monkeypatch) -> None:
    from PySide6.QtWidgets import QMessageBox

    window = make_window(qtbot)
    shown = {}

    def fake_exec(box) -> int:
        shown["text"] = box.text()
        shown["buttons"] = [b.text() for b in box.buttons()]
        shown["default"] = box.defaultButton().text()
        return 0

    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    from pwgui.gui.jobs import Job

    running = Job(1, "a", None, RunSpec(), tmp_path, status="running")
    queued = Job(2, "b", None, RunSpec(), tmp_path, status="queued")
    assert window.ask_quit_with_jobs([running, queued]) == "cancel"  # closed without a choice
    assert "1 job is running" in shown["text"]
    assert "Queued jobs of a project start again" in shown["text"]
    assert shown["default"] == "Leave 1 Job Running"
    assert "Stop Jobs and Quit" in shown["buttons"]
