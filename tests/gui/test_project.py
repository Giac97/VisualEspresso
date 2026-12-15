# SPDX-License-Identifier: GPL-3.0-or-later
"""Projects in the GUI: create/open/close, explorer, and jobs recorded as project calculations."""

import sys

import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from pwgui.core.project.store import Project
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.run.local import RunSpec
from pwgui.gui.main_window import MainWindow

pytestmark = pytest.mark.gui


@pytest.fixture
def window(qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w.close_project()


def structure_texts(w: MainWindow) -> list[str]:
    return w.explorer.item_texts(w.explorer.structures)


def test_new_project_adopts_session_structures(window, tmp_path) -> None:
    assert window.project_label.text() == "No project (session only)"
    assert not window.act_close_project.isEnabled()
    window.open_example("Si (diamond)")
    project = window.new_project(tmp_path / "Demo")
    assert project is not None
    assert project.root == tmp_path / "Demo.pwgui"
    assert window.project_label.text() == "Project: Demo"
    assert window.explorer_dock.windowTitle() == "Project — Demo"
    assert window.windowTitle().startswith("Demo")
    assert window.act_close_project.isEnabled()
    assert len(project.list_structures()) == 1
    assert structure_texts(window) == ["Si  ·  Si2"]
    window.open_example("Si (diamond)")  # same content: stored once
    window.open_example("Al (fcc)")
    assert len(project.list_structures()) == 2


def test_reopen_project_and_activate_structure(window, tmp_path) -> None:
    with Project.create(tmp_path / "P") as p:
        from pwgui.core.structure.examples import example

        sid = p.add_structure(example("Al (fcc)"))
    window.open_example("Si (diamond)")
    window.open_project(tmp_path / "P.pwgui")
    # the project's Al, plus the session's Si (adopted, as with a new project)
    assert structure_texts(window) == ["Al  ·  Al", "Si  ·  Si2"]
    assert window.project.has_structure(sid)
    window.explorer.tree.activated.emit(window.explorer.structures.child(0).index())
    assert window.current_structure().structure.id == sid


def test_switching_projects_closes_their_documents(window, tmp_path) -> None:
    window.new_project(tmp_path / "A")
    window.open_example("Si (diamond)")
    assert len(window.structure_documents()) == 1
    window.new_project(tmp_path / "B")
    assert window.structure_documents() == []
    assert window.project.list_structures() == []
    window.open_project(tmp_path / "A.pwgui")
    doc = window.open_project_structure(window.project.list_structures()[0].id)
    assert doc is not None
    assert doc.structure.formula == "Si2"
    assert window.open_project_structure(doc.structure.id) is doc  # focuses, no second tab
    assert len(window.structure_documents()) == 1


def test_close_project_back_to_session(window, tmp_path) -> None:
    window.new_project(tmp_path / "A")
    window.open_example("Si (diamond)")
    window.close_project()
    assert window.project is None
    assert window.project_label.text() == "No project (session only)"
    assert window.explorer_dock.windowTitle() == "Project"
    assert structure_texts(window) == ["Si  ·  Si2"]  # the open tab, session-style


def test_open_errors_are_reported(window, tmp_path, monkeypatch) -> None:
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    assert window.open_project(tmp_path) is None
    assert "not a PWGui project" in shown[-1]
    (tmp_path / "X.pwgui").mkdir()
    (tmp_path / "X.pwgui" / "file").write_text("x")
    assert window.new_project(tmp_path / "X") is None
    assert "already exists" in shown[-1]
    assert window.project is None


def test_dialog_flows(window, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))
    window.act_new_project.trigger()
    assert window.project is None  # cancelled
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "Via.pwgui"), "")
    )
    window.act_new_project.trigger()
    assert window.project.root == tmp_path / "Via.pwgui"
    window.act_close_project.trigger()
    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path / "Via.pwgui")
    )
    window.act_open_project.trigger()
    assert window.project.name == "Via"


@pytest.mark.skipif(sys.platform == "win32", reason="fake pw.x is a POSIX script")
def test_job_recorded_in_project(qtbot, window, tmp_path, fake_qe, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    window.config = window.config.with_value("qe.bin_dir", str(fake_qe))
    doc = window.open_example("Si (diamond)")
    window.new_project(tmp_path / "Runs")
    library = window.pseudo_library()
    calc = PwCalculation.default_scf(doc.structure, {"Si": library.choose("Si")})
    job = window.submit_job(calc, RunSpec(), "Si SCF")
    project = window.project
    (record,) = project.list_calculations()
    assert job.workdir == project.calc_dir(record.id)
    assert job.workdir.is_relative_to(project.root)
    qtbot.waitUntil(lambda: job.finished, timeout=15000)
    record = project.get_calculation(record.id)
    assert record.status == "finished", job.message
    assert record.energy_ev == pytest.approx(job.results.energy_ev)
    assert (record.workdir / "pw.out").exists()
    calcs = window.explorer.item_texts(window.explorer.calculations)
    assert calcs[0].startswith("Si SCF  ·  done  ·  E = ")
    window.open_project_calculation(record.id)
    assert "E = " in window.statusBar().currentMessage()
    assert project.load_calculation(record.id, library).to_text() == calc.to_text()


@pytest.mark.skipif(sys.platform == "win32", reason="fake pw.x is a POSIX script")
def test_job_outliving_its_project_is_still_recorded(
    qtbot, window, tmp_path, fake_qe, monkeypatch
) -> None:
    monkeypatch.setenv("PWGUI_FAKE", "sleep")
    window.config = window.config.with_value("qe.bin_dir", str(fake_qe))
    doc = window.open_example("Si (diamond)")
    window.new_project(tmp_path / "First")
    library = window.pseudo_library()
    calc = PwCalculation.default_scf(doc.structure, {"Si": library.choose("Si")})
    job = window.submit_job(calc, RunSpec(), "slow")
    qtbot.waitUntil(lambda: job.status == "running", timeout=5000)
    window.close_project()
    window.job_manager.stop(job)
    qtbot.waitUntil(lambda: job.finished, timeout=15000)
    with Project.open(tmp_path / "First.pwgui") as p:
        assert p.list_calculations()[0].status == "cancelled"
