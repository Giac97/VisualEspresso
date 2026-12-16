# SPDX-License-Identifier: GPL-3.0-or-later
"""Live job monitor (M1 WP4): real pw.out files replayed by the fake pw.x; the tests check plot
data and tables, never pixels."""

import sys
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.pw_out import read_pw_out
from pwgui.core.qe.pw_rules import run_targets
from pwgui.core.qe.pw_setup import apply_settings
from pwgui.core.run.local import RunSpec
from pwgui.core.structure.model import Structure
from pwgui.gui.documents.monitor import (
    MonitorDocument,
    atoms_of_step,
    step_label,
    visible_plots,
)
from pwgui.gui.jobs import JobManager
from pwgui.gui.main_window import MainWindow
from pwgui.gui.theme import DARK, LIGHT, ThemeMode

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform == "win32", reason="fake pw.x is a POSIX script"),
]
DATA = Path(__file__).parents[1] / "data"
OUT = DATA / "qe" / "out"


def si_calc(calculation: str) -> PwCalculation:
    lib = PseudoLibrary([DATA / "pseudos"])
    lib.refresh()
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    calc = PwCalculation.default_scf(s, {"Si": lib.choose("Si")})
    return apply_settings(calc, [f"calculation={calculation}"])


@pytest.fixture
def replay(fake_qe, monkeypatch):
    """Run ``calculation`` while the fake pw.x replays ``out``; returns (manager, job)."""

    def start(qtbot, out: str, calculation: str, workdir: Path, pause_at: int | None = None):
        monkeypatch.setenv("PWGUI_FAKE", f"replay:{OUT / out}")
        if pause_at is not None:
            monkeypatch.setenv("PWGUI_FAKE_PAUSE_AT", str(pause_at))
        manager = JobManager(Config(qe_bin_dir=fake_qe))
        job = manager.submit(si_calc(calculation), RunSpec(), f"Si {calculation}", workdir)
        doc = MonitorDocument(job, manager)
        qtbot.addWidget(doc)
        return manager, job, doc

    return start


# ------------------------------------------------------------------ pure helpers
def test_visible_plots() -> None:
    relax = read_pw_out(OUT / "si-relax.out")
    vc = read_pw_out(OUT / "si-vcrelax.out")
    scf = read_pw_out(OUT / "si-scf-maxstep.out")
    targets = {
        c: run_targets({"control": {"calculation": c}}) for c in ("scf", "relax", "vc-relax")
    }
    assert visible_plots(targets["scf"], scf) == ["scf"]
    # the relax fixture was run with tstress: pw.x reports a pressure, so it is shown
    assert visible_plots(targets["relax"], relax) == ["scf", "energy", "force", "pressure"]
    assert visible_plots(targets["vc-relax"], vc) == ["scf", "energy", "force", "pressure"]
    assert visible_plots(targets["relax"], None) == ["scf", "energy", "force"]
    # an old job file without targets: decided by the output
    assert visible_plots(None, relax) == ["scf", "energy", "force", "pressure"]
    assert visible_plots(None, scf) == ["scf"]


def test_step_label_and_geometry() -> None:
    relax = read_pw_out(OUT / "si-relax.out")
    targets = run_targets({"control": {"calculation": "relax", "nstep": 30}})
    assert step_label(targets, relax) == f"ionic step {len(relax.steps)} of 30"
    assert step_label(run_targets({}), relax) == ""
    assert step_label(targets, None) == ""
    atoms = atoms_of_step(relax.steps[-1], (True, True, True))
    assert atoms is not None
    assert atoms.get_chemical_symbols() == ["Si", "Si"]
    assert atoms.positions.tolist() == [list(p) for p in relax.steps[-1].positions_ang]
    assert atoms.cell.array.tolist() == [list(v) for v in relax.steps[-1].cell_ang]


# ------------------------------------------------------------------ live runs
def test_relax_replay(qtbot, replay, tmp_path) -> None:
    expected = read_pw_out(OUT / "si-relax.out")
    _, job, doc = replay(qtbot, "si-relax.out", "relax", tmp_path / "w")
    qtbot.waitUntil(lambda: job.finished, timeout=20000)
    assert job.status == "done", job.message
    visible = {name for name, plot in doc.plots.items() if not plot.isHidden()}
    assert visible == {"scf", "energy", "force", "pressure"}
    assert doc.plots["pressure"].thresholds() == {}  # fixed cell: no target pressure

    n = len(expected.steps)
    xs, ys = doc.plots["energy"].series()
    assert xs == list(range(1, n + 1))
    e0 = expected.steps[0].energy_ev
    assert ys == pytest.approx([(s.energy_ev - e0) * 1000 for s in expected.steps])  # meV
    xs, forces = doc.plots["force"].series()
    assert forces == pytest.approx(
        [s.max_force_ev_ang for s in expected.steps if s.max_force_ev_ang]
    )
    xs, acc = doc.plots["scf"].series()
    assert acc == pytest.approx([it.accuracy_ev for it in expected.scf])
    targets = run_targets(si_calc("relax").params())
    assert job.targets == targets
    assert doc.plots["scf"].thresholds() == {"conv_thr": pytest.approx(targets.conv_thr_ev)}
    assert doc.plots["force"].thresholds() == {
        "forc_conv_thr": pytest.approx(targets.forc_conv_thr_ev_ang)
    }

    assert doc.steps_table.rowCount() == n
    assert doc.steps_table.item(n - 1, 1).text() == f"{expected.steps[-1].energy_ev:.6f}"
    assert doc.scf_table.rowCount() == len(expected.scf)
    assert "JOB DONE." in doc.output.toPlainText()
    assert doc.status.text() == "Done"
    assert "relaxation" in doc.detail.text()
    assert doc.energy.text() == f"E = {expected.steps[-1].energy_ev:.6f} eV"
    assert not doc.stop_button.isEnabled()
    assert doc.problems.isHidden()
    assert doc.view is not None  # the current geometry (a placeholder with PWGUI_NO_3D)
    assert len(doc.view.atoms) == 2
    doc.dispose()


def test_paused_relax_shows_the_step_in_progress(qtbot, replay, tmp_path) -> None:
    lines = (OUT / "si-relax.out").read_text().splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("!"))
    second_scf = [i for i, line in enumerate(lines) if "estimated scf accuracy" in line]
    pause = next(i for i in second_scf if i > first + 20) + 1  # 1st accuracy of the 2nd SCF
    _, job, doc = replay(qtbot, "si-relax.out", "relax", tmp_path / "w", pause_at=pause)
    qtbot.waitUntil(
        lambda: (
            job.progress is not None and len(job.progress.scf) == 1 and bool(job.progress.steps)
        ),
        timeout=20000,
    )
    assert job.status == "running"
    assert len(job.progress.steps) == 1
    assert "ionic step 2 of 50" in doc.detail.text()
    assert doc.plots["energy"].series() == ([1.0], [0.0])
    assert doc.stop_button.isEnabled()
    doc.stop_button.click()
    qtbot.waitUntil(lambda: job.finished, timeout=15000)
    assert job.status == "cancelled"
    assert doc.status.text() == "Stopped"
    assert not doc.stop_button.isEnabled()
    doc.dispose()


def test_vc_relax_replay_shows_pressure(qtbot, replay, tmp_path) -> None:
    expected = read_pw_out(OUT / "si-vcrelax.out")
    _, job, doc = replay(qtbot, "si-vcrelax.out", "vc-relax", tmp_path / "w")
    qtbot.waitUntil(lambda: job.finished, timeout=20000)
    assert not doc.plots["pressure"].isHidden()
    _, pressures = doc.plots["pressure"].series()
    assert pressures == pytest.approx([s.pressure_gpa for s in expected.steps])
    assert doc.plots["pressure"].thresholds() == {"press": 0.0}
    # Si keeps zero forces by symmetry: nothing to draw on a log scale, and the plot says so
    assert all(s.max_force_ev_ang == 0 for s in expected.steps)
    assert doc.plots["force"].series() == ([], [])
    assert doc.plots["force"].note_text() == "All values are 0"
    assert doc.plots["scf"].note_text() == ""
    assert "variable-cell relaxation" in doc.detail.text()
    final = doc.steps_table.item(doc.steps_table.rowCount() - 1, 0).text()
    assert final.endswith("(final SCF)")
    doc.dispose()


def test_failed_scf_shows_the_diagnosis(qtbot, replay, tmp_path) -> None:
    _, job, doc = replay(qtbot, "si-scf-maxstep.out", "scf", tmp_path / "w")
    qtbot.waitUntil(lambda: job.finished, timeout=20000)
    assert [d.code for d in job.diagnoses] == ["scf.not_converged"]
    assert [n for n, p in doc.plots.items() if not p.isHidden()] == ["scf"]
    assert len(doc.plots["scf"].series()[0]) == len(read_pw_out(OUT / "si-scf-maxstep.out").scf)
    assert not doc.problems.isHidden()
    assert doc.problems.text().startswith("Problem: The SCF did not converge")
    assert "Fix: " in doc.problems.text()
    doc.dispose()


# ------------------------------------------------------------------ main window
def test_monitor_from_jobs_panel_and_project(qtbot, fake_qe, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    monkeypatch.setenv("PWGUI_FAKE", "sleep")
    window = MainWindow()
    qtbot.addWidget(window)
    window.new_project(tmp_path / "Study")
    job = window.submit_job(si_calc("relax"), RunSpec(), "Si relax")
    qtbot.waitUntil(lambda: job.status == "running", timeout=5000)
    window.jobs.table.selectRow(0)
    assert window.jobs.monitor_button.isEnabled()
    window.jobs.monitor_button.click()
    (doc,) = window.monitor_documents()
    assert doc.job is job
    assert window.documents.currentWidget() is doc
    assert window.documents.tabText(window.documents.currentIndex()) == "Monitor: Si relax"
    window.documents.setCurrentIndex(0)
    window.jobs.monitor_selected()  # the same tab again, not a second one
    assert window.monitor_documents() == [doc]
    assert window.documents.currentWidget() is doc

    window.close_tab(window.documents.indexOf(doc))
    assert window.monitor_documents() == []
    (record,) = window.project.list_calculations()
    window.open_project_calculation(record.id)  # running: opens its monitor
    (doc,) = window.monitor_documents()
    assert doc.job is job

    window.set_theme(ThemeMode.DARK)
    assert doc.plots["scf"].backgroundBrush().color().name().upper() == DARK.base.upper()
    window.set_theme(ThemeMode.LIGHT)
    assert doc.plots["scf"].backgroundBrush().color().name().upper() == LIGHT.base.upper()
    window.job_manager.stop(job)
    qtbot.waitUntil(lambda: job.finished, timeout=15000)
    window.close_project()


def test_output_follows_its_end_unless_scrolled_up(qtbot, replay, tmp_path) -> None:
    """The output pane shows the newest lines while the run goes on, also when the monitor
    opens on a job that already printed a lot (before its layout settles); a user who
    scrolled up stays where they are."""
    manager, job, first = replay(qtbot, "si-relax.out", "relax", tmp_path / "w", pause_at=400)
    manager.job_output.connect(manager.record_output)  # as the Jobs panel does
    qtbot.waitUntil(lambda: len(job.output) >= 400, timeout=20000)  # held there
    first.dispose()
    doc = MonitorDocument(job, manager)  # opened on a job with 400 lines of output
    qtbot.addWidget(doc)
    doc.resize(900, 700)
    doc.show()
    qtbot.waitExposed(doc)
    bar = doc.output.verticalScrollBar()
    qtbot.waitUntil(lambda: bar.maximum() > 0)
    assert bar.value() == bar.maximum()  # at the end
    doc._on_output(job, "a new line")
    assert bar.value() == bar.maximum()  # following it
    bar.setValue(0)  # the user reads the beginning
    doc._on_output(job, "another line")
    assert bar.value() == 0
    bar.setValue(bar.maximum())  # back at the end: following again
    doc._on_output(job, "a third line")
    assert bar.value() == bar.maximum()
    manager.stop(job)
    qtbot.waitUntil(lambda: job.finished, timeout=20000)
    doc.dispose()
