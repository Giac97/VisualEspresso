# SPDX-License-Identifier: GPL-3.0-or-later
"""Results document (M1 WP5): project relaxations (replayed pw.out), a spin SCF from its XML,
session jobs, and the actions (final structure, continue, export)."""

import sys
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.pw_out import read_pw_out
from pwgui.core.qe.pw_setup import apply_settings
from pwgui.core.qe.results import read_pw_xml
from pwgui.core.run.export import load_deck
from pwgui.core.run.local import RunSpec
from pwgui.core.structure.model import Structure
from pwgui.gui import main_window as main_window_module
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.documents.results import ResultsDocument, ResultsSource
from pwgui.gui.main_window import MainWindow

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform == "win32", reason="fake pw.x is a POSIX script"),
]
DATA = Path(__file__).parents[1] / "data"
RELAX_OUT = DATA / "qe" / "out" / "si-relax.out"


def displaced_si_relax() -> PwCalculation:
    lib = PseudoLibrary([DATA / "pseudos"])
    lib.refresh()
    atoms = bulk("Si", "diamond", a=5.431)
    atoms.positions[1] += (0.05, 0.0, 0.0)
    s = Structure.from_ase(atoms, label="Si displaced")
    calc = PwCalculation.default_scf(s, {"Si": lib.choose("Si")})
    return apply_settings(calc, ["calculation=relax"])


def table_rows(table) -> list[list[str]]:
    return [
        [table.item(r, c).text() for c in range(table.columnCount())]
        for r in range(table.rowCount())
    ]


@pytest.fixture
def window(qtbot, fake_qe, monkeypatch):
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w.close_project()


def test_project_relaxation_results(qtbot, window, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE", f"replay:{RELAX_OUT}")
    monkeypatch.setenv("PWGUI_FAKE_DELAY", "0")
    expected = read_pw_out(RELAX_OUT)
    n = len(expected.steps)
    window.new_project(tmp_path / "Study")
    calc = displaced_si_relax()
    job = window.submit_job(calc, RunSpec(), "Si relax")
    qtbot.waitUntil(lambda: job.finished, timeout=20000)
    project = window.project
    (record,) = project.list_calculations()
    assert record.status == "finished", job.message

    window.open_project_calculation(record.id)
    (doc,) = window.results_documents()
    assert window.documents.currentWidget() is doc
    qtbot.waitUntil(lambda: doc.files_loaded, timeout=10000)
    summary = {row[0]: row[1:] for row in table_rows(doc.summary_table)}
    assert summary["Total energy"] == [f"{record.energy_ev:.6f}", "eV"]
    assert summary["Ionic steps"][0] == str(n)
    assert doc.status.text() == "Done"
    assert doc.problems.isHidden()

    # trajectory: stored steps in the plots, pw.out geometry on the slider
    _, energies = doc.plots["energy"].series()
    e0 = expected.steps[0].energy_ev
    assert energies == pytest.approx([(s.energy_ev - e0) * 1000 for s in expected.steps])
    assert set(doc.plots) == {"energy", "force", "pressure"}
    # the plots have their own tab, at full width; the 3D view and slider keep the right side
    trajectory = doc.tabs.widget(doc.tabs.indexOf(doc.trajectory_page))
    assert all(trajectory.isAncestorOf(plot) for plot in doc.plots.values())
    assert doc.plots["energy"].title == "Total energy"
    assert f"E₀ = {e0:.6f} eV" in doc.plots["energy"].toolTip()
    assert doc.minimumSizeHint().width() < 560  # the docks keep their room
    assert (doc.slider.maximum(), doc.slider.value()) == (n - 1, n - 1)
    assert doc.plots["energy"].marker() == n
    from tests.gui.test_structure_view import RecordingPlotter

    doc.view._plotter = plotter = RecordingPlotter()
    doc.slider.setValue(0)
    assert plotter.camera_calls() == []  # stepping keeps the user's camera
    doc.view._plotter = None
    assert np.allclose(doc.view.atoms.positions, expected.steps[0].positions_ang)
    assert doc.plots["force"].marker() == 1
    assert doc.step_label.text().startswith(f"1 of {n} · E = ")

    # before/after (the XML's final geometry differs from the displaced input)
    assert doc.tabs.indexOf(doc.geometry_table) >= 0
    rows = table_rows(doc.geometry_table)
    assert [r[0] for r in rows][:3] == ["a (Å)", "b (Å)", "c (Å)"]
    assert rows[-1][0] == "Largest displacement (Å)"
    assert float(rows[-1][2]) == pytest.approx(doc.change.max_displacement)
    params = dict((r[0], r[1]) for r in table_rows(doc.parameters_table))
    assert params["control.calculation"] == "'relax'"
    assert params["Pseudopotential Si"].endswith(".UPF")
    assert doc.input_text.toPlainText().startswith("&CONTROL")

    # the same calculation again: the same tab
    window.open_project_calculation(record.id)
    assert window.results_documents() == [doc]

    # open the final structure
    final_id = record.results["final_structure_id"]
    assert doc.open_final_button.isEnabled()
    doc.open_final_button.click()
    assert window.current_structure().structure.id == final_id

    # export a deck of this calculation
    deck = tmp_path / "deck"
    deck.mkdir()
    monkeypatch.setattr(main_window_module, "ask_export_directory", lambda parent: (deck, False))
    shown = []
    monkeypatch.setattr(
        main_window_module.QMessageBox, "information", lambda *a, **k: shown.append(a[2])
    )
    window.documents.setCurrentWidget(doc)
    doc.export_button.click()
    qtbot.waitUntil(lambda: bool(shown), timeout=10000)
    exported, _ = load_deck(deck)
    assert exported.structure == calc.structure
    assert exported.params() == calc.params()

    # continue from the last ionic step: a new project calculation, run like any other
    assert doc.continue_button.isEnabled()
    doc.continue_button.click()
    jobs = window.job_manager.jobs
    assert len(jobs) == 2
    continued = jobs[1]
    assert continued.name == "Si relax (continued)"
    assert np.allclose(continued.calc.structure.positions, expected.steps[-1].positions_ang)
    assert continued.calc.get("control", "calculation") == "relax"
    qtbot.waitUntil(lambda: continued.finished, timeout=20000)
    labels = sorted(c.label for c in project.list_calculations())
    assert labels == ["Si relax", "Si relax (continued)"]

    window.close_project()  # results of a project close with it
    assert window.results_documents() == []


def test_spin_scf_summary(qtbot, tmp_path) -> None:
    r = read_pw_xml(DATA / "qe" / "xml" / "fe-spin.xml")
    data = {"run_status": "done", "summary": "finished", "diagnoses": [], **r.to_dict()}
    source = ResultsSource(
        name="Fe spin",
        status="done",
        data=data,
        workdir=tmp_path / "gone",
        input_structure=r.structure,
        final_structure=r.structure,
        input={"parameters": {"control": {"calculation": "scf"}}, "kpoints": {"type": "gamma"}},
    )
    doc = ResultsDocument(source)
    qtbot.addWidget(doc)
    assert doc.files_loaded  # no work directory: nothing to read
    summary = {row[0]: row[1:] for row in table_rows(doc.summary_table)}
    assert summary["Site moments"] == ["Fe +2.149", "μB"]
    assert summary["Total magnetization"][1] == "μB/cell"
    assert doc.plots == {}
    assert doc.slider.isHidden()
    assert doc.continue_button.isHidden()  # not a relaxation
    assert not doc.open_final_button.isEnabled()  # the structure did not change
    assert doc.tabs.indexOf(doc.geometry_table) == -1
    assert not doc.folder_button.isEnabled()
    assert "No pw.in" in doc.input_text.placeholderText()
    assert ("K-points", "Γ only") in [tuple(r) for r in table_rows(doc.parameters_table)]
    doc.dispose()


def test_failed_run_shows_its_diagnosis(qtbot, tmp_path) -> None:
    r = read_pw_xml(DATA / "qe" / "xml" / "si-scf.xml")
    diagnosis = {
        "code": "scf.not_converged",
        "message": "The SCF did not converge.",
        "suggestion": "Lower mixing_beta.",
    }
    source = ResultsSource(
        name="Si",
        status="failed",
        data={**r.to_dict(), "diagnoses": [diagnosis]},
        workdir=tmp_path,
        input_structure=r.structure,
        final_structure=None,
        input={"parameters": {"control": {"calculation": "relax"}}},
    )
    doc = ResultsDocument(source)
    qtbot.addWidget(doc)
    qtbot.waitUntil(lambda: doc.files_loaded, timeout=10000)
    assert not doc.problems.isHidden()
    assert doc.problems.text() == "Problem: The SCF did not converge. Fix: Lower mixing_beta."
    assert "No pw.out" in doc.step_label.text()
    assert not doc.continue_button.isHidden()
    assert not doc.continue_button.isEnabled()  # no geometry to continue from
    doc.dispose()


def test_session_job_results_from_the_monitor(qtbot, window, monkeypatch) -> None:
    calc = displaced_si_relax()
    calc = apply_settings(calc, ["calculation=scf"])
    job = window.submit_job(calc, RunSpec(), "Si scf")
    monitor = window.open_monitor(job)
    qtbot.waitUntil(lambda: job.finished, timeout=20000)
    assert not monitor.results_button.isHidden()
    monitor.results_button.click()
    (doc,) = window.results_documents()
    assert doc.source.project_calc is None
    assert doc.source.calc is calc
    assert doc.title.text() == "Si scf"
    assert doc.status.text() == "Done"
    opened = []
    monkeypatch.setattr(CalculationSetupDialog, "exec", lambda self: opened.append(self) or 0)
    doc.new_calc_button.click()  # opens the structure and the setup dialog for it
    assert len(opened) == 1
    assert window.current_structure().structure.nat == 2
