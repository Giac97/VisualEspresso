# SPDX-License-Identifier: GPL-3.0-or-later
"""Convergence tests in the GUI (M5 WP2): the setup dialog's calculation type, the study run
as a workflow with the fake programs, its results document and "Use These Values"."""

import sys

import pytest
from PySide6.QtWidgets import QDialog

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, ScanOptions, build_pw
from pwgui.core.run.local import RunSpec
from pwgui.core.workflow.studies import plan_study
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.documents.study import StudyDocument
from pwgui.gui.main_window import MainWindow
from tests.gui.test_calc_setup_properties import issue_label, si, tabs

pytestmark = pytest.mark.gui


@pytest.fixture
def dialog(qtbot):
    d = CalculationSetupDialog(si(), Config.load())
    qtbot.addWidget(d)
    return d


def choose_convergence(d: CalculationSetupDialog) -> None:
    d.set_calculation_type("convergence")
    d.refresh()


def test_convergence_test_is_a_study_of_an_scf(dialog) -> None:
    assert dialog.scan_box.isHidden()
    choose_convergence(dialog)
    assert not dialog.scan_box.isHidden()
    assert not dialog.calc_type_note.isHidden()
    options = dialog.options()
    assert options.study == "convergence"
    assert options.calculation == "scf"
    assert options.scan.convergence == ("ecutwfc", "kspacing")
    workflow = dialog.workflow()
    assert workflow is not None
    assert workflow.study is not None
    assert tabs(dialog)[0] == "scf"
    assert len(tabs(dialog)) == len(workflow.steps) > 6
    assert all(s.kind == "variant" for s in workflow.steps[1:])
    assert not dialog.property_checks["bands"].isEnabled()  # a study is a calculation alone
    assert "scan" in dialog._unavailable_labels["bands"].text()
    assert not [i for i in dialog.current_issues if i.level == "error"]


def test_scan_choices_and_the_inverse(qtbot, dialog) -> None:
    choose_convergence(dialog)
    dialog.scan_checks["kspacing"].setChecked(False)
    dialog.scan_checks["ecutrho"].setChecked(True)  # PAW file: the dual can be scanned
    dialog.refresh()
    options = dialog.options()
    assert options.scan.convergence == ("ecutwfc", "ecutrho")
    other = CalculationSetupDialog(si(), Config.load())
    qtbot.addWidget(other)
    other.set_options(options)
    assert other.options().study == "convergence"
    assert other.options().scan == options.scan
    for check in dialog.scan_checks.values():
        check.setChecked(False)
    dialog.refresh()
    assert "nothing to scan" in issue_label(dialog, "study")
    assert any(i.where == "study" and i.level == "error" for i in dialog.current_issues)


def test_back_to_an_scf(dialog) -> None:
    choose_convergence(dialog)
    dialog.set_calculation_type("scf")
    dialog.refresh()
    assert dialog.scan_box.isHidden()
    assert dialog.options().study is None
    assert dialog.workflow() is None
    assert dialog.property_checks["bands"].isEnabled()


# ---------------------------------------------------------------------- in the main window
@pytest.fixture
def window(qtbot, fake_qe, monkeypatch):
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    w = MainWindow()
    w.config = w.config.with_value("qe.bin_dir", str(fake_qe))
    qtbot.addWidget(w)
    yield w
    w.job_manager.stop_all()
    w.close_project()


def test_menu_opens_the_setup_on_the_convergence_test(window, monkeypatch) -> None:
    opened = []

    def fake_exec(dialog) -> int:
        opened.append(dialog.options().study)
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(CalculationSetupDialog, "exec", fake_exec)
    window.open_example("Si (diamond)")
    window.act_convergence_test.trigger()
    assert opened == ["convergence"]


@pytest.mark.skipif(sys.platform == "win32", reason="fake programs are POSIX scripts")
def test_study_results_and_use_these_values(qtbot, window, tmp_path, monkeypatch) -> None:
    doc = window.open_example("Si (diamond)")
    library = window.pseudo_library()
    options = CalcOptions(
        study="convergence",
        scan=ScanOptions(convergence=("ecutwfc", "kspacing"), ecutwfc_ry=(20.0, 25.0)),
    )
    calc = build_pw(doc.structure, {"Si": library.choose("Si")}, options)
    window.new_project(tmp_path / "Study")
    job = window.submit_workflow(plan_study(calc, options, "Si"), RunSpec(), "Si conv")
    qtbot.waitUntil(lambda: job.finished, timeout=60000)
    assert job.status == "done", job.message
    (record,) = window.project.list_workflows()
    qtbot.waitUntil(
        lambda: window.project.get_workflow(record.id).status == "finished", timeout=5000
    )

    # a step of the study opens the study (here from the project tree)
    step = next(c for c in window.project.workflow_steps(record.id) if c.step == "ecutwfc_20")
    window.open_project_calculation(step.id)
    qtbot.waitUntil(lambda: bool(window.study_documents()), timeout=10000)
    (study,) = window.study_documents()
    assert window.tab_title(study) == "Convergence: Si conv"
    assert set(study.views) == {"ecutwfc", "kspacing"}
    view = study.views["ecutwfc"]
    assert view.table.rowCount() == 3
    # the fake runs all give one energy: the cheapest cutoff is suggested
    assert view.result.suggested.value == 20.0
    assert view.plot.marker() == 20.0
    assert view.plot.thresholds() == {"energy": 1.0}
    assert not view.plot.x_inverted
    assert study.views["kspacing"].plot.x_inverted  # denser meshes to the right
    assert "converged" in study.summary.text()
    assert study.use_button.isEnabled()

    seen = []

    def fake_exec(dialog) -> int:
        seen.append(dialog.options())
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(CalculationSetupDialog, "exec", fake_exec)
    study.use_button.click()
    (chosen,) = seen
    assert chosen.study is None
    assert chosen.ecutwfc_ry == 20.0
    assert chosen.kspacing == study.data.scans["kspacing"].suggested.value
    assert chosen.kpoints is None

    # reading it again replaces the document
    window.documents.setCurrentWidget(study)
    window.show_study()
    qtbot.waitUntil(lambda: study not in window.study_documents(), timeout=10000)
    qtbot.waitUntil(lambda: len(window.study_documents()) == 1, timeout=10000)
    assert isinstance(window.study_documents()[0], StudyDocument)


# ---------------------------------------------------------------------- equation of state
def test_equation_of_state_type(qtbot, dialog) -> None:
    dialog.set_calculation_type("eos")
    dialog.refresh()
    assert not dialog.eos_box.isHidden()
    assert dialog.scan_box.isHidden()
    options = dialog.options()
    assert (options.study, options.calculation) == ("eos", "scf")
    assert (options.scan.volume_range, options.scan.volume_points) == (0.06, 7)
    assert options.scan.relax_ions is None
    workflow = dialog.workflow()
    assert workflow.name.startswith("EOS: ")
    assert len(tabs(dialog)) == 7  # the SCF is the point at V × 1 (Si: ions not free)
    assert not dialog.relax_box.isEnabled()
    dialog.eos_start.setCurrentIndex(dialog.eos_start.findData("vc-relax"))
    dialog.eos_relax.setCurrentIndex(dialog.eos_relax.findData("yes"))
    dialog.eos_points.setValue(9)
    dialog.refresh()
    options = dialog.options()
    assert (options.calculation, options.scan.relax_ions) == ("vc-relax", True)
    assert dialog.relax_box.isEnabled()  # the relaxation's thresholds apply
    assert len(tabs(dialog)) == 10  # the relaxation and 9 volumes
    other = CalculationSetupDialog(si(), Config.load())
    qtbot.addWidget(other)
    other.set_options(options)
    assert other.options().scan == options.scan
    assert other.options().calculation == "vc-relax"
    assert other.options().study == "eos"


def synthetic_eos():
    import numpy as np

    from pwgui.core.analysis.eos import fit_birch_murnaghan
    from pwgui.core.structure import edit
    from pwgui.core.workflow.studies import EosData, EosPoint
    from tests.unit.workflow.test_studies import bm3

    base = si()
    points = []
    for scale in (0.94, 0.97, 1.0, 1.03, 1.06):
        s = edit.volume_scaled(base, scale)
        points.append(EosPoint(f"V_{scale:.3f}", scale, s.volume, bm3(s.volume), 0.0, s))
    fit = fit_birch_murnaghan([p.volume for p in points], [p.energy_ev for p in points], 2)
    assert np.isclose(fit.v0, 40.9)
    return EosData("EOS: Si", "low", False, tuple(points), fit, "", (), base)


def test_eos_document(qtbot, window, tmp_path) -> None:
    from pwgui.gui.documents.study import EosDocument

    data = synthetic_eos()
    doc = EosDocument(data, tmp_path)
    qtbot.addWidget(doc)
    assert "B₀ = 91" in doc.summary.text()
    assert doc.warnings.isHidden()
    curves = doc.energy_plot.curves()
    assert list(curves) == ["Birch–Murnaghan fit"]
    assert len(doc.energy_plot.points()["Runs"]) == 5
    assert doc.energy_plot.lines()["v0"][0] == pytest.approx(40.9 / 2)
    assert doc.table.rowCount() == 5
    assert doc.table.item(0, 5).text() in ("+0.000", "-0.000")  # exact data: no residual
    doc.structure_requested.connect(window.open_eos_structure)
    count = window.documents.count()
    doc.structure_button.click()
    assert window.documents.count() == count + 1
    opened = window.current_structure().structure
    assert opened.volume == pytest.approx(40.9, rel=1e-6)
    assert opened.provenance["parent"] == data.base.id


@pytest.mark.skipif(sys.platform == "win32", reason="fake programs are POSIX scripts")
def test_eos_runs_and_opens(qtbot, window, monkeypatch) -> None:
    from pwgui.gui.documents.study import EosDocument

    doc = window.open_example("Si (diamond)")
    library = window.pseudo_library()
    options = CalcOptions(study="eos", scan=ScanOptions(volume_points=5))
    calc = build_pw(doc.structure, {"Si": library.choose("Si")}, options)
    job = window.submit_workflow(plan_study(calc, options, "Si"), RunSpec(), "Si EOS")
    qtbot.waitUntil(lambda: job.finished, timeout=60000)
    assert job.status == "done", job.message
    window.open_workflow_step(job, "V_0.940")
    qtbot.waitUntil(lambda: bool(window.study_documents()), timeout=10000)
    (eos,) = window.study_documents()
    assert isinstance(eos, EosDocument)
    assert window.tab_title(eos) == "EOS: Si EOS"
    # the fake pw.x writes one XML (one volume) for every run: no fit, and the reason
    assert eos.summary.text().startswith("No fit: An equation of state needs at least 5")
    assert not eos.structure_button.isEnabled()
    assert eos.table.rowCount() == 5
