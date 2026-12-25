# SPDX-License-Identifier: GPL-3.0-or-later
"""The phonon document and its place in the main window and the setup dialog (M6 WP1)."""

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, PostOptions, ScanOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.phonon_data import load_phonons
from pwgui.core.workflow.recipes import plan_from_options, plan_workflow
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.documents.phonons import PhononDocument, phonon_summary
from pwgui.gui.main_window import MainWindow

DATA = Path(__file__).parents[1] / "data"
pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts"),
]


@pytest.fixture
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def si() -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")


@pytest.fixture
def finished(lib, fake_qe, post_run, tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-phonons")))
    calc = build_pw(si(), {"Si": lib.get("Si_ONCV_PBE-1.2.upf")}, CalcOptions(occupations="fixed"))
    post = PostOptions(phonon_qspacing=1.0, path_density=10)
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    job = submit_workflow(plan_workflow(calc, ["phonons"], post), tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=60) == "done"
    check_workflow(tmp_path / "wf")
    return tmp_path / "wf"


def test_document(qtbot, finished, tmp_path, monkeypatch) -> None:
    doc = PhononDocument(load_phonons(finished), finished)
    qtbot.addWidget(doc)
    curves = doc.band_plot.curves()
    assert len(curves) == 6
    assert np.nanmax(curves["mode 6"][1]) == pytest.approx(517.2, abs=0.1)
    assert [t for _, t in doc.band_plot.x_ticks()][:2] == ["Γ", "X"]
    assert set(doc.dos_plot.curves()) == {"Total"}  # one kind: its DOS is the total
    assert doc.band_plot.ranges()[1] == pytest.approx(doc.dos_plot.ranges()[1])
    doc.unit.setCurrentIndex(doc.unit.findData("THz"))
    assert np.nanmax(doc.band_plot.curves()["mode 6"][1]) == pytest.approx(15.505, abs=0.01)
    assert "THz" in doc.frequency_table.horizontalHeaderItem(1).text()
    assert "no imaginary modes" in doc.summary.text()

    (free_energy,) = doc.thermo_plot.curves().values()
    assert free_energy[1][0] == pytest.approx(124.0, abs=0.1)
    doc.quantity.setCurrentIndex(doc.quantity.findData("heat_capacity"))
    (heat,) = doc.thermo_plot.curves().values()
    assert heat[1][0] == 0
    assert doc.thermo_table.rowCount() == len(heat[0])

    target = tmp_path / "out.csv"
    monkeypatch.setattr(doc, "ask_csv_path", lambda name: str(target))
    doc.export_button.click()
    qtbot.waitUntil(lambda: "Wrote" in doc.export_note.text(), timeout=5000)
    assert target.read_text().startswith("distance")
    doc.restyle()


def test_imaginary_modes_are_said_in_words(qtbot, finished) -> None:
    data = load_phonons(finished)
    assert data.dispersion is not None
    shifted = dataclasses.replace(
        data.dispersion, frequencies_cm1=data.dispersion.frequencies_cm1 - 80
    )
    unstable = dataclasses.replace(
        data, dispersion=shifted, thermo=None, thermo_note="Unstable: no free energy."
    )
    assert "Warning: imaginary modes" in phonon_summary(unstable)
    doc = PhononDocument(unstable, finished)
    qtbot.addWidget(doc)
    assert doc.band_plot.ranges()[1][0] < -80
    assert doc.thermo_plot.curves() == {}
    assert doc.thermo_note.text() == "Unstable: no free energy."
    doc.tabs.setCurrentIndex(2)
    assert doc.csv_text() is None


def test_main_window_opens_it(qtbot, finished) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    assert window.workflow_actions["Phonons (DFPT)"].isEnabled()
    window.open_phonons(finished, "Si")
    qtbot.waitUntil(lambda: bool(window.phonon_documents()), timeout=10000)
    (doc,) = window.phonon_documents()
    assert window.tab_title(doc) == "Phonons: Si"


def test_setup_dialog(qtbot, lib) -> None:
    dialog = CalculationSetupDialog(si(), Config(), library=lib)
    qtbot.addWidget(dialog)
    assert not dialog.ph_qspacing.isEnabled()
    dialog.set_calculation_type("phonons")  # an SCF with the property ticked
    assert dialog.calc_type.currentData() == "scf"
    assert dialog.properties() == ("phonons",)
    assert dialog.ph_qspacing.isEnabled()
    assert dialog.path_edit.isEnabled()  # the path is the band structure's
    dialog.ph_qspacing.setValue(1.0)
    options = dataclasses.replace(
        dialog.options(),
        post=dataclasses.replace(
            dialog.post_options(), phonon_tr2=1e-15, phonon_asr="simple", phonon_dos_step_cm1=2.0
        ),
    )
    dialog.set_options(options)
    post = dialog.post_options()
    assert (post.phonon_qspacing, post.phonon_tr2, post.phonon_asr) == (1.0, 1e-15, "simple")
    assert post.phonon_dos_step_cm1 == 2.0  # no field shows it: kept


def test_modes_are_animated(qtbot, finished) -> None:
    doc = PhononDocument(load_phonons(finished), finished)
    qtbot.addWidget(doc)
    assert doc.mode_view.view is None  # nothing is read before the tab is shown
    doc.tabs.setCurrentIndex(3)
    qtbot.waitUntil(lambda: doc.branch.count() == 6, timeout=10000)
    assert doc.q_point.itemText(0).startswith("Γ")
    doc.branch.setCurrentIndex(5)
    assert doc.mode_view.view is not None
    assert len(doc.mode_view.view.atoms) == 2
    assert "517" in doc.mode_view.note.text()
    x = next(i for i in range(doc.q_point.count()) if doc.q_point.itemText(i).startswith("X"))
    doc.q_point.setCurrentIndex(x)
    qtbot.waitUntil(lambda: len(doc.mode_view.view.atoms) > 2, timeout=10000)
    assert doc.branch.currentIndex() == 5  # the branch stays
    assert "cells" in doc.mode_view.note.text()
    doc.dispose()


# ---------------------------------------------------------------------- phonopy (M9 WP1)
@pytest.fixture
def displaced(lib, fake_qe, post_run, tmp_path, monkeypatch) -> Path:
    pytest.importorskip("phonopy")
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-phonopy")))
    options = CalcOptions(
        occupations="fixed",
        kspacing=0.55,
        study="phonopy",
        scan=ScanOptions(phonon_supercell=(2, 2, 2)),
    )
    calc = build_pw(si(), {"Si": lib.get("Si_ONCV_PBE-1.2.upf")}, options)
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    job = submit_workflow(plan_from_options(calc, options, "Si"), tmp_path / "fd", cfg, RunSpec())
    assert job.wait(timeout_s=60) == "done"
    return tmp_path / "fd"


def test_displacements_open_as_phonons(qtbot, displaced) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.open_study(displaced, "Si")
    qtbot.waitUntil(lambda: bool(window.phonon_documents()), timeout=20000)
    (doc,) = window.phonon_documents()
    assert not window.study_documents()
    assert "finite displacements in 2×2×2 cells (phonopy)" in doc.summary.text()
    assert "DFPT" not in doc.summary.text()
    noted = dataclasses.replace(doc.data, notes=("The crystal is not at a minimum.",))
    assert "Note: The crystal is not at a minimum." in phonon_summary(noted)
    doc.tabs.setCurrentIndex(3)  # the modes come from phonopy too
    qtbot.waitUntil(lambda: doc.q_modes is not None, timeout=20000)
    assert doc.branch.count() == 6


def test_displacements_in_the_setup_dialog(qtbot, lib) -> None:
    pytest.importorskip("phonopy")
    dialog = CalculationSetupDialog(si(), Config(), library=lib)
    qtbot.addWidget(dialog)
    dialog.set_calculation_type("phonopy")
    assert not dialog.phonopy_box.isHidden()
    assert not dialog.start_box.isHidden()
    assert dialog.eos_box.isHidden()
    assert dialog.options().scan.phonon_supercell is None
    assert [box.value() for box in dialog.phonon_repeats] == [4, 4, 4]  # 10 Å
    assert not dialog.phonon_repeats[0].isEnabled()
    assert dialog.phonon_size.text() == "Each run has 128 atoms."
    dialog.phonon_width.setValue(13)
    assert "Warning" in dialog.phonon_size.text()  # 5×5×5 cells: 250 atoms
    dialog.phonon_auto.setChecked(False)
    for box, n in zip(dialog.phonon_repeats, (2, 2, 1), strict=True):
        box.setValue(n)
    dialog.phonon_displacement.setValue(0.02)
    scan = dialog.options().scan
    assert (scan.phonon_supercell, scan.phonon_displacement) == ((2, 2, 1), 0.02)
    workflow = dialog.workflow()
    assert workflow.study is not None
    assert workflow.study.options["supercell"] == [2, 2, 1]
    other = CalculationSetupDialog(si(), Config(), library=lib)
    qtbot.addWidget(other)
    other.set_options(dialog.options())
    assert other.options().study == "phonopy"
    assert other.options().scan == scan


def test_thermal_expansion_in_the_setup_dialog(qtbot, lib) -> None:
    pytest.importorskip("phonopy")
    dialog = CalculationSetupDialog(si(), Config(), library=lib)
    qtbot.addWidget(dialog)
    dialog.set_calculation_type("qha")
    assert not dialog.phonopy_box.isHidden()
    assert not dialog.eos_box.isHidden()
    assert dialog.study_relax.isEnabled()
    dialog.phonon_auto.setChecked(False)
    dialog.eos_points.setValue(5)
    workflow = dialog.workflow()
    assert len(workflow.steps) == 1 + 4 + 5  # the SCF, four more volumes, a displacement each
    dialog.set_calculation_type("eos")
    assert dialog.eos_box.title() == "Equation of state"


def test_thermal_expansion_document(qtbot, tmp_path, monkeypatch) -> None:
    from pwgui.core.workflow.quasiharmonic import QhaData, VolumePoint
    from pwgui.gui.documents.quasiharmonic import QuasiHarmonicDocument
    from tests.unit.analysis.test_quasiharmonic import V0, einstein, solve

    result = solve(2.0)
    points = (VolumePoint("V_1.000", V0, 0.0, einstein(V0, 2.0), 517.0),)
    data = QhaData("Expansion", "done", si(), (2, 2, 2), points, result, "", ("A note.",))
    doc = QuasiHarmonicDocument(data, tmp_path)
    qtbot.addWidget(doc)
    assert "at 300 K" in doc.summary.text()
    assert doc.notes.text() == "Note: A note."
    assert doc.table.rowCount() == len(result.temperatures)
    (curve,) = doc.plot.curves().values()
    assert curve[1] == pytest.approx(1e6 * result.expansion)
    doc.quantity.setCurrentIndex(1)
    (curve,) = doc.plot.curves().values()
    assert curve[1] == pytest.approx(result.volume)
    monkeypatch.setattr(doc, "ask_csv_path", lambda name: str(tmp_path / name))
    doc.export_button.click()
    qtbot.waitUntil(lambda: "Wrote" in doc.export_note.text(), timeout=5000)
    lines = (tmp_path / "thermal-expansion.csv").read_text().splitlines()
    assert lines[0].startswith("T_K,V_A3,alpha_V_1_K")
    assert len(lines) == 1 + len(result.temperatures)
    waiting = dataclasses.replace(data, result=None, error="too few volumes")
    empty = QuasiHarmonicDocument(waiting, tmp_path)
    qtbot.addWidget(empty)
    assert "No thermal expansion: too few volumes" in empty.summary.text()
    assert not empty.export_button.isEnabled()
