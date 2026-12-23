# SPDX-License-Identifier: GPL-3.0-or-later
"""The phonon document and its place in the main window and the setup dialog (M6 WP1)."""

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.phonon_data import load_phonons
from pwgui.core.workflow.recipes import plan_workflow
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
