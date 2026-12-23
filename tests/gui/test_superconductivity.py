# SPDX-License-Identifier: GPL-3.0-or-later
"""The superconductivity document and dialog fields (M6 WP13)."""

import numpy as np
import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, PostOptions
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.supercond import Eigenvalues, Gap, Spectrum
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.supercond_data import SupercondData
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.documents.superconductivity import SupercondDocument
from pwgui.gui.main_window import MainWindow

pytestmark = pytest.mark.gui


def data(**changes) -> SupercondData:
    w = np.linspace(0.1, 40.0, 400)
    a2f = 0.4 * np.exp(-(((w - 25) / 5) ** 2))
    cumulative = np.cumsum(2 * a2f / w) * (w[1] - w[0])
    gaps = tuple(
        Gap(t, gap, gap, gap, -0.001, 9, ok)
        for t, gap, ok in ((1.0, 0.7, True), (3.0, 0.5, True), (5.0, 0.01, False))
    )
    values = {
        "spectrum": Spectrum(w, a2f, cumulative, float(cumulative[-1]), 0.1),
        "eigenvalues": Eigenvalues(np.array([2.0, 4.0, 5.0]), np.array([1.2, 1.01, 0.9])),
        "mode": "isotropic",
        "gaps": gaps,
        "k_mesh": (18, 18, 18),
        "q_mesh": (9, 9, 9),
        **changes,
    }
    return SupercondData("Al", "done", **values)


def test_the_document(qtbot, tmp_path, monkeypatch) -> None:
    doc = SupercondDocument(data(), tmp_path)
    qtbot.addWidget(doc)
    assert set(doc.spectrum_plot.curves()) == {"α²F", "λ(ω)"}
    assert doc.gap_plot.curves()["Gap"] == ([1.0, 3.0], [0.7, 0.5])  # the converged ones
    assert doc.gap_plot.lines()["tc"][0] == pytest.approx(4.07, abs=0.02)
    assert "closes between 3 and 5 K" in doc.summary.text()
    assert "2Δ/k_BTc" in doc.summary.text()
    assert doc.table.rowCount() == 6
    assert doc.table.item(0, 2).text() == "0.7"
    assert "not converged" in doc.table.item(2, 2).text()
    assert doc.table.item(3, 1).text() == "1.2000"
    assert doc.notes.isHidden()
    monkeypatch.setattr(doc, "ask_csv_path", lambda name: str(tmp_path / name))
    doc.export_button.click()
    qtbot.waitUntil(lambda: "Wrote" in doc.export_note.text(), timeout=5000)
    assert (tmp_path / "superconductivity.csv").is_file()
    doc.restyle()


def test_another_muc_changes_the_estimate(qtbot, tmp_path) -> None:
    doc = SupercondDocument(data(), tmp_path)
    qtbot.addWidget(doc)
    before = doc.estimate.text()
    assert "Allen–Dynes" in before
    doc.muc.setValue(0.0)
    assert doc.estimate.text() != before
    doc.muc.setValue(0.5)
    assert "No superconductivity" in doc.estimate.text()


def test_an_anisotropic_gap(qtbot, tmp_path) -> None:
    gaps = (Gap(1.0, 0.7, 0.4, 1.1, -0.001, 9, True),)
    doc = SupercondDocument(data(mode="anisotropic", gaps=gaps, notes=("Beware.",)), tmp_path)
    qtbot.addWidget(doc)
    assert set(doc.gap_plot.curves()) == {"Highest", "Average", "Lowest"}
    assert "above 1 K" in doc.summary.text()
    assert "Warning: Beware." in doc.notes.text()


def test_without_a_gap(qtbot, tmp_path) -> None:
    doc = SupercondDocument(data(gaps=(), eigenvalues=None), tmp_path)
    qtbot.addWidget(doc)
    assert doc.gap_plot.isHidden()
    assert doc.table.rowCount() == 0


def test_the_window_opens_it(qtbot, tmp_path, monkeypatch) -> None:
    from pwgui.gui import main_window

    window = MainWindow()
    qtbot.addWidget(window)
    monkeypatch.setattr(main_window, "load_supercond", lambda _: data())
    for _ in range(2):  # the second replaces the first
        window.open_supercond(tmp_path, "Al")
        qtbot.waitUntil(lambda: len(window.supercond_documents()) == 1, timeout=10000)
    monkeypatch.setattr(
        main_window, "load_supercond", lambda _: SupercondData("Al", "failed", error="no luck")
    )
    window.open_supercond(tmp_path, "Al")
    qtbot.waitUntil(lambda: "no luck" in window.statusBar().currentMessage(), timeout=10000)
    assert window.supercond_documents() == []


def test_the_dialog(qtbot) -> None:
    from pathlib import Path

    library = PseudoLibrary([Path(__file__).parents[1] / "data" / "pseudos-metal"])
    library.refresh()
    al = Structure.from_ase(bulk("Al", "fcc", a=4.05), label="Al")
    dialog = CalculationSetupDialog(al, Config.load(), library=library)
    qtbot.addWidget(dialog)
    post = PostOptions(
        supercond_muc=0.13,
        supercond_gap="anisotropic",
        supercond_temperatures=(2.0, 4.0),
        supercond_fine_kspacing=0.12,
        supercond_fine_qspacing=0.24,
        supercond_smearing_ev=0.05,
        supercond_window_ev=0.3,
    )
    overrides = {"system": {"ecutwfc": 30.0, "ecutrho": 120.0}}
    dialog.set_options(
        CalcOptions(
            occupations="smearing",
            properties=("superconductivity",),
            post=post,
            overrides=overrides,
        )
    )
    assert dialog.options().post == post
    assert dialog.options().properties == ("superconductivity",)
    assert dialog.sc_muc.isEnabled()
    assert dialog.ph_qspacing.isEnabled()
    assert dialog.w90_form.itemAt(0, dialog.w90_form.ItemRole.FieldRole).widget().isEnabled()
    dialog.sc_temperatures.setText("")
    assert dialog.options().post.supercond_temperatures == ()  # chosen from Tc
    dialog.sc_temperatures.setText("two")
    assert dialog.options().post.supercond_temperatures == (0.0,)  # an issue, not automatic
    dialog.property_checks["superconductivity"].setChecked(False)
    assert not dialog.sc_muc.isEnabled()
