# SPDX-License-Identifier: GPL-3.0-or-later
"""The Fermi surface document, its setup fields and menu entries (M9 WP4)."""

import dataclasses

import numpy as np
import pytest
from ase.build import bulk
from PySide6.QtCore import Qt

from pwgui.config import Config
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.fermi_data import FermiData, Sheet
from pwgui.gui import main_window
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.documents.fermi import FermiDocument

pytestmark = pytest.mark.gui


def sheet(band: int, spin: int = 0, speed: float = 1e6) -> Sheet:
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    faces = np.array([[0, 1, 2], [0, 1, 3]])
    velocity = np.tile([speed, 0, 0], (2, 1))
    return Sheet(band, spin, vertices, faces, np.full(2, speed), velocity, "closed")


def surface(**changes) -> FermiData:
    data = FermiData(
        "Al",
        "fsnscf",
        "done",
        fermi_ev=7.85,
        sheets=(sheet(2), sheet(3), sheet(3, speed=5e5)),
        zone=np.zeros((1, 2, 3)),
        dos=0.43,
        electrons=3.0,
        nelec=3.0,
    )
    return dataclasses.replace(data, **changes)


@pytest.fixture
def document(qtbot, tmp_path):
    asked = []

    def load(workdir, offset, factor):
        asked.append((workdir, offset, factor))
        if offset > 1:
            raise RuntimeError("no such energy")
        return surface(offset_ev=offset, interpolation=factor, notes=("too coarse",))

    doc = FermiDocument(surface(), tmp_path, load=load)
    qtbot.addWidget(doc)
    doc.asked = asked
    yield doc
    doc.dispose()


def cell(doc, row: int, column: int) -> str:
    return doc.table.item(row, column).text()


def test_table_and_colors(document) -> None:
    assert document.table.rowCount() == 2  # the pieces of a band share a row
    assert [cell(document, 1, c) for c in (0, 1, 2, 3, 4)] == ["3", "–", "2", "2.000", "7.50"]
    assert "7.850 eV" in document.summary.text()
    assert document.notes.isHidden()
    assert [c for _, c in document.view.drawn] == ["speed"] * 3
    document.color.setCurrentIndex(document.color.findData("band"))
    colors = [c for _, c in document.view.drawn]
    assert colors[0] != colors[1] == colors[2]
    assert document.color.findData("spin") == -1  # nothing to tell apart
    document.table.item(1, 0).setCheckState(Qt.CheckState.Unchecked)
    assert [s.band for s, _ in document.view.drawn] == [2]


def test_spin(qtbot, tmp_path) -> None:
    doc = FermiDocument(surface(nspin=2, sheets=(sheet(5), sheet(5, spin=1))), tmp_path)
    qtbot.addWidget(doc)
    assert [cell(doc, r, 1) for r in (0, 1)] == ["up", "down"]
    doc.color.setCurrentIndex(doc.color.findData("spin"))
    assert len({c for _, c in doc.view.drawn}) == 2
    doc.dispose()


def test_recompute(qtbot, document, tmp_path) -> None:
    document.energy.setValue(-0.2)
    document.interpolation.setValue(8)
    document.compute_button.click()
    assert not document.compute_button.isEnabled()
    document.recompute()  # one at a time
    qtbot.waitUntil(lambda: not document.busy)
    assert document.asked == [(tmp_path, -0.2, 8)]
    assert "-0.200 eV from E_F" in document.summary.text()
    assert document.notes.text() == "Warning: too coarse"
    document.energy.setValue(2)
    document.compute_button.click()
    qtbot.waitUntil(lambda: not document.busy)
    assert "no such energy" in document.summary.text()


def test_csv(document, tmp_path) -> None:
    document.ask_csv = lambda: ""
    document.export_csv()
    document.ask_csv = lambda: str(tmp_path / "fs.csv")
    document.export_csv()
    lines = (tmp_path / "fs.csv").read_text().splitlines()
    assert lines[0].startswith("band,spin,kx")
    assert len(lines) == 1 + 6


@pytest.fixture
def window(qtbot):
    w = main_window.MainWindow()
    qtbot.addWidget(w)
    return w


def test_window(qtbot, window, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(main_window, "load_fermi", lambda _path: surface())
    window.open_fermi(tmp_path, "Al & co")
    qtbot.waitUntil(lambda: bool(window.fermi_documents()))
    assert window.tab_title(window.fermi_documents()[0]) == "Fermi surface: Al & co"
    window.open_fermi(tmp_path, "Al & co")  # opened again: replaced, not doubled
    qtbot.waitUntil(lambda: bool(window.fermi_documents()))
    assert len(window.fermi_documents()) == 1
    monkeypatch.setattr(
        main_window, "load_fermi", lambda _path: surface(error="the step is running")
    )
    window.open_fermi(tmp_path / "other", "Fe")
    qtbot.waitUntil(lambda: "the step is running" in window.statusBar().currentMessage())
    assert len(window.fermi_documents()) == 1


def test_show_without_a_workflow(window) -> None:
    window.act_fermi_results.trigger()
    assert "Select a workflow" in window.statusBar().currentMessage()


def test_setup_fields(qtbot) -> None:
    al = Structure.from_ase(bulk("Al", "fcc", a=4.05), label="Al")
    dialog = CalculationSetupDialog(al, Config.load())
    qtbot.addWidget(dialog)
    assert not dialog.fs_kspacing.isEnabled()
    dialog.property_checks["fermi_surface"].setChecked(True)
    assert dialog.fs_kspacing.isEnabled()
    dialog.fs_kspacing.setValue(0.21)
    options = dialog.options()
    assert "fermi_surface" in options.properties
    assert options.post.fermi_kspacing == pytest.approx(0.21)
    other = CalculationSetupDialog(al, Config.load())
    qtbot.addWidget(other)
    other.set_options(options)
    assert other.options().post.fermi_kspacing == pytest.approx(0.21)
