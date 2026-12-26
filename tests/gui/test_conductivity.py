# SPDX-License-Identifier: GPL-3.0-or-later
"""The thermal conductivity document and its setup fields (M9 WP2)."""

import dataclasses

import numpy as np
import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.conductivity import (
    Conductivity,
    ConductivityData,
    ConductivitySettings,
)
from pwgui.gui import main_window
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.documents.conductivity import ConductivityDocument

pytestmark = pytest.mark.gui


def si() -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=5.40), label="Si")


def data(settings=ConductivitySettings(), zz: float = 1.0, **changes) -> ConductivityData:  # noqa: B008
    t = np.array([100.0, 300.0, 600.0])
    tensor = np.outer(30000 / t, [1, 1, zz, 0, 0, 0])
    result = Conductivity(
        settings.mesh or (19, 19, 19),
        t,
        tensor,
        np.tile([1e3, 1e2, 1e4], (3, 1)),
        np.outer(tensor[:, :3].mean(axis=1), [0.5, 0.2, 0.3]),
        0.0,
    )
    found = ConductivityData("Si", "done", si(), (3, 3, 3), 16, 0.03, settings, result, result)
    return dataclasses.replace(found, **changes)


@pytest.fixture
def document(qtbot, tmp_path):
    asked = []

    def load(workdir, settings, stopped):
        asked.append(settings)
        assert not stopped()
        if settings.mesh == (1, 1, 1):
            raise RuntimeError("phono3py failed")
        return data(settings, notes=("use a denser mesh",))

    doc = ConductivityDocument(data(), tmp_path, load=load)
    qtbot.addWidget(doc)
    doc.asked = asked
    return doc


def test_document(document, tmp_path) -> None:
    assert "κ = 100 W/(m·K)" in document.summary.text()
    assert "16 runs of 3×3×3 cells" in document.summary.text()
    assert document.notes.isHidden()
    assert set(document.plot.curves()) == {"average"}  # the same in every direction
    assert [document.table.item(1, c).text() for c in (0, 1, 2, 5)] == ["300", "100", "100", "0"]
    x, y = document.path_plot.curves()["300 K"]
    assert list(x) == pytest.approx([1, 2, 3])  # 10, 100 and 1000 nm
    assert list(y) == pytest.approx([20, 70, 100])
    document.ask_csv = lambda: str(tmp_path / "k.csv")
    document.export_csv()
    assert (tmp_path / "k.csv").read_text().count("\n") == 4


def test_directions(qtbot, tmp_path) -> None:
    doc = ConductivityDocument(data(zz=0.5), tmp_path)
    qtbot.addWidget(doc)
    assert set(doc.plot.curves()) == {"average", "xx", "yy", "zz"}


def test_recompute(qtbot, document) -> None:
    document.mesh[0].setValue(11)
    document.method.setCurrentIndex(document.method.findData("exact"))
    document.isotopes.setChecked(False)
    document.compute_button.click()
    document.recompute()  # one at a time
    qtbot.waitUntil(lambda: not document.busy)
    assert document.asked == [ConductivitySettings((11, 19, 19), "exact", False)]
    assert document.notes.text() == "Warning: use a denser mesh"
    for box in document.mesh:
        box.setValue(1)
    document.compute_button.click()
    qtbot.waitUntil(lambda: not document.busy)
    assert document.summary.text() == "phono3py failed"


def test_no_result(qtbot, tmp_path) -> None:
    doc = ConductivityDocument(data(result=None, error="imaginary phonons"), tmp_path)
    qtbot.addWidget(doc)
    assert "imaginary phonons" in doc.summary.text()
    assert doc.table.rowCount() == 0
    assert not doc.csv_button.isEnabled()


def test_window(qtbot, tmp_path, monkeypatch) -> None:
    window = main_window.MainWindow()
    qtbot.addWidget(window)
    monkeypatch.setattr(main_window, "study_kind", lambda _path: "phono3py")
    monkeypatch.setattr(main_window, "load_study", lambda _path: data())
    window.open_study(tmp_path, "Si")
    qtbot.waitUntil(lambda: bool(window.study_documents()))
    assert window.tab_title(window.study_documents()[0]) == "Thermal conductivity: Si"
    waiting = data(result=None, state="running", error="Not all runs have finished")
    monkeypatch.setattr(main_window, "load_study", lambda _path: waiting)
    window.open_study(tmp_path, "Si")
    qtbot.waitUntil(lambda: "Not all runs" in window.statusBar().currentMessage())
    assert window.study_documents() == []


def test_setup(qtbot) -> None:
    dialog = CalculationSetupDialog(si(), Config.load())
    qtbot.addWidget(dialog)
    dialog.calc_type.setCurrentIndex(dialog.calc_type.findData("phono3py"))
    assert not dialog.phonopy_box.isHidden()
    assert dialog.phonon_displacement.isHidden()
    assert not dialog.conductivity_runs.isHidden()
    options = dialog.options()
    assert options.study == "phono3py"
    assert options.scan.conductivity_runs is None
    dialog.conductivity_runs.setValue(20)
    dialog.conductivity_displacement.setValue(0.02)
    options = dialog.options()
    other = CalculationSetupDialog(si(), Config.load())
    qtbot.addWidget(other)
    other.set_options(options)
    scan = other.options().scan
    assert (scan.conductivity_runs, scan.conductivity_displacement) == (20, 0.02)
    dialog.calc_type.setCurrentIndex(dialog.calc_type.findData("phonopy"))
    assert dialog.conductivity_runs.isHidden()
    assert not dialog.phonon_displacement.isHidden()


def test_figure_of_merit(qtbot, tmp_path, monkeypatch) -> None:
    from pwgui.core.workflow.transport_data import TransportData
    from pwgui.gui.documents import transport

    ones = np.ones((1, 2, 3))
    coefficients = TransportData(
        "Si", "btp2t", "done", np.array([300.0]), np.array([0.0, 0.1]), np.zeros((1, 2)),
        1e19 * ones, 2e-4 * ones, 1e14 * ones,
    )  # fmt: skip
    doc = transport.TransportDocument(coefficients, tmp_path)
    qtbot.addWidget(doc)
    assert doc.zt_row.isHidden()
    doc.quantity.setCurrentIndex(doc.quantity.findData("zt"))
    assert not doc.zt_row.isHidden()
    doc.tau.setValue(10)
    doc.lattice.setValue(2)
    assert doc.plot.curves()["300 K"][1] == pytest.approx([0.4, 0.4])
    monkeypatch.setattr(transport, "load_lattice", lambda _folder, _own: data())
    doc.ask_study = lambda: ""
    doc.use_study()  # cancelled
    assert doc.study is None
    doc.ask_study = lambda: str(tmp_path)
    doc.lattice_button.click()
    qtbot.waitUntil(lambda: doc.study is not None)
    assert doc.plot.curves()["300 K"][1] == pytest.approx([1.2 / 101] * 2)
    assert doc.lattice_text.text() == "from Si"
    doc.lattice.setValue(3)  # a number again
    assert doc.study is None

    def refuse(_folder, _own):
        raise RuntimeError("not a study")

    monkeypatch.setattr(transport, "load_lattice", refuse)
    doc.lattice_button.click()
    qtbot.waitUntil(lambda: doc.lattice_text.text() == "not a study")
