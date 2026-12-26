# SPDX-License-Identifier: GPL-3.0-or-later
"""The trajectory document (M7 WP3), its menu entry, and MD in the monitor and the setup dialog."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from pwgui.core.md import load_trajectory
from pwgui.core.qe.pw_out import read_pw_out
from pwgui.gui.documents.monitor import visible_plots
from pwgui.gui.documents.trajectory import TrajectoryDocument
from pwgui.gui.main_window import MainWindow

from ..unit.test_md import trajectory

pytestmark = pytest.mark.gui
OUT = Path(__file__).parents[1] / "data" / "qe" / "out"


@pytest.fixture
def doc(qtbot, tmp_path):
    """Two species on a random walk."""
    rng = np.random.default_rng(6)
    walk = np.cumsum(rng.normal(scale=0.05, size=(1000, 8, 3)), axis=0)
    t = trajectory(walk, np.eye(3) * 6, ["Na"] * 4 + ["Cl"] * 4, thermostat="svr", target_k=300.0,
                   coupling_steps=100.0)  # fmt: skip
    doc = TrajectoryDocument(t, tmp_path, "salt")
    qtbot.addWidget(doc)
    qtbot.waitUntil(lambda: doc.analysis is not None, timeout=60000)
    yield doc
    doc.dispose()


def value(doc: TrajectoryDocument, name: str) -> str:
    rows = {
        doc.table.item(r, 0).text(): doc.table.item(r, 1).text()
        for r in range(doc.table.rowCount())
    }
    return rows[name]


def test_analysis(qtbot, doc) -> None:
    assert set(doc.energy_plot.curves()) == {"potential", "potential + kinetic"}
    lines = doc.temperature_plot.lines()
    assert lines["target"][0] == 300
    assert lines["mean"][0] == pytest.approx(300)
    assert list(doc.rdf_plot.curves()) == ["Na–Na", "Na–Cl", "Cl–Cl"]
    assert list(doc.msd_plot.curves()) == ["Na", "Cl"]
    assert "cm²/s" in value(doc, "Diffusion of Na")
    doc.pair.setCurrentIndex(doc.pair.findText("Na–Cl"))
    assert list(doc.rdf_plot.curves()) == ["Na–Cl"]
    assert "Only 0.80 ps" in doc.notes.text()


def test_settings(qtbot, doc) -> None:
    assert doc.skip.value() == pytest.approx(0.2, abs=0.001)
    before = doc.analysis
    doc.rmax.setValue(4.0)
    qtbot.waitUntil(lambda: doc.analysis is not before, timeout=60000)
    assert max(doc.rdf_plot.curves()["Na–Na"][0]) < 4.0
    before = doc.analysis
    doc.skip.setValue(0.5)
    qtbot.waitUntil(lambda: doc.analysis is not before, timeout=60000)
    assert doc.fit_to.value() == pytest.approx(0.1, abs=0.001)  # follows the part analysed
    assert doc.temperature_plot.lines()["skip"][0] == pytest.approx(0.5)
    doc.fit_from.setValue(0.3)  # past the end of the fit
    qtbot.waitUntil(lambda: "Error" in doc.status.text(), timeout=60000)


def test_player(doc) -> None:
    doc.advance()
    assert doc.slider.value() == 2  # 1000 steps in about 400 pictures
    assert "0.002 ps" in doc.frame_label.text()
    fractional = doc.view.atoms.get_scaled_positions(wrap=False)
    assert fractional.min() > -0.01
    assert fractional.max() < 1.01
    doc.slider.setValue(999)
    doc.advance()
    assert doc.slider.value() == 0
    doc.play_button.click()
    assert doc._timer.isActive()
    doc.play_button.click()
    assert not doc._timer.isActive()


def test_export(qtbot, doc, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(doc, "ask_folder", lambda: str(tmp_path))
    doc.csv_button.click()
    qtbot.waitUntil(lambda: "Wrote" in doc.status.text(), timeout=5000)
    assert (tmp_path / "msd.csv").read_text().startswith("lag (ps),MSD Na")
    target = tmp_path / "t.xyz"
    monkeypatch.setattr(doc, "ask_xyz_path", lambda: str(target))
    doc.xyz_button.click()
    qtbot.waitUntil(lambda: str(target) in doc.status.text(), timeout=60000)
    assert target.is_file()


def test_main_window(qtbot, tmp_path, monkeypatch) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.act_trajectory.trigger()  # nothing selected
    assert "Select" in window.statusBar().currentMessage()
    shutil.copy(OUT / "si-md.out", tmp_path / "pw.out")
    monkeypatch.setattr(window, "_run_target", lambda: (tmp_path, "Si", (True, True, True)))
    window.act_trajectory.trigger()
    qtbot.waitUntil(lambda: len(window.trajectory_documents()) == 1, timeout=60000)
    (doc,) = window.trajectory_documents()
    assert window.tab_title(doc) == "Trajectory: Si"
    qtbot.waitUntil(lambda: doc.analysis is not None, timeout=60000)
    assert "too few steps" in value(doc, "Diffusion of Si")
    shutil.copy(OUT / "si-relax.out", tmp_path / "pw.out")
    window.act_trajectory.trigger()
    qtbot.waitUntil(lambda: "no molecular" in window.statusBar().currentMessage(), timeout=60000)
    assert window.trajectory_documents() == []


def test_monitor_plots_the_temperature() -> None:
    assert "temperature" in visible_plots(None, read_pw_out(OUT / "si-md.out"))
    assert "temperature" not in visible_plots(None, read_pw_out(OUT / "si-relax.out"))
    assert len(load_trajectory(OUT / "si-md.out")) == 12
