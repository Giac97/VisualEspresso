# SPDX-License-Identifier: GPL-3.0-or-later
"""The exciton document (M6 WP14), from replayed real runs."""

import sys
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.exciton import load_exciton_run
from pwgui.core.workflow.recipes import plan_workflow
from pwgui.gui.documents.exciton import FULL_SIZE, ExcitonDocument
from pwgui.gui.main_window import MainWindow

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform == "win32", reason="the fake programs are POSIX scripts"),
]
DATA = Path(__file__).parents[1] / "data"
POST = PostOptions(
    path_density=8.0, gw_kspacing=0.7, gw_nbnd=14, gw_block_ry=3.0, gw_rim_points=20000
)


@pytest.fixture
def cfg(fake_qe) -> Config:
    return Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"), yambo_bin_dir=fake_qe)


@pytest.fixture
def finished(cfg, post_run, tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-gw")))
    monkeypatch.setenv("PWGUI_FAKE_EXCITON", str(post_run("si-exciton")))
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    options = CalcOptions(
        occupations="fixed", overrides={"system": {"ecutwfc": 20.0, "ecutrho": 80.0}}
    )
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    calc = build_pw(s, {"Si": library.get("Si_ONCV_PBE-1.2.upf")}, options)
    job = submit_workflow(plan_workflow(calc, ["bse"], POST), tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=90) == "done"
    return tmp_path / "wf"


@pytest.fixture
def doc(qtbot, finished, cfg):
    document = ExcitonDocument(load_exciton_run(finished), 1, lambda: cfg)
    qtbot.addWidget(document)
    yield document
    document.dispose()


def test_pairs(qtbot, doc, tmp_path, monkeypatch) -> None:
    assert not doc.export_button.isEnabled()
    qtbot.waitUntil(lambda: doc.weights is not None, timeout=10000)
    assert "degenerate states 1 to 3" in doc.summary.text()
    pairs = doc.weights.pairs
    assert doc.table.rowCount() == len(pairs.share)
    assert doc.table.item(0, 0).text() == str(pairs.valence[0])
    assert doc.table.item(0, 3).text() == f"{100 * pairs.share[0]:.1f} %"
    marks = doc.band_plot.points()["Exciton"]
    gap = doc.run.bands.qp_gap
    assert any(y <= gap.vbm_ev + 1e-6 for _, y in marks)  # holes
    assert any(y >= gap.cbm_ev - 1e-6 for _, y in marks)  # electrons
    sizes = doc.band_plot._points["Exciton"][1].data["size"]
    assert 0 < sizes.min() < sizes.max() < FULL_SIZE
    assert "not on this path" in doc.off_path.text()
    monkeypatch.setattr(doc, "ask_csv_path", lambda name: str(tmp_path / name))
    doc.export_button.click()
    qtbot.waitUntil(lambda: "Wrote" in doc.export_note.text(), timeout=5000)
    assert (tmp_path / "exciton-1.csv").read_text().startswith("valence_band,")


def test_wavefunction(qtbot, doc) -> None:
    assert doc.view.volume is None
    assert not doc.level.isEnabled()
    assert [doc.atom.itemText(i) for i in range(doc.atom.count())] == ["Si (atom 1)", "Si (atom 2)"]
    doc.compute_button.click()
    assert not doc.compute_button.isEnabled()
    qtbot.waitUntil(lambda: doc.wave is not None, timeout=10000)
    assert doc.compute_button.isEnabled()
    assert len(doc.view.atoms) == 54
    assert np.allclose(doc.view.centres, [doc.wave.hole])
    assert "denser mesh" in doc.wave_text.text()
    assert doc.view.isosurfaces[0].level == pytest.approx(0.2)
    doc.level.setValue(50)
    qtbot.waitUntil(lambda: doc.view.isosurfaces[0].level == pytest.approx(0.5), timeout=5000)
    doc.restyle()


def test_errors_clear_the_picture(qtbot, doc, monkeypatch) -> None:
    doc.compute_wavefunction()
    qtbot.waitUntil(lambda: doc.wave is not None, timeout=10000)
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "exciton")
    doc.state.setValue(5)  # another exciton: both are asked for again
    qtbot.waitUntil(lambda: "Error" in doc.wave_text.text(), timeout=10000)
    qtbot.waitUntil(lambda: "Error" in doc.summary.text(), timeout=10000)
    assert doc.wave is None
    assert doc.view.volume is None
    assert doc.weights is None
    assert doc.table.rowCount() == 0
    assert doc.band_plot.points() == {}
    assert doc.compute_button.isEnabled()


def test_opens_from_the_absorption(qtbot, finished, cfg) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.config = cfg
    window.open_bse(finished, "Si")
    qtbot.waitUntil(lambda: bool(window.bse_documents()), timeout=10000)
    absorption = window.bse_documents()[0]
    absorption.exciton_button.click()
    qtbot.waitUntil(lambda: bool(window.exciton_documents()), timeout=10000)
    document = window.exciton_documents()[0]
    assert document.state.value() == 1
    absorption.table.cellDoubleClicked.emit(3, 0)  # the open document changes
    assert window.exciton_documents() == [document]
    assert document.state.value() == 4
    assert window.documents.currentWidget() is document
    window.close_tab(window.documents.indexOf(document))
    assert window.exciton_documents() == []


def test_runs_it_cannot_open(qtbot, finished) -> None:
    (finished / "steps/p2y/SAVE/ns.wf").unlink()
    window = MainWindow()
    qtbot.addWidget(window)
    window.open_exciton(finished, "Si", 1)
    qtbot.waitUntil(lambda: "cluster" in window.statusBar().currentMessage(), timeout=10000)
    assert window.exciton_documents() == []
