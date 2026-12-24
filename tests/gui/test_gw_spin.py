# SPDX-License-Identifier: GPL-3.0-or-later
"""The GW and exciton documents of a ferromagnetic insulator (M6 WP15), from a replayed run."""

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

from pwgui.config import Config
from pwgui.core.qe.exciton import PairWeights
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import submit_workflow
from pwgui.core.workflow.exciton import load_exciton_run, path_points
from pwgui.core.workflow.gw_data import load_gw
from pwgui.gui.documents.exciton import ExcitonDocument
from pwgui.gui.documents.gw import GwDocument

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform == "win32", reason="the fake programs are POSIX scripts"),
]


@pytest.fixture
def cfg(fake_qe) -> Config:
    return Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"), yambo_bin_dir=fake_qe)


@pytest.fixture
def finished(spin_workflow, cfg, post_run, tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("hhe-gw")))
    monkeypatch.setenv("PWGUI_FAKE_EXCITON", str(post_run("hhe-exciton")))
    job = submit_workflow(spin_workflow("hhe"), tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=90) == "done"
    return tmp_path / "wf"


def test_both_spins_are_shown(qtbot, finished, cfg) -> None:
    data = load_gw(finished)
    doc = GwDocument(data, finished)
    qtbot.addWidget(doc)
    names = {"DFT, spin up", "DFT, spin down", "G₀W₀, spin up", "G₀W₀, spin down"}
    assert set(doc.band_plot.legend_names()) >= names
    assert len(doc.band_plot.curves()) == 4 * len(data.energies.bands)
    states = data.energies.dft_ev.size
    assert len(doc.correction_plot.points()["corrections"]) == 2 * states
    assert doc.gap_table.item(0, 3).text().endswith("spin up")
    assert doc.gap_table.item(0, 4).text().endswith("spin down")

    pairs = ExcitonDocument(load_exciton_run(finished), 1, lambda: cfg)
    qtbot.addWidget(pairs)
    qtbot.waitUntil(lambda: pairs.weights is not None, timeout=10000)
    assert pairs.table.horizontalHeaderItem(4).text() == "Spin"
    assert pairs.table.item(0, 4).text() == "up"
    assert {"G₀W₀, spin up", "G₀W₀, spin down"} <= set(pairs.band_plot.legend_names())
    assert "not on this path" in pairs.off_path.text()  # a coarse mesh: its points are elsewhere
    # one pair of each spin at Γ: every marker sits on the bands of its own spin
    one = np.ones(2, int)
    made = PairWeights(0 * one, one, 3 * one, 0.5 * one, np.array([0, 1]))
    pairs._show_weights(dataclasses.replace(pairs.weights, pairs=made))
    bands = pairs.run.bands
    gamma = path_points(pairs.run)[0][0]
    # Γ is on the path more than once
    drawn = {round(float(energy), 6) for _, energy in pairs.band_plot.points()["Exciton"]}
    expected = {round(float(part.qp_ev[gamma, b]), 6) for part in bands.channels() for b in (0, 2)}
    assert drawn == expected
    assert len(expected) == 4
    pairs.dispose()
