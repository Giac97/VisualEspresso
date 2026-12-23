# SPDX-License-Identifier: GPL-3.0-or-later
"""The mobility document and dialog fields (M6 WP9), from a replayed real run."""

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.epw import Mobility
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.mobility_data import MobilityData, load_mobility
from pwgui.core.workflow.recipes import plan_workflow
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.documents.mobility import MobilityDocument
from pwgui.gui.main_window import MainWindow

pytestmark = pytest.mark.gui
posix = pytest.mark.skipif(sys.platform == "win32", reason="the fake programs are POSIX scripts")
DATA = Path(__file__).parents[1] / "data"
POST = PostOptions(
    phonon_qspacing=1.1, wannier_kspacing=0.6, wannier_num_wann=8, path_density=5,
    mobility_temperatures=(300.0, 400.0), mobility_fine_kspacing=0.16,
)  # fmt: skip


@pytest.fixture
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def silicon() -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")


def carrier(name="electrons", temperatures=(300.0,), converged=True) -> Mobility:
    tensor = np.array([np.eye(3) * 1000.0 * 300.0 / t for t in temperatures])
    ts = np.array(temperatures)
    return Mobility(name, ts, np.zeros(len(ts)), 1e13, tensor, tensor * 0.8, 12, converged)


@posix
def test_from_a_finished_run(qtbot, lib, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-mobility")))
    calc = build_pw(
        silicon(), {"Si": lib.get("Si_ONCV_PBE-1.2.upf")}, CalcOptions(occupations="fixed")
    )
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    job = submit_workflow(plan_workflow(calc, ["mobility"], POST), tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=90) == "done", job.info()
    window = MainWindow()
    qtbot.addWidget(window)
    window.open_mobility(tmp_path / "wf", "Si")
    qtbot.waitUntil(lambda: bool(window.mobility_documents()), timeout=10000)
    doc = window.mobility_documents()[0]
    data = load_mobility(tmp_path / "wf")
    assert "Electrons" in doc.summary.text()
    assert "13×13×13" in doc.summary.text()
    assert set(doc.plot.curves()) == {"Electrons", "Electrons (SERTA)", "Holes", "Holes (SERTA)"}
    assert doc.plot.curves()["Holes"][1] == pytest.approx(list(data.carriers[1].average))
    assert doc.table.rowCount() == 4
    assert doc.table.item(0, 0).text() == "Electrons"
    monkeypatch.setattr(doc, "ask_csv_path", lambda name: str(tmp_path / name))
    doc.export_button.click()
    qtbot.waitUntil(lambda: "Wrote" in doc.export_note.text(), timeout=5000)
    assert (tmp_path / "mobility.csv").read_text().count("\n") == 5
    window.open_mobility(tmp_path / "wf", "Si")  # replaces the tab
    qtbot.waitUntil(lambda: window.mobility_documents() not in ([], [doc]), timeout=10000)
    assert len(window.mobility_documents()) == 1


def test_one_temperature_is_a_point(qtbot, tmp_path) -> None:
    doc = MobilityDocument(MobilityData("Si", "done", (carrier(),)), tmp_path)
    qtbot.addWidget(doc)
    assert doc.plot.points()["electrons"] == [(300.0, 1000.0)]
    low, high = doc.plot.ranges()[0]
    assert low < 300 < high
    assert doc.notes.isHidden()
    doc.restyle()


def test_problems_are_shown(qtbot, tmp_path) -> None:
    data = MobilityData("Si", "done", (carrier(converged=False),), notes=("Did not converge.",))
    doc = MobilityDocument(data, tmp_path)
    qtbot.addWidget(doc)
    assert not doc.notes.isHidden()
    assert doc.notes.text() == "Warning: Did not converge."
    empty = MobilityDocument(MobilityData("Si", "failed", error="Step mob: failed."), tmp_path)
    qtbot.addWidget(empty)
    assert "failed" in empty.summary.text()
    assert not empty.export_button.isEnabled()


def test_dialog_fields_round_trip(qtbot, lib) -> None:
    dialog = CalculationSetupDialog(silicon(), Config.load(), library=lib)
    qtbot.addWidget(dialog)
    post = PostOptions(
        mobility_carriers="holes", mobility_temperatures=(200.0, 300.0),
        mobility_fine_kspacing=0.035, mobility_window_ev=0.4, phonon_qspacing=0.7,
        wannier_num_wann=8,
    )  # fmt: skip
    options = CalcOptions(occupations="fixed", properties=("mobility",), post=post)
    dialog.set_options(options)
    assert dialog.post_options() == post
    # the phonons' and the Wannier functions' meshes are its own too
    for field in (dialog.mob_fine, dialog.ph_qspacing, dialog.w90_kspacing):
        assert field.isEnabled()
    dialog.mob_temperatures.setText("300, warm")
    assert dialog.post_options().mobility_temperatures == ()
    dialog.set_options(dataclasses.replace(options, properties=("bands",)))
    assert not dialog.mob_fine.isEnabled()
