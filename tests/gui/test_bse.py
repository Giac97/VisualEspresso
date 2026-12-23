# SPDX-License-Identifier: GPL-3.0-or-later
"""The absorption document and dialog fields (M6 WP8), from a replayed real run."""

import dataclasses
import sys
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.bse_data import load_bse
from pwgui.core.workflow.recipes import plan_workflow
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.documents.bse import MAX_ROWS, BseDocument, bse_summary
from pwgui.gui.main_window import MainWindow

pytestmark = pytest.mark.gui
posix = pytest.mark.skipif(sys.platform == "win32", reason="the fake programs are POSIX scripts")
DATA = Path(__file__).parents[1] / "data"
POST = PostOptions(
    path_density=8.0, gw_kspacing=0.7, gw_nbnd=14, gw_block_ry=3.0, gw_rim_points=20000
)


@pytest.fixture
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def silicon() -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")


@pytest.fixture
def finished(lib, fake_qe, post_run, tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-gw")))
    options = CalcOptions(
        occupations="fixed", overrides={"system": {"ecutwfc": 20.0, "ecutrho": 80.0}}
    )
    calc = build_pw(silicon(), {"Si": lib.get("Si_ONCV_PBE-1.2.upf")}, options)
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"), yambo_bin_dir=fake_qe)
    job = submit_workflow(plan_workflow(calc, ["bse"], POST), tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=90) == "done"
    return tmp_path / "wf"


@posix
def test_document(qtbot, finished, tmp_path, monkeypatch) -> None:
    data = load_bse(finished)
    doc = BseDocument(data, finished)
    qtbot.addWidget(doc)
    assert "Strongest absorption at" in doc.summary.text()
    assert "binding energy" in doc.summary.text()
    curves = doc.plot.curves()
    assert set(curves) == {"With excitons", "Without excitons"}
    assert len(curves["With excitons"][0]) == 1001
    assert doc.plot.lines()["gap"][0] == pytest.approx(data.direct_gap_ev)
    absorption = curves["With excitons"][1]
    doc.part.setCurrentIndex(1)
    assert doc.plot.curves()["With excitons"][1] != absorption
    assert doc.table.rowCount() == MAX_ROWS
    kinds = {doc.table.item(r, 2).text() for r in range(MAX_ROWS)}
    assert kinds == {"bright", "dark"}
    monkeypatch.setattr(doc, "ask_csv_path", lambda name: str(tmp_path / name))
    doc.export_button.click()
    qtbot.waitUntil(lambda: "Wrote" in doc.export_note.text(), timeout=5000)
    assert (tmp_path / "absorption.csv").read_text().count("\n") == 1002
    doc.restyle()


@posix
def test_slabs_show_a_polarizability_and_haydock_no_list(qtbot, finished) -> None:
    data = load_bse(finished)
    slab = dataclasses.replace(data.spectrum, quantity="alpha")
    doc = BseDocument(dataclasses.replace(data, spectrum=slab, excitons=None), finished)
    qtbot.addWidget(doc)
    assert "bohr" in doc.part.itemText(0)
    assert doc.table.isHidden()
    assert "binding" not in bse_summary(doc.data)


@posix
def test_opens_from_the_window(qtbot, finished) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.open_bse(finished, "Si")
    qtbot.waitUntil(lambda: bool(window.bse_documents()), timeout=10000)
    window.open_bse(finished, "Si")  # replaces the tab
    qtbot.waitUntil(lambda: len(window.bse_documents()) == 1, timeout=10000)


def test_dialog_fields_round_trip(qtbot, lib) -> None:
    dialog = CalculationSetupDialog(silicon(), Config.load(), library=lib)
    qtbot.addWidget(dialog)
    post = PostOptions(
        gw_valence=6, gw_conduction=6, bse_valence=2, bse_conduction=5, bse_solver="haydock",
        bse_wmax_ev=15.0, bse_broadening_ev=0.05,
    )  # fmt: skip
    dialog.set_options(CalcOptions(occupations="fixed", properties=("bse",), post=post))
    assert dialog.post_options() == post
    assert dialog.gw_kspacing.isEnabled()  # the GW run it needs
    assert dialog.bse_wmax.isEnabled()
    dialog.set_options(CalcOptions(occupations="fixed", properties=("gw",), post=post))
    assert not dialog.bse_wmax.isEnabled()
