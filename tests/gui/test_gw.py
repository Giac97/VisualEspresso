# SPDX-License-Identifier: GPL-3.0-or-later
"""The GW document, dialog fields and Yambo's preferences (M6 WP7), from a replayed real run."""

import dataclasses
import sys
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.gw_data import load_gw
from pwgui.core.workflow.recipes import plan_workflow
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.dialogs.preferences import PreferencesDialog
from pwgui.gui.documents.gw import GwDocument, convergence_text
from pwgui.gui.main_window import MainWindow
from pwgui.gui.settings import GuiSettings

pytestmark = pytest.mark.gui
posix = pytest.mark.skipif(sys.platform == "win32", reason="the fake programs are POSIX scripts")
DATA = Path(__file__).parents[1] / "data"
NC = "Si_ONCV_PBE-1.2.upf"
POST = PostOptions(
    path_density=8.0, gw_kspacing=0.7, gw_nbnd=14, gw_block_ry=3.0, gw_rim_points=20000,
    gw_check=True,
)  # fmt: skip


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
    wf = plan_workflow(build_pw(silicon(), {"Si": lib.get(NC)}, options), ["gw"], POST)
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"), yambo_bin_dir=fake_qe)
    job = submit_workflow(wf, tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=90) == "done"
    check_workflow(tmp_path / "wf")
    return tmp_path / "wf"


@posix
def test_document(qtbot, finished, tmp_path, monkeypatch) -> None:
    data = load_gw(finished)
    doc = GwDocument(data, finished)
    qtbot.addWidget(doc)
    assert "Gap 0.96 eV (DFT 0.56 eV)" in doc.summary.text()
    assert "3×3×3 k-points, 14 bands, 3 Ry matrix" in doc.summary.text()
    table = doc.gap_table
    rows = [[table.item(r, c).text() for c in range(5)] for r in range(table.rowCount())]
    assert rows[0][:4] == ["Gap, on the mesh", "0.708", "1.133", "(0, 0, 0)"]
    assert rows[2][:4] == ["Gap, along the path", "0.561", "0.959", "Γ"]
    assert rows[3] == ["Direct gap, along the path", "2.546", "3.148", "Γ", "Γ"]
    curves = doc.band_plot.curves()
    assert len(curves) == 16  # eight corrected bands, twice
    assert doc.band_plot.legend_names()[:2] == ["DFT", "G₀W₀"]
    assert len(doc.band_plot.points()["edges"]) == 2
    assert len(doc.correction_plot.points()["corrections"]) == 32
    assert doc.check_table.rowCount() == 6
    assert doc.check_note.text().startswith("Warning: not converged.")
    monkeypatch.setattr(doc, "ask_csv_path", lambda name: str(tmp_path / name))
    doc.export_button.click()
    qtbot.waitUntil(lambda: "Wrote" in doc.export_note.text(), timeout=5000)
    assert (tmp_path / "quasiparticles.csv").read_text().count("\n") == 33
    doc.restyle()


@posix
def test_verdicts_on_convergence(finished) -> None:
    data = load_gw(finished)
    assert convergence_text(data)[0] == "issue-warning"
    role, text = convergence_text(dataclasses.replace(data, checks=()))
    assert role == "muted"
    assert "No convergence check" in text
    same = tuple(
        dataclasses.replace(c, gap_ev=1.0, block_size=51 if c.parameter == "block" else 0)
        for c in data.checks
    )
    role, text = convergence_text(dataclasses.replace(data, checks=same))
    assert role == "muted"
    assert "bands +0 meV" in text
    assert "No smaller run to compare with for the dielectric matrix" in text


@posix
def test_opens_from_the_window(qtbot, finished) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.open_gw(finished, "Si")
    qtbot.waitUntil(lambda: bool(window.gw_documents()), timeout=10000)
    window.open_gw(finished, "Si")  # replaces the tab
    qtbot.waitUntil(lambda: len(window.gw_documents()) == 1, timeout=10000)
    assert window.act_gw_results.isEnabled()


def test_dialog_fields_round_trip(qtbot, lib) -> None:
    dialog = CalculationSetupDialog(silicon(), Config.load(), library=lib)
    qtbot.addWidget(dialog)
    post = dataclasses.replace(
        PostOptions(), gw_kspacing=0.3, gw_nbnd=80, gw_block_ry=9.0, gw_valence=2,
        gw_conduction=6, gw_terminator=False, gw_check=True, gw_rim_points=5000,
    )  # fmt: skip
    dialog.set_options(CalcOptions(occupations="fixed", properties=("gw",), post=post))
    assert dialog.post_options() == post  # gw_rim_points has no field and is kept
    dialog.gw_nbnd.setValue(0)
    assert dialog.post_options().gw_nbnd is None


def test_preferences_take_yambos_launcher(qtbot) -> None:
    dialog = PreferencesDialog(GuiSettings(), Config.load_file())
    qtbot.addWidget(dialog)
    dialog.code_dirs["yambo"].setText("/opt/yambo/bin")
    dialog.code_launchers["yambo"].setText("/opt/yambo/bin/mpirun")
    cfg = dialog.edited_config()
    assert cfg.yambo_bin_dir == Path("/opt/yambo/bin")
    assert cfg.yambo_mpirun == "/opt/yambo/bin/mpirun"
    assert set(dialog.code_launchers) == {"yambo"}
