# SPDX-License-Identifier: GPL-3.0-or-later
"""Entry points that start the setup dialog from existing calculations (M1 WP6): Import pw.x
Input, Import Input Deck, Clone Settings in the project tree, and the results document's
New Calculation from Final Structure."""

import dataclasses
import sys
from pathlib import Path

import pytest

from pwgui.core.qe.pw_read import read_pw_input
from pwgui.core.run.export import export_deck
from pwgui.core.run.local import RunSpec
from pwgui.gui import main_window as main_window_module
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.main_window import MainWindow
from tests.gui.test_results_document import RELAX_OUT, displaced_si_relax

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform == "win32", reason="fake pw.x is a POSIX script"),
]
DATA = Path(__file__).parents[1] / "data"
HANDWRITTEN = DATA / "qe" / "in" / "si-handwritten.pw.in"


@pytest.fixture
def window(qtbot, fake_qe, monkeypatch):
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    w = MainWindow()
    qtbot.addWidget(w)
    yield w
    w.close_project()


@pytest.fixture
def opened(monkeypatch) -> list[CalculationSetupDialog]:
    """Setup dialogs the window opened (not shown: exec returns at once)."""
    dialogs: list[CalculationSetupDialog] = []
    monkeypatch.setattr(CalculationSetupDialog, "exec", lambda self: dialogs.append(self) or 0)
    return dialogs


def test_import_pw_input(qtbot, window, opened) -> None:
    window.import_pw_input(HANDWRITTEN)
    qtbot.waitUntil(lambda: bool(opened), timeout=10000)
    (dialog,) = opened
    expected, _ = read_pw_input(HANDWRITTEN)
    assert window.current_structure().structure == expected.structure
    # the library's copy of the same file (name and md5) is selected: only pseudo_dir differs
    same_dir = dataclasses.replace(dialog.calculation(), pseudo_dir=Path("pseudo"))
    assert same_dir.to_text(force=True) == dataclasses.replace(
        expected, pseudo_dir=Path("pseudo")
    ).to_text(force=True)
    assert "Settings from si-handwritten.pw.in." in dialog.origin.text()
    assert "CONSTRAINTS" in dialog.origin.text()


def test_import_failure_is_reported(qtbot, window, opened, tmp_path, monkeypatch) -> None:
    bad = tmp_path / "ibrav.in"
    bad.write_text(HANDWRITTEN.read_text().replace("ibrav = 0", "ibrav = 2"))
    warnings = []
    monkeypatch.setattr(
        main_window_module.QMessageBox, "warning", lambda *a, **k: warnings.append(a[2])
    )
    window.import_pw_input(bad)
    qtbot.waitUntil(lambda: bool(warnings), timeout=10000)
    assert "ibrav = 2" in warnings[0]
    assert opened == []
    assert window.current_structure() is None


def test_import_deck_with_its_run_setup(qtbot, window, opened, tmp_path) -> None:
    calc = displaced_si_relax()
    export_deck(calc, tmp_path / "deck", scripts=(), run_spec=RunSpec(nprocs=1, omp_threads=2))
    window.import_deck(tmp_path / "deck")
    qtbot.waitUntil(lambda: bool(opened), timeout=10000)
    (dialog,) = opened
    assert dialog.calculation().params() == calc.params()
    assert dialog.threads.value() == 2
    assert dialog.origin.text() == "Settings from the deck deck."
    info = dialog.selected_pseudos()["Si"]
    assert info is not None
    assert info.md5 == calc.pseudos["Si"].md5


def test_clone_settings_from_the_project_tree(qtbot, window, opened, tmp_path, monkeypatch):
    monkeypatch.setenv("PWGUI_FAKE", f"replay:{RELAX_OUT}")
    monkeypatch.setenv("PWGUI_FAKE_DELAY", "0")
    window.new_project(tmp_path / "Study")
    calc = displaced_si_relax()
    job = window.submit_job(calc, RunSpec(), "Si relax")
    qtbot.waitUntil(lambda: job.finished, timeout=20000)
    (record,) = window.project.list_calculations()

    menu = window.explorer.calculation_menu(record.id)
    texts = [a.text() for a in menu.actions() if not a.isSeparator()]
    assert texts == ["Open", "Clone Settings…", "Open Work Directory", "Rename…", "Delete…"]
    menu.actions()[1].trigger()
    (dialog,) = opened
    assert dialog.structure.id == record.structure_id  # the input structure, not the relaxed one
    assert dialog.calculation().params() == calc.params()
    assert dialog.origin.text() == "Settings from Si relax."

    # New Calculation from Final Structure: the relaxed structure, the same settings
    window.open_project_calculation(record.id)
    (results,) = window.results_documents()
    qtbot.waitUntil(lambda: results.files_loaded, timeout=10000)
    results.new_calc_button.click()
    assert len(opened) == 2
    final = opened[1]
    assert final.structure.id == record.results["final_structure_id"]
    assert final.calculation().get("control", "calculation") == "relax"
    assert final.calculation().get("control", "title") == calc.get("control", "title")


def test_import_actions_are_in_the_file_menu(window) -> None:
    file_menu = window.menuBar().actions()[0].menu()
    texts = [a.text() for a in file_menu.actions()]
    assert "Import pw.x &Input…" in texts
    assert "Import Input &Deck…" in texts
    assert window.act_import_pw.isEnabled()
