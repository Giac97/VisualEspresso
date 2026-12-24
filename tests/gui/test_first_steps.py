# SPDX-License-Identifier: GPL-3.0-or-later
"""What a new user meets without pseudopotentials or programs: the setup says what is missing
and leads to it."""

from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialogButtonBox

from pwgui.config import Config
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.structure.examples import example
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.dialogs.pseudo_library import PseudoLibraryDialog
from pwgui.gui.main_window import MainWindow

pytestmark = pytest.mark.gui

DATA = Path(__file__).parents[1] / "data" / "pseudos"


def library(directory: Path) -> PseudoLibrary:
    lib = PseudoLibrary((directory,))
    lib.refresh()
    return lib


@pytest.fixture
def empty(tmp_path) -> PseudoLibrary:
    (tmp_path / "none").mkdir()
    return library(tmp_path / "none")


@pytest.fixture
def setup(qtbot, fake_qe, empty, monkeypatch):
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    dialog = CalculationSetupDialog(example("Si (diamond)"), Config.load(), library=empty)
    qtbot.addWidget(dialog)
    return dialog


def test_setup_says_why_run_is_off_and_where_to_get_files(setup, qtbot) -> None:
    assert not setup.run_button.isEnabled()
    assert setup.run_note.isVisibleTo(setup)
    assert "No pseudopotential for Si" in setup.run_note.text()
    assert setup.get_pseudos_button.text() in setup.run_note.text()
    with qtbot.waitSignal(setup.pseudos_requested):
        setup.get_pseudos_button.click()


def test_downloaded_files_reach_the_open_setup(setup) -> None:
    setup.set_library(library(DATA))
    assert setup.selected_pseudos()["Si"] is not None
    assert setup.run_button.isEnabled()
    assert not setup.run_note.isVisibleTo(setup)


def test_a_new_library_keeps_the_users_pick(setup) -> None:
    setup.set_library(library(DATA))
    combo = setup.pseudo_combos["Si"]
    if combo.count() < 2:
        pytest.skip("needs two files for Si")
    other = next(i for i in range(combo.count()) if i != combo.currentIndex())
    combo.setCurrentIndex(other)
    picked = setup.selected_pseudos()["Si"].path
    setup.set_library(library(DATA))
    assert setup.selected_pseudos()["Si"].path == picked


def test_missing_program_is_named_next_to_run(qtbot) -> None:
    """conftest points QE at an empty directory."""
    dialog = CalculationSetupDialog(example("Si (diamond)"), Config.load(), library=library(DATA))
    qtbot.addWidget(dialog)
    assert "pw.x" in dialog.run_note.text()
    assert "Preferences → Quantum ESPRESSO" in dialog.run_note.text()  # where that directory is set
    dialog.target.setCurrentIndex(dialog.target.findData("export"))
    dialog.refresh()
    assert not dialog.run_note.isVisibleTo(dialog)  # the user does not want to run it


def test_library_without_files_opens_on_the_families(qtbot, empty) -> None:
    dialog = PseudoLibraryDialog(empty)
    qtbot.addWidget(dialog)
    assert dialog.tabs.tabText(dialog.tabs.currentIndex()) == "Families"
    assert dialog.selected_family() is not None
    assert dialog.files_button.isEnabled()
    full = PseudoLibraryDialog(library(DATA))
    qtbot.addWidget(full)
    assert full.tabs.tabText(full.tabs.currentIndex()) == "Files"


def test_window_connects_setup_library_and_help(qtbot, monkeypatch) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.open_example("Si (diamond)")
    seen = {}

    def exec_(dialog: CalculationSetupDialog) -> int:
        dialog.get_pseudos_button.click()
        library_dialog = dialog.findChild(PseudoLibraryDialog)
        assert library_dialog is not None
        assert library_dialog.tabs.currentIndex() == 1
        calls = []
        monkeypatch.setattr(dialog, "set_library", calls.append)
        library_dialog.rescan()  # as after a download
        qtbot.waitUntil(lambda: calls == [library_dialog.library], timeout=10000)
        dialog.buttons.button(QDialogButtonBox.StandardButton.Help).click()
        seen["page"] = window.help_window.current_page()
        # the help stays readable beside the open dialog
        assert dialog.windowModality() == Qt.WindowModality.WindowModal
        assert window.help_window.parent() is None
        return 0

    monkeypatch.setattr(CalculationSetupDialog, "exec", exec_)
    window.new_calculation()
    assert seen["page"] == "calculation-setup.md"
