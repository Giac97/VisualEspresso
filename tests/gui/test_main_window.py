# SPDX-License-Identifier: GPL-3.0-or-later
import pytest
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QApplication

from pwgui.gui.main_window import MainWindow, StructureDocument
from pwgui.gui.widgets.welcome import WelcomePage

pytestmark = pytest.mark.gui


@pytest.fixture
def window(qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    return w


def test_layout_has_docks_and_welcome(window) -> None:
    for dock in (window.explorer_dock, window.properties_dock, window.log_dock, window.jobs_dock):
        assert dock.objectName()
    assert isinstance(window.documents.widget(0), WelcomePage)
    assert not window.act_new_calc.isEnabled()


def test_open_example_updates_explorer_and_properties(window) -> None:
    doc = window.open_example("Si (diamond)")
    assert isinstance(doc, StructureDocument)
    assert window.current_structure() is doc
    assert window.properties.values["formula"].text() == "Si2"
    assert window.properties.values["spacegroup"].text().startswith("Fd-3m")
    assert window.explorer.structures.rowCount() == 1
    assert window.act_new_calc.isEnabled()


def test_close_tab_removes_structure(window) -> None:
    window.open_example("Al (fcc)")
    window.close_current_tab()
    assert window.explorer.structures.rowCount() == 0
    assert window.properties.placeholder.isVisibleTo(window.properties)


def test_import_structure_file(window, tmp_path) -> None:
    from ase.build import bulk
    from ase.io import write

    path = tmp_path / "nacl.cif"
    write(path, bulk("NaCl", "rocksalt", a=5.64))
    doc = window.import_structure(path)
    assert doc is not None
    assert doc.structure.label == "nacl"
    assert window.documents.tabText(window.documents.currentIndex()) == "nacl"


def test_tab_titles_show_an_ampersand(window) -> None:
    """A lone & in a tab title marks a shortcut in Qt (it vanished and underlined the next
    letter, e.g. "Bands _DOS"): titles are escaped."""
    from ase.build import bulk

    from pwgui.core.structure.model import Structure

    doc = window.open_structure(Structure.from_ase(bulk("Cu"), label="Cu & Au"), "test")
    index = window.documents.indexOf(doc)
    assert window.documents.tabText(index) == "Cu && Au"  # Qt shows one &
    assert window.tab_title(doc) == "Cu & Au"


def test_import_pw_input_shows_kinds(window, data_dir) -> None:
    doc = window.import_structure(data_dir / "structures" / "fe-afm.pw.in")
    assert doc is not None
    assert doc.structure.kinds == ("Fe1", "Fe2")
    assert window.properties.values["species"].text() == "Fe1 (Fe), Fe2 (Fe)"
    assert window.properties.values["spacegroup"].text().startswith("Pm-3m (#221)")


@pytest.mark.parametrize(("answer", "opened"), [("Yes", True), ("No", False)])
def test_import_molecule_offers_vacuum_box(window, data_dir, monkeypatch, answer, opened) -> None:
    from PySide6.QtWidgets import QMessageBox

    asked = []

    def fake_question(*args, **kwargs):
        asked.append(args[2])
        return getattr(QMessageBox.StandardButton, answer)

    monkeypatch.setattr(QMessageBox, "question", fake_question)
    doc = window.import_structure(data_dir / "structures" / "h2o.xyz")
    assert "no unit cell" in asked[0]
    assert (doc is not None) is opened
    if doc is not None:
        assert doc.structure.pbc == (False, False, False)


def test_import_garbage_warns(window, tmp_path, monkeypatch) -> None:
    from PySide6.QtWidgets import QMessageBox

    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    bad = tmp_path / "bad.cif"
    bad.write_text("not a cif\n")
    assert window.import_structure(bad) is None
    assert "bad.cif" in shown[0]


def test_shortcuts_are_unique(window) -> None:
    seen: dict[str, str] = {}
    for action in window.findChildren(type(window.act_import)):
        key = action.shortcut().toString()
        if key:
            assert key not in seen, f"{key} used by {seen[key]!r} and {action.text()!r}"
            seen[key] = action.text()


def test_planned_actions_say_when(window) -> None:
    window._planned("Something", "M9")
    planned = [
        a
        for a in window.findChildren(type(window.act_import))
        if a.toolTip().startswith("Planned for")
    ]
    assert planned
    assert all(not a.isEnabled() for a in planned)


def test_theme_switch(window) -> None:
    from pwgui.gui.theme import ThemeMode, tokens

    window.set_theme(ThemeMode.DARK)
    assert tokens().dark
    window_color = QApplication.instance().palette().color(QPalette.ColorRole.Window).name()
    assert window_color.lower() == tokens().window.lower()
    window.set_theme(ThemeMode.LIGHT)
    assert not tokens().dark


def test_status_bar_reports_missing_pw_x(window) -> None:
    assert window.qe_label.text().startswith("Warning: pw.x not found")


def test_status_bar_detects_version(qtbot, monkeypatch, tmp_path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "pw.x"
    exe.write_text('#!/bin/sh\necho "  Program PWSCF v.7.4 starts on"; echo "  Serial version"\n')
    exe.chmod(0o755)
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(bin_dir))
    w = MainWindow()
    qtbot.addWidget(w)
    qtbot.waitUntil(lambda: w.qe_version is not None, timeout=5000)
    assert w.qe_label.text() == "QE 7.4 · serial"


def test_preferences_save_config(qtbot, isolated_config) -> None:
    from pwgui.config import Config
    from pwgui.gui.dialogs.preferences import PreferencesDialog
    from pwgui.gui.settings import GuiSettings

    dialog = PreferencesDialog(GuiSettings(), Config.load_file())
    qtbot.addWidget(dialog)
    dialog.mpirun.setText("/opt/mpi/bin/mpirun")
    dialog.nprocs.setValue(6)
    dialog.max_parallel.setValue(dialog.max_parallel.maximum())
    dialog.dirs.addItem("/data/pseudos")
    dialog.accept()
    saved = Config.load_file()
    assert saved.mpirun == "/opt/mpi/bin/mpirun"
    assert saved.default_nprocs == 6
    assert saved.max_parallel == dialog.max_parallel.maximum()
    assert [str(p) for p in saved.pseudo_dirs] == ["/data/pseudos"]


def test_preferences_codes_page(qtbot, isolated_config, fake_qe, monkeypatch, tmp_path) -> None:
    from pwgui.config import Config
    from pwgui.gui.dialogs.preferences import PreferencesDialog
    from pwgui.gui.settings import GuiSettings

    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.delenv("PWGUI_QE_BIN_DIR", raising=False)
    dialog = PreferencesDialog(GuiSettings(), Config.load_file())
    qtbot.addWidget(dialog)
    assert dialog.version_text("qe") == "Not found"
    assert "0 of 15 found" in dialog.codes_table.item(0, 2).text()
    (fake_qe / "btp2").unlink()
    dialog.bin_dir.setText(str(fake_qe))  # QE's directory also holds the fake Wannier90
    dialog.refresh_codes()
    assert dialog.code_status["qe"].found
    assert dialog.code_status["wannier90"].found
    assert dialog.version_text("wannier90") == "Not checked"
    assert dialog.version_text("boltztrap2") == "Not found"
    dialog.codes_table.selectRow(3)
    assert "To install: BoltzTraP2" in dialog.code_details.text()
    dialog.check_codes()
    qtbot.waitUntil(lambda: dialog.codes_check.isEnabled(), timeout=10000)
    assert dialog.version_text("wannier90") == "3.1.0"
    # a directory of its own is authoritative
    dialog.code_dirs["wannier90"].setText(str(tmp_path / "w90"))
    dialog.refresh_codes()
    assert dialog.code_status["wannier90"].missing == ("wannier90.x", "postw90.x")
    dialog.accept()
    assert Config.load_file().bin_dir("wannier90") == tmp_path / "w90"


def test_invalid_config_falls_back_to_defaults(qtbot, isolated_config, monkeypatch) -> None:
    from PySide6.QtWidgets import QMessageBox

    isolated_config.write_text("[qe]\ndefault_nprocs = 0\n")
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a))
    w = MainWindow()
    qtbot.addWidget(w)
    assert w.config.default_nprocs == 1
    assert shown


def test_variable_reference_action_opens_dialog(window, qtbot) -> None:
    from pwgui.gui.dialogs.variable_reference import VariableReferenceDialog

    assert window.act_variable_reference.isEnabled()
    window.act_variable_reference.trigger()
    dialogs = window.findChildren(VariableReferenceDialog)
    assert len(dialogs) == 1
    assert dialogs[0].isVisible()
    dialogs[0].close()


def test_pseudo_library_dialog(window, qtbot) -> None:
    from pwgui.gui.dialogs.pseudo_library import PseudoLibraryDialog

    assert window.act_pseudo_library.isEnabled()
    window.act_pseudo_library.trigger()
    (dialog,) = window.findChildren(PseudoLibraryDialog)
    assert dialog.table.rowCount() == 6
    assert dialog.table.item(0, 0).text() == "Fe"  # ascending by element
    assert "6 files for 4 elements" in dialog.status.text()
    dialog.filter.setText("fe")
    assert sorted(dialog.visible_files()) == [
        "Fe.pbe-spn-rrkjus_psl.1.0.0.UPF",
        "Fe.rel-pbe-spn-kjpaw_psl.1.0.0.UPF",
    ]
    dialog.filter.setText("oncv")
    assert dialog.visible_files() == ["Si_ONCV_PBE-1.2.upf"]
    dialog.rescan()
    qtbot.waitUntil(lambda: dialog.rescan_button.isEnabled(), timeout=5000)
    assert "Rescan: 0 added" in dialog.status.text()
    dialog.close()


def test_new_calculation_uses_window_library(window, monkeypatch) -> None:
    from pwgui.gui.dialogs import calc_setup

    seen = {}
    monkeypatch.setattr(
        calc_setup.CalculationSetupDialog, "exec", lambda self: seen.setdefault("d", self)
    )
    window.open_example("Si (diamond)")
    window.new_calculation()
    assert seen["d"].library is window.pseudo_library()
