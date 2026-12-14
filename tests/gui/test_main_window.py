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
    assert doc.label == "nacl.cif"


def test_shortcuts_are_unique(window) -> None:
    seen: dict[str, str] = {}
    for action in window.findChildren(type(window.act_import)):
        key = action.shortcut().toString()
        if key:
            assert key not in seen, f"{key} used by {seen[key]!r} and {action.text()!r}"
            seen[key] = action.text()


def test_planned_actions_say_when(window) -> None:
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
