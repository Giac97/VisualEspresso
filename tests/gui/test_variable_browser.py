# SPDX-License-Identifier: GPL-3.0-or-later
import pytest
from PySide6.QtCore import QUrl

from pwgui.core.qe.schema.registry import load_schema
from pwgui.gui.dialogs.variable_reference import VariableReferenceDialog
from pwgui.gui.widgets.variable_browser import VariableBrowser, dimensions, variable_html

pytestmark = pytest.mark.gui


@pytest.fixture
def browser(qtbot):
    b = VariableBrowser(load_schema("pw", "7.5"))
    qtbot.addWidget(b)
    return b


def test_filter_by_name_and_help(browser) -> None:
    browser.search.setText("degauss")
    assert "degauss" in browser.visible_names()
    assert all("degauss" in n for n in browser.visible_names())
    browser.search.setText("marzari")
    assert browser.visible_names() == []
    browser.in_help.setChecked(True)
    assert "smearing" in browser.visible_names()
    browser.search.clear()
    assert len(browser.visible_names()) > 300  # namelists + card fields


def test_select_and_follow_link(browser) -> None:
    received = []
    browser.currentVariableChanged.connect(received.append)
    assert browser.select("ECUTRHO")
    assert browser.current().name == "ecutrho"
    assert "4 * ecutwfc" in browser.help.toPlainText()
    browser._follow_link(QUrl("var:ecutwfc"))
    assert browser.current().name == "ecutwfc"
    assert [v.name for v in received] == ["ecutrho", "ecutwfc"]
    assert not browser.select("nope")


def test_select_clears_hiding_filter(browser) -> None:
    browser.search.setText("ecut")
    assert browser.select("nspin")
    assert browser.search.text() == ""


def test_help_html_escapes_and_lists_options() -> None:
    pw = load_schema("pw", "7.5")
    smearing = pw.find("smearing")
    html = variable_html(smearing)
    assert "marzari-vanderbilt" in html
    assert "<code>cold</code>" in html
    assert dimensions(pw.find("starting_magnetization")) == "(1:ntyp)"
    assert dimensions(smearing) == ""


def test_help_shows_units_where_qe_documents_them() -> None:
    assert "<code>4 * ecutwfc</code>" in variable_html(load_schema("pw", "7.6").find("ecutrho"))
    assert "Units" in variable_html(load_schema("pw", "7.6").find("ecutrho"))
    assert "Units" not in variable_html(load_schema("pw", "7.5").find("ecutrho"))


def test_reference_dialog_switches_program(qtbot) -> None:
    dialog = VariableReferenceDialog("7.5")
    qtbot.addWidget(dialog)
    assert dialog.browser.schema.program == "pw.x"
    dialog.program.setCurrentIndex(dialog.program.findData("ph"))
    assert dialog.browser.schema.program == "ph.x"
    assert dialog.browser.select("tr2_ph")


def test_reference_dialog_notes_version_fallback(qtbot) -> None:
    dialog = VariableReferenceDialog("7.4")
    qtbot.addWidget(dialog)
    assert dialog.schema_version == "7.5"
