# SPDX-License-Identifier: GPL-3.0-or-later
"""Build → Search Structure Databases, served by the recorded answers in tests/data/optimade."""

import threading
import urllib.error

import pytest
from PySide6.QtCore import QThreadPool
from PySide6.QtGui import QDesktopServices

from pwgui.core.structure import optimade
from pwgui.core.structure.optimade import OptimadeQuery
from pwgui.gui.dialogs.database_search import (
    DatabaseSearchDialog,
    ElementPicker,
    _prepare,
    parse_elements,
    table_position,
)
from pwgui.gui.main_window import MainWindow
from tests.unit.structure.test_optimade import Fake, http_error, modified, recorded

pytestmark = pytest.mark.gui


@pytest.fixture
def dialog(qtbot):
    d = DatabaseSearchDialog()
    qtbot.addWidget(d)
    yield d
    QThreadPool.globalInstance().waitForDone(5000)
    d.dispose()


def serve(monkeypatch, **answers) -> Fake:
    fake = Fake(**answers)
    monkeypatch.setattr(optimade, "_download", fake)
    return fake


def recorded_answers() -> dict:
    return {
        "mp": recorded("mp_pt"),
        "alexandria": recorded("alexandria_pt"),
        "cod": recorded("cod_pt"),
    }


def search_pt(qtbot, dialog) -> None:
    dialog.set_query(OptimadeQuery(elements=("Pt",), nelements_max=1))
    dialog.search()
    qtbot.waitUntil(lambda: not dialog.searching(), timeout=10000)


def issue_text(dialog, where: str) -> str:
    label = dialog._issue_labels[where]
    return "" if label.isHidden() else label.text()


# ----------------------------------------------------------------------------- the form
def test_parse_elements() -> None:
    assert parse_elements(" pt, o;FE ") == ("Pt", "O", "Fe")
    assert parse_elements("Pt Pt") == ("Pt",)
    assert parse_elements("Xx") == ("Xx",)  # kept, so the query's check names it
    assert parse_elements("") == ()


def test_the_form_is_the_query(dialog) -> None:
    assert not dialog.search_button.isEnabled()  # nothing to search for
    assert issue_text(dialog, "elements").startswith("Error: Give at least one criterion")
    query = OptimadeQuery(
        elements=("Pt", "O"),
        match="exactly",
        nelements_min=2,
        nelements_max=3,
        formula="PtO2",
        nsites_max=12,
        spacegroup=225,
        raw="nsites>=2",
    )
    dialog.set_query(query)
    assert dialog.query() == query
    assert dialog.search_button.isEnabled()
    dialog.elements.setText("Pt Xx")
    assert issue_text(dialog, "elements").startswith("Error:")
    assert "Xx" in issue_text(dialog, "elements")
    assert not dialog.search_button.isEnabled()
    dialog.elements.setText("Pt")
    dialog.nelements_min.setValue(4)  # above the maximum
    assert issue_text(dialog, "nelements").startswith("Error:")
    dialog.nelements_min.setValue(0)
    assert dialog.search_button.isEnabled()


def test_databases_to_ask(dialog) -> None:
    assert [p.key for p in dialog.chosen()] == ["mp", "alexandria", "cod"]  # OQMD: unticked
    dialog.elements.setText("Pt")
    for box in dialog.provider_checks.values():
        box.setChecked(False)
    assert not dialog.search_button.isEnabled()
    assert not dialog.databases_issue.isHidden()
    assert dialog.databases_issue.text() == "Error: Tick at least one database."
    dialog.provider_checks["cod"].setChecked(True)
    assert dialog.search_button.isEnabled()
    assert dialog.databases_issue.isHidden()


def test_nothing_goes_out_before_search(qtbot, monkeypatch) -> None:
    fake = serve(monkeypatch, **recorded_answers())
    d = DatabaseSearchDialog()
    qtbot.addWidget(d)
    d.set_query(OptimadeQuery(elements=("Pt",)))
    d.provider_checks["oqmd"].setChecked(True)
    assert fake.urls == []
    d.dispose()


# ----------------------------------------------------------------------------- searching
def test_search_fills_the_results(qtbot, dialog, monkeypatch) -> None:
    fake = serve(monkeypatch, **recorded_answers())
    search_pt(qtbot, dialog)
    hosts = sorted(url.split("/")[2] for url in fake.urls)
    assert hosts == sorted(p.host for p in dialog.chosen())
    assert dialog.results.rowCount() == 6
    assert dialog.status_text("mp") == "2 of 3 matches shown."
    assert dialog.status_text("alexandria") == "2 of 23 matches shown."
    assert dialog.status_text("cod") == "2 of 17 matches shown."
    assert dialog.errors == {}
    assert dialog.offline.isHidden()
    assert not dialog.stop_button.isEnabled()
    ids = {dialog.results.item(r, 1).text() for r in range(6)}
    assert ids >= {"mp-126", "agm002180024", "1011103"}
    # sorting by sites keeps numbers numeric
    dialog.results.sortItems(3)
    sites = [dialog.results.item(r, 3).text() for r in range(6)]
    assert sites == sorted(sites, key=lambda t: -1 if t == "—" else int(t))


def test_preview_import_and_browser(qtbot, dialog, monkeypatch) -> None:
    serve(monkeypatch, **recorded_answers())
    search_pt(qtbot, dialog)
    assert not dialog.import_button.isEnabled()
    assert dialog.select("mp", "mp-126")
    qtbot.waitUntil(lambda: dialog.preview is not None, timeout=10000)
    assert dialog.preview.entry.id == "mp-126"
    info = dialog.info.text()
    assert info.startswith("Pt · Materials Project mp-126 · Fm-3m (#225) cubic · 1 atom · ")
    assert "21." in info  # g/cm³
    assert dialog.import_button.isEnabled()
    assert dialog.view.atoms.get_chemical_formula() == "Pt"
    received = []
    dialog.import_requested.connect(lambda s, source: received.append((s, source)))
    structure = dialog.import_selected()
    assert received == [(structure, "OPTIMADE: Materials Project mp-126")]
    assert structure.provenance["source"] == "optimade"
    assert dialog.entry_url() == "https://next-gen.materialsproject.org/materials/mp-126"
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toString()))
    dialog.open_in_browser()
    assert opened == ["https://next-gen.materialsproject.org/materials/mp-126"]


def test_an_unusable_entry_cannot_be_imported() -> None:
    from tests.unit.structure.test_optimade import first

    entry = modified(first("cod_pt", "cod"), structure_features=["disorder"])
    preview = _prepare(entry)
    assert preview.structure is None
    assert [i.code for i in preview.issues] == ["optimade.disorder"]


def test_a_failure_stays_in_its_row(qtbot, dialog, monkeypatch) -> None:
    answers = recorded_answers()
    answers["alexandria"] = http_error(400, recorded("alexandria_error_400"))
    serve(monkeypatch, **answers)
    search_pt(qtbot, dialog)  # an unpatched QMessageBox would fail the test
    status = dialog.status_text("alexandria")
    assert status.startswith("Error: Alexandria (PBE) refused the query (HTTP 400)")
    assert dialog.errors["alexandria"].reason == "refused"
    assert "alexandria" not in dialog._more_buttons  # nothing to ask more of
    assert dialog._more_buttons["mp"].isEnabled()
    assert dialog.status_text("mp") == "2 of 3 matches shown."
    assert dialog.results.rowCount() == 4
    assert dialog.offline.isHidden()  # the others answered


def test_offline_keeps_the_form(qtbot, dialog, monkeypatch) -> None:
    down = urllib.error.URLError("Temporary failure in name resolution")
    serve(monkeypatch, mp=down, alexandria=down, cod=down)
    search_pt(qtbot, dialog)
    assert not dialog.offline.isHidden()
    assert dialog.offline.text().startswith("Warning: none of the databases could be reached")
    assert dialog.elements.text() == "Pt"
    assert dialog.search_button.isEnabled()
    assert dialog.status_text("cod").startswith("Error: Could not reach COD")


def test_more_and_stop(qtbot, dialog, monkeypatch) -> None:
    release = threading.Event()
    answers = recorded_answers()

    class Slow(Fake):
        def __call__(self, url: str, timeout: float) -> bytes:
            if "page_offset" in url:  # COD's next page waits
                release.wait(10)
            return super().__call__(url, timeout)

    fake = Slow(**answers)
    monkeypatch.setattr(optimade, "_download", fake)
    search_pt(qtbot, dialog)
    more = dialog._more_buttons["cod"]
    assert more.isEnabled()
    try:
        more.click()
        assert dialog.searching()
        assert dialog.status_text("cod").endswith("loading more…")
        assert dialog.stop_button.isEnabled()
        dialog.stop()
        assert not dialog.searching()
        assert dialog.status_text("cod") == "2 of 17 matches shown."
        assert more.isEnabled()  # it can be asked again
    finally:
        release.set()
    QThreadPool.globalInstance().waitForDone(5000)
    qtbot.wait(50)
    assert dialog.results.rowCount() == 6  # the stopped answer is dropped
    # asked again, the next page arrives and is added
    dialog._more_buttons["cod"].click()
    qtbot.waitUntil(lambda: not dialog.searching(), timeout=10000)
    assert dialog.results.rowCount() == 8
    assert dialog.status_text("cod") == "4 of 17 matches shown."


# ----------------------------------------------------------------------------- picker
def test_periodic_table_positions() -> None:
    assert table_position(1) == (0, 0)
    assert table_position(2) == (0, 17)
    assert table_position(5) == (1, 12)  # B
    assert table_position(26) == (3, 7)  # Fe
    assert table_position(56) == (5, 1)  # Ba
    assert table_position(57) == (8, 2)  # La: the f-block row
    assert table_position(72) == (5, 3)  # Hf
    assert table_position(86) == (5, 17)  # Rn
    assert table_position(103) == (9, 16)  # Lr
    assert table_position(104) == (6, 3)  # Rf
    assert table_position(118) == (6, 17)  # Og
    cells = [table_position(z) for z in range(1, 119)]
    assert len(set(cells)) == 118
    assert all(0 <= col <= 17 for _row, col in cells)


def test_element_picker(qtbot) -> None:
    picker = ElementPicker(("O", "Pt"))
    qtbot.addWidget(picker)
    assert picker.selected() == ("O", "Pt")  # by atomic number
    picker.buttons["Fe"].setChecked(True)
    assert picker.selected() == ("O", "Fe", "Pt")
    picker.clear()
    assert picker.selected() == ()


# ----------------------------------------------------------------------------- main window
@pytest.fixture
def window(qtbot, monkeypatch):
    w = MainWindow()
    monkeypatch.setattr(MainWindow, "ask_save_structures", lambda self, docs: "discard")
    qtbot.addWidget(w)
    yield w
    QThreadPool.globalInstance().waitForDone(5000)
    w.close_project()


def test_import_opens_a_structure(qtbot, window, monkeypatch) -> None:
    serve(monkeypatch, **recorded_answers())
    assert window.act_search_databases.isEnabled()
    d = window.open_database_search()
    assert window.open_database_search() is d  # one dialog, kept with its results
    search_pt(qtbot, d)
    d.select("cod", "1011103")
    qtbot.waitUntil(lambda: d.import_button.isEnabled(), timeout=10000)
    d.import_button.click()
    (doc,) = window.structure_documents()
    assert doc.structure.provenance["provider"] == "cod"
    assert window.tab_title(doc) == doc.structure.label
    assert window.documents.tabToolTip(window.documents.indexOf(doc)) == "OPTIMADE: COD 1011103"
    d.close()
