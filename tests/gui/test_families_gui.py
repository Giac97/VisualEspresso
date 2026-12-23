# SPDX-License-Identifier: GPL-3.0-or-later
"""Pseudopotential families in the GUI (WP8): the family selector of the setup dialog and the
Families tab of the library dialog. Families are synthetic (tests.unit.qe.test_families)."""

import dataclasses
import hashlib
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe import families
from pwgui.core.structure.model import Structure
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.dialogs.pseudo_library import PseudoLibraryDialog
from tests.unit.qe.test_families import (
    DOJO,
    SYNTHETIC_REPOS,
    djrepo_archive,
    oncv_family,
    write_cached_family,
)

pytestmark = pytest.mark.gui


def make_dialog(qtbot, structure=None) -> CalculationSetupDialog:
    structure = structure or Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    d = CalculationSetupDialog(structure, Config.load())
    # a refresh still pending must not run once this test's family cache is gone
    qtbot.addWidget(d, before_close_func=lambda w: w._timer.stop())
    return d


def family_items(d: CalculationSetupDialog) -> dict[str, tuple[str, bool]]:
    model = d.family.model()
    return {
        d.family.itemData(i): (d.family.itemText(i), model.item(i).isEnabled())
        for i in range(1, d.family.count())
    }


def test_family_selector_lists_available_families(qtbot) -> None:
    d = make_dialog(qtbot)
    items = family_items(d)
    assert items["sssp-1.3-pbe-efficiency"] == (
        "SSSP Efficiency 1.3.0 (PBE): 0/1 elements in the library",
        True,
    )
    assert items[DOJO] == ("PseudoDojo NC SR 0.4 standard (PBE): not downloaded", False)
    assert d.family.currentData() is None
    assert d.options().pseudo_family is None
    assert d.family_note.isHidden()


def test_choosing_a_family_selects_its_files_and_cutoffs(qtbot) -> None:
    write_cached_family(oncv_family())
    d = make_dialog(qtbot)
    # core's default: the family covers every element (Si), so the dialog starts with it
    assert d.family.currentData() == DOJO
    assert d.pseudos()["Si"] == "Si_ONCV_PBE-1.2.upf"
    d._select(d.family, None)
    assert d.pseudos()["Si"] == "Si.pbe-n-kjpaw_psl.1.0.0.UPF"  # the library's own choice
    d._select(d.functional, "PBE")  # a functional change keeps the family chosen by hand
    assert d.family.currentData() is None
    d.pseudo_combos["Si"].setCurrentIndex(
        d.pseudo_combos["Si"].findText("Si.pbe-n-kjpaw_psl.1.0.0.UPF")
    )  # a pick by hand: replaced by the family's choice
    d._select(d.family, DOJO)
    assert d.pseudos()["Si"] == "Si_ONCV_PBE-1.2.upf"
    assert (d.ecutwfc.value(), d.ecutrho.value()) == (36.0, 144.0)
    assert d.cutoff_source.text().startswith(
        "Suggested by the pseudopotentials: 36 / 144 Ry (tested by PseudoDojo NC SR 0.4 "
        "standard (PBE))"
    )
    details = d.pseudo_table.item(0, 2)
    assert details.text().endswith("36/144 Ry · PseudoDojo NC SR 0.4 standard")
    assert "tested cutoffs 36 / 144 Ry" in details.toolTip()
    assert d.options().pseudo_family == DOJO
    assert d.family_note.text().startswith("Cite: M. J. van Setten")
    d.refresh()
    assert not [i for i in d.current_issues if i.code.startswith("pseudo.family")]
    # a file outside the family: an info, not a blocker
    combo = d.pseudo_combos["Si"]
    combo.setCurrentIndex(combo.findText("Si.pbe-n-kjpaw_psl.1.0.0.UPF"))
    d.refresh()
    assert [i.code for i in d.current_issues if i.code.startswith("pseudo.family")] == [
        "pseudo.family_mixed"
    ]
    # the options round trip keeps the family and the files
    options = d.options()
    d.set_options(options)
    assert d.options() == options
    assert d.pseudos()["Si"] == "Si.pbe-n-kjpaw_psl.1.0.0.UPF"


def test_family_follows_the_functional(qtbot) -> None:
    write_cached_family(oncv_family())
    d = make_dialog(qtbot)
    assert d.family.currentData() == DOJO
    d._select(d.functional, "PBEsol")  # no PBEsol family covers Si: none, the library's choice
    assert d.family.currentData() is None
    d._select(d.functional, "")
    assert d.family.currentData() == DOJO


def test_family_note_names_missing_files(qtbot) -> None:
    write_cached_family(oncv_family())
    fe = Structure.from_ase(bulk("Fe", "bcc", a=2.87), label="Fe")
    d = make_dialog(qtbot, fe)
    d._select(d.family, DOJO)
    assert "Not in the library (Fe: Fe.pbe-spn-rrkjus_psl.1.0.0.UPF)" in d.family_note.text()
    d.refresh()  # the library file of that name has another md5
    assert "pseudo.family_md5" in [i.code for i in d.current_issues]


def test_library_dialog_families_tab(qtbot, monkeypatch) -> None:
    from pwgui.core.qe.pseudos import PseudoLibrary, default_cache_path

    data = djrepo_archive(SYNTHETIC_REPOS)
    pinned = dataclasses.replace(
        families.family_spec(DOJO), sha256=hashlib.sha256(data).hexdigest()
    )
    specs = tuple(pinned if s.key == DOJO else s for s in families.FAMILIES)
    monkeypatch.setattr(families, "FAMILIES", specs)
    from pwgui.gui.dialogs import pseudo_library

    monkeypatch.setattr(pseudo_library, "FAMILIES", specs)
    monkeypatch.setattr(families, "_download", lambda url: data)
    library = PseudoLibrary(Config.load().effective_pseudo_dirs(), cache=default_cache_path())
    library.refresh()
    dialog = PseudoLibraryDialog(library)
    qtbot.addWidget(dialog)
    dialog.tabs.setCurrentIndex(1)
    qtbot.waitUntil(lambda: bool(dialog.coverages), timeout=5000)
    table = dialog.family_table
    row = {table.item(r, 0).text(): r for r in range(table.rowCount())}
    sssp = row["SSSP Efficiency 1.3.0 (PBE)"]
    assert table.item(sssp, 2).text() == "0 / 103"
    assert table.item(sssp, 3).text() == "shipped"
    dojo = row["PseudoDojo NC SR 0.4 standard (PBE)"]
    assert (table.item(dojo, 2).text(), table.item(dojo, 3).text()) == ("—", "not downloaded")
    dialog.select_family("sssp-1.3-pbe-efficiency")
    assert not dialog.download_button.isEnabled()  # shipped
    dialog.select_family(DOJO)
    assert dialog.download_button.isEnabled()
    assert "Cite: M. J. van Setten" in dialog.family_details.text()
    dialog.download_selected()
    qtbot.waitUntil(lambda: dialog.coverages.get(DOJO) is not None, timeout=5000)
    assert families.family_available(DOJO)
    assert table.item(dojo, 3).text() == "downloaded"
    assert table.item(dojo, 2).text() == "0 / 2"
    assert dialog.download_button.text() == "Download Metadata Again"


def test_library_dialog_download_failure(qtbot, monkeypatch) -> None:
    from pwgui.core.qe.pseudos import PseudoLibrary

    def offline(url):
        raise OSError("no network")

    monkeypatch.setattr(families, "_download", offline)
    dialog = PseudoLibraryDialog(PseudoLibrary([]))
    qtbot.addWidget(dialog)
    dialog.select_family(DOJO)
    dialog.download_selected()
    qtbot.waitUntil(lambda: dialog.download_button.isEnabled(), timeout=5000)
    assert dialog.family_status.text().startswith("Error: Could not download")
    assert not families.family_available(DOJO)


# ---------------------------------------------------------------- family files
@pytest.fixture
def served(monkeypatch):
    """The synthetic family (Si: the ONCV fixture) with a pinned synthetic archive."""
    from pwgui.core.qe import family_files
    from tests.unit.qe.test_family_files import pin, serving, tarball

    write_cached_family(oncv_family())
    data = (Path(__file__).parents[1] / "data" / "pseudos" / "Si_ONCV_PBE-1.2.upf").read_bytes()
    archive = tarball({"Si_ONCV_PBE-1.2.upf": data})
    pin(monkeypatch, archive=archive)
    from pwgui.gui.dialogs import pseudo_library

    monkeypatch.setattr(pseudo_library, "FAMILIES", families.FAMILIES)
    monkeypatch.setattr(family_files, "_download_to", serving(archive))
    return family_files


def test_download_files(qtbot, served, monkeypatch) -> None:
    from pwgui.core.qe.pseudos import PseudoLibrary

    dialog = PseudoLibraryDialog(PseudoLibrary([]))
    qtbot.addWidget(dialog)
    asked = []
    monkeypatch.setattr(
        dialog, "ask_download_files", lambda spec, d: asked.append((spec.key, d)) or False
    )
    dialog.select_family(DOJO)
    assert dialog.files_button.isEnabled()
    assert "nc-sr-04_pbe_standard_upf.tgz (5 MB)" in dialog.family_details.text()
    dialog.download_files()  # declined
    target = served.default_family_dir(DOJO)
    assert asked == [(DOJO, target)]
    assert not target.exists()
    monkeypatch.setattr(dialog, "ask_download_files", lambda spec, d: True)
    with qtbot.waitSignal(dialog.files_installed, timeout=5000) as installed:
        dialog.download_files()
        assert not dialog.files_button.isEnabled()  # one download at a time
        assert not dialog.progress.isHidden()
    report = installed.args[0]
    assert report.written == ("Si_ONCV_PBE-1.2.upf",)
    assert (target / "Si_ONCV_PBE-1.2.upf").is_file()
    assert dialog.family_status.text().startswith("PseudoDojo NC SR 0.4 standard (PBE): 1 files")
    assert dialog.progress.isHidden()
    assert dialog.files_button.isEnabled()


def test_cancel_download(qtbot, served, monkeypatch) -> None:
    import time

    from pwgui.core.qe.pseudos import PseudoLibrary

    def slow(url, path, progress):
        for i in range(500):
            progress(i, 500)  # raises once cancelled
            time.sleep(0.01)
        raise AssertionError("not cancelled")

    monkeypatch.setattr(served, "_download_to", slow)
    dialog = PseudoLibraryDialog(PseudoLibrary([]))
    qtbot.addWidget(dialog)
    monkeypatch.setattr(dialog, "ask_download_files", lambda spec, d: True)
    dialog.select_family(DOJO)
    dialog.download_files()
    qtbot.waitUntil(lambda: dialog.progress.value() > 0, timeout=5000)
    assert dialog.progress.format().endswith(" / 0 MB")  # 500 bytes of a fake download
    dialog.cancel_button.click()
    qtbot.waitUntil(lambda: dialog.family_status.text().startswith("Error:"), timeout=5000)
    assert "cancelled" in dialog.family_status.text()
    assert not served.default_family_dir(DOJO).joinpath("Si_ONCV_PBE-1.2.upf").exists()


def test_main_window_adds_the_directory(qtbot, served, monkeypatch) -> None:
    from pwgui.gui.main_window import MainWindow
    from pwgui.gui.settings import GuiSettings

    window = MainWindow(GuiSettings())
    qtbot.addWidget(window)
    window.act_pseudo_library.trigger()
    (dialog,) = window.findChildren(PseudoLibraryDialog)
    monkeypatch.setattr(dialog, "ask_download_files", lambda spec, d: True)
    dialog.select_family(DOJO)
    dialog.download_files()
    target = served.default_family_dir(DOJO)
    qtbot.waitUntil(
        lambda: not dialog.files_button.isHidden() and dialog._cancel is None, timeout=5000
    )
    qtbot.waitUntil(lambda: target in dialog.library.dirs, timeout=5000)
    assert Config.load_file().pseudo_dirs[-1] == target
    assert Config.load_file().pseudo_dirs[0] == window.config.pseudo_dirs[0]  # QE default kept
    assert window.pseudo_library(refresh=False) is dialog.library
    qtbot.waitUntil(lambda: dialog.coverages.get(DOJO) is not None, timeout=5000)
    assert "Si" in dialog.coverages[DOJO].present
    dialog.close()
