# SPDX-License-Identifier: GPL-3.0-or-later
"""Run for Several Structures (M7 WP1): the dialog and the queue."""

import sys

import pytest
from ase.build import bulk
from ase.io import write
from PySide6.QtWidgets import QDialog

from pwgui.config import Config
from pwgui.core.project.store import Project
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.structure.model import Structure
from pwgui.gui.dialogs.batch import BatchDialog
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.main_window import MainWindow

from ..conftest import DATA

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts"),
]


def crystal(a: float, element: str = "Si") -> Structure:
    lattice = "diamond" if element == "Si" else "fcc"
    return Structure.from_ase(bulk(element, lattice, a=a), label=f"{element} {a}")


@pytest.fixture
def library() -> PseudoLibrary:
    lib = PseudoLibrary([DATA / "pseudos"])
    lib.refresh()
    return lib


@pytest.fixture
def config(fake_qe) -> Config:
    return Config(qe_bin_dir=fake_qe, pseudo_dirs=(DATA / "pseudos",), max_parallel=2)


@pytest.fixture
def dialog(qtbot, config, library) -> BatchDialog:
    structures = [crystal(5.4), crystal(5.5), crystal(4.1, "Au")]
    dialog = BatchDialog(structures, [structures[0].id], config, library)
    qtbot.addWidget(dialog)
    return dialog


def press_run(monkeypatch, change=lambda dialog: None) -> list[CalculationSetupDialog]:
    """The setup dialog opens, is changed, and its Run button is pressed."""
    opened = []

    def fake_exec(setup: CalculationSetupDialog) -> int:
        opened.append(setup)
        change(setup)
        setup.refresh()
        assert setup.run_button.text() == "Use These Settings"
        setup.run_button.click()
        return setup.result()

    monkeypatch.setattr(CalculationSetupDialog, "exec", fake_exec)
    return opened


def column(dialog: BatchDialog, index: int) -> list[str]:
    return [dialog.table.item(row, index).text() for row in range(dialog.table.rowCount())]


def test_dialog(qtbot, dialog, monkeypatch) -> None:
    assert not dialog.queue_button.isEnabled()
    assert dialog.status.text() == "Set up the calculation."
    opened = press_run(monkeypatch, lambda d: d.property_checks["dos"].setChecked(True))
    dialog.setup_button.click()
    qtbot.waitUntil(dialog.queue_button.isEnabled, timeout=10000)
    assert dialog.queue_button.text() == "Queue 1 Run"
    assert column(dialog, 5) == ["scf, nscf, dos", "", ""]
    dialog.tick_all.click()
    assert not dialog.queue_button.isEnabled()  # the old plan is gone at once
    qtbot.waitUntil(dialog.queue_button.isEnabled, timeout=10000)
    assert dialog.queue_button.text() == "Queue 2 Runs"
    assert "1 left out" in dialog.status.text()
    assert column(dialog, 6)[2] == "Error: left out"  # no gold pseudopotential
    assert "Au 4.1: Error" in dialog.issues.toPlainText()
    assert len(set(column(dialog, 3)[:2])) == 1
    dialog.setup_button.click()  # the settings are still there
    assert opened[1].properties() == ("dos",)
    dialog.set_ticked(dialog.structures[0].id, False)
    dialog.set_ticked(dialog.structures[1].id, False)
    dialog.set_ticked(dialog.structures[2].id, False)
    assert dialog.status.text() == "Tick at least one structure."
    assert not dialog.setup_button.isEnabled()


def test_settings_that_fit_one_cell_only(dialog, monkeypatch) -> None:
    def shifted(setup: CalculationSetupDialog) -> None:
        setup.kmode.setCurrentIndex(setup.kmode.findData("mesh"))
        setup.kshift.setCurrentIndex(1)

    press_run(monkeypatch, shifted)
    dialog.setup_button.click()
    assert "k-point spacing" in dialog.status.text()
    assert not dialog.queue_button.isEnabled()


def test_add_files(dialog, tmp_path, monkeypatch) -> None:
    good, bad = tmp_path / "si.cif", tmp_path / "bad.cif"
    write(good, bulk("Si", "diamond", a=5.6))
    bad.write_text("nothing")
    monkeypatch.setattr(dialog, "ask_files", lambda: [str(good), str(bad)])
    dialog.add_button.click()
    assert dialog.table.rowCount() == 4
    assert len(dialog.ticked()) == 2
    assert "bad.cif" in dialog.issues.toPlainText()


def test_main_window_queues_a_batch(qtbot, config, tmp_path, monkeypatch) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.config = config
    window.job_manager.config = config
    monkeypatch.setattr(window, "pseudo_library", lambda refresh=True: _library())
    project = Project.create(tmp_path / "p.pwgui")
    for a in (5.4, 5.5, 5.6):
        project.add_structure(crystal(a))
    window.set_project(project)
    press_run(monkeypatch)

    def fake_exec(dialog: BatchDialog) -> int:
        assert dialog.table.rowCount() == 3
        dialog.tick_all.click()
        dialog.setup_button.click()
        qtbot.waitUntil(dialog.queue_button.isEnabled, timeout=10000)
        dialog.name_edit.setText("cells")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(BatchDialog, "exec", fake_exec)
    window.act_batch.trigger()
    (batch,) = project.list_batches()
    assert batch.name == "cells"
    assert len(project.batch_members(batch.id)) == 3
    qtbot.waitUntil(
        lambda: {m.status for m in project.batch_members(batch.id)} == {"finished"}, timeout=30000
    )


def test_without_a_project(qtbot, config, library) -> None:
    from pwgui.core.batch import plan_batch
    from pwgui.core.qe.options import CalcOptions

    window = MainWindow()
    qtbot.addWidget(window)
    window.config = config
    plan = plan_batch([crystal(5.4), crystal(5.5)], CalcOptions(), library)
    jobs = window.queue_batch(plan, RunSpec(), "cells")
    assert [j.name for j in jobs] == ["Si 5.4", "Si 5.5"]
    qtbot.waitUntil(lambda: all(j.finished for j in jobs), timeout=30000)


def _library() -> PseudoLibrary:
    lib = PseudoLibrary([DATA / "pseudos"])
    lib.refresh()
    return lib
