# SPDX-License-Identifier: GPL-3.0-or-later
"""Fill with Molecules (Packmol) and Quick Relaxation (xTB), with fake programs."""

import numpy as np
import pytest
from ase import Atoms
from PySide6.QtWidgets import QDialog

from pwgui.config import Config
from pwgui.core.structure.model import Structure
from pwgui.gui.dialogs.builders import PackDialog, XtbDialog
from pwgui.gui.main_window import MainWindow

BOX = Structure.from_ase(
    Atoms("He2", [[2, 2, 4.0], [6, 6, 7.0]], cell=[10, 10, 20], pbc=True), label="helium"
)


@pytest.fixture
def cfg(fake_builders) -> Config:
    return Config(packmol_bin_dir=fake_builders, tblite_bin_dir=fake_builders)


def codes(dialog) -> list[str]:
    return [i.code for i in dialog.issues()]


def test_pack_runs_and_a_change_makes_it_stale(qtbot, cfg) -> None:
    dialog = PackDialog(cfg, None)
    qtbot.addWidget(dialog)
    assert dialog.mode.findData("around") == -1  # nothing to go around
    assert not dialog.build_button.isEnabled()
    dialog.run_button.click()
    assert dialog.stop_button.isEnabled()
    qtbot.waitUntil(dialog.build_button.isEnabled)
    built = dialog.structure()
    assert built is not None
    assert built.nat == 48
    assert "1.000 g/cm³" in dialog.summary.text()
    dialog.seed.setValue(2)
    dialog.refresh()
    assert not dialog.build_button.isEnabled()
    dialog.seed.setValue(1)
    dialog.refresh()
    assert dialog.structure() is built


def test_pack_around_a_structure_with_a_molecule_from_a_file(qtbot, cfg, tmp_path) -> None:
    path = tmp_path / "mine.xyz"
    path.write_text("2\n\nH 0 0 0\nF 0 0 0.92\n")
    dialog = PackDialog(cfg, BOX)
    qtbot.addWidget(dialog)
    dialog.ask_file = lambda: str(path)
    dialog._remove()
    dialog.file_button.click()
    dialog.mode.setCurrentIndex(dialog.mode.findData("around"))
    assert dialog.spec().z_range is None  # the whole cell
    dialog.heights[0].setValue(8)
    assert dialog.spec().z_range == (8, 20)
    dialog.start()
    qtbot.waitUntil(dialog.build_button.isEnabled)
    built = dialog.structure()
    assert built is not None
    assert built.symbols == ["He", "He", "H", "F"]


def test_failure_and_missing_program_are_shown(qtbot, cfg, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "packmol")
    dialog = PackDialog(cfg, None)
    qtbot.addWidget(dialog)
    dialog.start()
    qtbot.waitUntil(lambda: codes(dialog) == ["packmol.failed"])
    assert not dialog.build_button.isEnabled()
    assert dialog.run_button.isEnabled()
    missing = PackDialog(Config(packmol_bin_dir=tmp_path), None)
    qtbot.addWidget(missing)
    assert codes(missing) == ["codes.missing"]
    assert not missing.run_button.isEnabled()


def test_xtb_relaxes_and_can_be_stopped(qtbot, cfg, monkeypatch) -> None:
    dialog = XtbDialog(cfg, BOX)
    qtbot.addWidget(dialog)
    dialog.start()
    qtbot.waitUntil(dialog.build_button.isEnabled, timeout=30000)
    built = dialog.structure()
    assert built is not None
    assert np.allclose(built.positions[:, 2], 5, atol=0.05)
    assert "moved by up to 2.0" in dialog.summary.text()
    monkeypatch.setenv("PWGUI_FAKE_SLEEP", "30")
    dialog.steps.setValue(50)
    dialog.start()
    assert dialog.running
    dialog.stop()
    assert not dialog.running
    assert dialog.structure() is None


def test_unconverged_relaxation_is_a_warning(qtbot, cfg) -> None:
    dialog = XtbDialog(cfg, BOX)
    qtbot.addWidget(dialog)
    dialog.steps.setValue(1)
    dialog.fmax.setValue(0.001)
    dialog.start()
    qtbot.waitUntil(dialog.build_button.isEnabled)
    assert codes(dialog) == ["xtb.not_converged"]


@pytest.mark.parametrize("kind", ["pack", "xtb"])
def test_window_opens_the_result(qtbot, cfg, monkeypatch, kind) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    monkeypatch.setattr(MainWindow, "ask_save_structures", lambda self, docs: "discard")
    window.config = cfg
    assert window.build_actions["pack"].isEnabled()
    assert not window.build_actions["xtb"].isEnabled()
    window.open_structure(BOX, "test")
    cls = PackDialog if kind == "pack" else XtbDialog

    def run(dialog) -> QDialog.DialogCode:
        dialog.start()
        qtbot.waitUntil(dialog.build_button.isEnabled, timeout=30000)
        dialog._accept()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(cls, "exec", run)
    built = window.open_builder(kind)
    assert built is not None
    doc = window.current_structure()
    assert doc is not None
    assert doc.structure.id == built.id
    assert built.provenance.get("parent") == (BOX.id if kind == "xtb" else None)
