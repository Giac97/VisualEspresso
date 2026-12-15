# SPDX-License-Identifier: GPL-3.0-or-later
"""GUI tests run offscreen, without OpenGL, and with throw-away settings."""

import os
import shutil
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PWGUI_NO_3D", "1")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QCoreApplication, QSettings

pytestmark = pytest.mark.gui


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path))
    QCoreApplication.setOrganizationName("PWGuiTest")
    QCoreApplication.setApplicationName("PWGuiTest")
    pseudo = tmp_path / "pseudo"
    shutil.copytree(Path(__file__).parents[1] / "data" / "pseudos", pseudo)
    monkeypatch.setenv("ESPRESSO_PSEUDO", str(pseudo))
    # Never probe a real pw.x from GUI tests: point QE at an empty directory by default.
    empty_bin = tmp_path / "qe-bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(empty_bin))
    return tmp_path


@pytest.fixture(autouse=True)
def no_modal_message_boxes(monkeypatch):
    """A message box nobody patched would wait forever offscreen: fail the test instead."""
    from PySide6.QtWidgets import QMessageBox

    def refuse(box, *args, **kwargs):
        raise AssertionError(f"unexpected modal message box: {box.text()!r}")

    monkeypatch.setattr(QMessageBox, "exec", refuse)
