# SPDX-License-Identifier: GPL-3.0-or-later
"""GUI-only state stored with QSettings: window layout and theme.

Everything shared with the CLI (QE executables, MPI launcher, pseudopotential directories) lives in
:class:`pwgui.config.Config` instead.
"""

from __future__ import annotations

from PySide6.QtCore import QSettings

from pwgui.gui.theme import ThemeMode


class GuiSettings:
    def __init__(self, settings: QSettings | None = None) -> None:
        self.q = settings or QSettings()

    @property
    def theme(self) -> ThemeMode:
        try:
            return ThemeMode(str(self.q.value("ui/theme", ThemeMode.SYSTEM.value)))
        except ValueError:
            return ThemeMode.SYSTEM

    @theme.setter
    def theme(self, mode: ThemeMode) -> None:
        self.q.setValue("ui/theme", mode.value)
