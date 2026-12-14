# SPDX-License-Identifier: GPL-3.0-or-later
"""GUI-side settings on QSettings.

Only *GUI state* (window layout, theme) belongs here permanently. The QE and pseudopotential
entries are interim: they move to ``pwgui.config.Config`` (TOML, shared with the CLI) in M0 WP2.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings

from pwgui.gui import _interim
from pwgui.gui.theme import ThemeMode


class GuiSettings:
    def __init__(self, settings: QSettings | None = None) -> None:
        self.q = settings or QSettings()

    # --- GUI state (stays here)
    @property
    def theme(self) -> ThemeMode:
        try:
            return ThemeMode(str(self.q.value("ui/theme", ThemeMode.SYSTEM.value)))
        except ValueError:
            return ThemeMode.SYSTEM

    @theme.setter
    def theme(self, mode: ThemeMode) -> None:
        self.q.setValue("ui/theme", mode.value)

    # --- interim, TODO(M0 WP2): move to pwgui.config.Config
    @property
    def qe_bin_dir(self) -> str:
        return str(self.q.value("qe/bin_dir", ""))

    @qe_bin_dir.setter
    def qe_bin_dir(self, value: str) -> None:
        self.q.setValue("qe/bin_dir", value)

    @property
    def mpirun(self) -> str:
        return str(self.q.value("qe/mpirun", ""))

    @mpirun.setter
    def mpirun(self, value: str) -> None:
        self.q.setValue("qe/mpirun", value)

    @property
    def pseudo_dirs(self) -> list[Path]:
        raw = self.q.value("pseudos/dirs", None)
        if not raw:
            return _interim.default_pseudo_dirs()
        items: list[object] = list(raw) if isinstance(raw, list | tuple) else [raw]
        return [Path(str(p)).expanduser() for p in items if str(p).strip()]

    @pseudo_dirs.setter
    def pseudo_dirs(self, dirs: list[Path]) -> None:
        self.q.setValue("pseudos/dirs", [str(d) for d in dirs])
