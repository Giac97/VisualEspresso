# SPDX-License-Identifier: GPL-3.0-or-later
"""GUI-only state stored with QSettings: window layout, theme and recent projects.

Everything shared with the CLI (QE executables, MPI launcher, pseudopotential directories) lives in
:class:`pwgui.config.Config` instead.
"""

from __future__ import annotations

import json
from pathlib import Path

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

    # ------------------------------------------------------------------ recent projects
    MAX_RECENT = 8

    @property
    def recent_projects(self) -> list[Path]:
        """Most recent first (paths as stored; they may no longer exist)."""
        try:
            data = json.loads(str(self.q.value("projects/recent", "[]")))
        except json.JSONDecodeError:
            return []
        return [Path(p) for p in data if isinstance(p, str)] if isinstance(data, list) else []

    def _store_recent(self, paths: list[Path]) -> None:
        self.q.setValue("projects/recent", json.dumps([str(p) for p in paths]))

    def add_recent_project(self, path: Path) -> None:
        path = Path(path).absolute()
        rest = [p for p in self.recent_projects if p != path]
        self._store_recent([path, *rest][: self.MAX_RECENT])

    def remove_recent_project(self, path: Path) -> None:
        path = Path(path).absolute()
        self._store_recent([p for p in self.recent_projects if p != path])

    def clear_recent_projects(self) -> None:
        self._store_recent([])

    @property
    def reopen_last_project(self) -> bool:
        """Reopen the most recent project at start (default on)."""
        value = self.q.value("projects/reopen_last", True)
        return value if isinstance(value, bool) else str(value).lower() in ("true", "1")

    @reopen_last_project.setter
    def reopen_last_project(self, on: bool) -> None:
        self.q.setValue("projects/reopen_last", bool(on))
