# SPDX-License-Identifier: GPL-3.0-or-later
"""GUI-only state stored with QSettings: window layout, theme and recent projects.

The values carry a ``format`` number, and :data:`MIGRATIONS` reads those of an older version
(:mod:`pwgui.core.settings_format`). Opening the settings never writes. The first change copies the
file of another format, then brings the values to this one. Always go through ``value`` and
``set_value``, never through ``q``.

Everything shared with the CLI (QE executables, MPI launcher, pseudopotential directories) lives in
:class:`pwgui.config.Config` instead.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from PySide6.QtCore import QSettings

from pwgui.core.settings_format import (
    FORMAT_KEY,
    Step,
    add_number,
    backup,
    migrate,
    newer_note,
)
from pwgui.gui.theme import ThemeMode

log = logging.getLogger("pwgui.gui")

#: ``MIGRATIONS[i]`` turns the values (key → value) of format ``i`` into format ``i + 1``. Never
#: edit a released step: append a new one.
MIGRATIONS: list[Step] = [add_number]


class GuiSettings:
    def __init__(self, settings: QSettings | None = None) -> None:
        self.q = settings or QSettings()
        #: what to tell the user about the stored settings
        self.notes: tuple[str, ...] = ()
        self._version = 0
        #: the stored values in this format, until the first change writes them
        self._migrated: dict[str, Any] | None = None
        self._read()
        if self._version > len(MIGRATIONS):
            self.notes = (newer_note("The window settings", self._version, len(MIGRATIONS)),)

    # ------------------------------------------------------------------ values and their format
    def _read(self) -> None:
        self._version, self._migrated = self._stored_version(), None
        if self._version < len(MIGRATIONS):
            self._migrated = migrate(self._stored(), self._version, MIGRATIONS)

    def _stored_version(self) -> int:
        try:
            return max(0, int(str(self.q.value(FORMAT_KEY, 0))))
        except ValueError:
            return 0

    def _stored(self) -> dict[str, Any]:
        return {key: self.q.value(key) for key in self.q.allKeys() if key != FORMAT_KEY}

    def value(self, key: str, default: Any = None) -> Any:
        if self._migrated is not None:
            return self._migrated.get(key, default)
        return self.q.value(key, default)

    def set_value(self, key: str, value: Any) -> None:
        if self._version == len(MIGRATIONS) or self._to_this_format():
            self.q.setValue(key, value)

    def _to_this_format(self) -> bool:
        """Copy the stored file and bring its values to this format; False if it cannot be copied:
        then the settings of this session are not stored."""
        self.q.sync()
        self._read()  # another PWGui may have done it since
        if self._version == len(MIGRATIONS):
            return True
        path = Path(self.q.fileName())  # a registry key on Windows: no file to copy
        if path.is_file():
            try:
                copy = backup(path, f"format-{self._version}")
            except OSError as exc:
                log.warning("Window settings are not saved: cannot copy %s (%s).", path, exc)
                return False
            log.info("%s: the previous file is kept as %s.", path, copy)
        if self._migrated is not None:
            stored = self._stored()
            for key in stored.keys() - self._migrated.keys():
                self.q.remove(key)
            for key, value in self._migrated.items():
                if key not in stored or stored[key] != value:
                    self.q.setValue(key, value)
        self.q.setValue(FORMAT_KEY, len(MIGRATIONS))
        self._version, self._migrated = len(MIGRATIONS), None
        return True

    @property
    def theme(self) -> ThemeMode:
        try:
            return ThemeMode(str(self.value("ui/theme", ThemeMode.SYSTEM.value)))
        except ValueError:
            return ThemeMode.SYSTEM

    @theme.setter
    def theme(self, mode: ThemeMode) -> None:
        self.set_value("ui/theme", mode.value)

    # ------------------------------------------------------------------ recent projects
    MAX_RECENT = 8

    @property
    def recent_projects(self) -> list[Path]:
        """Most recent first (paths as stored; they may no longer exist)."""
        try:
            data = json.loads(str(self.value("projects/recent", "[]")))
        except json.JSONDecodeError:
            return []
        return [Path(p) for p in data if isinstance(p, str)] if isinstance(data, list) else []

    def _store_recent(self, paths: list[Path]) -> None:
        self.set_value("projects/recent", json.dumps([str(p) for p in paths]))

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
        value = self.value("projects/reopen_last", True)
        return value if isinstance(value, bool) else str(value).lower() in ("true", "1")

    @reopen_last_project.setter
    def reopen_last_project(self, on: bool) -> None:
        self.set_value("projects/reopen_last", bool(on))
