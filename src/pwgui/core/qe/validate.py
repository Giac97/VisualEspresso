# SPDX-License-Identifier: GPL-3.0-or-later
"""Validation issues for QE inputs.

An :class:`Issue` has a stable ``code`` (tests and the GUI rely on it, never on the message) and a
``where`` locating it: ``"system.ecutrho"`` (namelist.variable), ``"kind:Fe1"``, ``"site:3"``
(0-based), ``"kpoints"``, ``"pseudos"``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

Level = Literal["error", "warning", "info"]
LEVEL_PREFIX = {"error": "Error", "warning": "Warning", "info": "Note"}


@dataclass(frozen=True)
class Issue:
    """A validation problem: ``code`` is stable (tests use it), ``where`` e.g. ``system.ecutwfc``.

    ``str(issue)`` gives "Error: message [where]", so meaning never depends on color alone.
    """

    level: Level
    code: str
    message: str
    where: str | None = None

    def __str__(self) -> str:
        loc = f" [{self.where}]" if self.where else ""
        return f"{LEVEL_PREFIX[self.level]}: {self.message}{loc}"


def has_errors(issues: Iterable[Issue]) -> bool:
    """True if any issue is an error (writers then refuse to write unless forced)."""
    return any(i.level == "error" for i in issues)


__all__ = ["LEVEL_PREFIX", "Issue", "Level", "has_errors"]
