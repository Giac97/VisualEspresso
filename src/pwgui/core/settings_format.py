# SPDX-License-Identifier: GPL-3.0-or-later
"""Format numbers of the settings files (``config.toml`` and the GUI's QSettings).

Both files carry a top-level ``format`` number. ``steps[i]`` turns the values of format ``i`` into
format ``i + 1``, as ``MIGRATIONS`` does for projects: never edit a released step, append a new
one. A file without a number is format 0. Migration happens in memory: a file changes only when
settings are saved, and a file of another format is copied first (:func:`backup`).
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

#: the key of the number in both files
FORMAT_KEY = "format"
Step = Callable[[dict[str, Any]], dict[str, Any]]


def add_number(values: dict[str, Any]) -> dict[str, Any]:
    """0 → 1: the number itself; every other value stays as it is."""
    return values


def migrate(values: Mapping[str, Any], version: int, steps: Sequence[Step]) -> dict[str, Any]:
    """``values`` of format ``version`` in the current format, without the number. Values of a
    newer format are returned as they are."""
    current = {k: v for k, v in values.items() if k != FORMAT_KEY}
    for step in steps[version:]:
        current = step(current)
    return current


def newer_note(where: str | Path, version: int, supported: int) -> str:
    """What to tell the user about a file of a newer format."""
    return (
        f"{where} was written by a newer version of PWGui (format {version}; this version knows "
        f"up to {supported}). What it understands is used, the rest is ignored. The file is copied "
        "before this version changes it."
    )


def backup(path: Path, label: str) -> Path:
    """Copy ``path`` to ``<name>.<label>.bak`` beside it and return the copy. An earlier copy with
    other content is kept: the new one gets a number."""
    content = path.read_bytes()
    target = path.with_name(f"{path.name}.{label}.bak")
    n = 1
    while target.exists():
        if target.read_bytes() == content:
            return target
        n += 1
        target = path.with_name(f"{path.name}.{label}-{n}.bak")
    shutil.copy2(path, target)
    return target


__all__ = ["FORMAT_KEY", "Step", "add_number", "backup", "migrate", "newer_note"]
