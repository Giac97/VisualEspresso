# SPDX-License-Identifier: GPL-3.0-or-later
"""Bader charges (M5 WP9): one row per atom, as core ``load_bader`` read them. Tests read
``table`` and ``summary``."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.workflow.bader_data import BaderData

COLUMNS = [
    "Atom",
    "Species",
    "Valence (e)",
    "Basin (e)",
    "Net charge (e)",
    "Volume (Å³)",
    "Min. distance (Å)",
]


def bader_summary(data: BaderData) -> str:
    if data.charge is None:
        return data.error
    mode = (
        "all-electron partition (PAW)"
        if data.all_electron
        else "valence pseudo-density (no core: approximate near the nuclei)"
    )
    text = f"{mode}  ·  {data.electrons:.3f} electrons on the grid"
    if data.coarse:
        text += (
            f"  ·  Error: {100 * data.grid_error:+.2f} % against the valence count: the grid "
            "is too coarse, raise ecutrho"
        )
    if data.vacuum_volume > 0:
        text += f"  ·  vacuum {data.vacuum_charge:.3f} e in {data.vacuum_volume:.1f} Å³"
    return text


class BaderDocument(QWidget):
    """The charges of one workflow's atoms."""

    def __init__(self, data: BaderData, workdir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data = data
        self.workdir = Path(workdir)
        title = QLabel(data.name, self)
        title.setProperty("role", "heading")
        self.summary = QLabel(bader_summary(data), self)
        self.summary.setWordWrap(True)
        self.table = QTableWidget(0, len(COLUMNS), self)
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._fill()
        note = QLabel(
            "Net charge = valence electrons of the neutral atom − electrons in the basin "
            "(positive: cation). Bader charges are a partition, not an oxidation state.",
            self,
        )
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        column = QVBoxLayout(self)
        column.addWidget(title)
        column.addWidget(self.summary)
        column.addWidget(self.table, 1)
        column.addWidget(note)

    def _fill(self) -> None:
        d = self.data
        if d.charge is None or d.net is None or d.valence is None:
            return
        assert d.volume is not None
        assert d.min_distance is not None
        self.table.setRowCount(len(d.charge))
        for i in range(len(d.charge)):
            cells = [
                str(i + 1),
                d.kinds[i] if i < len(d.kinds) else "",
                f"{d.valence[i]:.3f}",
                f"{d.charge[i]:.4f}",
                f"{d.net[i]:+.4f}",
                f"{d.volume[i]:.3f}",
                f"{d.min_distance[i]:.3f}",
            ]
            for c, text in enumerate(cells):
                self.table.setItem(i, c, QTableWidgetItem(text))

    def rows(self) -> list[list[str]]:
        return [
            [
                item.text() if (item := self.table.item(r, c)) is not None else ""
                for c in range(self.table.columnCount())
            ]
            for r in range(self.table.rowCount())
        ]

    def restyle(self) -> None:
        pass


__all__ = ["BaderDocument", "bader_summary"]
