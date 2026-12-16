# SPDX-License-Identifier: GPL-3.0-or-later
"""Hubbard U from hp.x (M5 WP5): U per kind and per site, as core ``load_hubbard`` read them.

"Use Computed U…" asks for a new calculation with these values on the HUBBARD card
(``use_requested``; MainWindow applies core ``computed_u_options``).
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.workflow.hubbard import HubbardData

RIGHT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter


def hubbard_summary(data: HubbardData) -> str:
    projector = data.calculation.hubbard.projector if data.calculation.hubbard else "?"
    mesh = "×".join(map(str, data.q_mesh)) if data.q_mesh else "?"
    text = f"hp.x linear response  ·  {mesh} q-points  ·  {projector} projectors"
    return text if data.result is not None else f"{text}  ·  {data.error}"


class HubbardDocument(QWidget):
    """U per kind (what a new calculation uses) and per site (hp.x's table)."""

    use_requested = Signal(object)  # HubbardData

    def __init__(self, data: HubbardData, workdir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data = data
        self.workdir = Path(workdir)
        self.title = QLabel(data.name, self)
        self.title.setProperty("role", "heading")
        self.summary = QLabel(hubbard_summary(data), self)
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        notes = [f"Warning: {n}" for n in data.notes]
        self.warnings = QLabel("\n".join(notes), self)
        self.warnings.setWordWrap(True)
        self.warnings.setProperty("role", "issue-warning")
        self.warnings.setVisible(bool(notes))

        self.kinds = self._table(["Kind", "Manifold", "U (eV)", "Sites"])
        self.sites = self._table(["Site", "Kind", "U (eV)", "Spin", "hp.x type"])
        result = data.result
        if result is not None:
            u = result.u_by_kind()
            card = data.calculation.hubbard
            manifolds = {k: m for (k, m) in card.u} if card is not None else {}
            rows = []
            for kind, value in u.items():
                sites = [s for s in result.sites if s.kind == kind]
                manifold = sites[0].manifold or manifolds.get(kind, "")
                rows.append([kind, manifold, f"{value:.3f}", ", ".join(str(s.site) for s in sites)])
            self._fill(self.kinds, rows, numeric={2})
            self.kinds.setMaximumHeight(
                self.kinds.horizontalHeader().sizeHint().height()
                + sum(self.kinds.rowHeight(r) for r in range(len(rows)))
                + 2 * self.kinds.frameWidth()
                + 4
            )
            self._fill(
                self.sites,
                [
                    [str(s.site), s.kind, f"{s.u_ev:.4f}", f"{s.spin:+d}", s.new_kind]
                    for s in result.sites
                ],
                numeric={0, 2},
            )
        self.use_button = QPushButton("Use Computed U…", self)
        self.use_button.setToolTip(
            "A new calculation like the one hp.x read, with these U values on the HUBBARD card"
        )
        self.use_button.setEnabled(data.hubbard is not None)
        self.use_button.clicked.connect(lambda: self.use_requested.emit(self.data))

        caption = QLabel(
            "U per kind, as a new calculation uses it (the mean over the kind's sites):", self
        )
        caption.setProperty("role", "muted")
        site_caption = QLabel(
            "hp.x's table: sites of one kind that it finds equivalent share an hp.x type.", self
        )
        site_caption.setProperty("role", "muted")
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.use_button)
        column = QVBoxLayout(self)
        column.addWidget(self.title)
        column.addWidget(self.summary)
        column.addWidget(self.warnings)
        column.addWidget(caption)
        column.addWidget(self.kinds)
        column.addWidget(site_caption)
        column.addWidget(self.sites, 1)
        column.addLayout(buttons)

    def _table(self, headers: list[str]) -> QTableWidget:
        table = QTableWidget(0, len(headers), self)
        table.setHorizontalHeaderLabels(headers)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)
        return table

    @staticmethod
    def _fill(table: QTableWidget, rows: list[list[str]], numeric: set[int]) -> None:
        table.setRowCount(len(rows))
        for r, cells in enumerate(rows):
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c in numeric:
                    item.setTextAlignment(RIGHT)
                table.setItem(r, c, item)


__all__ = ["HubbardDocument", "hubbard_summary"]
