# SPDX-License-Identifier: GPL-3.0-or-later
"""Properties dock: summary of the active structure (cell, composition, symmetry)."""

from __future__ import annotations

from ase import Atoms
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFormLayout, QLabel, QVBoxLayout, QWidget

from pwgui.gui import _interim

FIELDS = (
    ("formula", "Formula"),
    ("nat", "Atoms"),
    ("spacegroup", "Space group"),
    ("lengths", "a, b, c (Å)"),
    ("angles", "α, β, γ (°)"),
    ("volume", "Volume (Å³)"),
    ("density", "Density (g/cm³)"),
    ("pbc", "Periodic"),
)


class PropertiesPanel(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.placeholder = QLabel("Select a structure to see its properties.", self)
        self.placeholder.setProperty("role", "muted")
        self.placeholder.setWordWrap(True)
        self.form = QFormLayout()
        self.form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self.values: dict[str, QLabel] = {}
        for key, label in FIELDS:
            value = QLabel("—", self)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.values[key] = value
            self.form.addRow(label, value)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self.placeholder)
        layout.addLayout(self.form)
        layout.addStretch(1)
        self.show_atoms(None)

    def show_atoms(self, atoms: Atoms | None) -> None:
        self.placeholder.setVisible(atoms is None)
        for i in range(self.form.rowCount()):
            self.form.setRowVisible(i, atoms is not None)
        if atoms is None:
            return
        s = _interim.structure_summary(atoms)
        self.values["formula"].setText(s.formula)
        self.values["nat"].setText(str(s.nat))
        self.values["spacegroup"].setText(s.spacegroup)
        self.values["lengths"].setText(", ".join(f"{x:.4f}" for x in s.lengths))
        self.values["angles"].setText(", ".join(f"{x:.2f}" for x in s.angles))
        self.values["volume"].setText(f"{s.volume:.3f}")
        self.values["density"].setText(f"{s.density:.3f}")
        self.values["pbc"].setText(" ".join("yes" if p else "no" for p in s.pbc))
