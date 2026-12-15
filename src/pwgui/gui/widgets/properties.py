# SPDX-License-Identifier: GPL-3.0-or-later
"""Properties dock: summary of the active structure (cell, composition, symmetry)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFormLayout, QLabel, QVBoxLayout, QWidget

from pwgui.core.structure.model import Structure
from pwgui.core.structure.symmetry import symmetry_info
from pwgui.errors import StructureError

FIELDS = (
    ("formula", "Formula"),
    ("nat", "Atoms"),
    ("species", "Species (QE kinds)"),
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
            value.setWordWrap(True)
            self.values[key] = value
            self.form.addRow(label, value)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self.placeholder)
        layout.addLayout(self.form)
        layout.addStretch(1)
        self.show_structure(None)

    def show_structure(self, structure: Structure | None) -> None:
        self.placeholder.setVisible(structure is None)
        for i in range(self.form.rowCount()):
            self.form.setRowVisible(i, structure is not None)
        if structure is None:
            return
        s = structure
        a, b, c, alpha, beta, gamma = s.cellpar()
        table = s.kind_table()
        species = ", ".join(k if k == table[k] else f"{k} ({table[k]})" for k in s.species)
        try:
            info = symmetry_info(s)
            spacegroup = f"{info}, {info.crystal_system}"
            tip = f"Hall {info.hall} · point group {info.pointgroup} · {info.n_operations} ops"
        except StructureError as exc:
            spacegroup, tip = "unknown", str(exc)
        self.values["formula"].setText(s.formula)
        self.values["nat"].setText(str(s.nat))
        self.values["species"].setText(species)
        self.values["spacegroup"].setText(spacegroup)
        self.values["spacegroup"].setToolTip(tip)
        self.values["lengths"].setText(f"{a:.4f}, {b:.4f}, {c:.4f}")
        self.values["angles"].setText(f"{alpha:.2f}, {beta:.2f}, {gamma:.2f}")
        self.values["volume"].setText(f"{s.volume:.3f}")
        self.values["density"].setText(f"{s.density:.3f}")
        self.values["pbc"].setText(" ".join("yes" if p else "no" for p in s.pbc))
