# SPDX-License-Identifier: GPL-3.0-or-later
"""Properties dock: summary of the active structure (cell, composition, symmetry), or of the
calculation selected in the project tree (status and key results from its stored results)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFormLayout, QLabel, QVBoxLayout, QWidget

from pwgui.core.project.store import CalculationRecord
from pwgui.core.qe.results import results_table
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
        self.calc_title = QLabel(self)
        self.calc_title.setProperty("role", "heading")
        self.calc_title.setWordWrap(True)
        self.calc_form = QFormLayout()
        self.calc_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self.placeholder)
        layout.addLayout(self.form)
        layout.addWidget(self.calc_title)
        layout.addLayout(self.calc_form)
        layout.addStretch(1)
        self.show_structure(None)

    def _clear_calculation(self) -> None:
        while self.calc_form.rowCount():
            self.calc_form.removeRow(0)
        self.calc_title.hide()
        self._calc_rows: list[tuple[str, str]] = []

    def show_calculation(self, record: CalculationRecord, calculation: str | None = None) -> None:
        """Show a project calculation: name, status, type and its key results (core
        :func:`results_table` of the stored results; nothing is re-parsed)."""
        from pwgui.gui.widgets.project_explorer import STATUS_TEXT

        self.placeholder.hide()
        for i in range(self.form.rowCount()):
            self.form.setRowVisible(i, False)
        self._clear_calculation()
        self.calc_title.setText(record.label)
        self.calc_title.show()
        results = record.results or {}
        status = STATUS_TEXT.get(record.status, record.status)
        if results.get("summary") and record.status not in ("draft", "queued"):
            status += f" ({results['summary']})"
        rows: list[tuple[str, str]] = [("Status", status)]
        if calculation:
            rows.append(("Calculation", calculation))
        if record.finished_at:
            rows.append(("Finished", record.finished_at.replace("T", " ")[:16]))
        rows += [(r.label, f"{r.text} {r.unit}".strip()) for r in results_table(results)]
        if record.qe_version and not any(label == "QE version" for label, _ in rows):
            rows.append(("QE version", record.qe_version))
        for diagnosis in results.get("diagnoses") or []:
            rows.append(("Diagnosis", f"{diagnosis.get('message', '')} ({diagnosis.get('code')})"))
        rows.append(("Work directory", str(record.workdir)))
        self._calc_rows = rows
        for label, text in rows:
            value = QLabel(text, self)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            value.setWordWrap(True)
            self.calc_form.addRow(label, value)

    def calculation_rows(self) -> list[tuple[str, str]]:
        """The rows shown for a calculation (for tests and accessibility)."""
        return list(self._calc_rows)

    def show_structure(self, structure: Structure | None) -> None:
        self._clear_calculation()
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
